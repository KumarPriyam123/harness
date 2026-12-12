"""Harness v8 step 3: does a gradient key pick a better 1,792-neuron MLP mask than activity?

Pre-registered in runs/research-2026-12-09T22-14-34-106Z-FA2Yd9/report.md (step 3). The plan put this on a T4; it runs
on the CPU instead, one layer at a time, with the documents, masks and per-arm losses that steps 1-2 saved
(v8_masks_cpu.py, Result 17), so every comparison is paired with the same windows. Key, per MLP neuron:
    mean over calibration tokens of |a * dL/da|,  a = post-SwiGLU activation, L = summed next-token loss (nats)
of the dense child on the same mixed windows as child_mixed, separately for halves A and B. The mask keeps the top
1,792 per layer (ties: lower index).
Rule, fixed before the run: PROMOTE only if grad_mixed passes the v8 loss rule against child_mixed and against the
stronger incumbent child_l2batch: mean gain >= 0.02 nats/byte, simultaneous 95% interval (Bonferroni over these 2
comparisons) above 0, a positive gain with both halves' masks, no domain losing more than 0.02. If the upper bound
against an incumbent is below 0.02, a material gain over it is ruled out. MATH is reported separately.

Also stored for later, not evaluated: the signed sum of a * dL/da and the L2-over-documents form of |a * dL/da|.

    python v8_gradient_cpu.py --scratch DIR --check   # gradients vs finite differences of the plain forward pass
    python v8_gradient_cpu.py --scratch DIR           # keys, masks, masked losses, verdict (resumable)
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

import v8_masks_cpu as v8
from cohort import M
from qwen35_cpu import Qwen35

HERE = Path(__file__).parent
ARM = "grad_mixed"
INCUMBENTS = ["child_mixed", "child_l2batch"]


class CachedQwen35(Qwen35):
    """Keeps the current layer's weights in memory, for passes that go layer by layer over several batches."""
    def __init__(self, folder):
        super().__init__(folder)
        self._layer, self._w = None, {}

    def W(self, l, s):
        if l != self._layer:
            self._layer, self._w = l, {}
        if s not in self._w:
            self._w[s] = super().W(l, s)
        return self._w[s]

    def layer(self, l, h, cs):
        """One decoder layer; returns the output and the post-SwiGLU activation."""
        x = self.norm1p(h, self.W(l, "input_layernorm.weight"))
        h = h + (self.attention(l, x, cs) if self.c["layer_types"][l] == "full_attention" else self.deltanet(l, x))
        x = self.norm1p(h, self.W(l, "post_attention_layernorm.weight"))
        a = F.silu(x @ self.W(l, "mlp.gate_proj.weight").T) * (x @ self.W(l, "mlp.up_proj.weight").T)
        return h + a @ self.W(l, "mlp.down_proj.weight").T, a

    def loss_grad(self, h, ids, mask, chunk=16384):
        """Summed next-token NLL (nats) and its gradient with respect to the last hidden states h."""
        with torch.enable_grad():
            hg = h.detach().requires_grad_(True)
            x = self.norm1p(hg, self.T(self.norm_key))
        xs, tgt, m = x.detach()[:, :-1], ids[:, 1:], mask[:, 1:].float()
        r, key = self.idx[self.emb_key], self.emb_key
        V = r.shape(key)[0]
        lse = torch.full(xs.shape[:2], float("-inf"))
        tl = torch.zeros(xs.shape[:2])
        for a in range(0, V, chunk):
            z = xs @ r.rows(key, a, min(V, a + chunk)).float().T
            lse = torch.logaddexp(lse, torch.logsumexp(z, -1))
            inside = (tgt >= a) & (tgt < a + chunk)
            tl[inside] = z[inside, tgt[inside] - a]
        g = torch.zeros_like(xs)
        for a in range(0, V, chunk):
            E = r.rows(key, a, min(V, a + chunk)).float()
            p = (xs @ E.T - lse[..., None]).exp()
            inside = (tgt >= a) & (tgt < a + chunk)
            p[inside, tgt[inside] - a] -= 1.0
            g += p @ E
        gx = torch.zeros_like(x)
        gx[:, :-1] = g * m[..., None]
        x.backward(gx)
        return float(((lse - tl) * m).sum()), hg.grad


def gradient_keys(model, docs, batch=2, log=None):
    """Per layer and neuron: mean |a dL/da|, summed a dL/da, and L2 over documents per position then mean."""
    L, inter = model.c["num_hidden_layers"], model.c["intermediate_size"]
    T = max(map(len, docs))
    cs = model.rope(T)
    parts = []
    for i in range(0, len(docs), batch):
        b = docs[i:i + batch]
        ids = torch.zeros(len(b), T, dtype=torch.long)
        mask = torch.zeros(len(b), T, dtype=torch.bool)
        for j, d in enumerate(b):
            ids[j, :len(d)] = torch.tensor(d)
            mask[j, :len(d)] = True
        parts.append(dict(ids=ids, mask=mask, h=[model.embed(ids)]))
    for l in range(L):
        for p in parts:
            p["h"].append(model.layer(l, p["h"][-1], cs)[0])
    loss = 0.0
    for p in parts:
        nll, p["g"] = model.loss_grad(p["h"].pop(), p["ids"], p["mask"])
        loss += nll
    if log:
        log("forward passes and loss gradients done")
    s_abs = torch.zeros(L, inter, dtype=torch.float64)
    s_sgn = torch.zeros(L, inter, dtype=torch.float64)
    l2b = torch.zeros(L, inter, dtype=torch.float64)
    valid_t = torch.stack([p["mask"].any(0) for p in parts]).any(0)
    for l in reversed(range(L)):
        sq = torch.zeros(T, inter, dtype=torch.float64)
        for p in parts:
            with torch.enable_grad():
                h = p["h"].pop().requires_grad_(True)
                out, a = model.layer(l, h, cs)
                a.retain_grad()
                out.backward(p["g"])
            p["g"] = h.grad
            ag = (a.detach() * a.grad).double() * p["mask"][..., None]
            s_abs[l] += ag.abs().sum((0, 1))
            s_sgn[l] += ag.sum((0, 1))
            sq += (ag * ag).sum(0)
            del h, out, a, ag
        l2b[l] = sq[valid_t].sqrt().mean(0)
        if log:
            log(f"layer {l} done")
    n = sum(int(p["mask"].sum()) for p in parts)
    return {"mean_abs": s_abs / n, "signed_sum": s_sgn, "l2batch": l2b, "loss": loss, "tokens": n}


def check(model, docs, layers=(0, 3, 12, 23), eps=0.02):
    """Scale all MLP activations of a layer, and its strongest neuron alone, by 1 +/- eps in Qwen35.run."""
    k = gradient_keys(model, docs)
    L, inter = k["signed_sum"].shape
    plain = float(model.run(docs, want_loss=True)["nll"][0].sum())
    print(f"loss: layer-wise {k['loss']:.4f}, plain forward {plain:.4f}", flush=True)
    worst = 0.0
    for l in layers:
        top = int(k["signed_sum"][l].abs().argmax())
        for what, sel in [("all neurons", slice(None)), (f"neuron {top}", top)]:
            f = []
            for sign in (1, -1):
                mk = {j: torch.ones(inter) for j in range(L)}
                mk[l][sel] = 1 + sign * eps
                f.append(float(model.run(docs, want_loss=True, mlp_mask=mk)["nll"][0].sum()))
            fd, an = (f[0] - f[1]) / (2 * eps), float(k["signed_sum"][l][sel].sum())
            rel = abs(fd - an) / max(abs(an), 1e-9)
            worst = max(worst, rel)
            print(f"layer {l} {what}: backprop {an:+.4f}, finite difference {fd:+.4f}, rel {rel:.3f}", flush=True)
    print(f"worst relative difference {worst:.3f}", flush=True)


def analyze(st, rows, info, out_path):
    boots = v8.boot_idx(st["dense"])
    out = dict(rule="promote only if the v8 loss rule passes against both incumbents", info=info,
               loss={n: {h: dict(zip(["mean", "by_domain"], v8.score(r[h]))) for h in "AB"}
                     for n, r in [(ARM, rows)] + [(i, st["arms"][i]) for i in INCUMBENTS]}, comparisons={})
    ok_all = True
    for inc in INCUMBENTS:
        c = v8.compare(st["arms"][inc], rows, boots, 0.05 / len(INCUMBENTS))
        c["passes"] = bool(c["gain"] >= v8.GAIN and c["lo"] > 0 and all(g > 0 for g in c["gain_by_half"])
                           and min(c["gain_by_domain"].values()) >= -v8.LOSE)
        c["material_gain_ruled_out"] = bool(c["hi"] < v8.GAIN)
        ok_all &= c["passes"]
        out["comparisons"][inc] = c
    out["verdict"] = "PROMOTE" if ok_all else "keep child_l2batch"
    Path(str(out_path) + ".json").write_text(json.dumps(out, indent=1), newline="\n")
    md = ["# Harness v8 step 3: gradient key at 1,792 (CPU, Qwen3.5-0.8B)", "",
          f"{ARM} loss A {out['loss'][ARM]['A']['mean']:.4f}, B {out['loss'][ARM]['B']['mean']:.4f} nats/byte "
          f"(dense {v8.score(st['dense'])[0]:.4f}). Verdict: **{out['verdict']}**", "",
          "| incumbent | gain of grad_mixed | simultaneous 95% | by half | MATH gain | passes | gain >= 0.02 ruled out |",
          "|---|---|---|---|---|---|---|"]
    for inc, c in out["comparisons"].items():
        md.append(f"| {inc} | {c['gain']:+.4f} | [{c['lo']:+.4f}, {c['hi']:+.4f}] | {c['gain_by_half']} | "
                  f"{c['gain_by_domain']['math']:+.4f} | {c['passes']} | {c['material_gain_ruled_out']} |")
    md += ["", "Gain by domain: " + "; ".join(f"vs {i}: {c['gain_by_domain']}" for i, c in out["comparisons"].items()),
           "", f"Kept-neuron overlap: {info['overlap']}"]
    Path(str(out_path) + ".md").write_text("\n".join(md) + "\n", newline="\n")
    print("\n".join(md), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scratch", required=True, help="folder with v8_masks_cpu.{docs.json,masks.pt,state.json}")
    ap.add_argument("--out", default=str(HERE / "v8_gradient_cpu"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    S = Path(args.scratch)
    D = json.loads((S / "v8_masks_cpu.docs.json").read_text())
    model = CachedQwen35(M / "base")
    if args.check:
        return check(model, [d["ids"][:48] for d in (D["code"]["A"][0], D["math"]["A"][0])])
    t0 = time.time()
    log = lambda s: print(f"{s}, {time.time() - t0:.0f} s", flush=True)  # noqa: E731
    st = json.loads((S / "v8_masks_cpu.state.json").read_text())
    saved = torch.load(S / "v8_masks_cpu.masks.pt")["masks"]
    f_keys, f_rows = S / "v8_gradient.keys.pt", S / "v8_gradient.rows.json"
    keys = torch.load(f_keys) if f_keys.exists() else {}
    for half in "AB":
        if half not in keys:
            mixed, _ = v8.calibration(D, half)
            keys[half] = gradient_keys(model, mixed, log=lambda s, h=half: log(f"{h}: {s}"))
            torch.save(keys, f_keys)
        log(f"{half}: key ready ({keys[half]['tokens']} tokens, "
            f"loss {keys[half]['loss'] / keys[half]['tokens']:.3f} nats/token)")
    masks = {h: v8.top_mask(keys[h]["mean_abs"], v8.W) for h in "AB"}
    n = masks["A"].sum()
    info = dict(tokens={h: keys[h]["tokens"] for h in "AB"},
                overlap={k: [round(float((masks[h] * saved[k][h]).sum() / n), 3) for h in "AB"]
                         for k in ["prefix"] + INCUMBENTS})
    info["overlap"]["half A vs B"] = round(float((masks["A"] * masks["B"]).sum() / n), 3)
    log(f"overlap {info['overlap']}")
    tok = AutoTokenizer.from_pretrained(str(M / "base"))
    rows = json.loads(f_rows.read_text()) if f_rows.exists() else {}
    for h in "AB":
        if h not in rows:
            rows[h] = v8.eval_losses(model, tok, D, masks[h])
            f_rows.write_text(json.dumps(rows))
        log(f"{ARM}/{h}: {v8.score(rows[h])[0]:.4f}")
    analyze(st, rows, info, args.out)


if __name__ == "__main__":
    main()
