"""CPU: which activity key, on which text, picks the 2B-Base units that 0.8B-Base kept? (2026-12-09)

Results 13-14: 0.8B-Base is a width cut of a trained 2B-shaped parent (2B-Base is its closest available relative):
1,024 of 2,048 residual channels and 3,584 of 6,144 MLP neurons per layer kept and sorted into an activity-like order.
Harness v7 step 3 asks which key and which data made the sort. Here 2B-Base itself is run (qwen35_cpu.py, one layer
at a time, fp32) on documents of each corpus, and candidate keys are computed for every 2B unit:
  MLP neuron j (a = silu(gate) * up, the input of down_proj): mean |a|, RMS a, max |a|, RMS a * |down column j|,
  mean |silu(gate)| (gate only), mean |up| (up only);
  residual channel i: mean |RMSNorm output| at every layer's input (SlimQwen's key), mean |h| of the residual stream.
Each 0.8B unit is matched to its 2B unit as in ancestry_units.py (map fitted on the head projections of all layers;
MLP: best joint gate/up/down match, kept only if above the 99th percentile of a control layer 12 away; residual: top
channel of the map). Per key, corpus and layer:
  keep AUC: P(key of a picked 2B unit > key of an unpicked one) (0.5 = no information; the cut key should be high);
  order rho: Spearman of the 0.8B index with the key of its matched 2B unit (the sort should make this negative).
2B-Base drifted after the cut (it is a continued relative, not the cut checkpoint), so absolute values are lower
bounds; the comparison between keys and corpora is the point.
Corpora here use local text only: code (the repo's Python files) and repo prose (its Markdown/text reports); prose,
math and Chinese from public datasets can be added with --corpus files.
Writes key_screen_cpu.json (and the per-unit keys to a .pt in --scratch). Run: python key_screen_cpu.py
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from ancestry_units import fit_B, joint, mlp
from cohort import M
from ordering import text_layer_keys
import torch.nn.functional as F

from qwen35_cpu import Qwen35
from st_reader import open_weights

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
torch.set_grad_enabled(False)
NDOC, NTOK = 32, 256


def local_corpora(tok, ndoc=NDOC):
    def chunks(files, skip=64, per_file=2):
        out = []
        for f in files:
            ids = tok(f.read_text(encoding="utf-8", errors="ignore"), add_special_tokens=False)["input_ids"]
            starts = list(range(skip, len(ids) - NTOK + 1, 4 * NTOK))[:per_file]  # spaced windows
            out += [ids[a:a + NTOK] for a in starts]
        return out
    py = sorted([p for d in ["pilot", "results_local/weights", "tools"] for p in (ROOT / d).rglob("*.py")
                 if ".tmp" not in p.parts])
    md = sorted([p for p in ROOT.rglob("*.md") if ".git" not in p.parts and "node_modules" not in p.parts
                 and ".tmp" not in p.parts] + list((ROOT / "topics").glob("*.txt")))
    rng = np.random.default_rng(0)
    out = {}
    for name, files in [("code", py), ("repo_prose", md)]:
        c = chunks(files)
        idx = rng.permutation(len(c))[:ndoc]
        out[name] = [c[i] for i in sorted(idx)]
    return out


def keys_2b(model, docs):
    c = model.c
    L, inter, hid = c["num_hidden_layers"], c["intermediate_size"], c["hidden_size"]
    s = {k: torch.zeros(L, inter, dtype=torch.float64) for k in ["abs", "sq", "max", "gate", "up"]}
    r = {k: torch.zeros(L, hid, dtype=torch.float64) for k in ["norm_out", "h"]}
    # the layer loop of Qwen35.run, with taps on the normed inputs and the gate/up halves
    B, T = len(docs), max(len(d) for d in docs)
    ids = torch.zeros(B, T, dtype=torch.long)
    mask = torch.zeros(B, T, dtype=torch.bool)
    for i, d in enumerate(docs):
        ids[i, :len(d)] = torch.tensor(d)
        mask[i, :len(d)] = True
    m = mask.reshape(-1)
    h = model.embed(ids)
    cs = model.rope(T)
    for l in range(L):
        x = model.norm1p(h, model.W(l, "input_layernorm.weight"))
        r["norm_out"][l] += x.reshape(-1, hid)[m].double().abs().sum(0)
        h = h + (model.attention(l, x, cs) if c["layer_types"][l] == "full_attention" else model.deltanet(l, x))
        x = model.norm1p(h, model.W(l, "post_attention_layernorm.weight"))
        g = F.silu(x @ model.W(l, "mlp.gate_proj.weight").T)
        u = x @ model.W(l, "mlp.up_proj.weight").T
        s["gate"][l] += g.reshape(-1, inter)[m].double().abs().sum(0)
        s["up"][l] += u.reshape(-1, inter)[m].double().abs().sum(0)
        a = g * u
        del g, u
        xa = a.reshape(-1, inter)[m].double()
        s["abs"][l] += xa.abs().sum(0)
        s["sq"][l] += (xa * xa).sum(0)
        s["max"][l] = torch.maximum(s["max"][l], xa.abs().max(0).values)
        h = h + a @ model.W(l, "mlp.down_proj.weight").T
        del a, xa
        r["h"][l] += h.reshape(-1, hid)[m].double().abs().sum(0)
    N = int(m.sum())
    down = torch.stack([model.W(l, "mlp.down_proj.weight").norm(dim=0).double() for l in range(L)])
    rmsa = (s["sq"] / N).sqrt()
    return {"mlp": {"mean_abs": s["abs"] / N, "rms": rmsa, "max_abs": s["max"], "rms_x_down": rmsa * down,
                    "gate_only": s["gate"] / N, "up_only": s["up"] / N},
            "resid": {"mean_abs_norm_out": r["norm_out"] / N, "mean_abs_h": r["h"] / N}, "tokens": N}


def auc(x, picked):
    from scipy.stats import rankdata
    rk = rankdata(x)
    n1, n0 = picked.sum(), (~picked).sum()
    return float((rk[picked].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def matches():
    i8, i2 = open_weights(M / "base08b"), open_weights(M / "base2b")
    l8, l2 = text_layer_keys(i8), text_layer_keys(i2)
    layers = sorted(l for l in l8 if "mlp.gate_proj.weight" in l8[l])
    T8 = lambda k: i8[k].get_tensor(k).float()
    T2 = lambda k: i2[k].get_tensor(k).float()
    B = fit_B(i8, i2, l8, l2, layers)
    share = (B ** 2) / (B ** 2).sum(0, keepdim=True)
    res_top = share.argmax(0).numpy()
    out = {}
    for l in layers:
        g8, u8, d8 = mlp(T8, l8[l])
        g2, u2, d2 = mlp(T2, l2[l])
        best, arg = joint(g8, u8, d8, g2, u2, d2, B).max(1)
        gc, uc, dc = mlp(T2, l2[(l + 12) % 24])
        bc = joint(g8, u8, d8, gc, uc, dc, B).max(1).values
        out[l] = (arg.numpy(), (best > torch.quantile(bc, 0.99)).numpy())
    return res_top, out


def combine(parts):
    """Token-weighted union of keys_2b results (means average, max takes the max, RMS averages squares)."""
    w = np.array([p["tokens"] for p in parts], float)
    w = w / w.sum()
    out = {"tokens": int(sum(p["tokens"] for p in parts)), "mlp": {}, "resid": {}}
    for kind in ["mlp", "resid"]:
        for k in parts[0][kind]:
            xs = [p[kind][k] for p in parts]
            if k == "max_abs":
                out[kind][k] = torch.stack(xs).max(0).values
            elif k in ("rms", "rms_x_down"):
                out[kind][k] = sum(wi * x ** 2 for wi, x in zip(w, xs)).sqrt()
            else:
                out[kind][k] = sum(wi * x for wi, x in zip(w, xs))
    return out


def evaluate(src, mm, res_top):
    res = {"mlp": {}, "resid": {}}
    for key, v in src["mlp"].items():
        aucs, rhos = [], []
        for l, (arg, conf) in mm.items():
            x = v[l].numpy()
            picked = np.zeros(len(x), bool)
            picked[arg[conf]] = True
            aucs.append(auc(x, picked))
            j = np.arange(len(arg))
            rhos.append(float(spearmanr(j[conf], x[arg[conf]])[0]))
        res["mlp"][key] = dict(keep_auc_median=round(float(np.median(aucs)), 3),
                               keep_auc_by_layer=[round(a, 3) for a in aucs],
                               order_rho_median=round(float(np.median(rhos)), 3),
                               order_rho_by_layer=[round(a, 3) for a in rhos])
    for key, v in src["resid"].items():
        x = v.mean(0).numpy()                       # mean over layers
        picked = np.zeros(len(x), bool)
        picked[res_top] = True
        res["resid"][key] = dict(keep_auc=round(auc(x, picked), 3),
                                 order_rho=round(float(spearmanr(np.arange(len(res_top)), x[res_top])[0]), 3))
    return res


def winner(table, metric, sign, lead=0.05):
    """Corpus that beats every other corpus by >= lead on metric in every half (sign -1: lower is better)."""
    corp = sorted(table)
    halves = range(len(next(iter(table.values()))))
    for c in corp:
        if all(all(sign * (table[c][h][metric] - table[o][h][metric]) >= lead for o in corp if o != c)
               for h in halves):
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", nargs="*", default=[], help="name=path.jsonl (field 'text'); first --ndoc docs")
    ap.add_argument("--ndoc", type=int, default=NDOC)
    ap.add_argument("--halves", action="store_true", help="also score two random halves of each corpus")
    ap.add_argument("--out", default="key_screen_cpu.json")
    ap.add_argument("--scratch", default=str(HERE))
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(M / "base2b"))
    corpora = {k: v[:args.ndoc] for k, v in local_corpora(tok, args.ndoc).items()}
    for spec in args.corpus:
        name, path = spec.split("=", 1)
        rows = [json.loads(x) for x in open(path, encoding="utf-8")]
        docs = [tok(r["text"], add_special_tokens=False)["input_ids"][:NTOK] for r in rows]
        corpora[name] = [d for d in docs if len(d) >= 64][:args.ndoc]
    print({k: (len(v), sum(map(len, v))) for k, v in corpora.items()}, flush=True)

    t0 = time.time()
    res_top, mm = matches()
    print(f"matches done {time.time() - t0:.0f} s; confident share "
          f"{np.mean([c.mean() for _, c in mm.values()]):.3f}", flush=True)

    model = Qwen35(M / "base2b")
    rng = np.random.default_rng(1)
    K, H = {}, {}
    for name, docs in corpora.items():
        t1 = time.time()
        if args.halves:
            perm = rng.permutation(len(docs))
            h = len(docs) // 2
            H[name] = [keys_2b(model, [docs[i] for i in sorted(perm[:h])]),
                       keys_2b(model, [docs[i] for i in sorted(perm[h:])])]
            K[name] = combine(H[name])
        else:
            K[name] = keys_2b(model, docs)
        print(f"{name}: {K[name]['tokens']} tokens, {time.time() - t1:.0f} s", flush=True)
    torch.save({"full": K, "halves": H}, Path(args.scratch) / Path(args.out).with_suffix(".pt").name)

    out = {"corpora": {k: dict(docs=len(v), tokens=K[k]["tokens"]) for k, v in corpora.items()}, "mlp": {}, "resid": {}}
    if len(corpora) > 1:
        K["pooled"] = combine(list(K.values()))
    for name, src in K.items():
        res = evaluate(src, mm, res_top)
        for kind in ["mlp", "resid"]:
            for key, d in res[kind].items():
                out[kind][f"{name}/{key}"] = d
    if H:
        hv = {name: [evaluate(p, mm, res_top) for p in parts] for name, parts in H.items()}
        out["halves"] = {name: [{"mlp_mean_abs_auc": r["mlp"]["mean_abs"]["keep_auc_median"],
                                 "mlp_mean_abs_rho": r["mlp"]["mean_abs"]["order_rho_median"],
                                 "resid_norm_out_auc": r["resid"]["mean_abs_norm_out"]["keep_auc"],
                                 "resid_norm_out_rho": r["resid"]["mean_abs_norm_out"]["order_rho"],
                                 "mlp_best_key_by_rho": min(r["mlp"], key=lambda k: r["mlp"][k]["order_rho_median"])}
                                for r in rs] for name, rs in hv.items()}
        t = out["halves"]
        out["corpus_winner"] = {m: winner(t, m, s) for m, s in [("mlp_mean_abs_auc", 1), ("mlp_mean_abs_rho", -1),
                                                                ("resid_norm_out_auc", 1), ("resid_norm_out_rho", -1)]}
        print("halves", json.dumps(t), flush=True)
        print("corpus winner (lead >= 0.05 in both halves):", out["corpus_winner"], flush=True)
    for kind in ["mlp", "resid"]:
        for k, d in out[kind].items():
            print(kind, k, {a: b for a, b in d.items() if "by_layer" not in a}, flush=True)
    (HERE / args.out).write_text(json.dumps(out, indent=1), newline="\n")


if __name__ == "__main__":
    main()
