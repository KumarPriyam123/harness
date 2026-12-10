"""Harness v8 CPU steps 1-2: which MLP mask at 1,792 neurons per layer gives Qwen3.5-0.8B the lowest held-out loss?

Pre-registered in runs/research-2026-12-09T22-14-34-106Z-FA2Yd9/report.md (summary in pilot/STATUS.md, Harness v8).
Model: the release Qwen3.5-0.8B (models/base, the project's `dense` arm). Every arm keeps 1,792 of 3,584 MLP neurons
in every layer (the others contribute nothing). Arms:
  prefix          indices 0..1,791 (zero-calibration baseline)
  child_mixed     top by the child's mean |post-SwiGLU| on the mixed calibration set (incumbent)
  child_code      the same key on code only, at the same token budget (substitute test)
  parent_mixed    top by the matched 2B-Base unit's mean |a| on the same mixed windows; 0.8B neurons without a
                  confident distinct 2B match copy child_mixed's keep/drop decision, the remaining slots go to the
                  matched neurons by parent score (ties: lower child index); fallback counts reported
  child_x_down    child mean |a| x |down column| (mixed)
  child_l2batch   child: L2 over the documents of the batch at each position, then mean over positions (mixed)
  staged          child_mixed cut to 2,688, the survivors rescored by the masked model on the same windows, cut to 1,792
Calibration: two document-disjoint halves (A, B); mixed = 6 windows of each of the 4 domains (code, repo prose,
WikiText, MATH), code-only = code windows up to the same token count. Evaluation: a separate set, up to 32 documents
per domain (256 tokens; repo files give up to 3 windows each, and the bootstrap resamples files; first token unscored), nats per UTF-8 byte (as width_common.doc_losses); a domain's loss is
sum NLL / sum bytes, the score the mean of the four domains.
Rule (per challenger vs child_mixed, gain = child_mixed loss - challenger loss, averaged over the two halves):
  promote if mean gain >= 0.02, its simultaneous 95% interval (paired, documents resampled within domains, Bonferroni
  over the 4 superiority comparisons) excludes 0, the gain is positive with both halves' masks, and no domain loses
  more than 0.02. child_code replaces child_mixed as a simpler substitute if the simultaneous 95% upper bound of its
  excess loss is <= 0.02 in every domain. staged is adopted only if it passes the same rule.
Data: WikiText-103 test paragraphs and MATH-500 solutions after the ones used by data/heldout_text.jsonl and
width_docs.jsonl (paragraphs from 424, solutions from 260), repo Python and Markdown files assigned to A/B/eval by
a hash of the path. Writes v8_masks_cpu.json and v8_masks_cpu.md. Documents, masks and per-arm losses go to --scratch as they are
made; a rerun resumes from them (--analyze-only recomputes the verdicts).
Run: python v8_masks_cpu.py <wikitext test parquet> <MATH-500 test.jsonl> [--scratch DIR]
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from cohort import M
from key_screen_cpu import keys_2b, matches
from qwen35_cpu import Qwen35

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
torch.set_grad_enabled(False)
W, W_STAGE, NTOK = 1792, 2688, 256
CAL_PER_DOMAIN, CAL_POOL, EVAL_PER_DOMAIN = 6, 24, 32
DOMAINS = ["code", "repo_prose", "wiki", "math"]
GAIN, LOSE, DRAWS = 0.02, 0.02, 2000


# ---------------------------------------------------------------------------------------------------- documents
def bucket(path):
    h = int(hashlib.sha1(str(path.relative_to(ROOT)).replace("\\", "/").encode()).hexdigest(), 16) % 10
    return "A" if h < 3 else "B" if h < 6 else "eval"


def repo_docs(tok):
    py = sorted(p for d in ["pilot", "results_local/weights", "tools"] for p in (ROOT / d).rglob("*.py")
                if ".tmp" not in p.parts)
    md = sorted([p for p in ROOT.rglob("*.md") if not {".git", "node_modules", ".tmp", ".harness-tools"} & set(p.parts)]
                + list((ROOT / "topics").glob("*.txt")))
    out = {}
    for name, files in [("code", py), ("repo_prose", md)]:
        d = {"A": [], "B": [], "eval": []}
        ev = []                                     # eval: up to 3 windows per file, taken round-robin
        for f in files:
            ids = tok(f.read_text(encoding="utf-8", errors="ignore"), add_special_tokens=False)["input_ids"]
            b = bucket(f)
            starts = list(range(64, len(ids) - NTOK + 1, 4 * NTOK))[:3 if b == "eval" else 2]
            wins = [dict(id=f"{f.relative_to(ROOT).as_posix()}@{a}", ids=ids[a:a + NTOK]) for a in starts]
            if b == "eval":
                ev.append(wins)
            else:
                d[b] += wins
        d["eval"] = [w[r] for r in range(3) for w in ev if len(w) > r]
        out[name] = d
    return out


def public_docs(tok, wt_path, m_path):
    wt = [t.strip() for t in pq.read_table(wt_path).column("text").to_pylist()]
    paras = [t for t in wt if len(t) > 500 and not t.startswith("=")][424:]
    m500 = [json.loads(x) for x in open(m_path, encoding="utf-8")]
    m500.sort(key=lambda r: hashlib.sha1(r["unique_id"].encode()).hexdigest())
    sols = [r["solution"] for r in m500 if len(r.get("solution", "")) > 200][260:]
    out = {}
    for name, texts, base in [("wiki", paras, 424), ("math", sols, 260)]:
        docs = [dict(id=f"{name}-{base + i}", ids=tok(t, add_special_tokens=False)["input_ids"][:NTOK])
                for i, t in enumerate(texts)]
        docs = [d for d in docs if len(d["ids"]) >= 64]
        n = CAL_POOL
        out[name] = {"A": docs[:n], "B": docs[n:2 * n], "eval": docs[2 * n:2 * n + EVAL_PER_DOMAIN]}
    return out


def calibration(D, half):
    mixed = [d["ids"] for name in DOMAINS for d in D[name][half][:CAL_PER_DOMAIN]]
    budget = sum(map(len, mixed))
    code, n = [], 0
    for d in D["code"][half]:
        if n >= budget:
            break
        code.append(d["ids"][:budget - n])
        n += len(code[-1])
    return mixed, code


# --------------------------------------------------------------------------------------------------------- keys
def child_keys(model, docs, mlp_mask=None):
    """mean |a|, mean |a| x |down col|, and L2 over documents per position then mean over positions."""
    c = model.c
    L, inter = c["num_hidden_layers"], c["intermediate_size"]
    B, T = len(docs), max(len(d) for d in docs)
    ids = torch.zeros(B, T, dtype=torch.long)
    mask = torch.zeros(B, T, dtype=torch.bool)
    for i, d in enumerate(docs):
        ids[i, :len(d)] = torch.tensor(d)
        mask[i, :len(d)] = True
    m = mask.reshape(-1)
    valid_t = mask.any(0)
    s_abs = torch.zeros(L, inter, dtype=torch.float64)
    l2b = torch.zeros(L, inter, dtype=torch.float64)
    h = model.embed(ids)
    cs = model.rope(T)
    for l in range(L):
        x = model.norm1p(h, model.W(l, "input_layernorm.weight"))
        h = h + (model.attention(l, x, cs) if c["layer_types"][l] == "full_attention" else model.deltanet(l, x))
        x = model.norm1p(h, model.W(l, "post_attention_layernorm.weight"))
        a = F.silu(x @ model.W(l, "mlp.gate_proj.weight").T) * (x @ model.W(l, "mlp.up_proj.weight").T)
        if mlp_mask is not None:
            a = a * mlp_mask[l]
        am = a * mask[..., None]
        s_abs[l] = am.abs().reshape(-1, inter).double().sum(0)
        l2b[l] = (am.double() ** 2).sum(0)[valid_t].sqrt().mean(0)
        h = h + a @ model.W(l, "mlp.down_proj.weight").T
        del a, am
    N = int(m.sum())
    down = torch.stack([model.W(l, "mlp.down_proj.weight").norm(dim=0).double() for l in range(L)])
    mean_abs = s_abs / N
    return {"mean_abs": mean_abs, "x_down": mean_abs * down, "l2batch": l2b, "tokens": N}


def top_mask(key, w, allowed=None):
    """[L, inter] 0/1, the w highest of each row (ties: lower index); allowed restricts the candidates."""
    L, n = key.shape
    out = torch.zeros(L, n)
    for l in range(L):
        k = key[l].clone()
        if allowed is not None:
            k[~allowed[l]] = -math.inf
        order = sorted(range(n), key=lambda j: (-float(k[j]), j))[:w]
        out[l, order] = 1.0
    return out


def parent_mask(parent_key, mm, child_mixed_mask, w):
    """Mapped-parent mask with the registered fallback; returns the mask and per-layer fallback counts."""
    L, n = child_mixed_mask.shape
    out = torch.zeros(L, n)
    fb = []
    for l in range(L):
        arg, conf = mm[l]
        counts = np.bincount(arg[conf], minlength=parent_key.shape[1])
        ok = conf & (counts[arg] == 1)                      # confident and distinct
        amb = ~ok
        keep_amb = child_mixed_mask[l].numpy().astype(bool) & amb
        out[l, torch.from_numpy(np.where(keep_amb)[0])] = 1.0
        slots = w - int(keep_amb.sum())
        cand = np.where(ok)[0]
        score = parent_key[l].numpy()[arg[cand]]
        order = sorted(range(len(cand)), key=lambda i: (-score[i], cand[i]))[:slots]
        out[l, torch.from_numpy(cand[order])] = 1.0
        fb.append(dict(ambiguous=int(amb.sum()), ambiguous_kept=int(keep_amb.sum()), parent_slots=slots))
    return out, fb


# --------------------------------------------------------------------------------------------------------- eval
def eval_losses(model, tok, D, mlp_mask=None):
    rows = []
    for name in DOMAINS:
        docs = D[name]["eval"]
        out = model.run([d["ids"] for d in docs], want_loss=True,
                        mlp_mask=None if mlp_mask is None else {l: mlp_mask[l] for l in range(len(mlp_mask))})
        s, n = out["nll"]
        for d, si in zip(docs, s.tolist()):
            rows.append(dict(id=d["id"], domain=name, nll=si,
                             bytes=len(tok.decode(d["ids"][1:], skip_special_tokens=False).encode("utf-8"))))
    return rows


def score(rows, idx=None):
    idx = range(len(rows)) if idx is None else idx
    per = {}
    for i in idx:
        r = rows[i]
        a = per.setdefault(r["domain"], [0.0, 0])
        a[0] += r["nll"]
        a[1] += r["bytes"]
    dom = {k: v[0] / v[1] for k, v in per.items()}
    return float(np.mean([dom[k] for k in DOMAINS])), dom


def boot_idx(rows, draws=DRAWS, seed=0):
    """Resample source files (repo windows of one file move together; a public document is its own file) within
    each domain, so the domain mix stays fixed."""
    rng = np.random.default_rng(seed)
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["domain"], {}).setdefault(r["id"].split("@")[0], []).append(i)
    clusters = {k: list(v.values()) for k, v in groups.items()}
    return [np.concatenate([np.concatenate([c[j] for j in rng.integers(0, len(c), len(c))])
                            for c in clusters.values()]) for _ in range(draws)]


def compare(inc, chal, boots, alpha):
    """inc, chal: {half: rows}. Gain = incumbent - challenger loss, averaged over halves."""
    def gain(idx):
        g, dg = [], {k: [] for k in DOMAINS}
        for h in inc:
            si, di = score(inc[h], idx)
            sc, dc = score(chal[h], idx)
            g.append(si - sc)
            for k in DOMAINS:
                dg[k].append(di[k] - dc[k])
        return float(np.mean(g)), {k: float(np.mean(v)) for k, v in dg.items()}, g
    point, dom, per_half = gain(None)
    draws = [gain(b) for b in boots]
    bs = sorted(d[0] for d in draws)
    dbs = {k: sorted(d[1][k] for d in draws) for k in DOMAINS}
    lo = bs[int(alpha / 2 * len(bs))]
    hi = bs[min(len(bs) - 1, int(math.ceil((1 - alpha / 2) * len(bs))) - 1)]
    dom_lo = {k: v[int(alpha / 2 * len(v))] for k, v in dbs.items()}
    return dict(gain=round(point, 4), lo=round(lo, 4), hi=round(hi, 4), gain_by_half=[round(x, 4) for x in per_half],
                gain_by_domain={k: round(v, 4) for k, v in dom.items()},
                domain_gain_lower={k: round(v, 4) for k, v in dom_lo.items()})


def analyze(st, out_path):
    """Verdicts from a finished state (dense rows, arm rows per half, docs, calibration and mask info)."""
    rows, dense = st["arms"], st["dense"]
    boots = boot_idx(dense)
    sup = ["parent_mixed", "child_x_down", "child_l2batch", "staged"]
    alpha = 0.05 / len(sup)
    out = dict(docs=st["counts"], cal_tokens=st["info"]["cal_tokens"], overlap_with_child_mixed=st["overlap"],
               fallback=st["info"]["fallback"], loss={"dense": dict(zip(["mean", "by_domain"], score(dense)))},
               comparisons={}, verdicts={})
    for name in rows:
        out["loss"][name] = {h: dict(zip(["mean", "by_domain"], score(rows[name][h]))) for h in ["A", "B"]}
    inc = rows["child_mixed"]
    for name in sup + ["prefix"]:
        c = compare(inc, rows[name], boots, alpha)
        out["comparisons"][name] = c
        if name in sup:
            ok = (c["gain"] >= GAIN and c["lo"] > 0 and all(g > 0 for g in c["gain_by_half"])
                  and min(c["gain_by_domain"].values()) >= -LOSE)
            out["verdicts"][name] = "PROMOTE" if ok else "keep child_mixed"
    cc = compare(inc, rows["child_code"], boots, 0.05 / len(DOMAINS))
    out["comparisons"]["child_code"] = cc
    excess_upper = {k: round(-v, 4) for k, v in cc["domain_gain_lower"].items()}
    out["child_code_excess_upper_by_domain"] = excess_upper
    out["verdicts"]["child_code"] = ("substitute OK" if max(excess_upper.values()) <= 0.02
                                     else "keep mixed calibration")
    out["minutes"] = st.get("minutes")
    Path(str(out_path) + ".json").write_text(json.dumps(out, indent=1), newline="\n")
    md = ["# Harness v8 steps 1-2: MLP masks at 1,792 (CPU, Qwen3.5-0.8B)", "",
          f"dense loss {out['loss']['dense']['mean']:.4f} nats/byte (mean of 4 domains)", "",
          "| arm | loss A | loss B | gain vs child_mixed | interval | by half | verdict |", "|---|---|---|---|---|---|---|"]
    for name in rows:
        c = out["comparisons"].get(name)
        md.append(f"| {name} | {out['loss'][name]['A']['mean']:.4f} | {out['loss'][name]['B']['mean']:.4f} | "
                  + (f"{c['gain']:+.4f} | [{c['lo']:+.4f}, {c['hi']:+.4f}] | {c['gain_by_half']} | "
                     f"{out['verdicts'].get(name, '')} |" if c else "(incumbent) | | | |"))
    md += ["", f"child_code excess-loss upper bounds by domain: {excess_upper}", ""]
    Path(str(out_path) + ".md").write_text("\n".join(md) + "\n", newline="\n")
    print("\n".join(md), flush=True)
    return out


def build_masks(D, child, info, t0):
    L, inter = child.c["num_hidden_layers"], child.c["intermediate_size"]
    pre = torch.zeros(L, inter)
    pre[:, :W] = 1.0
    masks = {"prefix": {"A": pre, "B": pre}}
    res_top, mm = matches()
    parent = Qwen35(M / "base2b")
    for half in ["A", "B"]:
        mixed, code = calibration(D, half)
        info["cal_tokens"][half] = dict(mixed=sum(map(len, mixed)), code=sum(map(len, code)))
        km = child_keys(child, mixed)
        kc = child_keys(child, code)
        print(f"{half}: child keys ({km['tokens']} mixed / {kc['tokens']} code tokens), {time.time() - t0:.0f} s",
              flush=True)
        cm = top_mask(km["mean_abs"], W)
        masks.setdefault("child_mixed", {})[half] = cm
        masks.setdefault("child_code", {})[half] = top_mask(kc["mean_abs"], W)
        masks.setdefault("child_x_down", {})[half] = top_mask(km["x_down"], W)
        masks.setdefault("child_l2batch", {})[half] = top_mask(km["l2batch"], W)
        stage1 = top_mask(km["mean_abs"], W_STAGE)
        k2 = child_keys(child, mixed, mlp_mask=stage1)
        masks.setdefault("staged", {})[half] = top_mask(k2["mean_abs"], W, allowed=stage1.bool())
        kp = keys_2b(parent, mixed)
        pm, fb = parent_mask(kp["mlp"]["mean_abs"], mm, cm, W)
        masks.setdefault("parent_mixed", {})[half] = pm
        info["fallback"][half] = fb
        print(f"{half}: masks done, {time.time() - t0:.0f} s", flush=True)
    for name, mk in masks.items():
        for half, m in mk.items():
            assert (m.sum(1) == W).all(), (name, half)
    return masks


def main():
    global CAL_PER_DOMAIN, EVAL_PER_DOMAIN
    ap = argparse.ArgumentParser()
    ap.add_argument("wikitext", nargs="?")
    ap.add_argument("math500", nargs="?")
    ap.add_argument("--scratch", default=str(HERE), help="frozen documents, masks and per-arm losses (resumable)")
    ap.add_argument("--cal-per-domain", type=int, default=CAL_PER_DOMAIN)
    ap.add_argument("--eval-per-domain", type=int, default=EVAL_PER_DOMAIN)
    ap.add_argument("--out", default=str(HERE / "v8_masks_cpu"), help="writes <out>.json and <out>.md")
    ap.add_argument("--analyze-only", action="store_true", help="verdicts from the saved state, no model runs")
    args = ap.parse_args()
    CAL_PER_DOMAIN, EVAL_PER_DOMAIN = args.cal_per_domain, args.eval_per_domain
    stem = Path(args.scratch) / Path(args.out).name
    f_docs, f_masks, f_state = (Path(f"{stem}.{x}") for x in ["docs.json", "masks.pt", "state.json"])
    st = json.loads(f_state.read_text()) if f_state.exists() else {"dense": None, "arms": {}, "seconds": 0.0}
    if args.analyze_only:
        return analyze(st, args.out)
    t0 = time.time() - st["seconds"]
    tok = AutoTokenizer.from_pretrained(str(M / "base"))
    if f_docs.exists():  # frozen at the first start, so a resumed run scores the same windows
        D = json.loads(f_docs.read_text())
    else:
        D = repo_docs(tok)
        D.update(public_docs(tok, args.wikitext, args.math500))
        for name in DOMAINS:
            assert len(D[name]["A"]) >= CAL_PER_DOMAIN and len(D[name]["B"]) >= CAL_PER_DOMAIN, name
            D[name]["eval"] = D[name]["eval"][:EVAL_PER_DOMAIN]
        f_docs.write_text(json.dumps(D))
    st["counts"] = {k: {h: len(v[h]) for h in v} for k, v in D.items()}
    print("docs", st["counts"], flush=True)
    child = Qwen35(M / "base")
    L = child.c["num_hidden_layers"]
    if f_masks.exists():
        saved = torch.load(f_masks)
        masks, st["info"] = saved["masks"], saved["info"]
    else:
        st["info"] = {"fallback": {}, "cal_tokens": {}}
        masks = build_masks(D, child, st["info"], t0)
        torch.save({"masks": masks, "info": st["info"]}, f_masks)
    st["overlap"] = {name: [round(float((masks[name][h] * masks["child_mixed"][h]).sum() / (L * W)), 3)
                            for h in "AB"] for name in masks}
    print("overlap with child_mixed", st["overlap"], flush=True)

    def save():
        st["seconds"] = time.time() - t0
        st["minutes"] = round(st["seconds"] / 60, 1)
        f_state.write_text(json.dumps(st))

    if st["dense"] is None:
        st["dense"] = eval_losses(child, tok, D)
        save()
    print(f"dense {score(st['dense'])[0]:.4f}, {time.time() - t0:.0f} s", flush=True)
    for name, mk in masks.items():
        done = st["arms"].setdefault(name, {})
        for half in ["A", "B"]:
            if half in done:
                continue
            done[half] = done["A"] if name == "prefix" and half == "B" else eval_losses(child, tok, D, mk[half])
            save()
            print(f"{name}/{half}: {score(done[half])[0]:.4f}, {time.time() - t0:.0f} s", flush=True)
    return analyze(st, args.out)


if __name__ == "__main__":
    main()
