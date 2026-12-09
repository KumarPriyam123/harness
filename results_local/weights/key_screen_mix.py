"""Is the pooled-corpus gain in key_screen_corpora.json a mixture effect or just more tokens? (2026-12-09)

key_screen_cpu.py --halves scored 2B-Base keys on four corpora (code, repo prose, WikiText prose, MATH solutions;
48 windows each, split in two random halves of 24). The pooled mixture of all four ordered 0.8B's kept units better
than any single corpus, while the two halves of each corpus agreed within 0.01 (so more tokens of one corpus do not
help). Here, from the saved per-half keys: (a) each half's four-corpus mixture alone (same token count as one full
corpus pair), (b) every two-corpus mixture of full corpora, (c) single corpora, for mean |post-SwiGLU| (MLP) and mean
|RMSNorm output| (residual). Writes key_screen_mix.json. Run: python key_screen_mix.py --scratch <dir of the .pt>
"""
import argparse
import itertools
import json
from pathlib import Path

import torch

from key_screen_cpu import combine, evaluate, matches

HERE = Path(__file__).parent


def row(r):
    return dict(mlp_auc=r["mlp"]["mean_abs"]["keep_auc_median"], mlp_rho=r["mlp"]["mean_abs"]["order_rho_median"],
                resid_auc=r["resid"]["mean_abs_norm_out"]["keep_auc"],
                resid_rho=r["resid"]["mean_abs_norm_out"]["order_rho"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True)
    args = ap.parse_args()
    d = torch.load(Path(args.scratch) / "key_screen_corpora.pt")
    H, K = d["halves"], d["full"]
    names = sorted(H)
    res_top, mm = matches()
    out = {}
    for h in (0, 1):
        src = combine([H[n][h] for n in names])
        out[f"mix4_half{h}"] = dict(row(evaluate(src, mm, res_top)), tokens=src["tokens"])
    for a, b in itertools.combinations(names, 2):
        src = combine([K[a], K[b]])
        out[f"mix2_{a}+{b}"] = dict(row(evaluate(src, mm, res_top)), tokens=src["tokens"])
    for n in names:
        out[f"single_{n}"] = dict(row(evaluate(K[n], mm, res_top)), tokens=K[n]["tokens"])
    src = combine([K[n] for n in names])
    out["mix4_full"] = dict(row(evaluate(src, mm, res_top)), tokens=src["tokens"])
    for k, v in out.items():
        print(f"{k:32s} {v}", flush=True)
    (HERE / "key_screen_mix.json").write_text(json.dumps(out, indent=1), newline="\n")


if __name__ == "__main__":
    main()
