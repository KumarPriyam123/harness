"""CPU, weights only: compare the Astra and CLC-sel loop edits against the base model (2026-12-07).

For each edit: which tensors changed, which down_proj columns, the rank of the change, and its residual-space
direction u (top left singular vector of the change). Then, per layer that both edits touch:
- |cos(u_astra, u_clcsel)|, against the random-direction null in 1,024 dimensions (99.9th percentile ~ 0.10).
- Neuron overlap of the two column sets, against (a) the uniform null 64*64/3584 and (b) an index-matched null:
  10,000 random sets with the same count of columns per 128-index block as the CLC-sel set (Result 6 shows the
  index is not arbitrary).
- Does one edit's direction pick out the other edit's neurons from base weights alone? Score each base down
  column by |cos(u, w_j)|; report the AUC for the other edit's set, overall and within 128-index blocks
  (stratified AUC), so index alone cannot produce it.
A change counts only above bf16 rounding: |delta| > 2^-7 |w| + 1e-6.

Reads models/{base,astra,clcsel}. Writes edit_compare.json next to this file. Run: python edit_compare.py
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import hypergeom, mannwhitneyu

from ordering import open_weights, text_layer_keys

HERE = Path(__file__).parent
M = HERE.parent.parent / "models"
N, BLK = 3584, 128
RNG = np.random.default_rng(0)


def changes(base, edit):
    bl, el = text_layer_keys(base), text_layer_keys(edit)
    out = {}
    for l in sorted(bl):
        for suf, bk in bl[l].items():
            ek = el.get(l, {}).get(suf)
            if ek is None:
                continue
            wb, eb = base[bk].get_tensor(bk), edit[ek].get_tensor(ek)
            if wb.shape == eb.shape and torch.equal(wb, eb):
                continue  # bit-identical, skip without converting (the embedding is 1 GB in fp32)
            w = wb.float()
            d = eb.float() - w
            mask = d.abs() > (2 ** -7) * w.abs() + 1e-6
            if mask.any():
                out[(l, suf)] = (w, d * mask)
    return out


def describe(w, d):
    info = dict(changed_entries=int((d != 0).sum()), shape=list(d.shape))
    s = torch.linalg.svdvals(d)
    info["singular_values_top4"] = [round(float(x), 4) for x in s[:4]]
    info["rank1_energy"] = round(float(s[0] ** 2 / (s ** 2).sum()), 4)
    if d.shape == (1024, N):  # down_proj: columns are neurons
        cols = torch.nonzero((d != 0).any(0)).flatten().numpy()
        info["changed_columns"] = cols.tolist()
        info["below_700"] = int((cols < 700).sum())
    return info


def top_direction(d):
    U, S, V = torch.linalg.svd(d, full_matrices=False)
    return U[:, 0]


def stratified_auc(score, members):
    """Mean over 128-index blocks of the AUC of score for members vs non-members (weighted by members)."""
    aucs, wts = [], []
    for b in range(N // BLK):
        sl = slice(b * BLK, (b + 1) * BLK)
        m = np.zeros(N, bool)
        m[members] = True
        pos, neg = score[sl][m[sl]], score[sl][~m[sl]]
        if len(pos) and len(neg):
            aucs.append(mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg)))
            wts.append(len(pos))
    return round(float(np.average(aucs, weights=wts)), 3)


def auc(score, members):
    m = np.zeros(N, bool)
    m[members] = True
    return round(float(mannwhitneyu(score[m], score[~m]).statistic / (m.sum() * (~m).sum())), 3)


def main():
    base = open_weights(M / "base")
    edits = {name: changes(base, open_weights(M / name)) for name in ("astra", "clcsel")}
    out = {"changed": {}, "layers": {}}
    dirs = {}
    for name, ch in edits.items():
        out["changed"][name] = {f"L{l}:{suf}": describe(w, d) for (l, suf), (w, d) in ch.items()}
        for (l, suf), (w, d) in ch.items():
            if suf == "mlp.down_proj.weight":
                dirs[(name, l)] = (top_direction(d), w, np.array(out["changed"][name][f"L{l}:{suf}"]["changed_columns"]))
    common = sorted({l for (n, l) in dirs if n == "astra"} & {l for (n, l) in dirs if n == "clcsel"})
    for l in common:
        ua, w, sa = dirs[("astra", l)]
        uc, _, sc = dirs[("clcsel", l)]
        ov = len(set(sa) & set(sc))
        hist = np.bincount(sc // BLK, minlength=N // BLK)
        null = []
        for _ in range(10000):
            pick = np.concatenate([RNG.choice(np.arange(b * BLK, (b + 1) * BLK), k, replace=False)
                                   for b, k in enumerate(hist) if k])
            null.append(len(set(sa) & set(pick)))
        null = np.array(null)
        wn = w / w.norm(dim=0, keepdim=True)
        score_a = (ua @ wn).abs().numpy()
        score_c = (uc @ wn).abs().numpy()
        out["layers"][l] = dict(
            abs_cos_directions=round(float((ua @ uc).abs()), 3),
            n_astra=len(sa), n_clcsel=len(sc), overlap=ov,
            uniform_null_mean=round(len(sa) * len(sc) / N, 2),
            uniform_null_p=float(hypergeom(N, len(sa), len(sc)).sf(ov - 1)),
            index_matched_null_mean=round(float(null.mean()), 2),
            index_matched_null_p=round(float((null >= ov).mean()), 4),
            auc_astra_dir_for_clcsel_set=auc(score_a, sc), stratified=stratified_auc(score_a, sc),
            auc_clcsel_dir_for_astra_set=auc(score_c, sa), stratified_rev=stratified_auc(score_c, sa),
            auc_own_astra=auc(score_a, sa), auc_own_clcsel=auc(score_c, sc))
    # Cross-layer direction cosines inside each edit and across edits.
    keys = sorted(dirs)
    out["direction_cosines"] = {f"{a[0]}L{a[1]}~{b[0]}L{b[1]}": round(float((dirs[a][0] @ dirs[b][0]).abs()), 3)
                                for i, a in enumerate(keys) for b in keys[i + 1:]}
    json.dump(out, open(HERE / "edit_compare.json", "w"), indent=1, default=str)
    for name, ch in out["changed"].items():
        print(name, "changed tensors:")
        for k, v in ch.items():
            print("  ", k, {x: v[x] for x in v if x != "changed_columns"})
    print("per common layer:", json.dumps(out["layers"], indent=1))
    print("direction |cos|:", out["direction_cosines"])


if __name__ == "__main__":
    main()
