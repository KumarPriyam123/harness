"""CPU, weights only: do 0.8B-Base and 2B-Base share head identity? (2026-12-09)

heads.py found the DeltaNet per-head scalars A_log and dt_bias nearly equal, head by head, in 0.8B-Base and 2B-Base
(r 0.96-0.99 in the layers checked, values far from any initial range). Result 10 found only a weak correspondence
for MLP neurons and residual dims. Here, every parameter whose shape is the same in both models, and per-head
statistics of the parameters whose shapes differ, are compared at the same layer and head index, against a
mismatched-layer control (the same parameter at every other layer of the same type) and, for per-head vectors, the
best of 2,000 random head orders. Also the release vs 0.8B-Base (expected near 1) as a reference.

Same shape in both models: linear_attn.A_log [16], dt_bias [16], conv1d [6144, 1, 4] (per-channel kernels),
linear_attn.norm [128], self_attn.q_norm / k_norm [256], and the q/k/v/z/a/b/out per-head norm profiles (16 values;
8 for gated attention query/gate/out). Writes ancestry_heads.json. Run: python ancestry_heads.py
"""
import json
from pathlib import Path

import numpy as np

from cohort import M
from heads import head_stats
from ordering import text_layer_keys
from st_reader import open_weights

HERE = Path(__file__).parent
SAME = ["linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.norm.weight", "self_attn.q_norm.weight",
        "self_attn.k_norm.weight"]


def r(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def load(name):
    idx = open_weights(M / name)
    lk = text_layer_keys(idx)
    T = lambda key: idx[key].get_tensor(key)
    out = {}
    for l in sorted(lk):
        k = lk[l]
        if "mlp.gate_proj.weight" not in k:
            continue
        d = {s: T(k[s]).float().numpy() for s in SAME if s in k}
        if "linear_attn.conv1d.weight" in k:
            d["conv1d"] = T(k["linear_attn.conv1d.weight"]).float().numpy()[:, 0, :]  # 6144 x 4
        kind, hs = head_stats(T, k)
        d.update({f"head_norm.{kind}.{s}": v for s, v in hs.items()})
        out[l] = d
    return out


def compare(A, B, rng):
    res = {}
    keys = sorted({s for d in A.values() for s in d})
    for s in keys:
        ls = [l for l in A if s in A[l] and s in B[l]]
        same, other, perm_best, zero_ch = [], [], [], []
        for l in ls:
            a, b = A[l][s], B[l][s]
            if s == "conv1d":  # per-channel kernel cosine, same channel vs shuffled channels
                na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
                ok = (na > 0) & (nb > 0)  # some channels are all zero
                zero_ch.append(int((~ok).sum()))
                an, bn = a[ok] / na[ok, None], b[ok] / nb[ok, None]
                same.append(float((an * bn).sum(1).mean()))
                other.append(float((an * bn[rng.permutation(len(bn))]).sum(1).mean()))
                continue
            same.append(r(a, b))
            other += [r(a, B[m][s]) for m in ls if m != l]
            if len(a) <= 16:
                perm_best.append(max(abs(r(a, b[rng.permutation(len(b))])) for _ in range(2000)))
        res[s] = dict(layers=len(ls), same_layer_median=round(float(np.nanmedian(same)), 3),
                      same_layer_min=round(float(np.nanmin(same)), 3),
                      other_layer_median=round(float(np.nanmedian(other)), 3),
                      other_layer_p95_abs=round(float(np.nanquantile(np.abs(other), 0.95)), 3),
                      random_order_best_abs_median=(round(float(np.median(perm_best)), 3) if perm_best else None),
                      per_layer=[round(x, 3) for x in same], zero_channels=zero_ch or None)
    return res


def main():
    rng = np.random.default_rng(11)
    b8, b2, rel = load("base08b"), load("base2b"), load("base")
    out = {"base08b_vs_base2b": compare(b8, b2, rng), "release_vs_base08b": compare(rel, b8, rng)}
    for pair, res in out.items():
        for s, d in res.items():
            print(f"{pair:20s} {s:26s} same {d['same_layer_median']:+.3f} (min {d['same_layer_min']:+.3f})  "
                  f"other-layer {d['other_layer_median']:+.3f} (p95 |r| {d['other_layer_p95_abs']:.3f})  "
                  f"best random order {d['random_order_best_abs_median']}", flush=True)
    (HERE / "ancestry_heads.json").write_text(json.dumps(out, indent=1), newline="\n")


if __name__ == "__main__":
    main()
