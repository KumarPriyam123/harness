"""CPU, weights only: are attention and DeltaNet heads ordered by index too? (2026-12-09, harness v7 CPU step)

The MLP neuron index and the residual dimension index of Qwen3.5-0.8B-Base are ordered (Results 6, 9, 12); 2B-Base
has no order (Result 10). Heads are as interchangeable as neurons (permuting a head with all its parameters keeps
the function), so an index trend in head statistics would also point to construction (a sort, or pruning that
reordered heads). 0.8B and 2B have the same head counts (8 query / 2 KV heads of 256 in the 6 gated-attention
layers; 16 DeltaNet heads of 128 in the other 18), so 2B-Base is a direct control.

Per layer and head h, weight statistics: gated attention: Frobenius norms of the query block, the output-gate block
(q_proj rows [512h, 512h+256) and [512h+256, 512h+512)) and o_proj columns [256h, 256h+256). DeltaNet:
norms of the q, k, v rows (in_proj_qkv = q | k | v, 2,048 rows each, head-major), z rows, a and b rows, out_proj
columns, and the scalars A_log and dt_bias. Statistic: Spearman of head index vs each statistic per layer,
averaged over layers of that type. Null: independent random head orders per layer (the same order for every
statistic of a layer, so their dependence is kept), 20,000 draws; familywise over statistics by max |mean rho|.
Writes heads.json. Run: python heads.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from cohort import M
from ordering import text_layer_keys
from st_reader import open_weights

HERE = Path(__file__).parent
DRAWS = 20_000


def blocks(w, size, axis=0):
    """Frobenius norm of consecutive blocks of `size` rows (axis 0) or columns (axis 1)."""
    w = w.float()
    if axis == 1:
        w = w.T
    return w.reshape(-1, size, w.shape[1]).pow(2).sum((1, 2)).sqrt().numpy()


def head_stats(T, k):
    if "self_attn.q_proj.weight" in k:
        q = T(k["self_attn.q_proj.weight"]).float().reshape(8, 512, -1)
        return "attn", {
            "query": q[:, :256].pow(2).sum((1, 2)).sqrt().numpy(),
            "gate": q[:, 256:].pow(2).sum((1, 2)).sqrt().numpy(),
            "out": blocks(T(k["self_attn.o_proj.weight"]), 256, axis=1),
        }
    qkv = T(k["linear_attn.in_proj_qkv.weight"])
    return "deltanet", {
        "q": blocks(qkv[:2048], 128), "k": blocks(qkv[2048:4096], 128), "v": blocks(qkv[4096:], 128),
        "z": blocks(T(k["linear_attn.in_proj_z.weight"]), 128),
        "a": T(k["linear_attn.in_proj_a.weight"]).float().norm(dim=1).numpy(),
        "b": T(k["linear_attn.in_proj_b.weight"]).float().norm(dim=1).numpy(),
        "out": blocks(T(k["linear_attn.out_proj.weight"]), 128, axis=1),
        "A_log": T(k["linear_attn.A_log"]).float().numpy(),
        "dt_bias": T(k["linear_attn.dt_bias"]).float().numpy(),
    }


def spearman_rows(idx_rank, vals):
    """Spearman of each permuted index (rows of idx_rank, already ranks) with one value vector."""
    v = rankdata(vals)
    v = (v - v.mean()) / v.std()
    r = (idx_rank - idx_rank.mean(1, keepdims=True)) / idx_rank.std(1, keepdims=True)
    return (r * v).mean(1)


def analyse(name):
    idx = open_weights(M / name)
    layers = text_layer_keys(idx)
    T = lambda key: idx[key].get_tensor(key)
    per_type = {}
    for l in sorted(layers):
        if "mlp.gate_proj.weight" not in layers[l]:
            continue
        kind, stats = head_stats(T, layers[l])
        per_type.setdefault(kind, []).append((l, stats))
    rng = np.random.default_rng(7)
    out = {}
    for kind, rows in per_type.items():
        n = len(next(iter(rows[0][1].values())))
        names = list(rows[0][1])
        obs = {s: [] for s in names}
        null = {s: np.zeros(DRAWS) for s in names}
        for l, stats in rows:
            perm = np.argsort(rng.random((DRAWS, n)), axis=1).astype(float)  # a random index order per draw
            ident = np.arange(n, dtype=float)[None]
            for s in names:
                obs[s].append(float(spearman_rows(ident, stats[s])[0]))
                null[s] += spearman_rows(perm, stats[s])
        L = len(rows)
        mean_obs = {s: float(np.mean(obs[s])) for s in names}
        null_mean = {s: null[s] / L for s in names}
        max_null = np.max([np.abs(null_mean[s]) for s in names], axis=0)
        out[kind] = dict(
            layers=[l for l, _ in rows], heads=n,
            stats={s: dict(mean_rho=round(mean_obs[s], 3),
                           p=round((1 + int((np.abs(null_mean[s]) >= abs(mean_obs[s])).sum())) / (1 + DRAWS), 4),
                           p_fw=round((1 + int((max_null >= abs(mean_obs[s])).sum())) / (1 + DRAWS), 4),
                           layers_pos=int(sum(r > 0 for r in obs[s])), per_layer=[round(r, 2) for r in obs[s]])
                   for s in names})
        for s in names:
            d = out[kind]["stats"][s]
            print(f"{name} {kind:8s} {s:8s} mean rho {d['mean_rho']:+.3f}  p {d['p']:.4f}  p_fw {d['p_fw']:.4f}  "
                  f"layers>0 {d['layers_pos']}/{L}", flush=True)
    return out


def main():
    res = {name: analyse(name) for name in ["base08b", "base2b"]}
    (HERE / "heads.json").write_text(json.dumps(res, indent=1), newline="\n")


if __name__ == "__main__":
    main()
