"""CPU, weights only: is 0.8B-Base a linear image of 2B-Base's residual space? (2026-12-09)

ancestry_heads.py: 0.8B-Base and 2B-Base share head and channel identity (DeltaNet conv kernels cosine 0.98 per
channel at the same index, per-head norms r 0.94-0.99). The projections into and out of the heads have different
shapes (residual 1,024 vs 2,048), so they can only match through a map between the residual spaces. If 0.8B was made
from 2B (or a common parent) by a linear compression of the residual stream (rotate and slice, as in SliceGPT, or a
learned projection), then one map B (2,048 -> 1,024) fitted on the token embeddings alone should also carry each 2B
head-projection row onto the 0.8B row at the same channel index, in every layer:
  input side  (rows read the residual):  W8[i] ~ W2[i] @ B          (in_proj_qkv, in_proj_z, in_proj_a/b, q/k/v_proj)
  output side (columns write it):        W8[:, j] ~ B^T @ W2[:, j]   (out_proj, o_proj)
B is the least-squares map of centred 2B embedding rows onto centred 0.8B embedding rows (R^2 0.52 in Result 10).
Per projection: median cosine of each 0.8B row/column with its mapped 2B counterpart at the same index, the same
with a shuffled index (control), and the cosine to the best-matching mapped 2B row among 512 random others.
Also the singular values of B (a rotate-and-slice map has equal singular values up to a scale).
Writes ancestry_map.json. Run: python ancestry_map.py
"""
import json
from pathlib import Path

import numpy as np
import torch

from ancestry import CHUNK, emb_key
from cohort import M
from ordering import text_layer_keys
from st_reader import open_weights

HERE = Path(__file__).parent
IN_SIDE = ["linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.in_proj_a.weight",
           "linear_attn.in_proj_b.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
           "self_attn.v_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight"]
OUT_SIDE = ["linear_attn.out_proj.weight", "self_attn.o_proj.weight", "mlp.down_proj.weight"]


def embedding_map(i8, i2):
    k8, k2 = emb_key(i8), emb_key(i2)
    r8, r2 = i8[k8], i2[k2]
    V = min(r8.shape(k8)[0], r2.shape(k2)[0])
    h8, h2 = r8.shape(k8)[1], r2.shape(k2)[1]
    s8 = torch.zeros(h8, dtype=torch.float64); s2 = torch.zeros(h2, dtype=torch.float64)
    x22 = torch.zeros(h2, h2, dtype=torch.float64); x28 = torch.zeros(h2, h8, dtype=torch.float64)
    q8 = torch.zeros(h8, dtype=torch.float64)
    for a in range(0, V, CHUNK):
        b = min(a + CHUNK, V)
        e8, e2 = r8.rows(k8, a, b).double(), r2.rows(k2, a, b).double()
        s8 += e8.sum(0); s2 += e2.sum(0); q8 += (e8 ** 2).sum(0)
        x22 += e2.T @ e2; x28 += e2.T @ e8
    m8, m2 = s8 / V, s2 / V
    c22 = x22 / V - torch.outer(m2, m2)
    c28 = x28 / V - torch.outer(m2, m8)
    B = torch.linalg.solve(c22 + 1e-9 * torch.eye(h2, dtype=torch.float64), c28)  # 2048 x 1024
    r2_total = float((c28 * B).sum() / (q8 / V - m8 ** 2).sum())
    return B.float(), r2_total


def cos_rows(a, b):
    return (torch.nn.functional.normalize(a, dim=1) * torch.nn.functional.normalize(b, dim=1)).sum(1)


def main():
    i8, i2 = open_weights(M / "base08b"), open_weights(M / "base2b")
    B, r2_total = embedding_map(i8, i2)
    sv = torch.linalg.svdvals(B)
    print(f"embedding map: total R^2 {r2_total:.3f}; singular values max {sv[0]:.3f} median {sv.median():.3f} "
          f"min {sv[-1]:.3f}", flush=True)
    l8, l2 = text_layer_keys(i8), text_layer_keys(i2)
    T8 = lambda k: i8[k].get_tensor(k).float()
    T2 = lambda k: i2[k].get_tensor(k).float()
    g = torch.Generator().manual_seed(5)
    res = {}
    for l in sorted(l8):
        if "mlp.gate_proj.weight" not in l8[l]:
            continue
        for name in IN_SIDE + OUT_SIDE:
            if name not in l8[l]:
                continue
            w8, w2 = T8(l8[l][name]), T2(l2[l][name])
            if name in IN_SIDE:
                a, b = w8, w2 @ B                       # rows: n x 1024
            else:
                a, b = w8.T, (B.T @ w2).T               # columns as rows: n x 1024
            if a.shape != b.shape:  # MLP widths differ (3,584 vs 6,144): no index correspondence to test
                continue
            n = len(a)
            same = cos_rows(a, b)
            shuf = cos_rows(a, b[torch.randperm(n, generator=g)])
            # best mapped match among 512 random rows (with the same index included half the time is not needed:
            # this is the chance level of a best match)
            cand = b[torch.randint(0, n, (512,), generator=g)]
            best = (torch.nn.functional.normalize(a, dim=1) @ torch.nn.functional.normalize(cand, dim=1).T).max(1).values
            d = res.setdefault(name, {"same": [], "shuffled": [], "best_random": [], "layers": []})
            d["same"].append(float(same.median())); d["shuffled"].append(float(shuf.median()))
            d["best_random"].append(float(best.median())); d["layers"].append(l)
    out = {"embedding_map": dict(r2_total=round(r2_total, 3), sv_max=round(float(sv[0]), 3),
                                 sv_median=round(float(sv.median()), 3), sv_min=round(float(sv[-1]), 3),
                                 sv_quantiles=[round(float(x), 3) for x in torch.quantile(sv, torch.tensor([.1, .25, .5, .75, .9]))])}
    for name, d in res.items():
        out[name] = dict(layers=len(d["layers"]), same_median=round(float(np.median(d["same"])), 3),
                         same_min=round(float(np.min(d["same"])), 3), shuffled_median=round(float(np.median(d["shuffled"])), 3),
                         best_random_median=round(float(np.median(d["best_random"])), 3),
                         per_layer=[round(x, 3) for x in d["same"]])
        print(f"{name:32s} same-index cos {out[name]['same_median']:+.3f} (min {out[name]['same_min']:+.3f})  "
              f"shuffled {out[name]['shuffled_median']:+.3f}  best of 512 random {out[name]['best_random_median']:+.3f}",
              flush=True)
    (HERE / "ancestry_map.json").write_text(json.dumps(out, indent=1), newline="\n")


if __name__ == "__main__":
    main()
