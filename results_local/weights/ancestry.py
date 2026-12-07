"""CPU, weights only: was Qwen3.5-0.8B-Base cut from Qwen3.5-2B-Base? (harness v5 step 3, 2026-12-07)

Result 9: the index ordering of 0.8B is already in 0.8B-Base. One way an index ends up sorted by importance is width
pruning of a larger model: keep the most important residual dimensions and MLP neurons, then continue training.
The 2B model has the same depth (24 layers) and twice the width (hidden 2,048 vs 1,024; MLP 6,144 vs 3,584).

1. Residual dimensions, from the token embeddings (same vocabulary in both): for each 0.8B column, its best
   correlated 2B column (|r| over all tokens) and the R^2 of a least-squares fit from all 2,048 2B columns.
   Independently trained models give |r| ~ 0.01 and R^2 ~ 2048/vocab ~ 0.008; a pruned model keeps much of its
   parent's columns (high |r|, one-to-one), a projected one is linearly predictable (high R^2, low single |r|).
2. MLP neurons, per layer: each 0.8B neuron (gate row, up row, down column, on its 1,024 residual dims) against
   every 2B neuron restricted to the matched 2B dims (with sign): best cosine, whether the matches are one-to-one,
   and whether matched 2B indices keep their order (Spearman of 0.8B index vs matched 2B index).
   Null: cosines of unrelated 3,072-dim vectors are ~0.02; the best of 6,144 ~ 0.08.
Also the 2B model's own index-norm ordering (is the larger model sorted too?).

Reads models/base08b and models/base2b tensor by tensor with plain file reads (chunked embeddings). Writes ancestry.json.
Run: python ancestry.py
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from ordering import rho, text_layer_keys
from st_reader import open_weights  # plain reads: memory-mapping the 4.5 GB 2B file fails on this laptop

HERE = Path(__file__).parent
M = HERE.parent.parent / "models"
CHUNK = 8192


def emb_key(idx):
    return next(k for k in idx if k.endswith("embed_tokens.weight") and "visual" not in k)


def embedding_stats(i8, i2):
    """Column correlations (1024 x 2048) and R^2 of predicting each 0.8B column from all 2B columns."""
    k8, k2 = emb_key(i8), emb_key(i2)
    r8, r2 = i8[k8], i2[k2]  # row ranges only: the tensors are 0.5 and 1 GB
    (n8, h8), (n2, h2) = r8.shape(k8), r2.shape(k2)
    V = min(n8, n2)
    s8 = torch.zeros(h8, dtype=torch.float64); s2 = torch.zeros(h2, dtype=torch.float64)
    q8 = torch.zeros_like(s8); x22 = torch.zeros(h2, h2, dtype=torch.float64)
    x28 = torch.zeros(h2, h8, dtype=torch.float64)
    for a in range(0, V, CHUNK):
        b = min(a + CHUNK, V)
        b8, b2 = r8.rows(k8, a, b).double(), r2.rows(k2, a, b).double()
        s8 += b8.sum(0); s2 += b2.sum(0); q8 += (b8 ** 2).sum(0)
        x22 += b2.T @ b2; x28 += b2.T @ b8
    m8, m2 = s8 / V, s2 / V
    c22 = x22 / V - torch.outer(m2, m2)          # 2B column covariance
    c28 = x28 / V - torch.outer(m2, m8)          # cross covariance
    v8 = q8 / V - m8 ** 2
    corr = (c28 / torch.sqrt(torch.diag(c22))[:, None] / torch.sqrt(v8)[None, :]).T  # 1024 x 2048
    beta = torch.linalg.solve(c22 + 1e-9 * torch.eye(len(c22), dtype=torch.float64), c28)
    r2 = (c28 * beta).sum(0) / v8                # explained share of each 0.8B column's variance
    return corr.float(), r2.float(), V, n8, n2


def main():
    i8, i2 = open_weights(M / "base08b"), open_weights(M / "base2b")
    T8 = lambda k: i8[k].get_tensor(k).float()
    T2 = lambda k: i2[k].get_tensor(k).float()
    out = {}

    corr, r2, V, v8, v2 = embedding_stats(i8, i2)
    a = corr.abs()
    best = a.argmax(1)
    top2 = a.topk(2, dim=1).values
    sign = torch.sign(corr[torch.arange(len(best)), best])
    out["embedding"] = dict(
        vocab_used=V, vocab_08b=v8, vocab_2b=v2,
        best_abs_r_median=round(float(top2[:, 0].median()), 4), best_abs_r_p10=round(float(top2[:, 0].quantile(0.1)), 4),
        second_abs_r_median=round(float(top2[:, 1].median()), 4),
        r2_median=round(float(r2.median()), 4), r2_p10=round(float(r2.quantile(0.1)), 4),
        r2_chance=round(2048 / V, 4),
        distinct_best_2b_dims=int(len(set(best.tolist()))),
        rho_08b_dim_vs_matched_2b_dim=round(float(spearmanr(np.arange(len(best)), best.numpy()).statistic), 4),
        share_matched_2b_dim_below_1024=round(float((best < 1024).float().mean()), 4),
        share_identity=round(float((best == torch.arange(len(best))).float().mean()), 4))
    print("embedding:", json.dumps(out["embedding"]), flush=True)

    L8, L2 = text_layer_keys(i8), text_layer_keys(i2)
    out["layers"] = {}
    for l in sorted(L8):
        s8, s2 = L8[l], L2[l]
        g8, u8, d8 = (T8(s8[f"mlp.{p}_proj.weight"]) for p in ("gate", "up", "down"))
        g2, u2, d2 = (T2(s2[f"mlp.{p}_proj.weight"]) for p in ("gate", "up", "down"))
        # 2B weights on the matched residual dims, with the matched sign: gate/up columns, down rows.
        v8 = torch.cat([g8, u8, d8.T], 1)
        v2 = torch.cat([g2[:, best] * sign, u2[:, best] * sign, (d2[best] * sign[:, None]).T], 1)
        v8 = v8 / v8.norm(dim=1, keepdim=True); v2 = v2 / v2.norm(dim=1, keepdim=True)
        c = v8 @ v2.T                                  # 3584 x 6144, signed
        # A neuron's sign is free only jointly (gate and up flip the activation differently), so keep it signed.
        bc, bi = c.max(1)
        prod2 = g2.norm(dim=1) * u2.norm(dim=1) * d2.norm(dim=0)
        res = dict(best_cos_median=round(float(bc.median()), 4), best_cos_p10=round(float(bc.quantile(0.1)), 4),
                   share_best_cos_above_0_3=round(float((bc > 0.3).float().mean()), 4),
                   distinct_matched_2b_neurons=int(len(set(bi.tolist()))),
                   rho_08b_index_vs_matched_2b_index=round(float(spearmanr(np.arange(len(bi)), bi.numpy()).statistic), 4),
                   share_matched_below_3584=round(float((bi < 3584).float().mean()), 4),
                   share_identity=round(float((bi == torch.arange(len(bi))).float().mean()), 4),
                   rho_2b_index_vs_norm_product=rho(prod2),
                   rho_matched_2b_norm_product_rank_vs_08b_index=round(float(spearmanr(
                       np.arange(len(bi)), prod2[bi].numpy()).statistic), 4),
                   rho_2b_residual_down_row=rho(d2.norm(dim=1)))
        out["layers"][l] = res
        print(f"L{l:02d} best cos med {res['best_cos_median']:.3f} p10 {res['best_cos_p10']:.3f} >0.3 "
              f"{res['share_best_cos_above_0_3']:.2f} | distinct {res['distinct_matched_2b_neurons']} | "
              f"rho idx {res['rho_08b_index_vs_matched_2b_index']:+.3f} | <3584 {res['share_matched_below_3584']:.2f} "
              f"identity {res['share_identity']:.3f} | 2B rho prod {res['rho_2b_index_vs_norm_product']:+.3f} "
              f"resid {res['rho_2b_residual_down_row']:+.3f}", flush=True)
    L = out["layers"]
    out["summary"] = {k: round(float(np.median([L[l][k] for l in L])), 4) for k in next(iter(L.values()))}
    json.dump(out, open(HERE / "ancestry.json", "w"), indent=1)
    print("median over layers:", json.dumps(out["summary"]))


if __name__ == "__main__":
    main()
