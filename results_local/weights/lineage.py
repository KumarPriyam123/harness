"""CPU, weights only: are the two Qwen3.5 base pairs (0.8B/2B, 4B/9B) related to each other? (2026-12-09)

Result 13: 0.8B-Base and 2B-Base share DeltaNet head identity (conv1d kernels cosine 0.98 per channel at the same
layer and channel). A depth-and-width cut (Minitron style) of a 32-layer, 4B/9B-shaped model into a 24-layer,
2B-shaped one would keep some layers and, inside them, the query/key heads (16 key heads x 128 in all four models,
so the q and k conv channels have the same layout). Then some 2B layers would match some 4B/9B layers channel by
channel. Separately trained models give per-channel cosine ~0 (shuffled-channel null).

Per model pair and per pair of DeltaNet layers: mean cosine of the per-channel conv kernels over the q and k channels
(the first 4,096 conv channels), at the same channel and with channels shuffled. Value heads differ in number
(16 vs 32), so v channels are matched head to head: for each head of the model with fewer heads, the best head of
the other (mean channel cosine over the head's 128 channels). Also A_log / dt_bias of the best-matched layers.
Writes lineage.json. Run: python lineage.py
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

from cohort import M
from ordering import text_layer_keys
from st_reader import open_weights

HERE = Path(__file__).parent
MODELS = ["base08b", "base2b", "base4b", "base9b"]
QK = 4096


def conv(name):
    idx = open_weights(M / name)
    lk = text_layer_keys(idx)
    out = {}
    for l, k in sorted(lk.items()):
        if "linear_attn.conv1d.weight" in k:
            key = k["linear_attn.conv1d.weight"]
            w = idx[key].get_tensor(key).float()[:, 0, :]
            a = idx[k["linear_attn.A_log"]].get_tensor(k["linear_attn.A_log"]).float()
            d = idx[k["linear_attn.dt_bias"]].get_tensor(k["linear_attn.dt_bias"]).float()
            out[l] = (w / w.norm(dim=1, keepdim=True).clamp_min(1e-12), a, d)
    return out


def main():
    rng = np.random.default_rng(5)
    models = sys.argv[1:] or MODELS
    C = {m: conv(m) for m in models}
    res = {}
    for a, b in itertools.combinations(models, 2):
        la, lb = sorted(C[a]), sorted(C[b])
        S = np.zeros((len(la), len(lb)))
        N = np.zeros_like(S)
        for i, l in enumerate(la):
            x = C[a][l][0][:QK]
            perm = torch.from_numpy(rng.permutation(QK))
            for j, m in enumerate(lb):
                y = C[b][m][0][:QK]
                S[i, j] = float((x * y).sum(1).mean())
                N[i, j] = float((x * y[perm]).sum(1).mean())
        best_j = S.argmax(1)
        rows = []
        for i, l in enumerate(la):
            j = best_j[i]
            m = lb[j]
            # value heads: best head of the other model for each head of the model with fewer v heads
            va, vb = C[a][l][0][QK:], C[b][m][0][QK:]
            ha, hb = len(va) // 128, len(vb) // 128
            small, big = (va, vb) if ha <= hb else (vb, va)
            hs = small.reshape(-1, 128, 4)
            hbig = big.reshape(-1, 128, 4)
            hc = torch.einsum("icd,jcd->ijc", hs, hbig).mean(2)          # heads_small x heads_big
            vbest, varg = hc.max(1)
            rows.append(dict(layer_a=l, best_layer_b=m, qk_cos=round(S[i, j], 3),
                             qk_cos_second=round(float(np.sort(S[i])[-2]), 3), qk_null_max=round(float(N[i].max()), 3),
                             v_head_best_median=round(float(vbest.median()), 3),
                             v_heads=[int(ha), int(hb)],
                             v_distinct=int(len(set(varg.tolist())))))
        res[f"{a}_vs_{b}"] = dict(
            qk_cos_max_overall=round(float(S.max()), 3), qk_cos_median_overall=round(float(np.median(S)), 3),
            null_max_overall=round(float(N.max()), 3), best_per_layer=rows,
            best_layer_monotone=bool(np.all(np.diff(best_j) >= 0)))
        print(f"{a} vs {b}: qk cos max {S.max():.3f} median {np.median(S):.3f}, null max {N.max():.3f}; "
              f"best per layer {[(r['layer_a'], r['best_layer_b'], r['qk_cos']) for r in rows]}", flush=True)
    (HERE / "lineage.json").write_text(json.dumps(res, indent=1), newline="\n")


if __name__ == "__main__":
    main()
