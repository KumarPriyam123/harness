"""CPU, weights only: one linear map between the residual spaces of 2B-Base and 0.8B-Base? (2026-12-09)

ancestry_heads.py: head and channel identity is shared (DeltaNet conv kernels cosine 0.98 per channel at the same
index; per-head norms, A_log, dt_bias r 0.94-0.99). ancestry_map.py: through the embedding-fitted map (R^2 0.52),
head projection rows also match at the same index (cosine 0.17-0.42, shuffled 0.00).

If 0.8B-Base was derived from 2B-Base or a common parent by compressing the residual stream (a channel subset, as in
Minitron width pruning, or a rotation and slice), all layers share one map B (2,048 -> 1,024) up to later training
drift, and a B fitted on the head projections of the even layers predicts the odd layers at the same index. If the
two models only share initial head parameters (for example the same seed) and were otherwise trained separately,
nothing ties their residual bases and a B fitted on some layers transfers to others no better than the embedding map.
Rows: W8[i] ~ W2[i] @ B for the read side (in_proj_qkv, in_proj_z, q/k/v_proj), and the same form with columns for the
write side (out_proj, o_proj). B is ridge least squares from summed Gram matrices of the fit layers.
Arms: same-index pairs; shuffled pairs (row order permuted within each tensor before fitting: the null).
Metrics on the held-out layers: median cosine of W8 rows with W2 rows @ B; total R^2.
Also: B's singular values and, per 0.8B channel, the share of its column energy in the largest 2B channel (a
channel subset gives shares near 1). Writes ancestry_fit.json. Run: python ancestry_fit.py
"""
import json
from pathlib import Path

import numpy as np
import torch

from cohort import M
from ordering import text_layer_keys
from st_reader import open_weights

HERE = Path(__file__).parent
IN_SIDE = ["linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "self_attn.q_proj.weight",
           "self_attn.k_proj.weight", "self_attn.v_proj.weight"]
OUT_SIDE = ["linear_attn.out_proj.weight", "self_attn.o_proj.weight"]
RIDGE = 1e-3


def pairs(i8, i2, l8, l2, layer):
    """(rows of 0.8B, rows of 2B) for every head projection of a layer, write side as columns."""
    T8 = lambda k: i8[k].get_tensor(k).float()
    T2 = lambda k: i2[k].get_tensor(k).float()
    out = []
    for name in IN_SIDE + OUT_SIDE:
        if name in l8[layer]:
            a, b = T8(l8[layer][name]), T2(l2[layer][name])
            if name in OUT_SIDE:
                a, b = a.T, b.T
            out.append((name, a, b))
    return out


def main():
    i8, i2 = open_weights(M / "base08b"), open_weights(M / "base2b")
    l8, l2 = text_layer_keys(i8), text_layer_keys(i2)
    layers = sorted(l for l in l8 if "mlp.gate_proj.weight" in l8[l])
    g = torch.Generator().manual_seed(3)
    data = {l: pairs(i8, i2, l8, l2, l) for l in layers}
    res = {}
    for arm in ["same_index", "shuffled"]:
        for fit_par, test_par in [(0, 1), (1, 0)]:
            G = torch.zeros(2048, 2048, dtype=torch.float64)
            C = torch.zeros(2048, 1024, dtype=torch.float64)
            for l in layers:
                if l % 2 != fit_par:
                    continue
                for _, a, b in data[l]:
                    a = a / a.norm(dim=1, keepdim=True).clamp_min(1e-12)  # each row counts equally
                    b = b / b.norm(dim=1, keepdim=True).clamp_min(1e-12)
                    if arm == "shuffled":
                        b = b[torch.randperm(len(b), generator=g)]
                    G += b.double().T @ b.double()
                    C += b.double().T @ a.double()
            lam = RIDGE * G.diagonal().mean()
            B = torch.linalg.solve(G + lam * torch.eye(2048, dtype=torch.float64), C).float()
            per = {}
            for l in layers:
                if l % 2 != test_par:
                    continue
                for name, a, b in data[l]:
                    p = b @ B
                    cos = torch.nn.functional.cosine_similarity(a, p, dim=1)
                    # R^2 of the row-normalised targets
                    an = a / a.norm(dim=1, keepdim=True)
                    pn = (b / b.norm(dim=1, keepdim=True)) @ B
                    r2 = 1 - float(((an - pn) ** 2).sum() / ((an - an.mean(0)) ** 2).sum())
                    per.setdefault(name, []).append((float(cos.median()), r2))
            key = f"{arm}/fit_{'even' if fit_par == 0 else 'odd'}"
            res[key] = {name: dict(cos_median=round(float(np.median([c for c, _ in v])), 3),
                                   cos_min_layer=round(float(np.min([c for c, _ in v])), 3),
                                   r2_median=round(float(np.median([r for _, r in v])), 3))
                        for name, v in per.items()}
            if arm == "same_index":
                sv = torch.linalg.svdvals(B)
                share = (B ** 2).max(0).values / (B ** 2).sum(0)
                res[key]["B"] = dict(sv_max=round(float(sv[0]), 3), sv_median=round(float(sv.median()), 3),
                                     sv_min=round(float(sv[-1]), 3),
                                     top_channel_share_median=round(float(share.median()), 3),
                                     top_channel_share_p90=round(float(share.quantile(0.9)), 3),
                                     top_channel_share_chance=round(1 / 2048, 4))
            for name, d in res[key].items():
                print(f"{key:22s} {name:32s} {d}", flush=True)
    (HERE / "ancestry_fit.json").write_text(json.dumps(res, indent=1), newline="\n")


if __name__ == "__main__":
    main()
