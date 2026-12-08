"""CPU, weights only: which 2B-Base units do 0.8B-Base's MLP neurons and residual channels come from? (2026-12-09)

ancestry_fit.py: one linear map B (2,048 -> 1,024) fitted on the head projections of half the layers predicts the
other half at the same index (cosine 0.30-0.67), and B is channel-concentrated (median top-channel share 0.19, chance
0.0005). Here B is fitted on the head projections of all 24 layers (no MLP weights are used), then:
1. Residual channels: each 0.8B channel's top 2B channel under B (share of column energy, distinct count). Do the
   matched 2B channels carry 0.8B's channel order? 0.8B's down_proj row norms rise with channel index (Result 6);
   2B's channel index is unordered, so a trend in the matched 2B channel's trait vs the 0.8B index means the order
   travels with channel identity. Traits: mean over layers of down_proj row norm and of input RMSNorm weight.
2. MLP neurons: per layer, joint similarity of each 0.8B neuron with each mapped 2B neuron,
   S = (cos gate + s cos up + s cos down) / 3 with s = sign(cos up) (SwiGLU allows flipping up and down together).
   Best match, distinct count, and a control with the 2B layer 12 away. Then the matched 2B neuron's traits
   (norm product ||gate|| ||up|| ||down|| in 2B; its share of 2B's top half by that product) vs the 0.8B index,
   next to 0.8B's own norm product vs index. And: are the 2B neurons that no 0.8B neuron picks different?
Writes ancestry_units.json. Run: python ancestry_units.py
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from ancestry_fit import RIDGE, pairs
from cohort import M
from ordering import text_layer_keys
from st_reader import open_weights

HERE = Path(__file__).parent
torch.set_grad_enabled(False)


def fit_B(i8, i2, l8, l2, layers):
    G = torch.zeros(2048, 2048, dtype=torch.float64)
    C = torch.zeros(2048, 1024, dtype=torch.float64)
    for l in layers:
        for _, a, b in pairs(i8, i2, l8, l2, l):
            a = a / a.norm(dim=1, keepdim=True).clamp_min(1e-12)
            b = b / b.norm(dim=1, keepdim=True).clamp_min(1e-12)
            G += b.double().T @ b.double()
            C += b.double().T @ a.double()
    lam = RIDGE * G.diagonal().mean()
    return torch.linalg.solve(G + lam * torch.eye(2048, dtype=torch.float64), C).float()


def unit(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)


def mlp(T, k):
    g, u, d = T(k["mlp.gate_proj.weight"]), T(k["mlp.up_proj.weight"]), T(k["mlp.down_proj.weight"]).T
    return g, u, d


def joint(g8, u8, d8, g2, u2, d2, B):
    """S (n8 x n2) for 0.8B rows vs 2B rows mapped into 0.8B's residual space."""
    cg = unit(g8) @ unit(g2 @ B).T
    cu = unit(u8) @ unit(u2 @ B).T
    cd = unit(d8) @ unit(d2 @ B).T
    s = torch.sign(cu)
    return (cg + s * cu + s * cd) / 3


def rho(x, y):
    return float(spearmanr(x, y)[0])


def main():
    i8, i2 = open_weights(M / "base08b"), open_weights(M / "base2b")
    l8, l2 = text_layer_keys(i8), text_layer_keys(i2)
    layers = sorted(l for l in l8 if "mlp.gate_proj.weight" in l8[l])
    T8 = lambda k: i8[k].get_tensor(k).float()
    T2 = lambda k: i2[k].get_tensor(k).float()
    B = fit_B(i8, i2, l8, l2, layers)
    out = {}

    # 1. residual channels
    share = (B ** 2) / (B ** 2).sum(0, keepdim=True)          # 2048 x 1024, column-normalised
    top = share.argmax(0).numpy(); top_share = share.max(0).values.numpy()
    dn8 = np.mean([T8(l8[l]["mlp.down_proj.weight"]).norm(dim=1).numpy() for l in layers], 0)
    dn2 = np.mean([T2(l2[l]["mlp.down_proj.weight"]).norm(dim=1).numpy() for l in layers], 0)
    ln8 = np.mean([T8(l8[l]["input_layernorm.weight"]).abs().numpy() for l in layers], 0)
    ln2 = np.mean([T2(l2[l]["input_layernorm.weight"]).abs().numpy() for l in layers], 0)
    j = np.arange(1024)
    picked = np.zeros(2048, bool); picked[top] = True
    out["residual"] = dict(
        top_share_median=round(float(np.median(top_share)), 3),
        top_share_by_quarter=[round(float(np.median(top_share[q * 256:(q + 1) * 256])), 3) for q in range(4)],
        distinct_top=int(len(set(top.tolist()))),
        rho_index_vs_own_downnorm_08b=round(rho(j, dn8), 3),
        rho_index_vs_matched_2b_downnorm=round(rho(j, dn2[top]), 3),
        rho_index_vs_own_lnweight_08b=round(rho(j, ln8), 3),
        rho_index_vs_matched_2b_lnweight=round(rho(j, ln2[top]), 3),
        rho_downnorm_08b_vs_matched_2b=round(rho(dn8, dn2[top]), 3),
        downnorm_2b_picked_vs_unpicked=[round(float(np.median(dn2[picked])), 4), round(float(np.median(dn2[~picked])), 4)],
        rho_index_vs_matched_2b_index=round(rho(j, top), 3),
    )
    print("residual", out["residual"], flush=True)

    # 2. MLP neurons
    rows = []
    n8 = 3584
    jj = np.arange(n8)
    for l in layers:
        g8, u8, d8 = mlp(T8, l8[l]); g2, u2, d2 = mlp(T2, l2[l])
        S = joint(g8, u8, d8, g2, u2, d2, B)
        best, arg = S.max(1)
        lc = (l + 12) % 24
        gc, uc, dc = mlp(T2, l2[lc])
        Sc = joint(g8, u8, d8, gc, uc, dc, B)
        bc = Sc.max(1).values
        np8 = (g8.norm(dim=1) * u8.norm(dim=1) * d8.norm(dim=1)).numpy()
        np2 = (g2.norm(dim=1) * u2.norm(dim=1) * d2.norm(dim=1)).numpy()
        arg = arg.numpy()
        picked = np.zeros(6144, bool); picked[arg] = True
        top_half_2b = np2 >= np.median(np2)
        confident = best.numpy() > np.quantile(bc.numpy(), 0.99)   # matches above the control's 99th percentile
        rows.append(dict(
            layer=l, best_median=round(float(best.median()), 3), control_best_median=round(float(bc.median()), 3),
            confident_share=round(float(confident.mean()), 3), distinct=int(len(set(arg.tolist()))),
            rho_index_vs_own_normprod=round(rho(jj, np8), 3),
            rho_index_vs_matched_2b_normprod=round(rho(jj, np2[arg]), 3),
            rho_index_vs_matched_2b_normprod_confident=(round(rho(jj[confident], np2[arg][confident]), 3)
                                                         if confident.sum() > 50 else None),
            rho_index_vs_best=round(rho(jj, best.numpy()), 3),
            rho_index_vs_matched_2b_index=round(rho(jj, arg), 3),
            matched_in_2b_top_half=round(float(top_half_2b[arg].mean()), 3),
            normprod_2b_picked_vs_unpicked=[round(float(np.median(np2[picked])), 4), round(float(np.median(np2[~picked])), 4)],
        ))
        print(rows[-1], flush=True)
    out["mlp"] = rows
    keys = ["best_median", "control_best_median", "confident_share", "rho_index_vs_own_normprod",
            "rho_index_vs_matched_2b_normprod", "rho_index_vs_best", "rho_index_vs_matched_2b_index",
            "matched_in_2b_top_half"]
    out["mlp_summary"] = {k: round(float(np.median([r[k] for r in rows])), 3) for k in keys}
    print("summary", out["mlp_summary"], flush=True)
    (HERE / "ancestry_units.json").write_text(json.dumps(out, indent=1), newline="\n")


if __name__ == "__main__":
    main()
