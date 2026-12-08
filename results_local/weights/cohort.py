"""CPU, weights only: was the 0.8B MLP grown in cohorts? (harness v6 CPU step 3, 2026-12-08)

Results 6 and 9: the MLP neuron index of Qwen3.5-0.8B-Base is ordered (activation importance falls, weight norm
rises with index); Result 10: 2B-Base has no ordering and 0.8B-Base is not a cut of it. One way an index gets ordered
is growth: train narrow, add neurons later (cohorts added at different times end up different). Two growth styles
leave traces this script looks for, per layer:

1. Copy growth (split a neuron into two): twins whose gate rows, up rows and down columns all stay parallel.
   J_ij = min(cos_gate, |cos_up|, sign(cos_up) * cos_down) (an up/down sign flip is the same function).
   Statistic per layer: max J over pairs. Null: permute the up rows and the down columns (independently,
   primary; jointly, secondary) relative to the gate rows, which keeps each cosine matrix's distribution but breaks
   neuron identity. Familywise over 24 layers: Westfall-Young single-step min-p. Exact on pairs with cos_gate >= tau
   (98th percentile): J <= cos_gate, so no other pair can exceed tau; null maxima below tau are set to tau
   (conservative). Also counts of J >= 0.5 / 0.8, top pairs, their index offsets and down-norm ratios (a split
   shares the old down column's norm between the twins).
2. Block assembly (add neurons in blocks of 512): a change at multiples of 512 in neuron index. Six layer-averaged
   profiles over a boundary position b, each standardized per layer: local similarity contrast (mean |cos| of
   pairs on the same side of b minus pairs straddling it, 64 neurons each side) for gate rows, up rows and down
   columns, and the step in mean log norm across b for the same three. Statistic: mean profile at b = 512k.
   Null: the same at b = 512k + s for shifts 32 <= |s| <= 448. Familywise over the six profiles: max-T on
   shift-standardized scores. Exploratory: periods 256, 896 and 1024 and the profiles' highest peaks.

Pre-registered (v6 report): familywise p < 0.05 in 0.8B-Base raises copy growth or block assembly; a null leaves
learned growth (or no growth) open. The release (models/base) should repeat 0.8B-Base; 2B-Base has no index
ordering and is the comparison.

Reads models/{base08b,base,base2b} layer by layer with plain file reads (peak < 1 GB for 2B). Writes cohort.json.
Run: python cohort.py [model ...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ordering import text_layer_keys
from st_reader import open_weights

HERE = Path(__file__).parent
M = HERE.parent.parent / "models"
MODELS = ["base08b", "base", "base2b"]
W = 64                 # neurons on each side of a boundary
PERIOD = 512
EXPLORE = [256, 896, 1024]
MIN_SHIFT = 32
TAU_Q = 0.98
K_IND, K_JOINT = 1000, 500
TOP = 20
torch.set_num_threads(max(1, torch.get_num_threads()))


def unit(x):
    n = x.norm(dim=1, keepdim=True)
    return x / n.clamp_min(1e-12), n.squeeze(1)


def cos_matrix(x):
    """Full cosine matrix of unit rows, float16, built in row blocks (no N x N float32)."""
    n = len(x)
    out = torch.empty(n, n, dtype=torch.float16)
    for a in range(0, n, 1024):
        out[a:a + 1024] = (x[a:a + 1024] @ x.T).half()
    return out


# ---------------------------------------------------------------- copy growth (twins)

def twins(cg, cu, cd, n_down, n_gate, layer):
    n = len(cg)
    g = torch.Generator().manual_seed(7 + layer)
    iu = torch.randint(0, n, (2_000_000,), generator=g)
    ju = torch.randint(0, n, (2_000_000,), generator=g)
    keep = iu != ju
    tau = float(torch.quantile(cg[iu[keep], ju[keep]].float()[:1_000_000], TAU_Q))
    mask = torch.triu(cg >= tau, diagonal=1)
    i, j = mask.nonzero(as_tuple=True)
    del mask
    cgs = cg[i, j].float()
    fu, fd = cu.reshape(-1), cd.reshape(-1)

    def jstat(pu, pd):
        u = fu[pu[i] * n + pu[j]].float()
        d = fd[pd[i] * n + pd[j]].float()
        return torch.minimum(cgs, torch.minimum(u.abs(), torch.sign(u) * d))

    ident = torch.arange(n)
    J = jstat(ident, ident)
    obs = float(J.max())
    null_ind, null_joint = [], []
    for k in range(K_IND):
        null_ind.append(max(float(jstat(torch.randperm(n, generator=g), torch.randperm(n, generator=g)).max()), tau))
    for k in range(K_JOINT):
        p = torch.randperm(n, generator=g)
        null_joint.append(max(float(jstat(p, p).max()), tau))
    top = torch.topk(J, min(TOP, len(J)))
    pairs = []
    for v, t in zip(top.values.tolist(), top.indices.tolist()):
        a, b = int(i[t]), int(j[t])
        pairs.append(dict(i=a, j=b, J=round(v, 3), cg=round(float(cg[a, b]), 3), cu=round(float(cu[a, b]), 3),
                          cd=round(float(cd[a, b]), 3),
                          down_norm_ratio=round(float(min(n_down[a], n_down[b]) / max(n_down[a], n_down[b])), 3),
                          gate_norm_ratio=round(float(min(n_gate[a], n_gate[b]) / max(n_gate[a], n_gate[b])), 3)))
    return dict(tau=round(tau, 4), pairs_scored=int(len(J)), max_J=round(obs, 4),
                n_J05=int((J >= 0.5).sum()), n_J08=int((J >= 0.8).sum()),
                null_ind=np.array(null_ind), null_joint=np.array(null_joint), top=pairs)


def perm_p(obs, null):
    return (1 + int((null >= obs).sum())) / (1 + len(null))


def westfall_young(obs, nulls):
    """Single-step min-p over layers. obs: [L]; nulls: [L, K] (independent across layers)."""
    nulls = np.asarray(nulls)
    L, K = nulls.shape
    p_obs = np.array([perm_p(o, nl) for o, nl in zip(obs, nulls)])
    # per-layer p of each permutation value against its own layer's null
    p_null = np.empty_like(nulls, dtype=float)
    for l in range(L):
        s = np.sort(nulls[l])
        p_null[l] = (K - np.searchsorted(s, nulls[l], side="left")) / K
    min_null = p_null.min(0)
    adj = [(1 + int((min_null <= p).sum())) / (1 + K) for p in p_obs]
    return p_obs, np.array(adj), float(min(adj))


# ---------------------------------------------------------------- block assembly

def band_contrast(x, w=W):
    """L(b) for b in [w, n-w]: mean |cos| same-side pairs minus straddling pairs, 2w-neuron window."""
    n = len(x)
    cs = torch.zeros(2 * w, n + 1, dtype=torch.float64)
    for d in range(1, 2 * w):
        diag = (x[:-d] * x[d:]).sum(1).abs().double()          # |cos(i, i+d)|, length n-d
        cs[d, 1:n - d + 1] = torch.cumsum(diag, 0)
        cs[d, n - d + 1:] = cs[d, n - d]
    b = torch.arange(w, n - w + 1)

    def seg(d, lo, hi):
        hi = torch.maximum(hi, lo)
        return cs[d, hi] - cs[d, lo]

    same = torch.zeros(len(b), dtype=torch.float64)
    cross = torch.zeros(len(b), dtype=torch.float64)
    for d in range(1, w):
        same += seg(d, b - w, b - d) + seg(d, b, b + w - d)
    for d in range(1, 2 * w):
        cross += seg(d, torch.maximum(b - w, b - d), torch.minimum(b, b + w - d))
    return (same / (w * (w - 1)) - cross / (w * w)).numpy()


def norm_step(lognorm, w=W):
    n = len(lognorm)
    c = np.concatenate([[0.0], np.cumsum(lognorm.astype(np.float64))])
    b = np.arange(w, n - w + 1)
    return np.abs((c[b + w] - c[b]) / w - (c[b] - c[b - w]) / w)


def zscore(p):
    return (p - p.mean()) / (p.std() + 1e-12)


def period_test(profile, n, period, w=W):
    """Mean profile at period*k vs shifted copies. profile[b - w] is the value at boundary b."""
    kmax = (n - period) // period
    ks = np.arange(1, kmax + 1) * period
    shifts = [s for s in range(-(period - w), period - w + 1) if abs(s) >= MIN_SHIFT]
    t0 = float(profile[ks - w].mean())
    ts = np.array([profile[ks + s - w].mean() for s in shifts])
    return t0, ts, shifts


def peaks(profile, n, w=W, k=8, sep=32):
    order = np.argsort(-profile)
    out = []
    for o in order:
        if all(abs(o - q) > sep for q in out):
            out.append(int(o))
        if len(out) == k:
            break
    return [o + w for o in out]


# ---------------------------------------------------------------- driver

def run_model(name):
    t0 = time.time()
    idx = open_weights(M / name)
    layers = text_layer_keys(idx)
    T = lambda k: idx[k].get_tensor(k).float()
    L = sorted(l for l in layers if "mlp.gate_proj.weight" in layers[l])
    per_layer, nulls_ind, nulls_joint = [], [], []
    prof = {k: [] for k in ["cos_gate", "cos_up", "cos_down", "step_gate", "step_up", "step_down"]}
    n = None
    for l in L:
        k = layers[l]
        G, ng = unit(T(k["mlp.gate_proj.weight"]))
        U, nu = unit(T(k["mlp.up_proj.weight"]))
        D, nd = unit(T(k["mlp.down_proj.weight"]).T.contiguous())
        n = len(G)
        for key, x in [("cos_gate", G), ("cos_up", U), ("cos_down", D)]:
            prof[key].append(zscore(band_contrast(x)))
        for key, v in [("step_gate", ng), ("step_up", nu), ("step_down", nd)]:
            prof[key].append(zscore(norm_step(v.log().numpy())))
        cg = cos_matrix(G); cu = cos_matrix(U); cd = cos_matrix(D)
        del G, U, D
        tw = twins(cg, cu, cd, nd, ng, l)
        del cg, cu, cd
        nulls_ind.append(tw.pop("null_ind")); nulls_joint.append(tw.pop("null_joint"))
        tw.update(layer=l, null_ind_mean=round(float(nulls_ind[-1].mean()), 4),
                  null_ind_q95=round(float(np.quantile(nulls_ind[-1], 0.95)), 4),
                  null_joint_mean=round(float(nulls_joint[-1].mean()), 4))
        per_layer.append(tw)
        print(f"{name} L{l:2d} n={n} tau={tw['tau']:.3f} maxJ={tw['max_J']:.3f} (null {tw['null_ind_mean']:.3f}, "
              f"q95 {tw['null_ind_q95']:.3f}) J>=.5:{tw['n_J05']} J>=.8:{tw['n_J08']}  {time.time() - t0:.0f}s",
              flush=True)

    obs = np.array([r["max_J"] for r in per_layer])
    p_i, adj_i, fw_i = westfall_young(obs, nulls_ind)
    p_j, adj_j, fw_j = westfall_young(obs, nulls_joint)
    for r, a, b, c, d in zip(per_layer, p_i, adj_i, p_j, adj_j):
        r.update(p_ind=round(a, 4), p_ind_fw=round(b, 4), p_joint=round(c, 4), p_joint_fw=round(d, 4))

    # index pattern of the top pairs, pooled over layers
    tops = [(p["i"], p["j"]) for r in per_layer for p in r["top"]]
    off = np.array([b - a for a, b in tops])
    half = n // 2
    index_pattern = dict(
        pairs=len(tops),
        frac_offset_mult_512=round(float(np.mean(off % 512 == 0)), 3), expected_mult_512=round(1 / 512, 4),
        frac_offset_lt_64=round(float(np.mean(off < W)), 3), expected_lt_64=round(2 * W / n, 3),
        frac_offset_half=round(float(np.mean(off == half)), 3),
        frac_both_first_half=round(float(np.mean([b < half for a, b in tops])), 3),
        frac_straddle=round(float(np.mean([a < half <= b for a, b in tops])), 3),
        frac_both_second_half=round(float(np.mean([a >= half for a, b in tops])), 3),
        median_offset=int(np.median(off)),
        median_down_norm_ratio=round(float(np.median([p["down_norm_ratio"] for r in per_layer for p in r["top"]])), 3),
    )

    # block assembly
    avg = {k: np.mean(v, 0) for k, v in prof.items()}
    blocks = {"period": PERIOD, "stats": {}}
    z0, zs = [], []
    for key, pr in avg.items():
        t, ts, shifts = period_test(pr, n, PERIOD)
        mu, sd = ts.mean(), ts.std() + 1e-12
        z0.append((t - mu) / sd); zs.append((ts - mu) / sd)
        blocks["stats"][key] = dict(at_512=round(t, 4), shift_mean=round(float(mu), 4), z=round(float((t - mu) / sd), 2),
                                    p=round(perm_p(t, ts), 4), peaks=peaks(pr, n))
    zs = np.array(zs)
    blocks["n_shifts"] = len(shifts)
    blocks["maxT"] = round(float(max(z0)), 2)
    blocks["p_fw"] = round(perm_p(max(z0), zs.max(0)), 4)
    blocks["explore"] = {}
    for per in EXPLORE:
        if n // per < 2:
            continue
        blocks["explore"][str(per)] = {key: round(perm_p(*period_test(pr, n, per)[:2]), 4) for key, pr in avg.items()}

    fw_j_note = "joint null keeps each neuron's up row and down column together"
    return dict(model=name, layers=len(L), inter=n, seconds=round(time.time() - t0),
                twins=dict(familywise_p_ind=round(fw_i, 4), familywise_p_joint=round(fw_j, 4), note=fw_j_note,
                           K_ind=K_IND, K_joint=K_JOINT, tau_quantile=TAU_Q,
                           layers_fw_sig_ind=[r["layer"] for r in per_layer if r["p_ind_fw"] < 0.05],
                           total_J05=sum(r["n_J05"] for r in per_layer), total_J08=sum(r["n_J08"] for r in per_layer),
                           index_pattern=index_pattern, per_layer=per_layer),
                blocks=blocks)


def main():
    names = sys.argv[1:] or MODELS
    path = HERE / "cohort.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for name in names:
        out[name] = run_model(name)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=1), newline="\n")
        tmp.replace(path)
        r = out[name]
        print(f"== {name}: twins fw p ind={r['twins']['familywise_p_ind']} joint={r['twins']['familywise_p_joint']} "
              f"J>=.5={r['twins']['total_J05']} J>=.8={r['twins']['total_J08']}; blocks maxT={r['blocks']['maxT']} "
              f"p_fw={r['blocks']['p_fw']}", flush=True)


if __name__ == "__main__":
    main()
