"""CPU, weights only: is Qwen3.5-4B-Base cut from a 9B-shaped parent, as 0.8B-Base was from a 2B-shaped one? (2026-12-09)

Result 13 (0.8B vs 2B): heads kept whole at the same index (DeltaNet conv kernels cosine 0.98 per channel), one
residual map B across layers, residual channels and MLP neurons a near one-to-one subset of 2B's, reordered so that
the index carries an activity-like order. Qwen3.5-4B-Base and 9B-Base pair the same way (32 layers, 16 attention
heads with 4 KV heads, 16 DeltaNet key heads and 32 value heads in both; hidden 2,560 vs 4,096, MLP 9,216 vs 12,288).
Prediction (Result 13): the same cut, so 4B's residual and MLP indexes are ordered and 9B's are not.

Data: fetch_pair.py's selection from Hugging Face (all small per-head tensors in all layers; attention k/v
projections; the full MLP of layer 26; gate/up row blocks of 7 more layers). To make the numbers comparable, every
test is run with the same tensor set on the 0.8B/2B pair as a calibration (layer 26 of 32 ~ layer 19 of 24).

1. Heads: conv1d per-channel kernel cosine at the same index (null: shuffled channels); A_log, dt_bias,
   linear_attn.norm, q_norm, k_norm; row-norm profiles of in_proj_a/b and k/v_proj; same layer vs other layers vs
   the best of 2,000 random head orders.
2. Residual map: ridge B (big -> small) fitted on row-normalised read-side rows (k_proj, v_proj, in_proj_a,
   in_proj_b) of half the layers, tested on the other half at the same index; null: rows shuffled before fitting.
3. Residual channels: B from all layers; each small-model channel's top big-model channel (share, distinct count);
   traits not used in the fit (down_proj row norm of the full-MLP layer, input/post RMSNorm weights) vs index.
4. MLP neurons of the full layer: joint S = (cos gate + s cos up + s cos down) / 3, s = sign(cos up), through B;
   control: big-model neurons with up rows and down columns permuted independently (breaks unit identity).
5. Index order: Spearman of index with gate/up row norms (sampled blocks) and residual-channel traits, all four models.
Writes pair_tests.json. Run: python pair_tests.py [4b_vs_9b] [08b_vs_2b]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from cohort import M
from ordering import text_layer_keys
from st_reader import open_weights

HERE = Path(__file__).parent
torch.set_grad_enabled(False)
RIDGE = 1e-3
READ = ["self_attn.k_proj.weight", "self_attn.v_proj.weight", "linear_attn.in_proj_a.weight",
        "linear_attn.in_proj_b.weight"]
PAIRS = {"4b_vs_9b": ("base4b", "base9b", 26), "08b_vs_2b": ("base08b", "base2b", 19)}
BLOCKS, BLOCK = 8, 256


class Model:
    def __init__(self, name):
        self.name = name
        self.idx = open_weights(M / name)
        self.lk = text_layer_keys(self.idx)
        cfg = json.load(open(M / name / "config.json"))
        self.cfg = cfg.get("text_config", cfg)
        self.types = self.cfg["layer_types"]
        self.layers = list(range(self.cfg["num_hidden_layers"]))

    def has(self, l, s):
        return s in self.lk.get(l, {})

    def T(self, l, s):
        k = self.lk[l][s]
        return self.idx[k].get_tensor(k).float()

    def rows(self, l, s):
        """(rows, neuron indices) for gate/up: the fetched blocks, or the same blocks cut from a full tensor."""
        if self.has(l, s + "@rows"):
            return self.T(l, s + "@rows"), self.T(l, s + "@idx").long().numpy()
        if not self.has(l, s):
            return None, None
        w = self.T(l, s)
        starts = np.linspace(0, len(w) - BLOCK, BLOCKS).round().astype(int)
        ix = np.concatenate([np.arange(a, a + BLOCK) for a in starts])
        return w[ix], ix


def r(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    return float("nan") if a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1])


def rho(x, y):
    return round(float(spearmanr(x, y)[0]), 3)


def unit(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)


def q(v, f=np.nanmedian):
    return round(float(f(np.asarray(v, float))), 3)


# 1. heads -----------------------------------------------------------------------------------------------------
def head_tests(S, Bg, rng):
    vecs = {
        "A_log": lambda m, l: m.T(l, "linear_attn.A_log").numpy(),
        "dt_bias": lambda m, l: m.T(l, "linear_attn.dt_bias").numpy(),
        "linear_attn.norm": lambda m, l: m.T(l, "linear_attn.norm.weight").numpy(),
        "q_norm": lambda m, l: m.T(l, "self_attn.q_norm.weight").numpy(),
        "k_norm": lambda m, l: m.T(l, "self_attn.k_norm.weight").numpy(),
        "in_proj_a_rownorm": lambda m, l: m.T(l, "linear_attn.in_proj_a.weight").norm(dim=1).numpy(),
        "in_proj_b_rownorm": lambda m, l: m.T(l, "linear_attn.in_proj_b.weight").norm(dim=1).numpy(),
        "k_proj_rownorm": lambda m, l: m.T(l, "self_attn.k_proj.weight").norm(dim=1).numpy(),
        "v_proj_rownorm": lambda m, l: m.T(l, "self_attn.v_proj.weight").norm(dim=1).numpy(),
    }
    need = {"A_log": "linear_attn.A_log", "dt_bias": "linear_attn.dt_bias", "linear_attn.norm": "linear_attn.norm.weight",
            "q_norm": "self_attn.q_norm.weight", "k_norm": "self_attn.k_norm.weight",
            "in_proj_a_rownorm": "linear_attn.in_proj_a.weight", "in_proj_b_rownorm": "linear_attn.in_proj_b.weight",
            "k_proj_rownorm": "self_attn.k_proj.weight", "v_proj_rownorm": "self_attn.v_proj.weight"}
    res = {}
    # conv1d: per-channel kernel cosine
    same, shuf, zero = [], [], []
    for l in S.layers:
        if not S.has(l, "linear_attn.conv1d.weight"):
            continue
        a, b = S.T(l, "linear_attn.conv1d.weight")[:, 0, :], Bg.T(l, "linear_attn.conv1d.weight")[:, 0, :]
        ok = (a.norm(dim=1) > 0) & (b.norm(dim=1) > 0)
        zero.append(int((~ok).sum()))
        an, bn = unit(a[ok]), unit(b[ok])
        same.append(float((an * bn).sum(1).mean()))
        shuf.append(float((an * bn[torch.from_numpy(rng.permutation(len(bn)))]).sum(1).mean()))
    res["conv1d_channel_cos"] = dict(layers=len(same), same_median=q(same), same_min=q(same, np.min),
                                     shuffled_median=q(shuf), zero_channels=zero)
    for name, f in vecs.items():
        ls = [l for l in S.layers if S.has(l, need[name]) and Bg.has(l, need[name])]
        A = {l: f(S, l) for l in ls}
        Bv = {l: f(Bg, l) for l in ls}
        same = [r(A[l], Bv[l]) for l in ls]
        other = [r(A[l], Bv[m]) for l in ls for m in ls if m != l]
        best = [max(abs(r(A[l], Bv[l][rng.permutation(len(Bv[l]))])) for _ in range(2000)) for l in ls
                if len(A[l]) <= 32]
        res[name] = dict(layers=len(ls), n=len(A[ls[0]]), same_median=q(same), same_min=q(same, np.nanmin),
                         other_layer_median=q(other), other_layer_p95_abs=q(np.abs(other), lambda v: np.nanquantile(v, 0.95)),
                         random_order_best_abs_median=(q(best) if best else None))
    return res


# 2-3. residual map ------------------------------------------------------------------------------------------------
def read_rows(S, Bg, l):
    out = []
    for s in READ:
        if S.has(l, s) and Bg.has(l, s):
            out.append((s, S.T(l, s), Bg.T(l, s)))
    return out


def fit(S, Bg, layers, shuffle=None):
    hb, hs = Bg.cfg["hidden_size"], S.cfg["hidden_size"]
    G = torch.zeros(hb, hb, dtype=torch.float64)
    C = torch.zeros(hb, hs, dtype=torch.float64)
    n = 0
    for l in layers:
        for _, a, b in read_rows(S, Bg, l):
            a, b = unit(a).double(), unit(b).double()
            if shuffle is not None:
                b = b[torch.randperm(len(b), generator=shuffle)]
            G += b.T @ b
            C += b.T @ a
            n += len(a)
    lam = RIDGE * G.diagonal().mean()
    return torch.linalg.solve(G + lam * torch.eye(hb, dtype=torch.float64), C).float(), n


def halves(m):
    """Two layer halves, each with half of the attention layers and half of the DeltaNet layers."""
    att = [l for l in m.layers if m.types[l] == "full_attention"]
    lin = [l for l in m.layers if m.types[l] != "full_attention"]
    return sorted(att[0::2] + lin[0::2]), sorted(att[1::2] + lin[1::2])


def map_tests(S, Bg):
    g = torch.Generator().manual_seed(3)
    h = halves(S)
    res = {}
    for arm in ["same_index", "shuffled"]:
        for fi, ti in [(0, 1), (1, 0)]:
            B, n = fit(S, Bg, h[fi], shuffle=g if arm == "shuffled" else None)
            per = {}
            for l in h[ti]:
                for s, a, b in read_rows(S, Bg, l):
                    per.setdefault(s, []).append(float(torch.nn.functional.cosine_similarity(a, b @ B, dim=1).median()))
            key = f"{arm}/fit_half{fi}"
            res[key] = {s.split(".")[-2]: dict(cos_median=q(v), cos_min_layer=q(v, np.min), layers=len(v))
                        for s, v in per.items()}
            res[key]["fit_rows"] = n
            if arm == "same_index":
                sv = torch.linalg.svdvals(B)
                share = (B ** 2).max(0).values / (B ** 2).sum(0)
                res[key]["B"] = dict(sv_max=q([sv[0]]), sv_median=q([sv.median()]), sv_min=q([sv[-1]]),
                                     top_share_median=q(share.numpy()),
                                     top_share_chance=round(1 / Bg.cfg["hidden_size"], 5))
    return res


def residual_traits(m, full):
    t = {}
    if m.has(full, "mlp.down_proj.weight"):
        t["downnorm_full_layer"] = m.T(full, "mlp.down_proj.weight").norm(dim=1).numpy()
    t["input_ln_mean_abs"] = np.mean([m.T(l, "input_layernorm.weight").abs().numpy() for l in m.layers], 0)
    t["post_ln_mean_abs"] = np.mean([m.T(l, "post_attention_layernorm.weight").abs().numpy() for l in m.layers], 0)
    att = [l for l in m.layers if m.types[l] == "full_attention"]
    t["kv_colnorm_mean"] = np.mean([torch.cat([m.T(l, "self_attn.k_proj.weight"), m.T(l, "self_attn.v_proj.weight")])
                                    .norm(dim=0).numpy() for l in att], 0)
    return t


def residual_units(S, Bg, B, full):
    hs, hb = S.cfg["hidden_size"], Bg.cfg["hidden_size"]
    share = (B ** 2) / (B ** 2).sum(0, keepdim=True)
    top = share.argmax(0).numpy()
    ts = share.max(0).values.numpy()
    tS, tB = residual_traits(S, full), residual_traits(Bg, full)
    j = np.arange(hs)
    picked = np.zeros(hb, bool)
    picked[top] = True
    out = dict(top_share_median=q(ts), top_share_by_quarter=[q(ts[k * hs // 4:(k + 1) * hs // 4]) for k in range(4)],
               distinct_top=int(len(set(top.tolist()))), n_small=hs, n_big=hb,
               rho_index_vs_matched_big_index=rho(j, top))
    for k in tS:
        out[k] = dict(rho_index_small_own=rho(j, tS[k]), rho_index_big_own=rho(np.arange(hb), tB[k]),
                      rho_index_small_vs_matched_big=rho(j, tB[k][top]), rho_small_vs_matched_big=rho(tS[k], tB[k][top]),
                      big_picked_vs_unpicked_median=[q(tB[k][picked]), q(tB[k][~picked])])
    return out


# 4. MLP neurons ---------------------------------------------------------------------------------------------------
def best_joint(gs, us, ds, gb, ub, db, B, step=1024):
    gbn, ubn, dbn = unit(gb @ B), unit(ub @ B), unit(db @ B)
    best, arg = [], []
    for a in range(0, len(gs), step):
        cg = unit(gs[a:a + step]) @ gbn.T
        cu = unit(us[a:a + step]) @ ubn.T
        cd = unit(ds[a:a + step]) @ dbn.T
        s = torch.sign(cu)
        v, i = ((cg + s * cu + s * cd) / 3).max(1)
        best.append(v)
        arg.append(i)
    return torch.cat(best).numpy(), torch.cat(arg).numpy()


def mlp_units(S, Bg, B, l, rng):
    def get(m):
        return m.T(l, "mlp.gate_proj.weight"), m.T(l, "mlp.up_proj.weight"), m.T(l, "mlp.down_proj.weight").T
    gs, us, ds = get(S)
    gb, ub, db = get(Bg)
    best, arg = best_joint(gs, us, ds, gb, ub, db, B)
    pu, pd = torch.from_numpy(rng.permutation(len(gb))), torch.from_numpy(rng.permutation(len(gb)))
    bc, _ = best_joint(gs, us, ds, gb, ub[pu], db[pd], B)
    nps = (gs.norm(dim=1) * us.norm(dim=1) * ds.norm(dim=1)).numpy()
    npb = (gb.norm(dim=1) * ub.norm(dim=1) * db.norm(dim=1)).numpy()
    jj = np.arange(len(gs))
    conf = best > np.quantile(bc, 0.99)
    picked = np.zeros(len(gb), bool)
    picked[arg] = True
    third = len(gs) // 3
    return dict(layer=l, n_small=len(gs), n_big=len(gb), best_median=q(best), control_best_median=q(bc),
                confident_share=q(conf.astype(float), np.mean), distinct=int(len(set(arg.tolist()))),
                rho_index_vs_own_normprod=rho(jj, nps), rho_index_vs_matched_big_normprod=rho(jj, npb[arg]),
                rho_index_vs_best=rho(jj, best), rho_index_vs_matched_big_index=rho(jj, arg),
                big_own_rho_index_vs_normprod=rho(np.arange(len(gb)), npb),
                matched_in_big_top_half=q((npb >= np.median(npb))[arg].astype(float), np.mean),
                matched_in_big_top_half_by_small_third=[q((npb >= np.median(npb))[arg[k * third:(k + 1) * third]]
                                                          .astype(float), np.mean) for k in range(3)],
                big_normprod_picked_vs_unpicked=[q(npb[picked]), q(npb[~picked])],
                small_kept_fraction=round(len(gs) / len(gb), 3))


# 5. index order ---------------------------------------------------------------------------------------------------
def mlp_order(m):
    out = {}
    for l in m.layers:
        g, ix = m.rows(l, "mlp.gate_proj.weight")
        u, _ = m.rows(l, "mlp.up_proj.weight")
        if g is None:
            continue
        gn, un = g.norm(dim=1).numpy(), u.norm(dim=1).numpy()
        out[l] = dict(rho_gate=rho(ix, gn), rho_up=rho(ix, un), rho_gate_x_up=rho(ix, gn * un))
    return out


def main():
    rng = np.random.default_rng(11)
    path = HERE / "pair_tests.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for pair in sys.argv[1:] or PAIRS:
        sname, bname, full = PAIRS[pair]
        S, Bg = Model(sname), Model(bname)
        print(f"== {pair}", flush=True)
        res = {"heads": head_tests(S, Bg, rng)}
        for k, v in res["heads"].items():
            print(f"  heads {k:20s} {v}", flush=True)
        res["map"] = map_tests(S, Bg)
        for k, v in res["map"].items():
            print(f"  map {k:22s} {v}", flush=True)
        B, n = fit(S, Bg, S.layers)
        res["residual_units"] = residual_units(S, Bg, B, full)
        print(f"  residual {res['residual_units']}", flush=True)
        res["mlp_units"] = mlp_units(S, Bg, B, full, rng)
        print(f"  mlp {res['mlp_units']}", flush=True)
        res["mlp_order"] = {sname: mlp_order(S), bname: mlp_order(Bg)}
        for nm, d in res["mlp_order"].items():
            v = {k: q([x[k] for x in d.values()]) for k in ["rho_gate", "rho_up", "rho_gate_x_up"]}
            print(f"  order {nm}: layers {sorted(d)} medians {v}", flush=True)
        out[pair] = res
        path.write_text(json.dumps(out, indent=1), newline="\n")


if __name__ == "__main__":
    main()
