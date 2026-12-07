"""Controls for ancestry.py's neuron matches (0.8B-Base vs 2B-Base), on six layers.

ancestry.py found best-match cosines of ~0.19 (above the ~0.08 of unrelated isotropic vectors) and matches that are
more one-to-one than chance. Trained weights are not isotropic, so that is not yet evidence of shared ancestry.
Per 0.8B layer l, the same statistics against:
  same    2B layer l through the embedding-derived residual map (as in ancestry.py)
  cross   2B layer (l + 12) mod 24 through the same map (shared ancestry predicts same >> cross)
  randmap 2B layer l through a random map onto 1,024 distinct 2B dims with random signs (no residual alignment)
and, for "same", whether the matched 2B neurons are the 2B layer's high-importance ones: the share of matches in
the top 3,584/6,144 by gate*up*down norm product (selection of the most important neurons predicts ~1; chance 0.583).
Expected distinct matches if 3,584 neurons each pick one of 6,144 at random: 6144 (1 - e^(-3584/6144)) ~ 2,716.
Writes ancestry_null.json. Run: python ancestry_null.py
"""
import json
from pathlib import Path

import torch

from ancestry import M, embedding_stats
from ordering import text_layer_keys
from st_reader import open_weights

HERE = Path(__file__).parent
LAYERS = (2, 8, 14, 15, 19, 23)


def mlp(T, s):
    return [T(s[f"mlp.{p}_proj.weight"]) for p in ("gate", "up", "down")]


def neurons(g, u, d, dims=None, sign=None):
    if dims is not None:
        g, u, d = g[:, dims] * sign, u[:, dims] * sign, (d[dims] * sign[:, None])
    v = torch.cat([g, u, d.T], 1)
    return v / v.norm(dim=1, keepdim=True)


def stats(v8, v2):
    bc, bi = (v8 @ v2.T).max(1)
    return dict(best_cos_median=round(float(bc.median()), 4), share_above_0_3=round(float((bc > 0.3).float().mean()), 4),
                distinct=int(len(set(bi.tolist())))), bi


def main():
    i8, i2 = open_weights(M / "base08b"), open_weights(M / "base2b")
    T8 = lambda k: i8[k].get_tensor(k).float()
    T2 = lambda k: i2[k].get_tensor(k).float()
    corr, _, _, _, _ = embedding_stats(i8, i2)
    best = corr.abs().argmax(1)
    sign = torch.sign(corr[torch.arange(len(best)), best])
    gen = torch.Generator().manual_seed(0)
    rdims = torch.randperm(2048, generator=gen)[:1024]
    rsign = torch.randint(0, 2, (1024,), generator=gen).float() * 2 - 1
    L8, L2 = text_layer_keys(i8), text_layer_keys(i2)
    out = {}
    for l in LAYERS:
        v8 = neurons(*mlp(T8, L8[l]))
        g2, u2, d2 = mlp(T2, L2[l])
        same, bi = stats(v8, neurons(g2, u2, d2, best, sign))
        prod2 = g2.norm(dim=1) * u2.norm(dim=1) * d2.norm(dim=0)
        top = set(prod2.argsort(descending=True)[:3584].tolist())
        same["share_matched_in_2b_top_by_norm"] = round(sum(int(i) in top for i in bi.tolist()) / len(bi), 4)
        cross, _ = stats(v8, neurons(*mlp(T2, L2[(l + 12) % 24]), best, sign))
        randmap, _ = stats(v8, neurons(g2, u2, d2, rdims, rsign))
        out[l] = dict(same=same, cross=cross, randmap=randmap)
        print(f"L{l:02d} same {same} | cross(L{(l + 12) % 24}) {cross} | randmap {randmap}", flush=True)
    json.dump(out, open(HERE / "ancestry_null.json", "w"), indent=1)


if __name__ == "__main__":
    main()
