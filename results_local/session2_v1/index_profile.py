"""Zero-GPU check: is the MLP neuron index meaningful in Qwen3.5-0.8B? (2026-12-07)

Permuting MLP neurons (gate/up rows with down columns) leaves the function unchanged, so in a model trained from
scratch the index should carry no information. Uses only saved files:
- Astra's edited down_proj columns (results/edit_meta.json), layers 15 and 19.
- Pruning masks that keep 2,816 of 3,584 neurons per layer (results/masks/*_unprot.json):
  magnitude = largest ||gate_j||*||up_j||*||down_j|| (weights only); maxrank = activation-based importance for
  either the fact or the reasoning task (05_make_masks.py).

Run: python index_profile.py   (writes index_profile.json next to this file)
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr

HERE = Path(__file__).parent
R = HERE / "results"
N, CUT = 3584, 700


def main():
    out = {"astra": {}, "masks": {}}
    meta = json.load(open(R / "edit_meta.json"))
    for layer, v in meta["layers"].items():
        c = np.array(v["changed_columns"])
        k = int((c < CUT).sum())
        out["astra"][layer] = dict(n=len(c), below_700=k, expected=round(len(c) * CUT / N, 1),
                                   p_binomial=float(binomtest(k, len(c), CUT / N).pvalue),
                                   per_512_block=np.histogram(c, bins=np.arange(0, N + 1, 512))[0].tolist())
    for fam in ("magnitude_unprot", "maxrank_unprot", "random11_unprot"):
        layers = json.load(open(R / "masks" / f"{fam}.json"))["layers"]
        pruned = np.zeros((24, N))
        for l, keep in layers.items():
            kept = np.zeros(N, bool)
            kept[np.array(keep)] = True
            pruned[int(l)] = ~kept
        blocks = pruned.mean(0).reshape(28, 128).mean(1)
        rho = [float(spearmanr(np.arange(N), pruned[l]).statistic) for l in range(24)]
        out["masks"][fam] = dict(
            pruned_rate_per_128_block=[round(float(x), 3) for x in blocks],
            per_layer_pruned_below_700=[round(float(pruned[l, :CUT].mean()), 3) for l in range(24)],
            per_layer_pruned_from_700=[round(float(pruned[l, CUT:].mean()), 3) for l in range(24)],
            spearman_index_vs_pruned_min_max=[round(min(rho), 3), round(max(rho), 3)])
    json.dump(out, open(HERE / "index_profile.json", "w"), indent=1)
    for layer, a in out["astra"].items():
        print(f"Astra layer {layer}: {a['below_700']}/{a['n']} edited columns below 700 "
              f"(expected {a['expected']}, p={a['p_binomial']:.1e}); per 512 block {a['per_512_block']}")
    for fam, m in out["masks"].items():
        print(f"{fam}: pruned rate by 128-index block {m['pruned_rate_per_128_block']}")
        print(f"   Spearman(index, pruned) per layer from {m['spearman_index_vs_pruned_min_max'][0]} "
              f"to {m['spearman_index_vs_pruned_min_max'][1]}")


if __name__ == "__main__":
    main()
