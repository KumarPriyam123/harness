"""Exploratory follow-up to cohort.py (2026-12-08): are index neighbours more alike than distant neurons?

cohort.py found that 0.8B's most similar neuron pairs sit at low indices and close together (21% within 64
indices vs 3% in 2B-Base). Here, per layer and index region, the mean |cosine| of neurons d = 1..8 apart minus the
mean |cosine| of the same neurons with partners 32+ indices away in the same region (a baseline inside the same model and
region), for gate rows, up rows and down columns. Regions: [0, 256), [256, 1024), [1024, n).
Reads models/{base08b,base2b}. Writes cohort_neighbors.json. Run: python cohort_neighbors.py
"""
import json
from pathlib import Path

import numpy as np
import torch

from cohort import M, unit
from ordering import text_layer_keys
from st_reader import open_weights

HERE = Path(__file__).parent
REGIONS = [(0, 256), (256, 1024), (1024, None)]
NEAR = range(1, 9)
MIN_FAR = 32


def region_gap(x, a, b):
    n = len(x)
    b = n if b is None else b
    idx = torch.arange(a, b)
    near = np.mean([float((x[idx[idx + d < n]] * x[idx[idx + d < n] + d]).sum(1).abs().mean()) for d in NEAR])
    span = b - a  # baseline partners: same region, 32+ indices away (wrapping inside the region)
    offs = MIN_FAR + torch.arange(len(idx)) % (span - 2 * MIN_FAR)
    far_partner = a + (idx - a + offs) % span
    far = float((x[idx] * x[far_partner]).sum(1).abs().mean())
    return near, far


def main():
    out = {}
    for name in ["base08b", "base2b"]:
        idx = open_weights(M / name)
        layers = text_layer_keys(idx)
        T = lambda k: idx[k].get_tensor(k).float()
        res = {}
        for l in sorted(layers):
            k = layers[l]
            if "mlp.gate_proj.weight" not in k:
                continue
            mats = {"gate": unit(T(k["mlp.gate_proj.weight"]))[0], "up": unit(T(k["mlp.up_proj.weight"]))[0],
                    "down": unit(T(k["mlp.down_proj.weight"]).T.contiguous())[0]}
            for m, x in mats.items():
                for a, b in REGIONS:
                    res.setdefault(f"{m}[{a},{b or 'n'})", []).append(region_gap(x, a, b))
        out[name] = {}
        for key, v in res.items():
            v = np.array(v)  # layers x (near, far)
            gap = v[:, 0] - v[:, 1]
            out[name][key] = dict(near=round(float(v[:, 0].mean()), 4), far=round(float(v[:, 1].mean()), 4),
                                  gap=round(float(gap.mean()), 4), layers_gap_pos=int((gap > 0).sum()),
                                  ratio=round(float(v[:, 0].mean() / v[:, 1].mean()), 2))
            print(name, key, out[name][key], flush=True)
    (HERE / "cohort_neighbors.json").write_text(json.dumps(out, indent=1), newline="\n")


if __name__ == "__main__":
    main()
