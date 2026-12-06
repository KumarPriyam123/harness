"""CPU, weights only: where does the index ordering live in Qwen3.5-0.8B? (2026-12-07)

Result 6 (pilot/STATUS.md) found that MLP neuron index predicts weight norm and activation importance. Permuting
MLP neurons, attention/DeltaNet heads or (jointly everywhere) hidden dimensions leaves the function unchanged, so in a
model trained from scratch none of these indices should correlate with anything. For each such index this script
reports the Spearman correlation between index and a per-unit weight norm; |rho| above ~3/sqrt(n) is unlikely
under a random order.

Reads models/base/*.safetensors tensor by tensor (low RAM). Writes ordering.json next to this file.
Run: python ordering.py
"""
import json
import re
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from scipy.stats import spearmanr

HERE = Path(__file__).parent
BASE = HERE.parent.parent / "models" / "base"


def open_weights(folder):
    files = sorted(folder.glob("*.safetensors"))
    handles = [safe_open(str(f), framework="pt") for f in files]
    index = {k: h for h in handles for k in h.keys()}
    return index


def text_layer_keys(index):
    """{layer: {suffix: full key}} for the text decoder layers."""
    out = {}
    for k in index:
        m = re.match(r"(?:model\.)?(?:language_model\.)?(?:model\.)?layers\.(\d+)\.(.+)$", k.replace("model.language_model.", ""))
        if m and "visual" not in k:
            out.setdefault(int(m.group(1)), {})[m.group(2)] = k
    return out


def rho(x):
    x = np.asarray(x, dtype=np.float64)
    return round(float(spearmanr(np.arange(len(x)), x).statistic), 3)


def main():
    idx = open_weights(BASE)
    T = lambda k: idx[k].get_tensor(k).float()
    layers = text_layer_keys(idx)
    cfg = json.load(open(BASE / "config.json"))
    tcfg = cfg.get("text_config", cfg)
    out = {"tensor_names_layer0": sorted(layers[0]), "mlp": {}, "heads": {}, "hidden": {}}

    # MLP neurons: gate/up rows, down columns.
    for l in sorted(layers):
        s = layers[l]
        g = T(s["mlp.gate_proj.weight"]).norm(dim=1)
        u = T(s["mlp.up_proj.weight"]).norm(dim=1)
        d = T(s["mlp.down_proj.weight"]).norm(dim=0)
        prod = g * u * d
        blk = prod.reshape(28, 128).mean(1)
        out["mlp"][l] = dict(rho_gate=rho(g), rho_up=rho(u), rho_down=rho(d), rho_product=rho(prod),
                             product_first_vs_last_block=round(float(blk[0] / blk[-1]), 3))

    # Heads: per-head norms of every attention / DeltaNet projection whose rows or columns split evenly into heads.
    n_heads = tcfg.get("num_attention_heads")
    for l in sorted(layers):
        res = {}
        for suf, key in layers[l].items():
            if not suf.endswith(".weight") or "mlp." in suf or "norm" in suf:
                continue
            w = T(key)
            if w.dim() != 2:
                continue
            for axis, name in ((0, "rows"), (1, "cols")):
                n = w.shape[axis]
                if n == tcfg["hidden_size"]:
                    continue  # residual side, not head-structured
                for h in (n_heads, tcfg.get("num_key_value_heads"), tcfg.get("linear_num_value_heads"),
                          tcfg.get("linear_num_key_heads")):
                    if h and h > 2 and n % h == 0:
                        per = w.reshape(h, n // h, -1).norm(dim=(1, 2)) if axis == 0 else \
                            w.T.reshape(h, n // h, -1).norm(dim=(1, 2))
                        res[f"{suf}:{name}:{h}heads"] = rho(per)
                        break
        out["heads"][l] = res

    # Hidden dimensions: a joint permutation of all residual-side dims is also a symmetry (RMSNorm is per-dim scaled).
    emb_key = next(k for k in idx if k.endswith("embed_tokens.weight") and "visual" not in k)
    emb = idx[emb_key].get_tensor(emb_key)  # bf16; 248,320 x 1,024, summed in chunks to keep RAM low
    sq = sum((emb[i:i + 16384].float() ** 2).sum(0) for i in range(0, emb.shape[0], 16384))
    out["hidden"]["embedding_column_norm"] = rho(sq.sqrt())
    del emb
    out["hidden"]["input_layernorm_weight_by_layer"] = [rho(T(layers[l]["input_layernorm.weight"])) for l in sorted(layers)]
    out["hidden"]["down_proj_row_norm_by_layer"] = [rho(T(layers[l]["mlp.down_proj.weight"]).norm(dim=1)) for l in sorted(layers)]

    json.dump(out, open(HERE / "ordering.json", "w"), indent=1)
    print("MLP neurons (n=3584; random-order |rho| > 0.05 is unlikely):")
    for l, r in out["mlp"].items():
        print(f"  L{l:02d} rho gate {r['rho_gate']:+.3f} up {r['rho_up']:+.3f} down {r['rho_down']:+.3f} "
              f"product {r['rho_product']:+.3f}  first/last block product {r['product_first_vs_last_block']}")
    print("Heads (few heads, so only |rho| near 1 means much):")
    for l, r in out["heads"].items():
        print(f"  L{l:02d}", {k.split(':')[0].replace('.weight', '') + ':' + k.split(':')[1]: v for k, v in r.items()})
    print("Hidden dims (n=1024; |rho| > 0.1 is unlikely):", {k: v for k, v in out["hidden"].items()})


if __name__ == "__main__":
    main()
