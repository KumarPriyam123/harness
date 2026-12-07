"""CPU, weights only: is the index ordering of Qwen3.5-0.8B already in Qwen3.5-0.8B-Base? (harness v5 step 2, 2026-12-07)

Result 6 found that MLP neuron index (and residual dimension index) predicts weight norm in the released model. The
three possibilities, and what each predicts here:
  A. ordering present in Base, release continues Base row for row -> Base rho ~ release rho, aligned cosines high;
  B. Base flat, release rows are Base rows re-sorted after training   -> Base rho ~ 0, aligned cosines low, but each
     release neuron's best Base match is a different index (a permutation);
  C. Base flat, ordering grew during post-training in place           -> Base rho ~ 0, aligned cosines high.
Per layer: Spearman of index vs gate*up*down norm product (MLP) and vs down_proj row norm (residual) in both models;
cosine of each release neuron's (gate row, up row, down column) with the same-index Base neuron and the share whose
best Base match (over all 3,584) is the same index; relative change ||W_rel - W_base|| / ||W_base||.

Reads models/base (release) and models/base08b (Base) tensor by tensor. Writes base_compare.json.
Run: python base_compare.py
"""
import json
from pathlib import Path

import numpy as np
import torch

from ordering import open_weights, rho, text_layer_keys

HERE = Path(__file__).parent
M = HERE.parent.parent / "models"


def neuron_vectors(T, s):
    """Each MLP neuron as one unit vector: [gate row, up row, down column] concatenated."""
    v = torch.cat([T(s["mlp.gate_proj.weight"]), T(s["mlp.up_proj.weight"]), T(s["mlp.down_proj.weight"]).T], dim=1)
    return v / v.norm(dim=1, keepdim=True)


def main():
    rel, base = open_weights(M / "base"), open_weights(M / "base08b")
    Tr = lambda k: rel[k].get_tensor(k).float()
    Tb = lambda k: base[k].get_tensor(k).float()
    Lr, Lb = text_layer_keys(rel), text_layer_keys(base)
    assert sorted(Lr) == sorted(Lb) and all(set(Lr[l]) == set(Lb[l]) for l in Lr), "different layer layouts"
    out = {"layers": {}}
    for l in sorted(Lr):
        sr, sb = Lr[l], Lb[l]
        res = {}
        for name, T, s in (("release", Tr, sr), ("base", Tb, sb)):
            g, u, d = (T(s[f"mlp.{p}_proj.weight"]) for p in ("gate", "up", "down"))
            prod = g.norm(dim=1) * u.norm(dim=1) * d.norm(dim=0)
            res[f"{name}_rho_mlp_product"] = rho(prod)
            res[f"{name}_mlp_first_vs_last_block"] = round(float(prod[:128].mean() / prod[-128:].mean()), 3)
            res[f"{name}_rho_residual_down_row"] = rho(d.norm(dim=1))
            res[f"{name}_rho_input_layernorm"] = rho(T(s["input_layernorm.weight"]))
        vr, vb = neuron_vectors(Tr, sr), neuron_vectors(Tb, sb)
        aligned = (vr * vb).sum(1)
        best = (vr @ vb.T).argmax(1)
        res["mlp_aligned_cos_median"] = round(float(aligned.median()), 4)
        res["mlp_aligned_cos_p10"] = round(float(aligned.quantile(0.1)), 4)
        res["mlp_best_match_same_index"] = round(float((best == torch.arange(len(best))).float().mean()), 4)
        # Residual dims: each dimension as its row of every residual-side matrix in this layer's MLP (down rows,
        # gate/up columns), compared with the same dimension in Base.
        rr = torch.cat([Tr(sr["mlp.down_proj.weight"]), Tr(sr["mlp.gate_proj.weight"]).T, Tr(sr["mlp.up_proj.weight"]).T], 1)
        rb = torch.cat([Tb(sb["mlp.down_proj.weight"]), Tb(sb["mlp.gate_proj.weight"]).T, Tb(sb["mlp.up_proj.weight"]).T], 1)
        rr, rb = rr / rr.norm(dim=1, keepdim=True), rb / rb.norm(dim=1, keepdim=True)
        res["residual_aligned_cos_median"] = round(float((rr * rb).sum(1).median()), 4)
        res["residual_best_match_same_index"] = round(float(((rr @ rb.T).argmax(1) == torch.arange(rr.shape[0])).float().mean()), 4)
        for p in ("gate", "up", "down"):
            k = f"mlp.{p}_proj.weight"
            res[f"rel_change_{p}"] = round(float((Tr(sr[k]) - Tb(sb[k])).norm() / Tb(sb[k]).norm()), 4)
        out["layers"][l] = res
        print(f"L{l:02d} MLP rho rel {res['release_rho_mlp_product']:+.3f} base {res['base_rho_mlp_product']:+.3f} | "
              f"first/last rel {res['release_mlp_first_vs_last_block']:.2f} base {res['base_mlp_first_vs_last_block']:.2f} | "
              f"aligned cos med {res['mlp_aligned_cos_median']:.3f} same-idx best {res['mlp_best_match_same_index']:.3f} | "
              f"resid rho rel {res['release_rho_residual_down_row']:+.3f} base {res['base_rho_residual_down_row']:+.3f} "
              f"cos {res['residual_aligned_cos_median']:.3f} | dW/W down {res['rel_change_down']:.3f}", flush=True)
    # Embedding column norms (residual dims), Base vs release, in chunks to keep RAM low.
    for name, idx in (("release", rel), ("base", base)):
        key = next(k for k in idx if k.endswith("embed_tokens.weight") and "visual" not in k)
        emb = idx[key].get_tensor(key)
        sq = sum((emb[i:i + 16384].float() ** 2).sum(0) for i in range(0, emb.shape[0], 16384))
        out[f"{name}_rho_embedding_column_norm"] = rho(sq.sqrt())
        del emb
    L = out["layers"]
    out["summary"] = {k: round(float(np.median([L[l][k] for l in L])), 4) for k in next(iter(L.values()))}
    json.dump(out, open(HERE / "base_compare.json", "w"), indent=1)
    print("median over layers:", json.dumps(out["summary"]))
    print("embedding column-norm rho: release", out["release_rho_embedding_column_norm"],
          "base", out["base_rho_embedding_column_norm"])


if __name__ == "__main__":
    main()
