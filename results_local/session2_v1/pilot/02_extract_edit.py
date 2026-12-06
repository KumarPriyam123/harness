"""Step 2: extract the released weight edit as a per-layer column set and rank-1 direction.

Compares every tensor of <work>/base and <work>/edited. Expects the only differences to be the
MLP down_proj matrices of the edited layers. Saves:
  <work>/edit/edited_down.pt    {layer: edited down_proj tensor (original dtype)}
  results/edit_meta.json        changed columns, entry counts, norms, rank-1 share, column-norm ranks
"""
import argparse

import torch

from pilot_common import LM_PREFIX, load_state, mlp_key, results_dir, work_dir, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=None)
    ap.add_argument("--edited", default=None)
    args = ap.parse_args()
    base = load_state(args.base or work_dir() / "base")
    edited = load_state(args.edited or work_dir() / "edited")
    if set(base) != set(edited):
        raise SystemExit(f"tensor names differ: {sorted(set(base) ^ set(edited))[:10]}")

    changed = [k for k in base if base[k].shape != edited[k].shape or not torch.equal(base[k], edited[k])]
    down_keys = {k for k in changed if k.startswith(LM_PREFIX) and k.endswith("mlp.down_proj.weight")}
    other = sorted(set(changed) - down_keys)
    if other:
        raise SystemExit(f"edit touches tensors other than MLP down_proj: {other}")

    meta = {"changed_tensors": sorted(down_keys), "layers": {}}
    edited_down = {}
    for key in sorted(down_keys, key=lambda k: int(k.split(".layers.")[1].split(".")[0])):
        layer = int(key.split(".layers.")[1].split(".")[0])
        wb, we = base[key].float(), edited[key].float()
        delta = we - wb
        cols = torch.nonzero(delta.abs().sum(0) > 0).flatten()
        sub = delta[:, cols]
        s = torch.linalg.svdvals(sub)
        col_norm = wb.norm(dim=0)
        rank_desc = col_norm.argsort(descending=True).argsort()  # 0 = largest column norm
        meta["layers"][str(layer)] = dict(
            tensor=key, shape=list(wb.shape), changed_entries=int((delta != 0).sum()),
            changed_columns=cols.tolist(), n_changed_columns=int(cols.numel()),
            delta_fro=float(delta.norm()), base_fro=float(wb.norm()),
            rank1_energy_share=float(s[0] ** 2 / (s ** 2).sum()),
            changed_col_norm_rank_median=float(rank_desc[cols].float().median()),
            changed_col_norm_rank_min=int(rank_desc[cols].min()),
            changed_col_norm_rank_max=int(rank_desc[cols].max()),
        )
        edited_down[layer] = edited[key].clone()
        print(f"layer {layer}: {meta['layers'][str(layer)]['changed_entries']} entries in "
              f"{cols.numel()} columns, rank-1 share {meta['layers'][str(layer)]['rank1_energy_share']:.6f}, "
              f"median column-norm rank {meta['layers'][str(layer)]['changed_col_norm_rank_median']:.0f} "
              f"of {wb.shape[1]}")
    meta["total_changed_entries"] = sum(v["changed_entries"] for v in meta["layers"].values())
    out = work_dir() / "edit"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(edited_down, out / "edited_down.pt")
    write_json(results_dir() / "edit_meta.json", meta)
    # Sanity check against the layer numbers in the published experiment log.
    if base[mlp_key(0, "down")].shape[1] == 3584 and sorted(int(l) for l in meta["layers"]) != [15, 19]:
        print("WARNING: expected the released edit to touch layers 15 and 19 only")


if __name__ == "__main__":
    main()
