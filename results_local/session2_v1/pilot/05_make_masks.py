"""Step 5: build MLP channel masks (which channels to KEEP) for every mask family.

Families (all at the same width in every layer):
  maxrank      keep channels important for EITHER task (preservation mask)
  select       drop channels most fact-specific (largest fact-rank minus reasoning-rank)
  shuffled<s>  'select' recomputed after shuffling task labels across calibration items (seed s)
  magnitude    keep largest ||gate_j||*||up_j||*||down_j||
  random<s>    uniform random (seed s)

Primary masks protect every channel the released edit changed: they are kept in all families, and the
remaining slots in those layers are filled by the family's own rule. '<family>_unprot' variants skip
protection (secondary analysis); for them the script reports how many edited channels and how much
squared edit norm survive.

Outputs results/masks/<family>.json {width, layers: {layer: sorted kept indices}} and
results/masks/summary.json (survival, pairwise Jaccard overlaps, removed-weight arithmetic).
"""
import argparse

import torch

from pilot_common import read_json, results_dir, work_dir, write_json


def percentile_rank(x: torch.Tensor) -> torch.Tensor:
    """Per-row rank in [0, 1]; 1 = most important. Ties broken by index (stable)."""
    order = x.argsort(dim=-1, stable=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(-1, order, torch.arange(x.shape[-1]).expand_as(order))
    return ranks.float() / (x.shape[-1] - 1)


def task_scores(sc, tasks):
    """RMS activation over answer tokens times down-column norm, per task -> [layers, inter]."""
    out = {}
    for t in ("fact", "reason"):
        idx = torch.tensor([i for i, x in enumerate(tasks) if x == t])
        sumsq = sc["item_sumsq"][idx].sum(0)
        count = sc["item_count"][idx].sum().clamp(min=1)
        out[t] = (sumsq / count).sqrt() * sc["col_norm"]
    return out


def keep_from_priority(priority: torch.Tensor, width: int, protect: dict | None, layers):
    """priority [layers, inter]: higher = keep first. protect {layer: [cols]} always kept."""
    keep = {}
    for li, layer in enumerate(layers):
        forced = list(protect.get(layer, [])) if protect else []
        if len(forced) > width:
            raise SystemExit(f"layer {layer}: {len(forced)} protected channels exceed width {width}")
        pr = priority[li].clone()
        if forced:
            pr[torch.tensor(forced)] = float("inf")
        kept = pr.argsort(descending=True, stable=True)[:width]
        keep[layer] = sorted(kept.tolist())
    return keep


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", default=None, help="default <work>/scores/base.pt")
    ap.add_argument("--compare-scores", default=None, help="optional scores from the edited model (overlap check)")
    ap.add_argument("--edit-meta", default=None, help="default results/edit_meta.json")
    ap.add_argument("--width", type=int, default=2816)
    ap.add_argument("--seeds", default="11,22,33")
    args = ap.parse_args()

    sc = torch.load(args.scores or work_dir() / "scores" / "base.pt")
    layers = sc["layers"]
    inter = sc["col_norm"].shape[1]
    hidden_guess = None
    meta = read_json(args.edit_meta or results_dir() / "edit_meta.json")
    protect = {int(l): v["changed_columns"] for l, v in meta["layers"].items()}
    seeds = [int(s) for s in args.seeds.split(",") if s]

    ts = task_scores(sc, sc["tasks"])
    r_fact, r_reason = percentile_rank(ts["fact"]), percentile_rank(ts["reason"])
    priorities = {
        "maxrank": torch.maximum(r_fact, r_reason) + 1e-6 * (r_fact + r_reason),
        "select": -(r_fact - r_reason) + 1e-6 * torch.maximum(r_fact, r_reason),
        "magnitude": sc["magnitude"],
    }
    for s in seeds:
        g = torch.Generator().manual_seed(s)
        priorities[f"random{s}"] = torch.rand(len(layers), inter, generator=g)
        perm = torch.randperm(len(sc["tasks"]), generator=g).tolist()
        shuffled = [sc["tasks"][p] for p in perm]
        tsh = task_scores(sc, shuffled)
        rf, rr = percentile_rank(tsh["fact"]), percentile_rank(tsh["reason"])
        priorities[f"shuffled{s}"] = -(rf - rr) + 1e-6 * torch.maximum(rf, rr)

    out = results_dir() / "masks"
    masks = {}
    for fam, pr in priorities.items():
        masks[fam] = keep_from_priority(pr, args.width, protect, layers)
        masks[fam + "_unprot"] = keep_from_priority(pr, args.width, None, layers)

    # Survival of the released edit under unprotected masks (count and squared-norm share).
    edited_down = torch.load(work_dir() / "edit" / "edited_down.pt") if (work_dir() / "edit" / "edited_down.pt").exists() else None
    summary = {"width": args.width, "inter": inter, "layers": layers, "families": sorted(masks),
               "protected_columns": {str(k): len(v) for k, v in protect.items()}, "survival": {}, "jaccard": {}}
    base_down = None
    if edited_down is not None:
        from pilot_common import load_state, mlp_key
        base_state = load_state(work_dir() / "base")
        base_down = {l: base_state[mlp_key(l, "down")].float() for l in protect}
        hidden_guess = next(iter(base_down.values())).shape[0]
        del base_state
    for fam, keep in masks.items():
        row = {}
        for l, cols in protect.items():
            kept = set(keep[l])
            surv = [c for c in cols if c in kept]
            entry = dict(edited_channels=len(cols), surviving_channels=len(surv))
            if base_down is not None:
                d2 = ((edited_down[l].float() - base_down[l]) ** 2).sum(0)
                entry["edit_sqnorm_retained"] = float(d2[surv].sum() / d2.sum()) if surv else 0.0
            row[str(l)] = entry
        summary["survival"][fam] = row

    def jac(a, b):
        tot_i = sum(len(set(a[l]) & set(b[l])) for l in layers)
        tot_u = sum(len(set(a[l]) | set(b[l])) for l in layers)
        return tot_i / tot_u
    primary = [f for f in masks if not f.endswith("_unprot")]
    for i, a in enumerate(primary):
        for b in primary[i + 1:]:
            summary["jaccard"][f"{a}|{b}"] = round(jac(masks[a], masks[b]), 4)

    if args.compare_scores:
        sc2 = torch.load(args.compare_scores)
        ts2 = task_scores(sc2, sc2["tasks"])
        r2f, r2r = percentile_rank(ts2["fact"]), percentile_rank(ts2["reason"])
        alt = {"maxrank": torch.maximum(r2f, r2r) + 1e-6 * (r2f + r2r),
               "select": -(r2f - r2r) + 1e-6 * torch.maximum(r2f, r2r)}
        summary["base_vs_compare_jaccard"] = {
            fam: round(jac(keep_from_priority(pr, args.width, None, layers), masks[fam + "_unprot"]), 4)
            for fam, pr in alt.items()}

    removed = (inter - args.width) * len(layers)
    if hidden_guess:
        summary["removed_weights"] = removed * 3 * hidden_guess
    summary["removed_channels_total"] = removed
    for fam, keep in masks.items():
        write_json(out / f"{fam}.json", {"family": fam, "width": args.width, "inter": inter,
                                          "layers": {str(l): keep[l] for l in layers}}, indent=None)
    write_json(out / "summary.json", summary)
    for fam in sorted(masks):
        s = summary["survival"][fam]
        print(f"{fam:18s} " + "  ".join(
            f"L{l}: {v['surviving_channels']}/{v['edited_channels']}"
            + (f" ({100 * v['edit_sqnorm_retained']:.1f}% norm^2)" if "edit_sqnorm_retained" in v else "")
            for l, v in s.items()))


if __name__ == "__main__":
    main()
