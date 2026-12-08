"""Width masks for the prefix-utility test (Harness v5 step 6): which MLP neurons does 0.8B need?

Qwen3.5-0.8B stores its MLP neurons in an order that tracks importance (STATUS Results 7, 9, 10). If the model
was trained nested-width style (every prefix of each MLP trained to work on its own), the first k neurons
should beat any other k neurons, including the k with the largest weights. If the order is only an
after-the-fact sort by a weight statistic, the first k should match the top-k by that statistic and no more.
In the release weights the norm mask overlaps the prefix at or below chance (share inside the prefix 0.27,
0.45, 0.71 at the three widths; chance 0.25, 0.50, 0.75), since MLP norms rise with index in layers 12-23
(Result 7). So prefix vs norm separates "first neurons" from "large neurons".

Per width w and layer, masks keep w of the `inter` neurons:
    prefix   neurons 0 .. w-1
    suffix   the last w neurons
    norm     top w by ||gate row|| * ||up row|| * ||down column|| (the statistic of Result 9)
    rand     uniform random w (one mask per seed; same seed -> same subset in every run)
  Harness v6 addendum (needs results/width/activity_key.pt from 16_activity_key.py; --families act,actm):
    act      top w by mean |post-SwiGLU activation| on fresh documents (ties -> lower index)
    actm     activity-matched random, default w = 1,792 only: per layer, the prefix's count in each activity decile
             is drawn uniformly from that decile (one mask per seed). Meta records the share of the prefix
             replaced and the mean-key imbalance against the prefix.

Writes <results>/masks/w_<family><width>[s<seed>].json in the step-5 format (06_build_arm.py --mask), so the
arm of the same name is `bash run_arm.sh w_prefix896 0` with STEPS=nll. Dense only: no edit, no protection.

    python 14_width_masks.py [--base <work>/base] [--widths 896,1792,2688] [--seeds 11,22,33]
                             [--families prefix,suffix,norm,rand | act,actm] [--matched-widths 1792]
"""
import argparse
import os
import random

from pilot_common import mlp_key, model_dims, read_json, results_dir, weights_path, work_dir, write_json

FAMILIES = ("prefix", "suffix", "norm", "rand")
KEY_FAMILIES = ("act", "actm")


def arm_names(widths, seeds):
    """Arm (and mask file) names in run order: per width, prefix, norm, suffix, then the random seeds."""
    out = []
    for w in widths:
        out += [f"w_prefix{w}", f"w_norm{w}", f"w_suffix{w}"] + [f"w_rand{w}s{s}" for s in seeds]
    return out


def norm_scores(base_dir, layers):
    """{layer: [score per neuron]} with score = |gate row| * |up row| * |down column| (float32)."""
    import torch
    from safetensors import safe_open
    out = {}
    with safe_open(str(weights_path(base_dir)), framework="pt") as f:
        for l in range(layers):
            g = f.get_tensor(mlp_key(l, "gate")).float().norm(dim=1)
            u = f.get_tensor(mlp_key(l, "up")).float().norm(dim=1)
            d = f.get_tensor(mlp_key(l, "down")).float().norm(dim=0)
            out[l] = (g * u * d).tolist()
    return out


def activity_key(path=None):
    """{layer: [mean |activation| per neuron]} from 16_activity_key.py."""
    import torch
    path = path or results_dir() / "width" / "activity_key.pt"
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: run 16_activity_key.py first")
    k = torch.load(path)
    return {l: k["mean_abs"][i].tolist() for i, l in enumerate(k["layers"])}


def mask_meta(keep, width, key):
    """Share of the index prefix replaced, and mean-key imbalance (mask mean / prefix mean - 1), per layer."""
    rep, imb = {}, {}
    for l, k in keep.items():
        rep[str(l)] = 1 - sum(j < width for j in k) / width
        km, kp = sum(key[l][j] for j in k) / width, sum(key[l][:width]) / width
        imb[str(l)] = km / kp - 1
    return dict(replaced=rep, key_imbalance=imb, replaced_mean=sum(rep.values()) / len(rep),
                key_imbalance_mean=sum(imb.values()) / len(imb))


def keep_sets(family, width, inter, layers, scores=None, seed=None):
    """{layer: sorted kept indices} for one mask (scores: weight norms for norm, activity key for act/actm)."""
    if not 0 < width <= inter:
        raise SystemExit(f"width {width} outside 1..{inter}")
    keep = {}
    for l in range(layers):
        if family == "prefix":
            k = list(range(width))
        elif family == "suffix":
            k = list(range(inter - width, inter))
        elif family == "norm":
            s = scores[l]
            k = sorted(range(inter), key=lambda i: (-s[i], i))[:width]  # ties -> lower index
        elif family == "rand":
            k = random.Random(seed * 1000 + l).sample(range(inter), width)
        elif family == "act":
            s = scores[l]
            k = sorted(range(inter), key=lambda i: (-s[i], i))[:width]
        elif family == "actm":
            s = scores[l]
            rank = {j: r for r, j in enumerate(sorted(range(inter), key=lambda i: (-s[i], i)))}
            dec = {j: rank[j] * 10 // inter for j in range(inter)}
            members = [[j for j in range(inter) if dec[j] == d] for d in range(10)]
            rng = random.Random(seed * 1000 + l + 500)
            k = []
            for d in range(10):
                k += rng.sample(members[d], sum(dec[j] == d for j in range(width)))
        else:
            raise SystemExit(f"unknown family {family}")
        keep[l] = sorted(k)
    return keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=None, help="default <work>/base")
    ap.add_argument("--widths", default="896,1792,2688")
    ap.add_argument("--seeds", default="11,22,33")
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--matched-widths", default="1792", help="widths for the actm family")
    args = ap.parse_args()

    base_dir = args.base or str(work_dir() / "base")
    dims = model_dims(base_dir)
    inter, layers = dims["inter"], dims["layers"]
    widths = [int(w) for w in args.widths.split(",") if w]
    seeds = [int(s) for s in args.seeds.split(",") if s]
    families = [f for f in args.families.split(",") if f]
    scores = norm_scores(base_dir, layers) if "norm" in families else None
    key = activity_key() if any(f in KEY_FAMILIES for f in families) else None
    matched = [int(w) for w in args.matched_widths.split(",") if w]

    mdir = results_dir() / "masks"
    mdir.mkdir(parents=True, exist_ok=True)
    written = []
    for w in widths:
        for fam in families:
            if fam == "actm" and w not in matched:
                continue
            for seed in (seeds if fam in ("rand", "actm") else [None]):
                name = f"w_{fam}{w}" + (f"s{seed}" if seed is not None else "")
                keep = keep_sets(fam, w, inter, layers, key if fam in KEY_FAMILIES else scores, seed)
                mask = dict(family=f"w_{fam}", width=w, inter=inter, seed=seed,
                            layers={str(l): k for l, k in keep.items()})
                if key is not None:
                    mask["meta"] = mask_meta(keep, w, key)
                path = mdir / f"{name}.json"
                tmp = path.with_suffix(f".tmp{os.getpid()}")  # two GPUs may run this at once
                write_json(tmp, mask, indent=None)
                os.replace(tmp, path)
                written.append(name)
    if scores is not None:  # how far the norm order is from the index order (prefix overlap per layer)
        ov = {str(l): {str(w): len(set(range(w)) & set(read_json(mdir / f"w_norm{w}.json")["layers"][str(l)])) / w
                       for w in widths} for l in range(layers)}
        write_json(mdir / "w_norm_prefix_overlap.json", ov)
    print(f"wrote {len(written)} masks to {mdir}: {' '.join(written)}")


if __name__ == "__main__":
    main()
