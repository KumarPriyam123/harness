"""Is there a utility jump at MLP index 896 (a trained width of 1/4)? Harness v6 addendum, step 3.

Masks act in memory on the dense model: a dropped neuron's down_proj column is set to zero, which removes its output
exactly as pruning does. Same mask in every layer. Loss is nats per byte of each document (first token unscored,
<= 256 tokens), on fresh documents from data/width_docs.jsonl.

Arms (fixed before the data):
  background  indices 0-703 and 1,088-1,663 (1,280 units)
  flanks      background + the 64 units just below a cut c (c-64 .. c-1) or just above it (c .. c+63),
              c in {768, 896, 1,024}; all six flanks lie in 704-1,087, outside the background
  contiguous  0-895 + 896-1,343 (width 1,344)
  random      0-895 + a random 448-subset of 896-1,791, 39 masks (per layer and mask seed)
Per document P(c) = loss(above c) - loss(below c) and D = P(896) - (P(768) + P(1,024)) / 2. A tier boundary at
896 makes the units above it less useful than those below by more than at the neighbouring cuts: D > 0.

1. Variance pilot (split "pilot", 24 documents, six flank arms). MDE for the 32-document screen = 2.49 x the
   stratified standard error of mean D (one-sided 5%, 80% power), with the pilot's within-domain SDs. Simulated power:
   2,000 screens of 16 + 16 documents resampled from the pilot with D centred and shifted by +0.005; share with
   mean / SE > 1.645. Powered if MDE <= 0.005 and simulated power >= 0.80.
2. Screen (split "screen", 32 documents, 46 arms), only if powered. Readings:
   tiers        lower 95% bound of mean D > 0, and the contiguous-minus-random interval lies inside +/-0.01
   no-896-tier  upper 95% bound of mean D < 0.005, contiguous-minus-random < -0.01 with upper bound < 0
   unclear      otherwise
   Mean D weights documents equally (stratified resampling); contiguous-minus-random is pooled nats/byte, with
   documents (within domain) and the 39 random masks resampled together.
If not powered, the screen is skipped and the generation check (g24 jobs) is the step's result.

    python 17_boundary_screen.py [--force-screen]
Writes results/width/boundary.json and boundary.md.
"""
import argparse
import random

import torch

from pilot_common import down_proj_modules, load_model, load_tokenizer, results_dir, work_dir, write_json
from width_common import doc_losses, docs, interval, strat_boot, strat_samples

CUTS = (768, 896, 1024)
BACKGROUND = list(range(0, 704)) + list(range(1088, 1664))
N_RANDOM = 39
MDE_MAX, POWER_MIN, SHIFT = 0.005, 0.80, 0.005


def flank_masks():
    out = {}
    for c in CUTS:
        out[f"below{c}"] = sorted(BACKGROUND + list(range(c - 64, c)))
        out[f"above{c}"] = sorted(BACKGROUND + list(range(c, c + 64)))
    return out


def width_masks(layers):
    """{name: {layer: kept}}; contiguous is the same in every layer, random masks differ by layer and seed."""
    out = {"contiguous": {l: list(range(1344)) for l in layers}}
    for m in range(N_RANDOM):
        out[f"random{m:02d}"] = {l: sorted(list(range(896)) + random.Random(7000 + 100 * m + l).sample(
            range(896, 1792), 448)) for l in layers}
    return out


class Masker:
    """Zero the down_proj columns of dropped neurons; restore the dense weights afterwards."""

    def __init__(self, model):
        self.downs = down_proj_modules(model)
        self.orig = {l: m.weight.detach().clone() for l, m in self.downs.items()}

    def apply(self, keep_by_layer):
        for l, m in self.downs.items():
            keep = keep_by_layer[l]
            w = self.orig[l].clone()
            drop = torch.ones(w.shape[1], dtype=torch.bool, device=w.device)
            drop[torch.tensor(keep, device=w.device)] = False
            w[:, drop] = 0
            m.weight.data.copy_(w)

    def restore(self):
        for l, m in self.downs.items():
            m.weight.data.copy_(self.orig[l])


def per_byte(rows):
    return {r["id"]: r["nll"] / r["bytes"] for r in rows}


def d_values(loss, ids):
    """Per-document D from {arm: {id: nats/byte}}."""
    p = {c: [loss[f"above{c}"][i] - loss[f"below{c}"][i] for i in ids] for c in CUTS}
    return [p[896][k] - (p[768][k] + p[1024][k]) / 2 for k in range(len(ids))]


def power_check(dv, strata, n_per=16, sims=2000, seed=1):
    groups = {}
    for v, s in zip(dv, strata):
        groups.setdefault(s, []).append(v)
    sd = {s: (sum((x - sum(g) / len(g)) ** 2 for x in g) / (len(g) - 1)) ** 0.5 for s, g in groups.items()}
    k = len(groups)
    se = (sum(v * v / n_per for v in sd.values())) ** 0.5 / k  # SE of the mean of k equal-weight domain means
    mde = 2.49 * se
    rng = random.Random(seed)
    centred = {s: [x - sum(g) / len(g) + SHIFT for x in g] for s, g in groups.items()}
    hits = 0
    for _ in range(sims):
        means, var = [], 0.0
        for g in centred.values():
            smp = [g[rng.randrange(len(g))] for _ in range(n_per)]
            mu = sum(smp) / n_per
            means.append(mu)
            var += sum((x - mu) ** 2 for x in smp) / (n_per - 1) / n_per
        m, se_s = sum(means) / k, var ** 0.5 / k
        hits += se_s > 0 and m / se_s > 1.645
    power = hits / sims
    return dict(sd_by_domain=sd, se_screen=se, mde=mde, simulated_power=power,
                powered=mde <= MDE_MAX and power >= POWER_MIN)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="dense")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--force-screen", action="store_true", help="run the screen even if the pilot says underpowered")
    args = ap.parse_args()

    arm_dir = work_dir() / "arms" / args.arm
    tok = load_tokenizer(arm_dir)
    model = load_model(arm_dir, args.dtype, args.device)
    mk = Masker(model)
    layers = sorted(mk.downs)
    out = dict(cuts=CUTS, background=[0, 703, 1088, 1663], n_random=N_RANDOM, thresholds=dict(
        mde_max=MDE_MAX, power_min=POWER_MIN, shift=SHIFT, band=0.01, no_tier_d_upper=0.005))

    nbytes = {}  # bytes per document: the same in every arm

    def run(arms, rows):
        loss = {}
        for name, keep in arms.items():
            mk.apply(keep if isinstance(keep, dict) else {l: keep for l in layers})
            res = doc_losses(model, tok, rows, args.device, args.max_tokens)
            nbytes.update({r["id"]: r["bytes"] for r in res})
            loss[name] = per_byte(res)
            print(f"  {name}: {sum(loss[name].values()) / len(loss[name]):.4f} nats/byte (doc mean)", flush=True)
        mk.restore()
        return loss

    # 1. variance pilot
    pilot = docs("pilot")
    print(f"pilot: {len(pilot)} documents, six flank arms", flush=True)
    pl = run(flank_masks(), pilot)
    ids = [r["id"] for r in pilot if all(r["id"] in v for v in pl.values())]
    strata = [next(r["domain"] for r in pilot if r["id"] == i) for i in ids]
    dv = d_values(pl, ids)
    out["pilot"] = dict(docs=len(ids), mean_d=sum(dv) / len(dv), **power_check(dv, strata))
    print("pilot:", out["pilot"], flush=True)

    # 2. screen
    if out["pilot"]["powered"] or args.force_screen:
        screen = docs("screen")
        print(f"screen: {len(screen)} documents, {6 + 1 + N_RANDOM} arms", flush=True)
        arms = dict(flank_masks())
        arms.update(width_masks(layers))
        sl = run(arms, screen)
        ids = [r["id"] for r in screen if all(r["id"] in v for v in sl.values())]
        meta = {r["id"]: r for r in screen}
        strata = [meta[i]["domain"] for i in ids]
        dv = d_values(sl, ids)
        d_pt, d_boots = strat_boot(lambda s: sum(dv[k] for k in s) / len(s), strata)
        d_lo, d_hi = interval(d_boots)
        # contiguous - random, pooled nats/byte; resample documents (within domain) and random masks together
        nb = [nbytes[i] for i in ids]
        cont = [sl["contiguous"][i] * nb[k] for k, i in enumerate(ids)]
        rnd = [[sl[f"random{m:02d}"][i] * nb[k] for k, i in enumerate(ids)] for m in range(N_RANDOM)]
        rng = random.Random(3)

        def cr(sample, masks=None):
            masks = masks or list(range(N_RANDOM))
            c = sum(cont[k] for k in sample)
            r = sum(sum(rnd[m][k] for k in sample) for m in masks) / len(masks)
            return (c - r) / sum(nb[k] for k in sample)
        cr_pt = cr(list(range(len(ids))))
        cr_boots = sorted(cr(s, [rng.randrange(N_RANDOM) for _ in range(N_RANDOM)]) for s in strat_samples(strata))
        cr_lo, cr_hi = interval(cr_boots)
        if d_lo > 0 and -0.01 < cr_lo and cr_hi < 0.01:
            reading = "tiers"
        elif d_hi < 0.005 and cr_pt < -0.01 and cr_hi < 0:
            reading = "no-896-tier"
        else:
            reading = "unclear"
        out["screen"] = dict(docs=len(ids), mean_d=d_pt, d_interval=[d_lo, d_hi],
                             p_by_cut={c: sum(sl[f"above{c}"][i] - sl[f"below{c}"][i] for i in ids) / len(ids)
                                       for c in CUTS},
                             contiguous_minus_random=cr_pt, cr_interval=[cr_lo, cr_hi], reading=reading,
                             arm_means={k: sum(v.values()) / len(v) for k, v in sl.items()})
    else:
        out["screen"] = None
        out["reading"] = "underpowered: screen skipped, use the generation check (g24)"
    R = results_dir() / "width"
    R.mkdir(parents=True, exist_ok=True)
    write_json(R / "boundary.json", out)
    md = ["# Boundary screen at MLP index 896", "", f"Pilot: {out['pilot']['docs']} docs, mean D "
          f"{out['pilot']['mean_d']:+.4f}, MDE {out['pilot']['mde']:.4f} (max {MDE_MAX}), simulated power "
          f"{out['pilot']['simulated_power']:.2f} -> {'powered' if out['pilot']['powered'] else 'underpowered'}."]
    if out["screen"]:
        s = out["screen"]
        md += ["", f"Screen: {s['docs']} docs. Mean D {s['mean_d']:+.4f} [{s['d_interval'][0]:+.4f}, "
               f"{s['d_interval'][1]:+.4f}]; P(c): " + ", ".join(f"{c}: {v:+.4f}" for c, v in s["p_by_cut"].items()),
               f"Contiguous - random (width 1,344): {s['contiguous_minus_random']:+.4f} "
               f"[{s['cr_interval'][0]:+.4f}, {s['cr_interval'][1]:+.4f}] nats/byte.", "",
               f"**Reading: {s['reading']}** (rules in 17_boundary_screen.py)."]
    else:
        md += ["", f"**{out['reading']}**"]
    (R / "boundary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))



if __name__ == "__main__":
    main()
