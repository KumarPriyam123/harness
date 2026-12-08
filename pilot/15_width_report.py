"""Report for the prefix-utility test: held-out loss of MLP-width arms (14_width_masks.py) against dense.

Reads <results>/nll/dense.json and <results>/nll/w_*.json (10_nll_bytes.py), writes <results>/width/report.md and
summary.json. Loss is nats per byte over all held-out documents (sum of NLL / sum of bytes); token perplexity is
exp(sum NLL / sum tokens), the measure of the blog claim (first half of each MLP: 8.6, random halves: 60-91).
Contrasts are paired by document; intervals resample documents within each domain (prose, math prose), so corpus
weights stay fixed (2,000 draws, fixed seed). Each contrast is also given per domain.

Reading, fixed before the data (2026-12-08):
  nested-width  prefix beats norm (upper bound < 0) and every random draw's mean (upper bound < 0) at all widths:
                the first neurons work as a unit beyond their weight size, as nested training would leave them.
  sorted        prefix beats random at all widths but not norm at 2 or more widths: the order only reflects a
                weight statistic, like a sort done after training.
  no-prefix     prefix fails to beat random (upper bound >= 0) at any width: the reported prefix concentration does
                not reproduce here.
  mixed         anything else.
Harness v6 (runs/research-2026-12-08T10-22-26-313Z-lmRFjz) asks to read these as performance patterns only: beating
norm at three widths cannot by itself identify nested training.

Addendum, fixed before the data (2026-12-08; activity key from 16_activity_key.py, masks act / actm):
  activity reading (width 1,792; actm - prefix, mean over the 3 activity-matched masks; positive = prefix better):
    near-identical       the matched masks replace < 25% of the prefix on average (little information)
    beyond-activity      lower 95% bound > +0.01 nats/byte: the index prefix is worth more than its activity
    activity-sufficient  95% interval inside +/-0.01: activity explains the prefix on these texts
    inconclusive         otherwise
  ranked-mask equivalence (export-sort check, loss half): act - prefix inside +/-0.01 at all three widths, with
    simultaneous intervals (Bonferroni over the widths, 98.3% each). "Export sort raised" needs this and the
    weight-side check in results/width/activity_key.json.
  generation check (data/gen24.jsonl, greedy, 384 tokens): accuracy, loop-at-end and cap-hit rates per arm; a paired
    95% interval for each accuracy gap; a gap whose lower bound is above 0 changes the capability conclusion.
"""
import math
import re
from collections import defaultdict

from pilot_common import read_json, read_jsonl, results_dir, write_json
from width_common import interval, strat_boot

NAME = re.compile(r"^w_(prefix|suffix|norm|rand|actm|act)(\d+)(?:s(\d+))?$")
FAMILY_ORDER = ("prefix", "norm", "act", "actm", "suffix", "rand")
BAND = 0.01


def load_runs(nll_dir):
    """{arm: {doc id: (domain, nll, bytes, tokens)}} for dense and every width arm present."""
    runs = {}
    for p in sorted(nll_dir.glob("*.json")):
        arm = p.stem
        if arm != "dense" and not NAME.match(arm):
            continue
        runs[arm] = {d["id"]: (d["domain"], d["nll"], d["bytes"], d["tokens"]) for d in read_json(p)["docs"]}
    return runs


def per_byte(run, ids):
    return sum(run[i][1] for i in ids) / sum(run[i][2] for i in ids)


def token_ppl(run, ids):
    return math.exp(sum(run[i][1] for i in ids) / sum(run[i][3] for i in ids))


def contrast(a_runs, b_runs, ids, alpha=0.05, draws=2000, seed=0):
    """Paired difference of per-byte loss, mean(a) - mean(b) over the given run lists; point and interval."""
    # per document: NLL difference of the run means, and bytes (the same in every arm: same tokenizer and texts)
    d = [sum(r[i][1] for r in a_runs) / len(a_runs) - sum(r[i][1] for r in b_runs) / len(b_runs) for i in ids]
    b = [a_runs[0][i][2] for i in ids]
    strata = [a_runs[0][i][0] for i in ids]
    point, boots = strat_boot(lambda s: sum(d[k] for k in s) / sum(b[k] for k in s), strata, draws, seed)
    lo, hi = interval(boots, alpha)
    return dict(diff=point, lo=lo, hi=hi, alpha=alpha)


def verdict(contrasts):
    widths = sorted(w for w in contrasts if "prefix-rand" in contrasts[w] or "prefix-norm" in contrasts[w])
    pr = [contrasts[w].get("prefix-rand") for w in widths]
    pn = [contrasts[w].get("prefix-norm") for w in widths]
    if not widths or any(c is None for c in pr + pn):
        return "incomplete"
    if all(c["hi"] < 0 for c in pr + pn):
        return "nested-width"
    if any(c["hi"] >= 0 for c in pr):
        return "no-prefix"
    if sum(c["hi"] >= 0 for c in pn) >= 2:
        return "sorted"
    return "mixed"


def activity_reading(c, replaced):
    if c is None or replaced is None:
        return "incomplete"
    if replaced < 0.25:
        return "near-identical"
    if c["lo"] > BAND:
        return "beyond-activity"
    if -BAND < c["lo"] and c["hi"] < BAND:
        return "activity-sufficient"
    return "inconclusive"


def mask_replaced(mask_dir, arms):
    vals = []
    for a in arms:
        p = mask_dir / f"{a}.json"
        if p.exists():
            m = read_json(p).get("meta")
            if m:
                vals.append(m["replaced_mean"])
    return sum(vals) / len(vals) if vals else None


def generation(R, arms=("dense", "w_prefix1792", "w_act1792"), draws=4000, seed=0):
    """Accuracy, loops and cap hits on the 24-prompt greedy check, and paired accuracy gaps."""
    import random
    res = {}
    for a in arms:
        p = R / "graded" / f"{a}__g384__gen24.jsonl"
        if p.exists():
            res[a] = {r["id"]: r for r in read_jsonl(p)}
    if not res:
        return None, []
    out = {a: dict(items=len(v), accuracy=sum(r["correct"] for r in v.values()) / len(v),
                   loop_end=sum(r["loop_end"] for r in v.values()) / len(v),
                   cap_hit=sum(r["cap_hit"] for r in v.values()) / len(v)) for a, v in res.items()}
    gaps, rng = {}, random.Random(seed)
    names = list(res)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ids = sorted(set(res[a]) & set(res[b]))
            d = [int(res[a][k]["correct"]) - int(res[b][k]["correct"]) for k in ids]
            boots = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(draws))
            lo, hi = interval(boots)
            gaps[f"{a}-{b}"] = dict(items=len(ids), gap=sum(d) / len(d), lo=lo, hi=hi, changes_view=lo > 0 or hi < 0)
    lines = ["", "## Generation check (24 MATH level 1-2 problems, greedy, 384 tokens)", "",
             "| arm | items | accuracy | loop at end | cap hit |", "|---|---|---|---|---|"]
    lines += [f"| {a} | {s['items']} | {s['accuracy']:.2f} | {s['loop_end']:.2f} | {s['cap_hit']:.2f} |"
              for a, s in out.items()]
    lines += ["", "| gap | items | accuracy difference | 95% interval |", "|---|---|---|---|"]
    lines += [f"| {k} | {g['items']} | {g['gap']:+.3f} | {g['lo']:+.3f} to {g['hi']:+.3f} |" for k, g in gaps.items()]
    return dict(arms=out, gaps=gaps), lines


def main():
    R = results_dir()
    runs = load_runs(R / "nll")
    if "dense" not in runs:
        raise SystemExit("results/nll/dense.json missing")
    ids = sorted(set.intersection(*(set(r) for r in runs.values())))
    domains = sorted({runs["dense"][i][0] for i in ids})
    by_width = defaultdict(lambda: defaultdict(list))  # width -> family -> [arm]
    for arm in runs:
        m = NAME.match(arm)
        if m:
            by_width[int(m.group(2))][m.group(1)].append(arm)

    dense = runs["dense"]
    rows, contrasts, by_domain, summary = [], {}, {}, {}
    n_act_widths = sum(1 for w in by_width if by_width[w].get("act"))
    for w in sorted(by_width):
        fams = by_width[w]
        summary[w] = {}
        for fam in FAMILY_ORDER:
            arms = sorted(fams.get(fam, []))
            if not arms:
                continue
            vals = [per_byte(runs[a], ids) for a in arms]
            ppls = [token_ppl(runs[a], ids) for a in arms]
            dom = {d: sum(per_byte(runs[a], [i for i in ids if dense[i][0] == d]) for a in arms) / len(arms)
                   for d in domains}
            summary[w][fam] = dict(arms=arms, nll_per_byte=vals, token_ppl=ppls, by_domain=dom)
            spread = f" ({min(vals):.3f}-{max(vals):.3f})" if len(vals) > 1 else ""
            rows.append(f"| {w} | {fam} | {len(arms)} | {sum(vals) / len(vals):.3f}{spread} | "
                        f"{sum(vals) / len(vals) - per_byte(dense, ids):+.3f} | "
                        f"{sum(ppls) / len(ppls):.1f} | " + " | ".join(f"{dom[d]:.3f}" for d in domains) + " |")
        c, cd = {}, {}
        get = lambda f: [runs[a] for a in sorted(fams.get(f, []))]  # noqa: E731
        for name, a, b, alpha in (("prefix-rand", "prefix", "rand", 0.05), ("prefix-norm", "prefix", "norm", 0.05),
                                  ("norm-rand", "norm", "rand", 0.05), ("suffix-rand", "suffix", "rand", 0.05),
                                  ("act-prefix", "act", "prefix", 0.05 / max(1, n_act_widths)),
                                  ("actm-prefix", "actm", "prefix", 0.05)):
            if get(a) and get(b):
                c[name] = contrast(get(a), get(b), ids, alpha)
                cd[name] = {d: contrast(get(a), get(b), [i for i in ids if dense[i][0] == d], alpha)
                            for d in domains}
        contrasts[w], by_domain[w] = c, cd

    v = verdict(contrasts)
    actm = contrasts.get(1792, {}).get("actm-prefix")
    replaced = mask_replaced(R / "masks", by_width.get(1792, {}).get("actm", []))
    act_v = activity_reading(actm, replaced)
    act_c = [contrasts[w]["act-prefix"] for w in sorted(contrasts) if "act-prefix" in contrasts[w]]
    equiv = (len(act_c) == 3 and all(-BAND < x["lo"] and x["hi"] < BAND for x in act_c)) if act_c else None
    key_path = R / "width" / "activity_key.json"
    key_side = read_json(key_path)["export_sort"] if key_path.exists() else None
    ov_path = R / "masks" / "w_norm_prefix_overlap.json"
    overlap = {}
    if ov_path.exists():
        ov = read_json(ov_path)
        for w in sorted(by_width):
            vals = [layer[str(w)] for layer in ov.values() if str(w) in layer]
            if vals:
                overlap[w] = sum(vals) / len(vals)

    lines = ["# Prefix utility: MLP-width arms vs dense (held-out loss)", "",
             f"{len(ids)} documents ({', '.join(domains)}). Dense: {per_byte(dense, ids):.3f} nats/byte, "
             f"token perplexity {token_ppl(dense, ids):.2f}.", "",
             "| width | family | arms | nats/byte (range) | vs dense | token ppl | "
             + " | ".join(domains) + " |",
             "|---|---|---|---|---|---|" + "---|" * len(domains)] + rows + ["",
             "## Paired contrasts (nats/byte; negative = first family better; intervals resample documents within "
             "domain; act-prefix intervals are simultaneous over widths)", "",
             "| width | contrast | difference | interval | " + " | ".join(domains) + " |",
             "|---|---|---|---|" + "---|" * len(domains)]
    for w, c in contrasts.items():
        for name, x in c.items():
            per = " | ".join(f"{by_domain[w][name][d]['diff']:+.4f} [{by_domain[w][name][d]['lo']:+.4f}, "
                             f"{by_domain[w][name][d]['hi']:+.4f}]" for d in domains)
            lines.append(f"| {w} | {name} | {x['diff']:+.4f} | {x['lo']:+.4f} to {x['hi']:+.4f} "
                         f"({100 * (1 - x['alpha']):.1f}%) | {per} |")
    if overlap:
        lines += ["", "Share of the norm mask inside the prefix (mean over layers): "
                  + ", ".join(f"{w}: {o:.2f}" for w, o in overlap.items())]
    lines += ["", f"**Registered reading: {v}** (a performance pattern; rules in 15_width_report.py)."]
    if actm is not None or act_c:
        lines += ["", f"**Activity reading: {act_v}** (actm replaces "
                  f"{'n/a' if replaced is None else f'{100 * replaced:.0f}%'} of the prefix on average).",
                  f"Ranked-mask equivalence (act within +/-{BAND} of prefix at all widths): {equiv}. Weight-side "
                  f"export-sort check: {None if key_side is None else key_side['raised']} "
                  f"({'' if key_side is None else key_side['layers_passing']} layers pass). Export sort raised: "
                  f"{bool(equiv) and bool(key_side and key_side['raised'])}."]
    gen, gen_lines = generation(R)
    lines += gen_lines
    bpath = R / "width" / "boundary.md"
    if bpath.exists():
        lines += [""] + ["#" + l if l.startswith("# ") else l for l in bpath.read_text(encoding="utf-8").splitlines()]
    out = R / "width"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out / "summary.json", dict(docs=len(ids), dense=per_byte(dense, ids), widths=summary,
                                          contrasts=contrasts, contrasts_by_domain=by_domain,
                                          norm_prefix_overlap=overlap, verdict=v, activity_reading=act_v,
                                          actm_replaced=replaced, ranked_mask_equivalence=equiv,
                                          export_sort_weight_side=key_side, generation=gen))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
