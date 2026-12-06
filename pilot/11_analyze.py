"""Step 11: paired statistics and pre-registered pass/fail checks.

Reads results/graded/*.jsonl, results/nll/*.json, results/arms/*.json and an analysis plan
(analysis_plan.json). For every paired comparison it resamples ITEMS with replacement (all draws of an
item stay together, both arms use the same resampled items) and reports Bonferroni-adjusted one-sided
bounds. Writes results/analysis.md and results/analysis.json.

Verdicts: PASS (bound clears the margin), FAIL (the opposite bound is past the margin), else
INCONCLUSIVE. On pilot/dev data these are feasibility estimates only; the decision rules apply to a
separately sized, sealed confirmatory set.
"""
import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from pilot_common import read_json, read_jsonl, results_dir, write_json

DOMAIN_PRESET = {"math": None, "facts": "facts"}  # None -> plan["primary_preset"]


def load_graded():
    acc = defaultdict(lambda: defaultdict(list))   # (arm, preset, domain) -> item -> [0/1...]
    stats = defaultdict(lambda: defaultdict(list))
    seen = set()  # the same request (item and seed) can sit in two files, e.g. a 64-item screen and the full set
    for f in sorted(glob.glob(str(results_dir() / "graded" / "*.jsonl"))):
        for r in read_jsonl(f):
            draw = (r["arm"], r["preset"], r["id"], r.get("seed"), r.get("sample"))
            if draw in seen:
                continue
            seen.add(draw)
            key = (r["arm"], r["preset"], r["domain"])
            acc[key][r["id"]].append(float(r["correct"]))
            for m in ("cap_hit", "loop_end", "missing_final"):
                stats[key][m].append(float(r.get(m, False)))
            stats[key]["n_tokens"].append(r["n_tokens"])
    return acc, stats


def paired(a: dict, b: dict, B: int, rng):
    items = sorted(set(a) & set(b))
    if not items:
        return None
    da = np.array([np.mean(a[i]) for i in items]) * 100
    db = np.array([np.mean(b[i]) for i in items]) * 100
    d = da - db
    idx = rng.integers(0, len(items), size=(B, len(items)))
    boots = d[idx].mean(1)
    return dict(n_items=len(items), estimate=float(d.mean()), boots=boots, a=float(da.mean()), b=float(db.mean()))


def bounds(boots, alpha):
    return float(np.quantile(boots, alpha)), float(np.quantile(boots, 1 - alpha))


def verdict_lower(lo, hi, margin):
    return "PASS" if lo > margin else ("FAIL" if hi < margin else "INCONCLUSIVE")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", default="analysis_plan.json")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--alpha", type=float, default=0.05, help="family-wise one-sided alpha per check family")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    plan = read_json(args.plan)
    th = plan["thresholds"]
    rng = np.random.default_rng(args.seed)
    acc, stats = load_graded()
    preset_for = lambda dom: DOMAIN_PRESET.get(dom) or plan["primary_preset"]  # noqa: E731
    out = {"pilot_warning": "Dev/pilot estimates only; decision rules apply to the sealed confirmatory set.",
           "summary": [], "preservation": [], "edit": [], "interaction": [], "selectivity": [], "nll": []}
    md = ["# Pilot analysis", "", f"> {out['pilot_warning']}", "",
          "## Per-arm summary (every attempt in the denominator)", "",
          "| arm | preset | domain | items | draws | accuracy % | cap hit % | loop at end % | no final % | mean tokens |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (arm, preset, dom), items in sorted(acc.items()):
        s = stats[(arm, preset, dom)]
        row = dict(arm=arm, preset=preset, domain=dom, items=len(items), draws=len(s["n_tokens"]),
                   accuracy=100 * np.mean([x for v in items.values() for x in v]),
                   cap_hit=100 * np.mean(s["cap_hit"]), loop_end=100 * np.mean(s["loop_end"]),
                   missing_final=100 * np.mean(s["missing_final"]), mean_tokens=float(np.mean(s["n_tokens"])))
        out["summary"].append(row)
        md.append(f"| {arm} | {preset} | {dom} | {row['items']} | {row['draws']} | {row['accuracy']:.2f} | "
                  f"{row['cap_hit']:.2f} | {row['loop_end']:.2f} | {row['missing_final']:.2f} | {row['mean_tokens']:.0f} |")

    dense = plan["dense"]
    arms_meta = {Path(f).stem: read_json(f) for f in glob.glob(str(results_dir() / "arms" / "*.json"))}

    # ---- preservation: compact - dense > margin in every domain, simultaneously ----
    doms = plan.get("domains", ["math", "facts"])
    k = max(1, len(plan["preservation"]) * len(doms))
    md += ["", f"## Preservation vs `{dense}` (margin {th['preserve_margin']} points, Bonferroni k={k})", "",
           "| arm | domain | items | compact % | dense % | diff | lower | upper | verdict |",
           "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for arm in plan["preservation"]:
        for dom in doms:
            p = preset_for(dom)
            r = paired(acc.get((arm, p, dom), {}), acc.get((dense, p, dom), {}), args.B, rng)
            if r is None:
                md.append(f"| {arm} | {dom} | 0 | | | | | | MISSING |")
                continue
            lo, hi = bounds(r["boots"], args.alpha / k)
            v = verdict_lower(lo, hi, th["preserve_margin"])
            out["preservation"].append(dict(arm=arm, domain=dom, preset=p, n_items=r["n_items"],
                                            estimate=r["estimate"], lower=lo, upper=hi, verdict=v))
            md.append(f"| {arm} | {dom} | {r['n_items']} | {r['a']:.2f} | {r['b']:.2f} | {r['estimate']:+.2f} | "
                      f"{lo:+.2f} | {hi:+.2f} | {v} |")
        m = arms_meta.get(arm, {})
        if m:
            rem = m["removed"]
            frac_bytes = rem["text_stored_bytes"] / m["params_before"]["text_stored_bytes"]
            md.append(f"| {arm} | size | | | | text params removed {rem['text_params']:,} "
                      f"({100 * rem['text_params_frac']:.2f}%), excl. embedding "
                      f"{rem['text_params_excl_embedding']:,} | | | "
                      f"{'PASS' if frac_bytes >= th['min_bytes_saved_frac'] else 'FAIL'} (bytes) |")

    # ---- held-out loss per byte: ratio upper bound < max ----
    nll = {Path(f).stem: read_json(f) for f in glob.glob(str(results_dir() / "nll" / "*.json"))}
    if dense in nll:
        md += ["", f"## Held-out loss per byte vs `{dense}` (ratio upper bound must be < {th['ppl_ratio_max']})", "",
               "| arm | domain | docs | ratio | upper | verdict |", "|---|---|---:|---:|---:|---|"]
        dd = {d["id"]: d for d in nll[dense]["docs"]}
        kn = max(1, len(plan["preservation"]) * len(nll[dense]["by_domain"]))
        for arm in plan["preservation"]:
            if arm not in nll:
                continue
            ad = {d["id"]: d for d in nll[arm]["docs"]}
            for dom in nll[dense]["by_domain"]:
                ids = [i for i in dd if i in ad and dd[i]["domain"] == dom]
                if not ids:
                    continue
                an = np.array([ad[i]["nll"] for i in ids]); ab = np.array([ad[i]["bytes"] for i in ids])
                dn = np.array([dd[i]["nll"] for i in ids]); db = np.array([dd[i]["bytes"] for i in ids])
                ratio = lambda ix: (an[ix].sum() / ab[ix].sum()) / (dn[ix].sum() / db[ix].sum())  # noqa: E731
                boots = np.array([ratio(rng.integers(0, len(ids), len(ids))) for _ in range(min(args.B, 4000))])
                est, hi = float(ratio(np.arange(len(ids)))), float(np.quantile(boots, 1 - args.alpha / kn))
                v = "PASS" if hi < th["ppl_ratio_max"] else ("FAIL" if np.quantile(boots, args.alpha / kn) > th["ppl_ratio_max"] else "INCONCLUSIVE")
                out["nll"].append(dict(arm=arm, domain=dom, docs=len(ids), ratio=est, upper=hi, verdict=v))
                md.append(f"| {arm} | {dom} | {len(ids)} | {est:.4f} | {hi:.4f} | {v} |")

    # ---- edit effect: edited - unedited >= +gain and lower bounds > 0 vs unedited and vs sham ----
    md += ["", f"## Edit effect under `{plan['primary_preset']}` (math; needs >= +{th['edit_min_gain']} observed, "
           "lower bounds > 0 vs unedited and sham)", "",
           "| edited | vs | items | diff | lower | upper |", "|---|---|---:|---:|---:|---:|"]
    p = plan["primary_preset"]
    for row in plan["edit"]:
        res = {}
        for ref_name in ("unedited", "sham"):
            r = paired(acc.get((row["edited"], p, "math"), {}), acc.get((row[ref_name], p, "math"), {}), args.B, rng)
            if r is None:
                continue
            lo, hi = bounds(r["boots"], args.alpha / 2)
            res[ref_name] = dict(estimate=r["estimate"], lower=lo, upper=hi, n_items=r["n_items"])
            md.append(f"| {row['edited']} | {row[ref_name]} | {r['n_items']} | {r['estimate']:+.2f} | {lo:+.2f} | {hi:+.2f} |")
        ok = (len(res) == 2 and res["unedited"]["estimate"] >= th["edit_min_gain"]
              and res["unedited"]["lower"] > 0 and res["sham"]["lower"] > 0)
        harm = "unedited" in res and res["unedited"]["upper"] < 0
        v = "PASS" if ok else ("HARM" if harm else ("INCONCLUSIVE" if len(res) == 2 else "MISSING"))
        out["edit"].append(dict(**row, results=res, verdict=v))
        md.append(f"| **{row['edited']}** | verdict | | **{v}** | | |")

    # ---- interaction: (compact_edit - compact) - (dense_edit - dense) ----
    if plan.get("interaction"):
        md += ["", "## Edit x compactness interaction (math, two-sided 95%)", "",
               "| compact edited | estimate | lower | upper |", "|---|---:|---:|---:|"]
    for row in plan.get("interaction", []):
        keys = [row[x] for x in ("compact_edited", "compact", "dense_edited", "dense")]
        sets = [acc.get((a, p, "math"), {}) for a in keys]
        items = sorted(set.intersection(*[set(s) for s in sets])) if all(sets) else []
        if not items:
            continue
        mats = [np.array([np.mean(s[i]) for i in items]) * 100 for s in sets]
        d = (mats[0] - mats[1]) - (mats[2] - mats[3])
        boots = d[rng.integers(0, len(items), size=(args.B, len(items)))].mean(1)
        lo, hi = bounds(boots, 0.025)
        out["interaction"].append(dict(**row, n_items=len(items), estimate=float(d.mean()), lower=lo, upper=hi))
        md.append(f"| {row['compact_edited']} | {d.mean():+.2f} | {lo:+.2f} | {hi:+.2f} |")

    # ---- selectivity: clear fact loss, preserved reasoning, beyond random controls ----
    for row in plan.get("selectivity", []):
        arm = row["arm"]
        res = {}
        for dom in ("facts", "math"):
            pr = preset_for(dom)
            r = paired(acc.get((arm, pr, dom), {}), acc.get((dense, pr, dom), {}), args.B, rng)
            if r:
                lo, hi = bounds(r["boots"], args.alpha / 2)
                res[dom] = dict(estimate=r["estimate"], lower=lo, upper=hi, boots=r["boots"])
        rand_gaps = []
        for ra in row.get("random", []):
            g = {}
            for dom in ("facts", "math"):
                pr = preset_for(dom)
                r = paired(acc.get((ra, pr, dom), {}), acc.get((dense, pr, dom), {}), args.B, rng)
                if r:
                    g[dom] = r["boots"]
            if len(g) == 2:
                rand_gaps.append(g["facts"] - g["math"])
        verdict = "MISSING"
        beyond = None
        if len(res) == 2:
            gap = res["facts"]["boots"] - res["math"]["boots"]
            if rand_gaps:
                beyond = float(np.quantile(gap - np.mean(rand_gaps, axis=0), 1 - args.alpha))
            sel = (res["facts"]["upper"] < th["fact_loss"] and res["math"]["lower"] > th["preserve_margin"]
                   and (beyond is None or beyond < 0))
            verdict = "SELECTIVE TRADE-OFF" if sel else "NOT SHOWN"
        out["selectivity"].append(dict(arm=arm, verdict=verdict, beyond_random_upper=beyond,
                                       **{d: {k2: v2 for k2, v2 in v.items() if k2 != "boots"} for d, v in res.items()}))
        md += ["", f"## Selectivity: `{arm}`", "",
               f"- facts diff {res.get('facts', {}).get('estimate', float('nan')):+.2f} "
               f"(upper {res.get('facts', {}).get('upper', float('nan')):+.2f}; needs < {th['fact_loss']})",
               f"- math diff {res.get('math', {}).get('estimate', float('nan')):+.2f} "
               f"(lower {res.get('math', {}).get('lower', float('nan')):+.2f}; needs > {th['preserve_margin']})",
               f"- (facts - math) gap minus random-mask gap, upper bound: {beyond}",
               f"- verdict: **{verdict}**"]

    write_json(results_dir() / "analysis.json", out)
    (results_dir() / "analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
