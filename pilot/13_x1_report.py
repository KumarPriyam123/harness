"""Report for experiment 1 (12_forced_closure.py). Reads whatever x1 outputs exist; safe to run at any time.

Inputs: <results>/x1/graded/*.jsonl and gen/*.jsonl, plus the C1 grades of dense and dense_edit
(<results>/graded/dense__c1__math_c1_subset.jsonl, dense_edit__c1__...).
Writes <results>/x1/report.json and report.md.

Item sets (from the C1 run the traces came from):
  A  dense hit the cap and the edit solved it (the edit's 30 solves on dense-capped problems in session 2)
  B  the edit solved it and dense did not (25 in session 2)
Per item, a cut's score is the share of its draws that are correct; a set's "expected solves" is the sum over its
items, with unavailable cuts counted as 0 so the denominator never shrinks.

Pre-registered (harness report, experiment 1): forced closure at the alarm cut recovers >= 21 of set A in expected
solves, and beats the prompt-only cut with a paired 95% interval above 0 -> the answer was still accessible on the
failing traces. Recovery that peaks before the loop and falls afterwards -> access deteriorates with looping.
Low recovery throughout is inconclusive (forced extraction can miss what free continuation finds).
Free readouts: dense_edit vs dense continuing from the same cut tests switching the edit on at that point.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from pilot_common import read_jsonl, results_dir, write_json

CUTS = ("prompt", "half", "before", "alarm", "late")
CLOSE = "</think>"
rng = np.random.default_rng(0)


def first_run(text, min_p=20, max_p=800):
    a = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    for p in range(min_p, min(max_p, len(a) // 3) + 1):
        eq = np.concatenate(([0], (a[:-p] == a[p:]).astype(np.int8), [0]))
        d = np.diff(eq)
        st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        if any(text[s:s + p].strip() for s in st[en - st >= 2 * p]):  # whitespace-only units do not count
            return True
    return False


def boot(x, n=10000):
    """95% interval of the mean of per-item values x (item-level bootstrap)."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return None
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def main():
    R = results_dir()
    c1 = {}
    for arm in ("dense", "dense_edit"):
        f = R / "graded" / f"{arm}__c1__math_c1_subset.jsonl"
        if not f.exists():
            raise SystemExit(f"missing {f} (grade the C1 runs first)")
        c1[arm] = {r["id"]: r for r in read_jsonl(f)}
    ids = sorted(c1["dense"])
    A = [i for i in ids if c1["dense"][i]["cap_hit"] and c1["dense_edit"][i]["correct"]]
    B = [i for i in ids if c1["dense_edit"][i]["correct"] and not c1["dense"][i]["correct"]]
    sets = {"all": ids, "A": A, "B": B}

    # score[(arm, mode)][cut][id] = share correct; extra per-draw facts for free mode
    score = defaultdict(lambda: defaultdict(dict))
    facts = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for g in sorted((R / "x1" / "graded").glob("*.jsonl")):
        gen = {(r["id"], r["cut"], r["draw"]): r for r in read_jsonl(R / "x1" / "gen" / g.name)}
        per = defaultdict(list)
        for r in read_jsonl(g):
            key = (r["arm"], r["preset"].removeprefix("x1"))
            per[(key, r["cut"], r["id"])].append(r["correct"])
            if key[1] == "free":
                t = gen[(r["id"], r["cut"], r["draw"])]["text"]
                think = t.split(CLOSE, 1)[0] if CLOSE in t else t
                f = facts[key][r["cut"]]
                f["closed_by_model"].append(r["closed_by_model"])
                f["repeat_in_continuation"].append(first_run(think))
                f["thinking_tokens"].append(r["thinking_tokens"])
        for (key, cut, i), v in per.items():
            score[key][cut][i] = float(np.mean(v))

    out = {"sets": {k: len(v) for k, v in sets.items()}, "readouts": {}}
    md = ["# Experiment 1: answer recovery along failing dense traces", "",
          f"Sets: all {len(ids)} items; A (dense capped, edit solved) {len(A)}; B (edit-only solves) {len(B)}.",
          "Expected solves = sum over the set of each item's share of correct draws (unavailable cut = 0).", ""]
    for key in sorted(score):
        arm, mode = key
        res = {}
        md += [f"## {arm}, {mode} readout", "",
               "| cut | available | all: expected solves | A: expected solves | B: expected solves |",
               "|---|---|---|---|---|"]
        for cut in CUTS:
            s = score[key].get(cut)
            if not s:
                continue
            row = {"available": len(s)}
            for name, S in sets.items():
                row[f"{name}_expected"] = round(sum(s.get(i, 0.0) for i in S), 2)
            if mode == "free":
                f = facts[key][cut]
                row.update(closed_by_model=round(float(np.mean(f["closed_by_model"])), 3),
                           repeat_in_continuation=round(float(np.mean(f["repeat_in_continuation"])), 3),
                           thinking_tokens_median=int(np.median(f["thinking_tokens"])))
            res[cut] = row
            md.append(f"| {cut} | {len(s)} | {row['all_expected']} | {row['A_expected']} of {len(A)} | "
                      f"{row['B_expected']} of {len(B)} |")
        if mode == "free":
            md += ["", "| cut | closed thinking itself | repeat run in continuation | median thinking tokens |",
                   "|---|---|---|---|"]
            md += [f"| {c} | {r['closed_by_model']} | {r['repeat_in_continuation']} | {r['thinking_tokens_median']} |"
                   for c, r in res.items()]
        # paired differences between cuts on set A (unavailable = 0, as in the expected solves)
        diffs = {}
        for a, b in (("alarm", "prompt"), ("before", "prompt"), ("before", "half"), ("alarm", "before"),
                     ("late", "alarm")):
            if a in score[key] and b in score[key]:
                d = [score[key][a].get(i, 0.0) - score[key][b].get(i, 0.0) for i in A]
                diffs[f"{a}-{b}"] = {"A_mean_per_item": round(float(np.mean(d)), 4) if d else None, "ci": boot(d)}
        res["paired_on_A"] = diffs
        if diffs:
            md += ["", "Paired differences on set A (mean per item, 95% interval):", ""]
            md += [f"- {k}: {v['A_mean_per_item']} {v['ci']}" for k, v in diffs.items()]
        out["readouts"][f"{arm}:{mode}"] = res
        md.append("")

    dec = {}
    f = score.get(("dense", "forced"))
    if f and "alarm" in f and "prompt" in f:
        rec = sum(f["alarm"].get(i, 0.0) for i in A)
        ci = out["readouts"]["dense:forced"]["paired_on_A"]["alarm-prompt"]["ci"]
        dec["primary"] = dict(alarm_expected_solves_A=round(rec, 2), threshold=21, n_A=len(A),
                              alarm_minus_prompt_ci=ci,
                              supports_answer_access=bool(rec >= 21 and ci and ci[0] > 0))
    # The same test with the larger answer budget (forcedlong: forced answers that hit 2,048 tokens continue to 8,192)
    f = score.get(("dense", "forcedlong"))
    if f and "alarm" in f and "prompt" in f:
        rec = sum(f["alarm"].get(i, 0.0) for i in A)
        ci = out["readouts"]["dense:forcedlong"]["paired_on_A"]["alarm-prompt"]["ci"]
        dec["primary_long_answers"] = dict(alarm_expected_solves_A=round(rec, 2), threshold=21, n_A=len(A),
                                           alarm_minus_prompt_ci=ci,
                                           supports_answer_access=bool(rec >= 21 and ci and ci[0] > 0))
    # Switching the edit on at a cut, against dense continuing from the same cut (free readouts, paired draws)
    fe, fd = score.get(("dense_edit", "free")), score.get(("dense", "free"))
    if fe and fd:
        for cut in CUTS:
            if cut in fe and cut in fd:
                common = [i for i in ids if i in fe[cut] and i in fd[cut]]
                d = [fe[cut][i] - fd[cut][i] for i in common]
                full = [float(c1["dense_edit"][i]["correct"]) - float(c1["dense"][i]["correct"]) for i in common]
                dec[f"edit_on_at_{cut}"] = dict(items=len(common), gain_per_item=round(float(np.mean(d)), 4),
                                                ci=boot(d), edit_from_start_gain_same_items=round(float(np.mean(full)), 4))
    out["decisions"] = dec
    md += ["## Decisions", "", "```", json.dumps(dec, indent=1), "```", ""]
    write_json(R / "x1" / "report.json", out)
    (R / "x1" / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
