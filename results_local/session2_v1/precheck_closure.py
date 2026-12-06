"""Zero-GPU pre-check on the session 2 thinking-on traces (dense vs dense_edit, 64 MATH items, same seed per item).

Question: where does the edited answer close its thinking, relative to where the dense run on the same problem
started its final loop? Also: where do the two texts first differ (same seed, so they match until the edit flips
a sampled token)?

Definitions (all positions are character offsets in the generated text; tokens are approximate, using each
trace's own characters-per-token ratio n_tokens / len(text)):
- loop unit p: smallest period 20..800 chars such that the last 3p chars are one chunk repeated three times
  (same rule as 09_grade.loop_at_end).
- loop onset: start of the longest exactly p-periodic suffix (walk back while text[i] == text[i + p]).
- first unit occurrence: earliest position where the loop unit (any rotation) appears in the text; a lower bound
  on when the loop content first showed up.
- close: position of "</think>".
- divergence: length of the common prefix of the dense and edited texts.

Run: python precheck_closure.py   (writes precheck_closure.json next to this file)
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
R = HERE / "results"


def load(path):
    return {r["id"]: r for r in (json.loads(l) for l in open(path, encoding="utf-8") if l.strip())}


def loop_unit(text, min_p=20, max_p=800):
    t = text[-3 * max_p:]
    for p in range(min_p, min(max_p, len(t) // 3) + 1):
        if t[-p:] == t[-2 * p:-p] == t[-3 * p:-2 * p]:
            return p
    return None


def loop_onset(text, p):
    i = len(text) - p - 1
    while i >= 0 and text[i] == text[i + p]:
        i -= 1
    return i + 1


def first_unit(text, onset, p):
    unit = text[onset:onset + p]
    best = onset
    for k in range(p):  # any rotation of the unit
        rot = unit[k:] + unit[:k]
        j = text.find(rot)
        if 0 <= j < best:
            best = j
    return best


def common_prefix(a, b):
    n = min(len(a), len(b))
    lo, hi = 0, n
    while lo < hi:  # binary search on prefix equality
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


gd = load(R / "gen/dense__c1__math_c1_subset.jsonl")
ge = load(R / "gen/dense_edit__c1__math_c1_subset.jsonl")
cd = load(R / "graded/dense__c1__math_c1_subset.jsonl")
ce = load(R / "graded/dense_edit__c1__math_c1_subset.jsonl")
ids = sorted(gd)
assert ids == sorted(ge) == sorted(cd) == sorted(ce) and len(ids) == 64

rows = []
for i in ids:
    td, te = gd[i]["text"], ge[i]["text"]
    rd, re_ = gd[i]["n_tokens"] / len(td), ge[i]["n_tokens"] / len(te)  # tokens per char
    row = dict(id=i, dense_correct=cd[i]["correct"], edit_correct=ce[i]["correct"],
               dense_cap=cd[i]["cap_hit"], edit_cap=ce[i]["cap_hit"],
               dense_len_tok=gd[i]["n_tokens"], edit_len_tok=ge[i]["n_tokens"])
    div = common_prefix(td, te)
    row["diverge_tok"] = round(div * rd)
    p = loop_unit(td) if cd[i]["loop_end"] else None
    if p:
        on = loop_onset(td, p)
        row.update(dense_period_chars=p, dense_onset_tok=round(on * rd),
                   dense_loop_share=round(1 - on / len(td), 3),
                   dense_first_unit_tok=round(first_unit(td, on, p) * rd))
    if "</think>" in te:
        row["edit_close_tok"] = round(te.index("</think>") * re_)
    pe = loop_unit(te) if ce[i]["loop_end"] else None
    if pe:
        row["edit_onset_tok"] = round(loop_onset(te, pe) * re_)
    rows.append(row)


def q(xs):
    xs = np.array(xs, float)
    return {"n": len(xs), "p10": int(np.percentile(xs, 10)), "median": int(np.median(xs)),
            "p90": int(np.percentile(xs, 90))} if len(xs) else {"n": 0}


looped = [r for r in rows if "dense_onset_tok" in r]
out = {"n_items": len(rows), "dense_loop_end": len(looped)}
out["dense_onset_tok"] = q([r["dense_onset_tok"] for r in looped])
out["dense_first_unit_tok"] = q([r["dense_first_unit_tok"] for r in looped])
out["dense_loop_share"] = q([100 * r["dense_loop_share"] for r in looped])
out["diverge_tok_all"] = q([r["diverge_tok"] for r in rows])
out["diverge_before_dense_onset"] = sum(r["diverge_tok"] < r["dense_onset_tok"] for r in looped)


def split(sub, name):
    """Where does the edited trace close, relative to the dense loop onset on the same item?"""
    before = [r for r in sub if "edit_close_tok" in r and r["edit_close_tok"] < r["dense_onset_tok"]]
    after = [r for r in sub if "edit_close_tok" in r and r["edit_close_tok"] >= r["dense_onset_tok"]]
    never = [r for r in sub if "edit_close_tok" not in r]
    res = {"n": len(sub)}
    for k, g in (("closed_before_onset", before), ("closed_after_onset", after), ("never_closed", never)):
        res[k] = {"n": len(g), "edit_correct": sum(r["edit_correct"] for r in g)}
    res["close_minus_onset_tok"] = q([r["edit_close_tok"] - r["dense_onset_tok"] for r in before + after])
    res["close_minus_first_unit_tok"] = q([r["edit_close_tok"] - r["dense_first_unit_tok"] for r in before + after])
    res["closed_before_first_unit"] = sum(r["edit_close_tok"] < r["dense_first_unit_tok"] for r in before + after)
    out[name] = res


split(looped, "all_dense_looped")
split([r for r in looped if r["edit_correct"]], "dense_looped_edit_correct")
split([r for r in looped if r["edit_correct"] and not r["dense_correct"]], "edit_only_solves_looped")
out["edit_only_solves_total"] = sum(r["edit_correct"] and not r["dense_correct"] for r in rows)
out["edit_only_solves_dense_not_looped"] = [
    {k: r.get(k) for k in ("id", "dense_cap", "dense_len_tok", "edit_close_tok")}
    for r in rows if r["edit_correct"] and not r["dense_correct"] and "dense_onset_tok" not in r]
# Robustness 1: the same before/after split in exact character positions (no token conversion).
cb = [i for i in ids if "dense_onset_tok" in next(r for r in rows if r["id"] == i) and "</think>" in ge[i]["text"]]
out["chars_closed_before_onset"] = sum(
    ge[i]["text"].index("</think>") < loop_onset(gd[i]["text"], loop_unit(gd[i]["text"])) for i in cb)


# Robustness 2: every repetition run in a trace (a 20..800-char unit repeated >= 3 times in a row), not only
# the one at the end. In a dense trace the first run is the earliest point a repetition-count alarm could fire.
# In an edited trace, a run that ends before </think> is a loop the edited model started and then left.
def repeat_runs(text, min_p=20, max_p=800):
    a = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    runs = []
    for p in range(min_p, min(max_p, len(a) // 3) + 1):
        eq = np.concatenate(([0], (a[:-p] == a[p:]).astype(np.int8), [0]))
        d = np.diff(eq)
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        keep = ends - starts >= 2 * p  # >= 3 copies of the unit
        runs += [(int(s), int(e) + p, p) for s, e in zip(starts[keep], ends[keep])]
    runs.sort()
    merged = []
    for s, e, p in runs:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


esc = {"edit_traces_with_run_before_close": 0, "of_those_correct": 0, "edit_closed": 0,
       "dense_first_run_tok": [], "dense_first_run_before_terminal_onset_by_1024plus": 0}
for r in rows:
    i = r["id"]
    td, te = gd[i]["text"], ge[i]["text"]
    if "dense_onset_tok" in r:
        rd = gd[i]["n_tokens"] / len(td)
        dr = repeat_runs(td)
        first = round(dr[0][0] * rd)
        r["dense_first_run_tok"] = first
        esc["dense_first_run_tok"].append(first)
        esc["dense_first_run_before_terminal_onset_by_1024plus"] += r["dense_onset_tok"] - first >= 1024
    if "</think>" in te:
        esc["edit_closed"] += 1
        c = te.index("</think>")
        er = [run for run in repeat_runs(te[:c])]
        r["edit_runs_before_close"] = len(er)
        if er:
            esc["edit_traces_with_run_before_close"] += 1
            esc["of_those_correct"] += r["edit_correct"]
esc["dense_first_run_tok"] = q(esc["dense_first_run_tok"])
out["repeat_runs"] = esc
out["rows"] = rows
(HERE / "precheck_closure.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
