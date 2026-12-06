"""Zero-GPU check of the loop trigger proposed for conditional repair (harness run 2026-12-06, v4).

Trigger: inside thinking (text before "</think>", or the whole text if thinking never closed), fire when the third
consecutive copy of a 20..800-character unit completes. Alarm position = the earliest such completion over all unit
lengths (run start + 3p). Units that are only whitespace (deep indentation) do not count. This is the same repetition rule as experiment 1 (12_forced_closure.py), but it takes the
earliest completed third copy rather than the earliest run start.

Questions:
- How often does it fire on traces that end well: the dense-correct problems, and edited traces that solved the
  problem (would the repair touch healthy thinking, and how far before closure)?
- On dense traces, is the run that fires the trigger the final loop, or does the model leave it first?

Run: python trigger_check.py   (writes trigger_check.json next to this file)
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
R = HERE / "results"
CLOSE = "</think>"


def load(path):
    return {r["id"]: r for r in (json.loads(l) for l in open(path, encoding="utf-8") if l.strip())}


def earliest_alarm(text, min_p=20, max_p=800):
    """(alarm char, run start, p) of the earliest completed third copy, or None."""
    a = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    best = None
    for p in range(min_p, min(max_p, len(a) // 3) + 1):
        eq = np.concatenate(([0], (a[:-p] == a[p:]).astype(np.int8), [0]))
        d = np.diff(eq)
        st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        for s in st[(en - st) >= 2 * p]:
            s = int(s)
            if best is not None and s + 3 * p >= best[0]:
                break
            if text[s:s + p].strip():  # a run of indentation spaces is not a loop
                best = (s + 3 * p, s, p)
                break
    return best


def final_loop_onset(text, p):
    """Start of the longest exactly p-periodic suffix, if the text ends in >= 3 copies of a p-unit."""
    if len(text) < 3 * p or not (text[-p:] == text[-2 * p:-p] == text[-3 * p:-2 * p]):
        return None
    i = len(text) - p
    while i > 0 and text[i - 1] == text[i - 1 + p]:
        i -= 1
    return i


def main():
    out = {}
    for arm in ("dense", "dense_edit"):
        gen = load(R / "gen" / f"{arm}__c1__math_c1_subset.jsonl")
        gr = load(R / "graded" / f"{arm}__c1__math_c1_subset.jsonl")
        rows = []
        for i, g in gen.items():
            t = g["text"]
            k = t.find(CLOSE)
            think = t if k < 0 else t[:k]
            cpt = len(t) / max(1, g["n_tokens"])  # characters per token for this trace
            al = earliest_alarm(think)
            row = dict(id=i, correct=gr[i]["correct"], closed=k >= 0, cap_hit=gr[i]["cap_hit"],
                       think_tokens=round(len(think) / cpt), fired=al is not None)
            if al:
                alarm, s, p = al
                row.update(alarm_tok=round(alarm / cpt), unit_chars=p,
                           tokens_alarm_to_close=round((k - alarm) / cpt) if k >= 0 else None,
                           unit=think[s:s + p][:80])
                # is the firing run the final loop? (dense traces that never close)
                fl = None
                for q in range(20, 801):
                    fl = final_loop_onset(t, q)
                    if fl is not None:
                        break
                row["final_loop_onset_tok"] = round(fl / cpt) if fl is not None else None
                row["fires_in_final_loop"] = fl is not None and alarm >= fl
            rows.append(row)
        out[arm] = rows

    def summ(rows, cond):
        sel = [r for r in rows if cond(r)]
        f = [r for r in sel if r["fired"]]
        return dict(n=len(sel), fired=len(f),
                    median_tokens_alarm_to_close=(int(np.median([r["tokens_alarm_to_close"] for r in f
                                                                 if r["tokens_alarm_to_close"] is not None]))
                                                  if any(r["tokens_alarm_to_close"] is not None for r in f) else None))

    d, e = out["dense"], out["dense_edit"]
    S = {
        "dense_all": summ(d, lambda r: True),
        "dense_correct": summ(d, lambda r: r["correct"]),
        "dense_fired_not_in_final_loop": sum(r["fired"] and not r["fires_in_final_loop"] for r in d),
        "edit_all": summ(e, lambda r: True),
        "edit_correct": summ(e, lambda r: r["correct"]),
        "edit_closed": summ(e, lambda r: r["closed"]),
        "edit_correct_on_dense_capped": summ(e, lambda r: r["correct"] and
                                             next(x for x in d if x["id"] == r["id"])["cap_hit"]),
    }
    json.dump(dict(summary=S, rows=out), open(HERE / "trigger_check.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps(S, indent=1))
    print("\ndense-correct traces:")
    for r in d:
        if r["correct"]:
            print(" ", r["id"], "closed" if r["closed"] else "open", "fired" if r["fired"] else "no alarm",
                  f"alarm_tok={r.get('alarm_tok')} close_after={r.get('tokens_alarm_to_close')} unit={r.get('unit', '')[:50]!r}")
    print("\ndense traces where the firing run is not the final loop:")
    for r in d:
        if r["fired"] and not r["fires_in_final_loop"]:
            print(" ", r["id"], "correct" if r["correct"] else "wrong", "closed" if r["closed"] else "open",
                  f"alarm_tok={r['alarm_tok']} final_loop_tok={r['final_loop_onset_tok']} unit={r['unit'][:50]!r}")


if __name__ == "__main__":
    main()
