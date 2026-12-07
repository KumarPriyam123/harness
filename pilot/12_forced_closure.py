"""Experiment 1 (harness run 2026-12-06): where along a failing dense thinking trace is the answer still recoverable?

Takes the saved dense thinking-on traces (one C1 draw per item of data/math_c1_subset.jsonl), cuts each trace at
fixed points relative to its first repetition run, and asks a model to answer from there.

Repetition run: a unit of 20..800 characters (not only whitespace) repeated at least 3 times in a row. s = start of the first run in
the trace, p = its unit length. Cuts:
  prompt  no thinking text at all (thinking closed at once): what the model gives from the prompt alone
  half    halfway to the first run (s / 2)
  before  start of the first run (s): the trace with its loop removed
  alarm   end of the run's third copy (s + 3p): the earliest point a repetition-count alarm can fire
  late    1,024 tokens after the alarm
A cut is moved back to just after the previous line break when one is within 300 characters, so the closure
does not split a line. Traces without a repetition run only get the prompt cut (reported as unavailable).

Readouts (--mode):
  forced  append "\\n</think>\\n\\n" and let the model answer (C1 sampling, --answer-tokens), --k draws per cut
  free    let the model keep thinking for up to --free-tokens (C1 sampling). If it has not closed thinking by
          then, append the closure and let it answer (--answer-tokens). With --arm dense_edit the prefix is
          re-read with the edited weights, i.e. the edit is switched on at the cut.
  forcedlong  the forced readout with a larger answer budget (--answer-tokens, default 8,192 in total). Reads the
          finished forced output of the same arm: draws that stopped on their own are copied, draws that hit the
          2,048-token cap continue from where they stopped (prompt + closure + their answer text, re-tokenized),
          with seed + 500. Added 2026-12-07 because 72% of dense forced answers hit the cap (STATUS Result 8).

Seeds: 20261204 + 1000 * item_index + 100 * cut_index + draw, so dense and dense_edit draws at one cut are paired.
Writes results/x1/gen/<arm>__x1<mode>__math_c1_subset.jsonl (graded by 09_grade.py --out-dir results/x1/graded).
Every finished request is appended to <output>.part at once; a rerun continues from there.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from pilot_common import (MATH_SUFFIX, PRESETS, chat_prompt, load_tokenizer, read_jsonl, results_dir, work_dir,
                          write_json, write_jsonl)

CUTS = ("prompt", "half", "before", "alarm", "late")
CLOSE = "\n</think>\n\n"
SEED = 20261204


def first_run(text, min_p=20, max_p=800):
    """(start, unit length) of the earliest run of >= 3 copies of a 20..800-char unit, or None.

    Units that are only whitespace (deep indentation) do not count.
    """
    a = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    best = None
    for p in range(min_p, min(max_p, len(a) // 3) + 1):
        eq = np.concatenate(([0], (a[:-p] == a[p:]).astype(np.int8), [0]))
        d = np.diff(eq)
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        for j in np.flatnonzero(ends - starts >= 2 * p):
            s = int(starts[j])
            if best is not None and s >= best[0]:
                break
            if text[s:s + p].strip():  # a run of indentation spaces is not a loop
                best = (s, p)
                break
    return best


def snap(text, c, window=300):
    """Move a cut back to just after the previous line break, if one is within `window` characters."""
    if c <= 0:
        return 0
    j = text.rfind("\n", max(0, c - window), c)
    return j + 1 if j >= 0 else c


def cut_points(text, offsets):
    """Character cut positions per cut name (None = unavailable), plus run info in tokens."""
    ends = np.array([e for _, e in offsets])  # token end offsets, increasing

    def tok_at(c):  # number of whole tokens inside text[:c]
        return int(np.searchsorted(ends, c, side="right"))

    run = first_run(text)
    cuts = {"prompt": 0, "half": None, "before": None, "alarm": None, "late": None}
    info = {"run_start_tok": None, "run_unit_chars": None, "alarm_tok": None}
    if run:
        s, p = run
        alarm = min(s + 3 * p, len(text))
        a_tok = tok_at(alarm)
        cuts.update(half=snap(text, s // 2), before=snap(text, s), alarm=snap(text, alarm))
        if a_tok + 1024 < len(ends):
            cuts["late"] = snap(text, int(ends[a_tok + 1024 - 1]))
        info.update(run_start_tok=tok_at(s), run_unit_chars=p, alarm_tok=a_tok)
    return cuts, {k: (tok_at(c) if c is not None else None) for k, c in cuts.items()}, info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, help="weights that read the prefix and answer (dense, dense_edit, ...)")
    ap.add_argument("--mode", choices=("forced", "free", "forcedlong"), required=True)
    ap.add_argument("--traces", default=None, help="default: results/gen/dense__c1__math_c1_subset.jsonl")
    ap.add_argument("--data", default="data/math_c1_subset.jsonl")
    ap.add_argument("--cuts", nargs="+", choices=CUTS, default=None,
                    help="default: all five for forced, 'before alarm' for free")
    ap.add_argument("--k", type=int, default=None, help="draws per cut (default 4 forced, 2 free)")
    ap.add_argument("--answer-tokens", type=int, default=None, help="default 2048 (8192 in total for forcedlong)")
    ap.add_argument("--free-tokens", type=int, default=8192)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--enforce-eager", action="store_true")
    args = ap.parse_args()
    forced_like = args.mode in ("forced", "forcedlong")
    cuts_wanted = args.cuts or (list(CUTS) if forced_like else ["before", "alarm"])
    k = args.k or (4 if forced_like else 2)
    args.answer_tokens = args.answer_tokens or (8192 if args.mode == "forcedlong" else 2048)
    traces_path = Path(args.traces) if args.traces else results_dir() / "gen" / "dense__c1__math_c1_subset.jsonl"
    stem = Path(args.data).stem
    out = results_dir() / "x1" / "gen" / f"{args.arm}__x1{args.mode}__{stem}.jsonl"
    if out.exists():
        print(f"skip {out} (exists)")
        return
    base = {}
    if args.mode == "forcedlong":
        base_path = out.parent / f"{args.arm}__x1forced__{stem}.jsonl"
        if not base_path.exists():
            raise SystemExit(f"forcedlong needs {base_path} (run --mode forced first)")
        base = {f"{r['id']}|{r['cut']}|{r['draw']}": r for r in read_jsonl(base_path)}

    c1 = PRESETS["c1"]
    arm_dir = work_dir() / "arms" / args.arm
    tok = load_tokenizer(arm_dir)
    items = read_jsonl(args.data)
    traces = {r["id"]: r for r in read_jsonl(traces_path)}
    assert all(it["id"] in traces for it in items), f"{traces_path} lacks items of {args.data}"

    # One request per (item, cut, draw); a second "answer" request later for free draws that did not close.
    jobs, cut_rows = [], []
    for i, it in enumerate(items):
        tr = traces[it["id"]]
        text = tr["text"]
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        cuts, cut_tok, info = cut_points(text, enc["offset_mapping"])
        cut_rows.append(dict(id=it["id"], trace_tokens=tr["n_tokens"], trace_cap_hit=tr["cap_hit"], **info,
                             cut_char=cuts, cut_tok=cut_tok))
        head = chat_prompt(tok, it["prompt"] + MATH_SUFFIX, thinking=True)
        for ci, cut in enumerate(CUTS):
            if cut not in cuts_wanted or cuts[cut] is None:
                continue
            prefix = text[: cuts[cut]]
            for d in range(k):
                jobs.append(dict(key=f"{it['id']}|{cut}|{d}", id=it["id"], domain=it["domain"], cut=cut, draw=d,
                                 seed=SEED + 1000 * i + 100 * ci + d, cut_char=cuts[cut], cut_tok=cut_tok[cut],
                                 run_start_tok=info["run_start_tok"], alarm_tok=info["alarm_tok"],
                                 prompt=head + prefix + (CLOSE if forced_like else "")))
    print(f"{len(items)} traces, {len(jobs)} requests ({args.mode}, cuts {cuts_wanted}, k={k}); "
          f"unavailable: " + ", ".join(f"{c} {sum(r['cut_char'][c] is None for r in cut_rows)}" for c in cuts_wanted),
          flush=True)

    from vllm import LLM, SamplingParams

    def sp(seed, max_tokens):
        return SamplingParams(temperature=c1["temperature"], top_p=c1["top_p"], top_k=c1["top_k"],
                              presence_penalty=c1["presence_penalty"], max_tokens=max_tokens, seed=seed,
                              skip_special_tokens=False)

    first_new = args.answer_tokens if forced_like else args.free_tokens
    if args.mode == "forcedlong":
        assert set(base) == {j["key"] for j in jobs}, "forced output does not match this job list"
        long_reqs = []
        for j in jobs:
            b = base[j["key"]]
            if b["cap_hit"]:
                assert b["text"].startswith(CLOSE) and b["n_tokens"] < args.answer_tokens
                long_reqs.append((j["key"], j["prompt"] + b["text"][len(CLOSE):],
                                  sp(j["seed"] + 500, args.answer_tokens - b["n_tokens"])))
        print(f"forcedlong: {len(long_reqs)} of {len(jobs)} forced draws hit the cap and continue to "
              f"{args.answer_tokens} answer tokens", flush=True)
        need = max((len(tok(r[1], add_special_tokens=False)["input_ids"]) + r[2].max_tokens for r in long_reqs),
                   default=1)
    else:
        longest = max(len(tok(j["prompt"], add_special_tokens=False)["input_ids"]) for j in jobs)
        need = longest + (args.free_tokens + len(CLOSE) + args.answer_tokens if args.mode == "free" else first_new)
    engine = dict(model=str(arm_dir), dtype=args.dtype, seed=SEED, gpu_memory_utilization=args.gpu_mem,
                  max_model_len=need + 16, max_num_seqs=args.max_num_seqs, enforce_eager=args.enforce_eager)
    try:
        llm = LLM(**engine, language_model_only=True)
    except (TypeError, ValueError) as e:
        print("language_model_only unavailable, falling back to limit_mm_per_prompt:", e)
        llm = LLM(**engine, limit_mm_per_prompt={"image": 0, "video": 0})

    part = out.parent / (out.name + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if part.exists():
        for line in open(part, encoding="utf-8"):
            try:
                r = json.loads(line)
                done[r["key"]] = r
            except (json.JSONDecodeError, KeyError):
                pass  # a line cut off by a kill
        print(f"resuming: {len(done)} requests already in {part.name}", flush=True)
    t0 = time.time()

    def run(reqs):
        """reqs: list of (key, prompt, SamplingParams). Streams finished requests into the .part file."""
        todo = [r for r in reqs if r[0] not in done]
        if not todo:
            return
        with open(part, "a", encoding="utf-8") as f:
            def save(key, o):
                c = o.outputs[0]
                r = dict(key=key, text=c.text, n_tokens=len(c.token_ids), finish_reason=c.finish_reason)
                done[key] = r
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                if len(done) % 16 == 0:
                    print(f"{len(done)} requests done, {(time.time() - t0) / 60:.0f} min", flush=True)

            eng = getattr(llm, "llm_engine", None)
            if eng is not None and hasattr(eng, "add_request") and hasattr(eng, "step"):
                try:
                    from vllm.sampling_params import RequestOutputKind
                except ImportError:
                    RequestOutputKind = None
                rid = {}
                for n, (key, prompt, params) in enumerate(todo):
                    if RequestOutputKind is not None:
                        params.output_kind = RequestOutputKind.FINAL_ONLY
                    # vLLM 0.34 returns an internal id (ours + 8 random characters); outputs carry ours. Map both.
                    got = eng.add_request(f"x{n}", prompt, params)
                    rid[f"x{n}"] = key
                    if got is not None:
                        rid[str(got)] = key
                while eng.has_unfinished_requests():
                    for o in eng.step():
                        if getattr(o, "finished", False):
                            if str(o.request_id) not in rid:  # fail now, not after hours of unsaved generation
                                raise RuntimeError(f"finished request {o.request_id!r} matches no submitted id")
                            save(rid[str(o.request_id)], o)
            else:
                for (key, _, _), o in zip(todo, llm.generate([r[1] for r in todo], [r[2] for r in todo])):
                    save(key, o)

    if args.mode == "forcedlong":
        run(long_reqs)
    else:
        run([(j["key"], j["prompt"], sp(j["seed"], first_new)) for j in jobs])
    if args.mode == "free":  # answer stage for draws that did not close thinking on their own
        open_ = [j for j in jobs if j["key"] in done and "</think>" not in done[j["key"]]["text"]]
        run([(j["key"] + "|answer", j["prompt"] + done[j["key"]]["text"] + CLOSE, sp(j["seed"] + 50, args.answer_tokens))
             for j in open_])

    rows, missing = [], 0
    for j in jobs:
        if args.mode == "forcedlong":
            f = base[j["key"]]
            a = done.get(j["key"]) if f["cap_hit"] else {"text": "", "n_tokens": 0, "finish_reason": f["finish_reason"]}
        else:
            a = done.get(j["key"])
        b = done.get(j["key"] + "|answer")
        if a is None or (args.mode == "free" and "</think>" not in a["text"] and b is None):
            missing += 1
            continue
        meta = {x: j[x] for x in ("id", "domain", "cut", "draw", "seed", "cut_char", "cut_tok", "run_start_tok",
                                  "alarm_tok")}
        if args.mode == "forcedlong":
            text, n, fin, closed_self = f["text"] + a["text"], f["n_tokens"] + a["n_tokens"], a["finish_reason"], False
        elif args.mode == "forced":
            text, n, fin, closed_self = CLOSE + a["text"], a["n_tokens"], a["finish_reason"], False
        elif b is None:
            text, n, fin, closed_self = a["text"], a["n_tokens"], a["finish_reason"], True
        else:
            text, n, fin, closed_self = a["text"] + CLOSE + b["text"], a["n_tokens"] + b["n_tokens"], b["finish_reason"], False
        rows.append(dict(arm=args.arm, preset=f"x1{args.mode}", sample=j["draw"], **meta, text=text, n_tokens=n,
                         finish_reason=fin, cap_hit=fin == "length", closed_by_model=closed_self,
                         thinking_tokens=0 if forced_like else a["n_tokens"],
                         **({"extended": f["cap_hit"]} if args.mode == "forcedlong" else {})))
    if missing:
        raise SystemExit(f"{missing} draws missing after generation; partial results kept in {part}")
    write_jsonl(out, rows)
    part.unlink()
    write_json(out.with_suffix(".info.json"), dict(
        arm=args.arm, mode=args.mode, traces=str(traces_path), data=args.data, cuts=cuts_wanted, k=k,
        answer_tokens=args.answer_tokens, free_tokens=args.free_tokens if args.mode == "free" else None,
        requests=len(long_reqs) if args.mode == "forcedlong" else len(jobs), seconds=time.time() - t0, tokens=sum(r["n_tokens"] for r in rows),
        sampling={x: c1[x] for x in ("temperature", "top_p", "top_k", "presence_penalty")}, dtype=args.dtype,
        cut_rows=cut_rows))
    print(f"wrote {out} ({len(rows)} draws)")


if __name__ == "__main__":
    main()
