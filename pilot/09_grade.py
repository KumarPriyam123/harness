"""Step 9: grade generations. Every attempt stays in the denominator.

Math: math-verify on the text after </think> (if present); the gold answer is wrapped as $...$.
      Fields: correct, has_boxed, missing_final (nothing parseable), cap_hit, loop_end.
Facts: normalized alias match within the first line of the answer (max 30 words; longer answers
       count as wrong so listing many candidates cannot score).
loop_end: the last 3*p characters are one chunk of length p (20..800) repeated three times.

Usage: python 09_grade.py results/gen/*.jsonl   (writes results/graded/<same name>; --out-dir to change)
"""
import argparse
import re
import string
from pathlib import Path

from pilot_common import read_jsonl, results_dir, strip_thinking, write_jsonl


def loop_at_end(text: str, min_p=20, max_p=800) -> bool:
    t = text[-3 * max_p:]
    for p in range(min_p, min(max_p, len(t) // 3) + 1):
        a, b, c = t[-p:], t[-2 * p:-p], t[-3 * p:-2 * p]
        if a == b == c:
            return True
    return False


def norm(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def grade_fact(pred: str, aliases) -> bool:
    lines = [l for l in pred.strip().splitlines() if l.strip()]
    first = lines[0] if lines else ""
    if len(first.split()) > 30:
        return False
    p = f" {norm(first)} "
    return any(norm(a) and f" {norm(a)} " in p for a in aliases)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gen_files", nargs="+")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default=None, help="default: <results>/graded")
    args = ap.parse_args()
    import os
    from math_verify import parse as mv_parse, verify as mv_verify
    # math-verify enforces timeouts with signals on Linux and with subprocesses on Windows, which fails in
    # some Windows shells. Kaggle is Linux; on Windows run without timeouts (local tests only).
    to = None if os.name == "nt" else 5
    parse = lambda s: mv_parse(s, parsing_timeout=to)  # noqa: E731
    verify = lambda g, p: mv_verify(g, p, timeout_seconds=to)  # noqa: E731

    for gf in args.gen_files:
        gf = Path(gf)
        stem = gf.stem.split("__")[-1]
        items = {r["id"]: r for r in read_jsonl(Path(args.data_dir) / f"{stem}.jsonl")}
        rows = read_jsonl(gf)
        out = []
        for r in rows:
            it = items[r["id"]]
            body = strip_thinking(r["text"])
            g = dict(r)
            g.pop("text", None)
            g["loop_end"] = loop_at_end(r["text"])
            g["thinking_closed"] = "</think>" in r["text"]
            if it["grader"] == "math":
                gold = parse(f"${it['answer']}$")
                pred = parse(body)
                g["has_boxed"] = "\\boxed" in body
                g["missing_final"] = len(pred) == 0
                try:
                    g["correct"] = bool(pred) and bool(verify(gold, pred))
                except Exception:  # noqa: BLE001 - unparseable comparison counts as wrong
                    g["correct"] = False
            else:
                g["missing_final"] = not body.strip()
                g["correct"] = grade_fact(body, it["answer"])
            out.append(g)
        dest = (Path(args.out_dir) if args.out_dir else results_dir() / "graded") / gf.name
        write_jsonl(dest, out)
        n = len(out)
        print(f"{gf.name}: n={n} acc={sum(o['correct'] for o in out) / n:.4f} "
              f"cap={sum(o['cap_hit'] for o in out) / n:.4f} loop={sum(o['loop_end'] for o in out) / n:.4f}")


if __name__ == "__main__":
    main()
