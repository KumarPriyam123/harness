"""Step 3: build calibration, evaluation, held-out-text and vocabulary-corpus files.

All splits are made by hashing item ids, so they are reproducible and disjoint:
  data/calibration.jsonl     128 closed-book fact + 128 reasoning prompts (teacher-forced answers),
                             paired by prompt length (pair_id)
  data/facts_dev.jsonl       PopQA, popular entities (positive-control knowledge), disjoint from calibration
  data/facts_test.jsonl
  data/math_dev.jsonl        MATH-500 split by id hash (public benchmark: dev screen only)
  data/math_test.jsonl
  data/math_c1_subset.jsonl  64 dev items for the thinking-on (C1) sensitivity run
  data/heldout_text.jsonl    WikiText-103 test paragraphs + MATH-500 solutions, for NLL per byte
  data/verify_prefixes.jsonl 64 short texts for the logit-equivalence check
  data/vocab_corpus.txt      frequency corpus for vocabulary trimming (no eval or held-out items)
  data/split_manifest.json   counts and SHA-256 of every file

The confirmatory study needs new, sealed, privately written items (see README). Replace the dev/test
files with those; this script only builds a public pilot set.
"""
import argparse
import hashlib
import json
import random
import re

from pilot_common import FACT_SUFFIX, MATH_SUFFIX, sha256_file, write_json, write_jsonl
from pathlib import Path


def bucket(key: str) -> int:
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest(), 16) % 100


def gsm8k_items(ds):
    out = []
    for i, r in enumerate(ds):
        rationale, final = r["answer"].split("####")
        rationale = re.sub(r"<<[^>]*>>", "", rationale).strip()
        final = final.strip().replace(",", "")
        out.append(dict(key=f"gsm8k-train-{i}", question=r["question"].strip(),
                        solution=f"{rationale}\nThe final answer is $\\boxed{{{final}}}$."))
    return out


def popqa_items(ds):
    out = []
    for r in ds:
        answers = r["possible_answers"]
        answers = json.loads(answers) if isinstance(answers, str) else list(answers)
        if not answers:
            continue
        out.append(dict(key=f"popqa-{r['id']}", question=r["question"].strip(), answers=answers,
                        s_pop=int(r["s_pop"]), prop=r.get("prop")))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data")
    ap.add_argument("--n-cal", type=int, default=128, help="calibration items per task")
    ap.add_argument("--facts-dev", type=int, default=100)
    ap.add_argument("--facts-test", type=int, default=300)
    ap.add_argument("--math-dev", type=int, default=200)
    ap.add_argument("--popular-frac", type=float, default=0.3,
                    help="keep the most popular fraction of PopQA subjects (positive-control knowledge)")
    ap.add_argument("--wikitext-chars", type=int, default=20_000_000, help="WikiText train chars for vocab corpus")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    from datasets import load_dataset

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # ---- facts (PopQA) ----
    pop = popqa_items(load_dataset("akariasai/PopQA", split="test"))
    pop.sort(key=lambda r: (-r["s_pop"], r["key"]))
    pop = pop[: int(len(pop) * args.popular_frac)]
    cal_pool = [r for r in pop if bucket(r["key"]) < 20]
    dev_pool = [r for r in pop if 20 <= bucket(r["key"]) < 60]
    test_pool = [r for r in pop if bucket(r["key"]) >= 60]
    for p in (cal_pool, dev_pool, test_pool):
        rng.shuffle(p)

    # ---- reasoning calibration (GSM8K train) ----
    gsm = gsm8k_items(load_dataset("openai/gsm8k", "main", split="train"))
    gsm_cal_pool = [r for r in gsm if bucket(r["key"]) < 50]
    rng.shuffle(gsm_cal_pool)

    facts_cal = cal_pool[: args.n_cal]
    reason_cal = gsm_cal_pool[: args.n_cal]
    # Pair by prompt length rank so each pair has a similar prompt length.
    facts_cal.sort(key=lambda r: len(r["question"]))
    reason_cal.sort(key=lambda r: len(r["question"]))
    cal = []
    for i, (f, g) in enumerate(zip(facts_cal, reason_cal)):
        cal.append(dict(id=f["key"], pair_id=i, task="fact", prompt=f["question"] + FACT_SUFFIX,
                        answer=f["answers"][0]))
        cal.append(dict(id=g["key"], pair_id=i, task="reason", prompt=g["question"] + MATH_SUFFIX,
                        answer=g["solution"]))
    write_jsonl(out / "calibration.jsonl", cal)

    def fact_rows(pool, n):
        return [dict(id=r["key"], domain="facts", grader="alias", prompt=r["question"], answer=r["answers"],
                     s_pop=r["s_pop"]) for r in pool[:n]]
    write_jsonl(out / "facts_dev.jsonl", fact_rows(dev_pool, args.facts_dev))
    write_jsonl(out / "facts_test.jsonl", fact_rows(test_pool, args.facts_test))

    # ---- math eval (MATH-500) ----
    m500 = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    m500.sort(key=lambda r: hashlib.sha1(r["unique_id"].encode()).hexdigest())
    rows = [dict(id=r["unique_id"], domain="math", grader="math", prompt=r["problem"], answer=r["answer"],
                 subject=r.get("subject"), level=r.get("level")) for r in m500]
    write_jsonl(out / "math_dev.jsonl", rows[: args.math_dev])
    write_jsonl(out / "math_test.jsonl", rows[args.math_dev:])
    write_jsonl(out / "math_c1_subset.jsonl", rows[:64])

    # ---- held-out text and verify prefixes (WikiText-103 test, MATH-500 solutions) ----
    wt_test = [t.strip() for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")["text"]]
    paras = [t for t in wt_test if len(t) > 500 and not t.startswith("=")]
    heldout = [dict(id=f"wikitext-test-{i}", domain="prose", text=t) for i, t in enumerate(paras[:300])]
    heldout += [dict(id=f"math500-sol-{r['unique_id']}", domain="math_prose", text=r["solution"])
                for r in m500 if len(r.get("solution", "")) > 200][:200]
    write_jsonl(out / "heldout_text.jsonl", heldout)
    write_jsonl(out / "verify_prefixes.jsonl",
                [dict(id=f"verify-{i}", text=t[:400]) for i, t in enumerate(paras[300:364])])

    # ---- vocabulary corpus: training splits only, never eval or held-out items ----
    with open(out / "vocab_corpus.txt", "w", encoding="utf-8") as f:
        for r in cal:
            f.write(r["prompt"] + "\n" + r["answer"] + "\n")
        for r in gsm:
            f.write(r["question"] + "\n" + r["solution"] + "\n")
        for r in cal_pool:
            f.write(r["question"] + "\n" + " | ".join(r["answers"]) + "\n")
        subjects = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                    "number_theory", "prealgebra", "precalculus"]
        for s in subjects:
            try:
                for r in load_dataset("EleutherAI/hendrycks_math", s, split="train"):
                    f.write(r["problem"] + "\n" + r["solution"] + "\n")
            except Exception as e:  # noqa: BLE001 - corpus still usable without MATH train
                print(f"skipping MATH train subject {s}: {e}")
        used = 0
        for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")["text"]:
            if used >= args.wikitext_chars:
                break
            if t.strip():
                f.write(t)
                used += len(t)

    manifest = {p.name: dict(sha256=sha256_file(p), lines=sum(1 for _ in open(p, encoding="utf-8")))
                for p in sorted(out.glob("*")) if p.suffix in (".jsonl", ".txt")}
    write_json(out / "split_manifest.json", manifest)
    for k, v in manifest.items():
        print(f"{k:28s} {v['lines']:>9d} lines  {v['sha256'][:12]}")


if __name__ == "__main__":
    main()
