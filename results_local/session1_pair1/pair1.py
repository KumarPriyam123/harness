import json
import random
import sys
from collections import defaultdict
from pathlib import Path

g = Path(sys.argv[1])
gen = Path(sys.argv[2])


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def per_item(rows):
    d = defaultdict(list)
    for r in rows:
        d[r["id"]].append(float(r["correct"]))
    return {k: sum(v) / len(v) for k, v in d.items()}


def paired(a, b, B=10000, seed=0):
    ids = sorted(a)
    diffs = [b[i] - a[i] for i in ids]
    n = len(diffs)
    mean = sum(diffs) / n
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return mean, boots[int(0.025 * B)], boots[int(0.975 * B)], sum(x > 0 for x in diffs), sum(x < 0 for x in diffs)


for stem in ("c3__math_dev", "facts__facts_dev"):
    a = load(g / f"dense__{stem}.jsonl")
    b = load(g / f"dense_edit__{stem}.jsonl")
    m, lo, hi, up, dn = paired(per_item(a), per_item(b))
    print(f"{stem}: edit - dense = {100*m:+.2f} pts  95% CI [{100*lo:+.2f}, {100*hi:+.2f}]  items better {up} / worse {dn}")
    for name, rows in (("dense", a), ("dense_edit", b)):
        n = len(rows)
        extra = ""
        if "math" in stem:
            toks = [r["n_tokens"] for r in rows]
            toks.sort()
            extra = (f" mean_tok={sum(toks)/n:.0f} median_tok={toks[n//2]} boxed={sum(r['has_boxed'] for r in rows)/n:.3f}"
                     f" no_final={sum(r['missing_final'] for r in rows)/n:.3f}")
        print(f"   {name}: acc={sum(r['correct'] for r in rows)/n:.4f}{extra}")

# facts spot check: a few wrong dense answers
data = {r["id"]: r for r in load(Path(sys.argv[3]) / "facts_dev.jsonl")}
txt = load(gen / "dense__facts__facts_dev.jsonl")
gr = {r["id"]: r for r in load(g / "dense__facts__facts_dev.jsonl")}
print("\nfacts wrong examples (dense):")
k = 0
for r in txt:
    if not gr[r["id"]]["correct"] and k < 12:
        k += 1
        print(" Q:", data[r["id"]]["prompt"][:90], "| gold:", data[r["id"]]["answer"][:3], "| pred:", r["text"].strip()[:80].replace("\n", " / "))
