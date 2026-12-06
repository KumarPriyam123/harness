"""Rebuild facts_dev (1000), math_dev, math_c1_subset exactly as 03_build_data.py does (same seed/order).
Facts selection depends only on PopQA + rng shuffles that happen before GSM8K, so GSM8K/WikiText are skipped.
Usage: python rebuild_eval_data.py PILOT_DIR OUT_DIR GEN_DIR
"""
import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path

pilot, out, gen = map(Path, sys.argv[1:4])
sys.path.insert(0, str(pilot))
spec = importlib.util.spec_from_file_location("bd", pilot / "03_build_data.py")
bd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bd)
from pilot_common import write_jsonl  # noqa: E402
from datasets import load_dataset  # noqa: E402

out.mkdir(parents=True, exist_ok=True)
rng = random.Random(1234)
pop = bd.popqa_items(load_dataset("akariasai/PopQA", split="test"))
pop.sort(key=lambda r: (-r["s_pop"], r["key"]))
pop = pop[: int(len(pop) * 0.3)]
cal_pool = [r for r in pop if bd.bucket(r["key"]) < 20]
dev_pool = [r for r in pop if 20 <= bd.bucket(r["key"]) < 60]
test_pool = [r for r in pop if bd.bucket(r["key"]) >= 60]
for p in (cal_pool, dev_pool, test_pool):
    rng.shuffle(p)
facts = [dict(id=r["key"], domain="facts", grader="alias", prompt=r["question"], answer=r["answers"],
              s_pop=r["s_pop"]) for r in dev_pool[:1000]]
write_jsonl(out / "facts_dev.jsonl", facts)

m500 = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
m500.sort(key=lambda r: hashlib.sha1(r["unique_id"].encode()).hexdigest())
rows = [dict(id=r["unique_id"], domain="math", grader="math", prompt=r["problem"], answer=r["answer"],
             subject=r.get("subject"), level=r.get("level")) for r in m500]
write_jsonl(out / "math_dev.jsonl", rows[:200])
write_jsonl(out / "math_c1_subset.jsonl", rows[:64])


def ids_in_order(path):
    seen, order = set(), []
    for line in open(path, encoding="utf-8"):
        i = json.loads(line)["id"]
        if i not in seen:
            seen.add(i)
            order.append(i)
    return order


for stem, data in (("facts_dev", facts), ("math_dev", rows[:200])):
    want = [d["id"] for d in data]
    for f in sorted(gen.glob(f"*__{stem}.jsonl")):
        print(f.name, "ids match:", ids_in_order(f) == want)
