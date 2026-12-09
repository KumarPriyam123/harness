"""Rebuild data/width_docs.jsonl (pilot/width_common.py build_docs) from local copies of its two sources.

build_docs calls datasets.load_dataset, which can fetch every split of WikiText-103 (~300 MB) to get the test split.
This reads the test parquet and MATH-500's test.jsonl directly and applies the same filters, order and splits.
    python width_docs_local.py <wikitext-103-raw-v1 test parquet> <MATH-500 test.jsonl> <out.jsonl>
"""
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pilot"))
from width_common import PARA_START, SOL_START, SPLITS  # noqa: E402


def main():
    wt_path, m_path, out = sys.argv[1:4]
    wt = [t.strip() for t in pq.read_table(wt_path).column("text").to_pylist()]
    paras = [t for t in wt if len(t) > 500 and not t.startswith("=")]
    m500 = [json.loads(x) for x in open(m_path, encoding="utf-8")]
    m500.sort(key=lambda r: hashlib.sha1(r["unique_id"].encode()).hexdigest())
    sols = [r for r in m500 if len(r.get("solution", "")) > 200]
    rows, k = [], 0
    for split, n in SPLITS.items():
        for j in range(k, k + n):
            rows.append(dict(id=f"wikitext-test-{PARA_START + j}", domain="prose", split=split,
                             text=paras[PARA_START + j]))
        for j in range(k, k + n):
            s = sols[SOL_START + j]
            rows.append(dict(id=f"math500-sol-{s['unique_id']}", domain="math_prose", split=split, text=s["solution"]))
        k += n
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(paras)} paragraphs, {len(sols)} solutions -> {len(rows)} docs in {out}")


if __name__ == "__main__":
    main()
