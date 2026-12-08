"""Shared helpers for the width tests: fresh documents, per-document loss, stratified bootstrap, 24-prompt set.

    python width_common.py docs     # write data/width_docs.jsonl (needs internet: WikiText-103, MATH-500)
    python width_common.py gen24    # write data/gen24.jsonl from data/math_test.jsonl

Fresh documents are disjoint from data/heldout_text.jsonl and data/verify_prefixes.jsonl: same sources, filters and
order as 03_build_data.py, taken after the items used there (WikiText-103 test paragraphs from index 364 on;
MATH-500 solutions longer than 200 characters from the 201st on). Splits, each half prose and half math prose:
key (64 docs, 16_activity_key.py), pilot (24) and screen (32) for 17_boundary_screen.py.
"""
import hashlib
import math
import random
import sys
from pathlib import Path

from pilot_common import read_jsonl, write_jsonl

DOCS = Path("data/width_docs.jsonl")
GEN24 = Path("data/gen24.jsonl")
SPLITS = {"key": 32, "pilot": 12, "screen": 16}  # documents per domain (prose, math_prose)
PARA_START, SOL_START = 364, 200  # first unused index in 03_build_data.py's lists


def build_docs(path=DOCS):
    from datasets import load_dataset
    wt = [t.strip() for t in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")["text"]]
    paras = [t for t in wt if len(t) > 500 and not t.startswith("=")]
    m500 = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    m500.sort(key=lambda r: hashlib.sha1(r["unique_id"].encode()).hexdigest())
    sols = [r for r in m500 if len(r.get("solution", "")) > 200]
    need = sum(SPLITS.values())
    if len(paras) < PARA_START + need or len(sols) < SOL_START + need:
        raise SystemExit(f"not enough fresh documents: {len(paras)} paragraphs, {len(sols)} solutions")
    rows, k = [], 0
    for split, n in SPLITS.items():
        for j in range(k, k + n):
            rows.append(dict(id=f"wikitext-test-{PARA_START + j}", domain="prose", split=split,
                             text=paras[PARA_START + j]))
        for j in range(k, k + n):
            s = sols[SOL_START + j]
            rows.append(dict(id=f"math500-sol-{s['unique_id']}", domain="math_prose", split=split, text=s["solution"]))
        k += n
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(path, rows)
    return rows


def docs(split, path=DOCS):
    if not Path(path).exists():
        build_docs(path)
    rows = [r for r in read_jsonl(path) if r["split"] == split]
    if not rows:
        raise SystemExit(f"no documents in split {split} of {path}")
    return rows


def build_gen24(path=GEN24, source="data/math_test.jsonl"):
    """24 short MATH-500 test problems (levels 1-2, file order, which 03_build_data.py hash-shuffled)."""
    rows = [r for r in read_jsonl(source) if str(r.get("level")) in ("1", "2")][:24]
    if len(rows) < 24:
        raise SystemExit(f"only {len(rows)} level 1-2 problems in {source}")
    write_jsonl(path, rows)
    return rows


def doc_losses(model, tok, rows, device, max_tokens=256):
    """Per-document summed NLL, bytes and tokens, as in 10_nll_bytes.py (first token unscored)."""
    import torch
    out = []
    with torch.no_grad():
        for d in rows:
            ids = tok(d["text"], add_special_tokens=False)["input_ids"][:max_tokens]
            if len(ids) < 2:
                continue
            x = torch.tensor([ids], device=device)
            logits = model(input_ids=x).logits[0, :-1].float()
            nll = torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="sum").item()
            n_bytes = len(tok.decode(ids[1:], skip_special_tokens=False).encode("utf-8"))
            out.append(dict(id=d["id"], domain=d["domain"], nll=nll, bytes=n_bytes, tokens=len(ids) - 1))
    return out


def strat_samples(strata, draws=2000, seed=0):
    """Bootstrap index samples that resample documents within each stratum (stratum sizes stay fixed)."""
    groups = {}
    for k, s in enumerate(strata):
        groups.setdefault(s, []).append(k)
    rng = random.Random(seed)
    out = []
    for _ in range(draws):
        sample = []
        for g in groups.values():
            sample += [g[rng.randrange(len(g))] for _ in g]
        out.append(sample)
    return out


def strat_boot(stat, strata, draws=2000, seed=0):
    """Point value of stat(index list) and its sorted bootstrap draws (strat_samples), so corpus weights stay fixed."""
    return stat(list(range(len(strata)))), sorted(stat(s) for s in strat_samples(strata, draws, seed))


def interval(boots, alpha=0.05):
    n = len(boots)
    return boots[int(alpha / 2 * n)], boots[min(n - 1, int(math.ceil((1 - alpha / 2) * n)) - 1)]


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "docs":
        print(f"wrote {len(build_docs())} documents to {DOCS}")
    elif what == "gen24":
        print(f"wrote {len(build_gen24())} problems to {GEN24}")
    else:
        raise SystemExit(__doc__)
