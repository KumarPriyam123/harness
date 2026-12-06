"""Session 2 (Kaggle ModelReduction2 v1): dense vs dense_edit with thinking on (C1), plus loss per byte.

Uses the graded files written by 09_grade.py on Kaggle. Paired by item (one draw per item, same seed in both arms).
Also reports the same 64 items under C3 (thinking off) from session 1 pair 1 for context.
Run: python c1_compare.py   (needs numpy)
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
R = HERE / "results"
P1 = HERE.parent / "session1_pair1"
rng = np.random.default_rng(0)


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def by_id(rows):
    out = {}
    for r in rows:
        out.setdefault(r["id"], []).append(r)
    return out


def boot_diff(a, b, n=10000):
    """Item-level bootstrap of mean(b) - mean(a); a, b are per-item arrays."""
    idx = rng.integers(0, len(a), size=(n, len(a)))
    d = b[idx].mean(1) - a[idx].mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def mcnemar_exact(n01, n10):
    from math import comb
    n = n01 + n10
    k = min(n01, n10)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return min(1.0, p)


out = {}
d = by_id(load(R / "graded/dense__c1__math_c1_subset.jsonl"))
e = by_id(load(R / "graded/dense_edit__c1__math_c1_subset.jsonl"))
ids = sorted(d)
assert ids == sorted(e) and len(ids) == 64
D = {i: d[i][0] for i in ids}
E = {i: e[i][0] for i in ids}
assert all(D[i]["seed"] == E[i]["seed"] for i in ids)


def summary(rows):
    tok = np.array([r["n_tokens"] for r in rows])
    fin = [r for r in rows if not r["cap_hit"]]
    return {
        "n": len(rows),
        "acc": round(np.mean([r["correct"] for r in rows]), 4),
        "cap_hit": round(np.mean([r["cap_hit"] for r in rows]), 4),
        "loop_end": round(np.mean([r["loop_end"] for r in rows]), 4),
        "thinking_closed": round(np.mean([r["thinking_closed"] for r in rows]), 4),
        "has_boxed": round(np.mean([r["has_boxed"] for r in rows]), 4),
        "tokens_mean": int(tok.mean()),
        "tokens_median": int(np.median(tok)),
        "finished": len(fin),
        "acc_when_finished": round(np.mean([r["correct"] for r in fin]), 4) if fin else None,
    }


out["c1"] = {"dense": summary(list(D.values())), "dense_edit": summary(list(E.values()))}
a = np.array([D[i]["correct"] for i in ids], float)
b = np.array([E[i]["correct"] for i in ids], float)
n11 = int(((a == 1) & (b == 1)).sum())
n10 = int(((a == 1) & (b == 0)).sum())
n01 = int(((a == 0) & (b == 1)).sum())
n00 = int(((a == 0) & (b == 0)).sum())
lo, hi = boot_diff(a, b)
out["c1_paired"] = {
    "edit_minus_dense_pts": round(100 * (b.mean() - a.mean()), 2),
    "ci95_pts": [round(100 * lo, 2), round(100 * hi, 2)],
    "both_correct": n11, "only_dense": n10, "only_edit": n01, "neither": n00,
    "mcnemar_exact_p": mcnemar_exact(n01, n10),
}
# Where does the gain come from? Split by what the dense answer did.
dense_cap = [i for i in ids if D[i]["cap_hit"]]
dense_fin = [i for i in ids if not D[i]["cap_hit"]]
out["c1_split"] = {
    "dense_capped_items": len(dense_cap),
    "dense_capped_edit_finished": sum(not E[i]["cap_hit"] for i in dense_cap),
    "dense_capped_edit_correct": sum(E[i]["correct"] for i in dense_cap),
    "dense_capped_dense_correct": sum(D[i]["correct"] for i in dense_cap),
    "dense_finished_items": len(dense_fin),
    "dense_finished_dense_correct": sum(D[i]["correct"] for i in dense_fin),
    "dense_finished_edit_correct": sum(E[i]["correct"] for i in dense_fin),
    "edit_capped_but_dense_finished": sum(E[i]["cap_hit"] and not D[i]["cap_hit"] for i in ids),
    "edit_capped_items": sum(E[i]["cap_hit"] for i in ids),
    "edit_capped_correct": sum(E[i]["correct"] and E[i]["cap_hit"] for i in ids),
}

# Same 64 items under C3 (thinking off), session 1 pair 1: 2 draws per item.
c3 = {}
for arm in ("dense", "dense_edit"):
    g = by_id(load(P1 / f"graded/{arm}__c3__math_dev.jsonl"))
    rows = [r for i in ids for r in g.get(i, [])]
    c3[arm] = {"draws": len(rows), "acc": round(np.mean([r["correct"] for r in rows]), 4),
               "cap_hit": round(np.mean([r["cap_hit"] for r in rows]), 4),
               "tokens_mean": int(np.mean([r["n_tokens"] for r in rows]))}
out["c3_same_items_session1"] = c3

# Loss per byte (fp32, held-out text), paired by document.
nd = json.load(open(R / "nll/dense.json"))
ne = json.load(open(R / "nll/dense_edit.json"))
nll = {}
for dom in nd["by_domain"]:
    nll[dom] = {"dense_bpb": round(nd["by_domain"][dom]["bits_per_byte"], 5),
                "edit_bpb": round(ne["by_domain"][dom]["bits_per_byte"], 5)}
    nll[dom]["rel_change_pct"] = round(100 * (nll[dom]["edit_bpb"] / nll[dom]["dense_bpb"] - 1), 3)
docs_d, docs_e = nd.get("docs"), ne.get("docs")
dd = {x["id"]: x for x in docs_d}
de = {x["id"]: x for x in docs_e}
for dom in nd["by_domain"]:
    keys = sorted(k for k in dd if dd[k]["domain"] == dom and k in de)
    assert all(dd[k]["bytes"] == de[k]["bytes"] for k in keys)
    # Per-document difference in nats per byte; positive = edit worse.
    diff = np.array([(de[k]["nll"] - dd[k]["nll"]) / dd[k]["bytes"] for k in keys])
    idx = rng.integers(0, len(diff), size=(10000, len(diff)))
    m = diff[idx].mean(1)
    nll[dom]["docs"] = len(keys)
    nll[dom]["docs_edit_worse"] = int((diff > 0).sum())
    nll[dom]["mean_diff_nats_per_byte"] = round(float(diff.mean()), 5)
    nll[dom]["ci95"] = [round(float(np.percentile(m, 2.5)), 5), round(float(np.percentile(m, 97.5)), 5)]
out["nll"] = nll

print(json.dumps(out, indent=1))
(HERE / "c1_compare.json").write_text(json.dumps(out, indent=1))
