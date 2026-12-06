"""Reanalyse published dose aggregates and the completed, paired local C3 draws."""
import hashlib
import json
import random
import statistics
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIR = HERE.parents[1] / "results_local/session1_pair1"
SOURCE = ("https://raw.githubusercontent.com/ianbruton/weight-space-programming-followup/"
          "2577e1a801f07f16a4ba1fd65042df72abe661fc/docs/data/part1/pair_round1_screen.json")


def read_rows(path, key):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
    by_key = {key(row): row for row in rows}
    assert len(rows) == len(by_key), path
    return by_key


def interactions():
    with urllib.request.urlopen(SOURCE, timeout=30) as response:
        raw = response.read()
    grid = json.loads(raw)["grid_shares_of_release"]
    results = []
    for i, first in enumerate(grid["rows_layer15_dose"][1:], 1):
        for j, second in enumerate(grid["cols_layer19_dose"][1:], 1):
            row = {"dose15": first, "dose19": second}
            for metric in ["s_loop_suppression", "h_harm_mean_of_T_and_N"]:
                cells = grid[metric]
                # Zero dose is the unedited reference; the table omits that cell.
                assert cells[0][0] is None
                row[metric] = round(cells[i][j] - cells[i][0] - cells[0][j], 3)
            results.append(row)
    return {"source": SOURCE, "sha256": hashlib.sha256(raw).hexdigest(),
            "unit": "fraction of full-release effect in the respective metric", "rows": results}


def paired_math():
    paths = [PAIR / "data/math_dev.jsonl"] + [
        PAIR / ("graded/" + arm + "__c3__math_dev.jsonl") for arm in ("dense", "dense_edit")]
    questions = read_rows(paths[0], lambda r: r["id"])
    left, right = [read_rows(p, lambda r: (r["id"], r["sample"])) for p in paths[1:]]
    assert left.keys() == right.keys() and len(left) == 400 and len(questions) == 200
    strata = {"levels_1_to_3": [], "levels_4_to_5": []}
    for qid, question in questions.items():
        scores = []
        for sample in (0, 1):
            a, b = left[qid, sample], right[qid, sample]
            assert a["seed"] == b["seed"] and all(type(r["correct"]) is bool for r in (a, b))
            scores.append((int(a["correct"]), int(b["correct"])))
        level = int(question["level"])
        assert 1 <= level <= 5
        strata["levels_1_to_3" if level <= 3 else "levels_4_to_5"].append(
            tuple(statistics.mean(column) for column in zip(*scores)))
    rng = random.Random(20261205)
    boot = {}
    summary = {}
    def interval(draws):
        ordered = sorted(draws)
        return [round(ordered[i], 2) for i in (249, 9749)]
    for group, rows in strata.items():
        n = len(rows)
        changes = [100 * (edited - dense) for dense, edited in rows]
        draws = [sum(rng.choices(changes, k=n)) / n for _ in range(10000)]
        boot[group] = draws
        summary[group] = {"items": n, "dense_pct": round(100 * statistics.mean(x for x,y in rows), 2),
                          "edited_pct": round(100 * statistics.mean(y for x,y in rows), 2),
                          "change_pp": round(statistics.mean(changes), 2), "interval_pp": interval(draws)}
    lo, hi = strata.keys()
    summary["higher_minus_lower_change"] = {
        "change_pp": round(summary[hi]["change_pp"] - summary[lo]["change_pp"], 2),
        "interval_pp": interval([b - a for a,b in zip(boot[lo], boot[hi])])}
    summary["input_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return summary


if __name__ == "__main__":
    data = {"dose_interactions": interactions(), "local_math": paired_math()}
    print(json.dumps(data, indent=2))
