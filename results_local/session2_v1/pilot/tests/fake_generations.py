"""Write synthetic generation files (no vLLM) so steps 9 and 11 can be tested.

Each arm gets a different accuracy; some outputs end in a loop or hit the cap.
Usage: python tests/fake_generations.py --data-dir data_tiny
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot_common import read_jsonl, results_dir, write_jsonl  # noqa: E402

ARMS = {"dense": 0.6, "dense_edit": 0.55, "dense_sham": 0.6, "c_maxrank": 0.5, "c_maxrank_edit": 0.5,
        "c_maxrank_sham": 0.5, "c_select": 0.45, "c_random11": 0.4, "c_random22": 0.42, "c_random33": 0.38,
        "v193024": 0.6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data_tiny")
    ap.add_argument("--samples", type=int, default=4)
    args = ap.parse_args()
    rng = random.Random(0)
    for stem, preset in (("math_dev", "c3"), ("facts_dev", "facts")):
        items = read_jsonl(Path(args.data_dir) / f"{stem}.jsonl")
        for arm, p in ARMS.items():
            rows = []
            for i, it in enumerate(items):
                for s in range(args.samples):
                    ok = rng.random() < p
                    if it["grader"] == "math":
                        ans = it["answer"] if ok else str(int(it["answer"]) + 1)
                        text = f"We add the numbers.\nThe final answer is $\\boxed{{{ans}}}$."
                        if not ok and rng.random() < 0.3:
                            text = "Let me think again. " * 40
                    else:
                        text = it["answer"][0] if ok else "I am not sure."
                    loop = text.endswith("again. ")
                    rows.append(dict(arm=arm, preset=preset, id=it["id"], domain=it["domain"], sample=s, seed=s,
                                     text=text, n_tokens=len(text) // 4, finish_reason="length" if loop else "stop",
                                     cap_hit=loop))
            write_jsonl(results_dir() / "gen" / f"{arm}__{preset}__{stem}.jsonl", rows)
    print("wrote fake generations to", results_dir() / "gen")


if __name__ == "__main__":
    main()
