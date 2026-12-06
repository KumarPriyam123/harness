"""Build a tiny random Qwen3.5 checkpoint (real tokenizer, 24 layers) plus a fake 'released edit', and
small data files, so steps 2 and 4-7, 9-11 can be tested on CPU without downloading the real model.

Usage: python tests/make_tiny.py --tokenizer-dir <dir with tokenizer.json, tokenizer_config.json,
       chat_template.jinja, config.json from Qwen/Qwen3.5-0.8B>
Writes $PILOT_WORK/base, $PILOT_WORK/edited and ./data_tiny/.
"""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot_common import EDITED_LAYERS, mlp_key, save_state, work_dir, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-dir", required=True)
    ap.add_argument("--data-out", default="data_tiny")
    args = ap.parse_args()
    import transformers
    src = Path(args.tokenizer_dir)
    cfg = json.load(open(src / "config.json", encoding="utf-8"))
    t = cfg["text_config"]
    t.update(hidden_size=64, intermediate_size=96, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
             linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=4, linear_num_value_heads=4)
    v = cfg["vision_config"]
    v.update(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)
    config = transformers.Qwen3_5Config(**cfg)
    torch.manual_seed(0)
    model = transformers.Qwen3_5ForConditionalGeneration(config).eval()
    base = work_dir() / "base"
    model.save_pretrained(str(base), safe_serialization=True)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy2(src / f, base / f)
    # Single-file weights, plus a fake MTP tensor so the MTP-drop path is exercised.
    from safetensors.torch import load_file
    shards = sorted(base.glob("model*.safetensors"))
    state = {}
    for s in shards:
        state.update(load_file(str(s)))
        s.unlink()
    for idx in base.glob("model.safetensors.index.json"):
        idx.unlink()
    state = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in state.items()}
    state["mtp.layers.0.mlp.down_proj.weight"] = torch.zeros(64, 96, dtype=torch.bfloat16)
    save_state(state, base)

    # Fake released edit: remove a direction u from 8 columns of down_proj in the edited layers.
    edited = work_dir() / "edited"
    shutil.copytree(base, edited, dirs_exist_ok=True)
    g = torch.Generator().manual_seed(1)
    for l in EDITED_LAYERS:
        k = mlp_key(l, "down")
        w = state[k].float()
        u = torch.randn(w.shape[0], generator=g); u /= u.norm()
        cols = torch.randperm(w.shape[1], generator=g)[:8]
        w[:, cols] -= 1.5 * torch.outer(u, u @ w[:, cols])
        state[k] = w.to(torch.bfloat16)
    save_state(state, edited)

    # Data.
    out = Path(args.data_out); out.mkdir(exist_ok=True)
    rnd = random.Random(0)
    facts = [("What is the capital of France?", "Paris"), ("Who wrote Hamlet?", "William Shakespeare"),
             ("What is the largest planet?", "Jupiter"), ("What is the chemical symbol for gold?", "Au")]
    cal = []
    for i in range(4):
        q, a = facts[i]
        cal.append(dict(id=f"f{i}", pair_id=i, task="fact", prompt=q, answer=a))
        x, y = rnd.randint(2, 99), rnd.randint(2, 99)
        cal.append(dict(id=f"r{i}", pair_id=i, task="reason", prompt=f"What is {x} + {y}?",
                        answer=f"{x} + {y} = {x + y}.\nThe final answer is $\\boxed{{{x + y}}}$."))
    write_jsonl(out / "calibration.jsonl", cal)
    prose = ["The quick brown fox jumps over the lazy dog. " * 6, "Photosynthesis converts light energy into "
             "chemical energy stored in glucose. " * 4, "In 1969 the Apollo 11 mission landed on the Moon. " * 5,
             "Prime numbers have exactly two divisors: one and themselves. " * 4]
    write_jsonl(out / "verify_prefixes.jsonl", [dict(id=f"v{i}", text=t) for i, t in enumerate(prose)])
    write_jsonl(out / "heldout_text.jsonl", [dict(id=f"h{i}", domain="prose", text=t) for i, t in enumerate(prose)]
                + [dict(id="m0", domain="math_prose", text="We have $x^2 - 5x + 6 = 0$, so $x = 2$ or $x = 3$.")])
    with open(out / "vocab_corpus.txt", "w", encoding="utf-8") as f:
        for r in cal:
            f.write(r["prompt"] + "\n" + r["answer"] + "\n")
        for t in prose[:2]:
            f.write(t + "\n")
    write_jsonl(out / "math_dev.jsonl", [dict(id=f"m{i}", domain="math", grader="math", prompt=f"What is {i}+{i}?",
                                              answer=str(2 * i)) for i in range(6)])
    write_jsonl(out / "facts_dev.jsonl", [dict(id=f"q{i}", domain="facts", grader="alias", prompt=q, answer=[a])
                                           for i, (q, a) in enumerate(facts)])
    print("tiny model at", base, "params", sum(v.numel() for v in state.values()))


if __name__ == "__main__":
    main()
