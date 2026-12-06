"""Step 8: generate answers for one arm with vLLM under a fixed decoding preset.

Every (item, sample) request gets its own seed = seed + 1000 * item_index + sample, identical across
arms, so arms are paired by item and draw. Writes results/gen/<arm>__<preset>__<data stem>.jsonl.

Presets (pilot_common.PRESETS):
  c3     primary: thinking off, T=1.0, top_p=1.0, top_k=20, presence_penalty=2.0, 32,768 new tokens
  c1     sensitivity: thinking on, T=0.6, top_p=0.95, top_k=20, presence_penalty=1.5, 32,768 new tokens
  facts  closed-book facts: C3 sampling with 256 new tokens

Kaggle T4 GPUs have no bfloat16: use --dtype float32 (default) or float16, and use the same dtype for
every arm.
"""
import argparse
import time
from pathlib import Path

from pilot_common import (FACT_SUFFIX, MATH_SUFFIX, PRESETS, chat_prompt, load_tokenizer, read_jsonl,
                          results_dir, work_dir, write_json, write_jsonl)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--preset", choices=sorted(PRESETS), required=True)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--max-tokens", type=int, default=None, help="override the preset's cap (record why)")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--enforce-eager", action="store_true")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    p = dict(PRESETS[args.preset])
    if args.max_tokens:
        p["max_tokens"] = args.max_tokens
    arm_dir = work_dir() / "arms" / args.arm
    items = read_jsonl(args.data)[: args.limit]
    tok = load_tokenizer(arm_dir)
    prompts, params, meta = [], [], []
    for i, it in enumerate(items):
        suffix = MATH_SUFFIX if it["grader"] == "math" else FACT_SUFFIX
        text = chat_prompt(tok, it["prompt"] + suffix, thinking=p["thinking"])
        for s in range(args.samples):
            seed = args.seed + 1000 * i + s
            prompts.append(text)
            params.append(SamplingParams(temperature=p["temperature"], top_p=p["top_p"], top_k=p["top_k"],
                                         presence_penalty=p["presence_penalty"], max_tokens=p["max_tokens"],
                                         seed=seed, skip_special_tokens=False))
            meta.append(dict(id=it["id"], domain=it["domain"], sample=s, seed=seed))
    prompt_len = max(len(tok(t, add_special_tokens=False)["input_ids"]) for t in set(prompts))
    engine = dict(model=str(arm_dir), dtype=args.dtype, seed=args.seed, gpu_memory_utilization=args.gpu_mem,
                  max_model_len=prompt_len + p["max_tokens"] + 8, max_num_seqs=args.max_num_seqs,
                  enforce_eager=args.enforce_eager)
    try:  # newer vLLM: skip the vision tower entirely (same as `vllm serve ... --language-model-only`)
        llm = LLM(**engine, language_model_only=True)
    except (TypeError, ValueError) as e:
        print("language_model_only unavailable, falling back to limit_mm_per_prompt:", e)
        llm = LLM(**engine, limit_mm_per_prompt={"image": 0, "video": 0})
    t0 = time.time()
    outs = llm.generate(prompts, params)
    secs = time.time() - t0
    rows = []
    for m, o in zip(meta, outs):
        c = o.outputs[0]
        rows.append(dict(arm=args.arm, preset=args.preset, **m, text=c.text, n_tokens=len(c.token_ids),
                         finish_reason=c.finish_reason, cap_hit=c.finish_reason == "length"))
    stem = Path(args.data).stem
    out = results_dir() / "gen" / f"{args.arm}__{args.preset}__{stem}.jsonl"
    write_jsonl(out, rows)
    tokens = sum(r["n_tokens"] for r in rows)
    info = dict(arm=args.arm, preset=args.preset, data=args.data, items=len(items), samples=args.samples,
                generations=len(rows), tokens=tokens, seconds=secs, tokens_per_sec=tokens / max(secs, 1e-9),
                cap_hit_rate=sum(r["cap_hit"] for r in rows) / len(rows), dtype=args.dtype, sampling=p)
    write_json(out.with_suffix(".info.json"), info)
    print(info)


if __name__ == "__main__":
    main()
