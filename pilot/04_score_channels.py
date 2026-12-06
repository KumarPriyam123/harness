"""Step 4: score every MLP channel on fact-recall vs reasoning calibration prompts.

Teacher-forces each calibration answer after the non-thinking chat prompt and records, per item and
per channel, the sum of squared down_proj inputs (silu(gate)*up) over the answer-token positions.
Keeping per-item sums lets step 5 recompute scores under shuffled task labels.

Saves <work>/scores/<name>.pt with
  item_sumsq [items, layers, inter] float32, item_count [items], tasks [items], pair_ids [items],
  col_norm [layers, inter] (||W_down[:, j]||), magnitude [layers, inter] (||gate_j||*||up_j||*||down_j||)
Run it on the base checkpoint for the primary masks; optionally on the edited checkpoint for the
base-vs-edited mask-overlap sensitivity check.
"""
import argparse
import hashlib
import json

import torch

from pilot_common import chat_prompt, down_proj_modules, load_model, load_tokenizer, read_jsonl, work_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=None, help="checkpoint dir (default <work>/base)")
    ap.add_argument("--name", default="base")
    ap.add_argument("--calibration", default="data/calibration.jsonl")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-len", type=int, default=2048)
    args = ap.parse_args()

    path = args.model or str(work_dir() / "base")
    tok = load_tokenizer(path)
    model = load_model(path, args.dtype, args.device)
    downs = down_proj_modules(model)
    layers = sorted(downs)
    inter = downs[layers[0]].in_features
    items = read_jsonl(args.calibration)

    item_sumsq = torch.zeros(len(items), len(layers), inter, dtype=torch.float32)
    item_count = torch.zeros(len(items), dtype=torch.long)
    current = {}

    def make_hook(li):
        def hook(_mod, inputs):
            x = inputs[0][0, current["pos"]].float()  # [answer_tokens, inter]
            item_sumsq[current["idx"], li] += (x * x).sum(0).cpu()
        return hook

    handles = [downs[l].register_forward_pre_hook(make_hook(i)) for i, l in enumerate(layers)]
    with torch.no_grad():
        for idx, it in enumerate(items):
            prompt = chat_prompt(tok, it["prompt"], thinking=False)
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            full_ids = tok(prompt + it["answer"], add_special_tokens=False)["input_ids"]
            if full_ids[: len(p_ids)] != p_ids:
                raise SystemExit(f"prompt tokens are not a prefix of prompt+answer for {it['id']}")
            full_ids = full_ids[: args.max_len]
            pos = torch.arange(len(p_ids), len(full_ids), device=args.device)
            if pos.numel() == 0:
                raise SystemExit(f"empty answer span for {it['id']}")
            current.update(idx=idx, pos=pos)
            model(input_ids=torch.tensor([full_ids], device=args.device))
            item_count[idx] = pos.numel()
            if idx % 32 == 0:
                print(f"{idx}/{len(items)} {it['task']} answer_tokens={pos.numel()}")
    for h in handles:
        h.remove()

    sd = model.state_dict()
    def w(layer, proj):
        key = next(k for k in sd if k.endswith(f"language_model.layers.{layer}.mlp.{proj}_proj.weight"))
        return sd[key].float().cpu()
    col_norm = torch.stack([w(l, "down").norm(dim=0) for l in layers])
    magnitude = torch.stack([w(l, "gate").norm(dim=1) * w(l, "up").norm(dim=1) * w(l, "down").norm(dim=0)
                             for l in layers])
    cal_hash = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    out = work_dir() / "scores"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(item_sumsq=item_sumsq, item_count=item_count, tasks=[it["task"] for it in items],
                    pair_ids=[it["pair_id"] for it in items], layers=layers, col_norm=col_norm,
                    magnitude=magnitude, calibration_sha256=cal_hash, model=path, dtype=args.dtype),
               out / f"{args.name}.pt")
    print("saved", out / f"{args.name}.pt", "items", len(items), "layers", len(layers), "inter", inter)


if __name__ == "__main__":
    main()
