"""Step 10: held-out language-modeling loss as negative log-likelihood per UTF-8 byte.

Per-byte loss is comparable across arms with different tokenizers (vocabulary-trimmed arms); raw
per-token perplexity is not. Each document is scored independently; the first token has no context and
is excluded, along with its bytes. Writes results/nll/<arm>.json with per-document values (for paired
bootstrap) and per-domain totals.
"""
import argparse
import math

import torch

from pilot_common import load_model, load_tokenizer, read_jsonl, results_dir, work_dir, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--texts", default="data/heldout_text.jsonl")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    arm_dir = work_dir() / "arms" / args.arm
    tok = load_tokenizer(arm_dir)
    model = load_model(arm_dir, args.dtype, args.device)
    docs = []
    with torch.no_grad():
        for d in read_jsonl(args.texts):
            ids = tok(d["text"], add_special_tokens=False)["input_ids"][: args.max_tokens]
            if len(ids) < 2:
                continue
            x = torch.tensor([ids], device=args.device)
            logits = model(input_ids=x).logits[0, :-1].float()
            nll = torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="sum").item()
            scored_text = tok.decode(ids[1:], skip_special_tokens=False)
            n_bytes = len(scored_text.encode("utf-8"))
            docs.append(dict(id=d["id"], domain=d.get("domain", "text"), nll=nll, bytes=n_bytes,
                             tokens=len(ids) - 1))
    by_domain = {}
    for dom in sorted({d["domain"] for d in docs}):
        ds = [d for d in docs if d["domain"] == dom]
        nll, b = sum(d["nll"] for d in ds), sum(d["bytes"] for d in ds)
        by_domain[dom] = dict(docs=len(ds), nll_per_byte=nll / b, bits_per_byte=nll / b / math.log(2),
                              tokens_per_byte=sum(d["tokens"] for d in ds) / b)
    out = dict(arm=args.arm, dtype=args.dtype, by_domain=by_domain, docs=docs)
    write_json(results_dir() / "nll" / f"{args.arm}.json", out, indent=None)
    print(args.arm, by_domain)


if __name__ == "__main__":
    main()
