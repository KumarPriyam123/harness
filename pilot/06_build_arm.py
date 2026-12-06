"""Step 6: build one experimental arm as a loadable checkpoint directory.

An arm = base checkpoint
  + optional released edit (--edit real) or norm-matched random-direction sham (--edit sham)
  + optional physical MLP pruning to a mask's width (--mask results/masks/<family>.json)
  + optional vocabulary trimming to an exact number of embedding rows (--vocab-rows N)

Every arm, including the dense reference, drops the multi-token-prediction (mtp.*) tensors and sets
mtp_num_hidden_layers = 0, so all arms share one export policy. Vision tensors stay in the file so the
standard loaders work; size accounting counts text tensors only.

Writes <work>/arms/<name>/ (weights, config, tokenizer) and results/arms/<name>.json (manifest).
"""
import argparse
import json

import torch

from pilot_common import (EMBED_KEY, copy_passthrough, load_state, mlp_key, param_counts, read_json,
                          results_dir, save_state, text_config, work_dir, write_json)


def sham_edit(base_down: torch.Tensor, real_down: torch.Tensor, cols, seed: int) -> torch.Tensor:
    """Remove a random unit direction v from the same columns, scaled to the real edit's Frobenius norm."""
    w = base_down.float()
    real_delta = real_down.float() - w
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(w.shape[0], generator=g)
    v = v / v.norm()
    idx = torch.tensor(cols)
    proj = torch.outer(v, v @ w[:, idx])            # v v^T W_cols
    scale = real_delta.norm() / proj.norm()
    out = w.clone()
    out[:, idx] = w[:, idx] - scale * proj
    return out.to(base_down.dtype)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", default=None, help="default <work>/base")
    ap.add_argument("--edit", choices=["none", "real", "sham"], default="none")
    ap.add_argument("--sham-seed", type=int, default=7)
    ap.add_argument("--mask", default=None, help="mask json from step 5")
    ap.add_argument("--allow-partial-edit", action="store_true",
                    help="allow an edit arm whose mask drops edited channels (secondary analysis only)")
    ap.add_argument("--vocab-rows", type=int, default=None, help="exact embedding rows after trimming")
    ap.add_argument("--vocab-corpus", default="data/vocab_corpus.txt")
    ap.add_argument("--verify-texts", default="data/heldout_text.jsonl")
    args = ap.parse_args()

    base_dir = args.base or str(work_dir() / "base")
    out_dir = work_dir() / "arms" / args.name
    cfg = read_json(f"{base_dir}/config.json")
    tc = text_config(cfg)
    state = load_state(base_dir)
    before = param_counts(state, cfg)
    manifest = dict(name=args.name, base=base_dir, edit=args.edit, mask=args.mask, vocab_rows=args.vocab_rows,
                    params_before=before)

    # MTP: drop in every arm (its MLP has the original width, and loaders use it only for speculative decoding).
    for k in [k for k in state if k.startswith("mtp.")]:
        del state[k]
    if "mtp_num_hidden_layers" in tc:
        tc["mtp_num_hidden_layers"] = 0

    # Edit (applied on the full-width matrix, before pruning).
    edit_cols = {}
    if args.edit != "none":
        meta = read_json(results_dir() / "edit_meta.json")
        edited_down = torch.load(work_dir() / "edit" / "edited_down.pt")
        for l, info in meta["layers"].items():
            l = int(l)
            key = mlp_key(l, "down")
            edit_cols[l] = info["changed_columns"]
            if args.edit == "real":
                state[key] = edited_down[l].clone()
            else:
                state[key] = sham_edit(state[key], edited_down[l], info["changed_columns"], args.sham_seed + l)
        manifest["edit_layers"] = sorted(edit_cols)

    # MLP pruning.
    if args.mask:
        mask = read_json(args.mask)
        width = mask["width"]
        survival = {}
        for l_str, keep in mask["layers"].items():
            l = int(l_str)
            if len(keep) != width:
                raise SystemExit(f"mask layer {l} keeps {len(keep)} != width {width}")
            idx = torch.tensor(keep)
            state[mlp_key(l, "gate")] = state[mlp_key(l, "gate")][idx].clone()
            state[mlp_key(l, "up")] = state[mlp_key(l, "up")][idx].clone()
            state[mlp_key(l, "down")] = state[mlp_key(l, "down")][:, idx].clone()
            if l in edit_cols:
                kept = set(keep)
                survival[l] = sum(c in kept for c in edit_cols[l])
                if survival[l] < len(edit_cols[l]) and not args.allow_partial_edit:
                    raise SystemExit(f"mask drops {len(edit_cols[l]) - survival[l]} edited channels in layer {l}; "
                                     "use a protected mask or --allow-partial-edit")
        tc["intermediate_size"] = width
        manifest["edit_channel_survival"] = {str(k): v for k, v in survival.items()}

    out_dir.mkdir(parents=True, exist_ok=True)
    # Vocabulary trimming.
    if args.vocab_rows:
        import vocab_trim
        from pilot_common import read_jsonl
        from pilot_common import FACT_SUFFIX, MATH_SUFFIX, chat_prompt, load_tokenizer
        tj = vocab_trim.load_tokenizer_json(f"{base_dir}/tokenizer.json")
        base_tok = load_tokenizer(base_dir)
        forced = [chat_prompt(base_tok, "Question?" + sfx, thinking=th) + "Answer.<|im_end|>\n"
                  for sfx in (MATH_SUFFIX, FACT_SUFFIX) for th in (False, True)]
        counts = vocab_trim.token_counts(f"{base_dir}/tokenizer.json", args.vocab_corpus, forced_texts=forced)
        sel = vocab_trim.select_tokens(tj, counts, args.vocab_rows, vocab_trim.added_tokens(base_dir))
        maps = vocab_trim.write_trimmed(base_dir, out_dir, sel)
        old_rows = torch.tensor([o if o >= 0 else 0 for o in maps["old_for_new_row"]])
        emb = state[EMBED_KEY][old_rows].clone()
        emb[torch.tensor([o < 0 for o in maps["old_for_new_row"]])] = 0
        state[EMBED_KEY] = emb
        if "lm_head.weight" in state or any(k.endswith("lm_head.weight") for k in state):
            raise SystemExit("untied lm_head found; trimming code assumes tied embeddings")
        tc["vocab_size"] = args.vocab_rows
        new_cfg = vocab_trim.remap_ids(cfg, maps["id_map"])
        cfg.clear()
        cfg.update(new_cfg)
        tc = text_config(cfg)
        with open(args.vocab_corpus, encoding="utf-8") as f:
            same = [line for _, line in zip(range(5000), f) if line.strip()] + forced
        other = [r["text"] for r in read_jsonl(args.verify_texts)] if args.verify_texts else []
        manifest["vocab"] = {k: v for k, v in sel.items() if k not in ("kept_vocab_ids", "added")}
        manifest["vocab"]["n_merges"] = maps["n_merges"]
        manifest["vocab"]["n_merges_before"] = maps["n_merges_before"]
        manifest["vocab"]["roundtrip"] = vocab_trim.check_roundtrip(
            f"{base_dir}/tokenizer.json", out_dir / "tokenizer.json", same, other)
        write_json(out_dir / "vocab_map.json", {"old_for_new_row": maps["old_for_new_row"]}, indent=None)
        copy_passthrough(base_dir, out_dir, include_tokenizer=False)
        print("vocab:", json.dumps(manifest["vocab"], indent=1))
    else:
        copy_passthrough(base_dir, out_dir, include_tokenizer=True)

    write_json(out_dir / "config.json", cfg)
    save_state(state, out_dir)
    manifest["params_after"] = param_counts(state, cfg)
    a, b = manifest["params_before"], manifest["params_after"]
    manifest["removed"] = dict(
        text_params=a["text_params"] - b["text_params"],
        text_params_frac=(a["text_params"] - b["text_params"]) / a["text_params"],
        text_params_excl_embedding=a["text_params_excl_embedding"] - b["text_params_excl_embedding"],
        text_stored_bytes=a["text_stored_bytes"] - b["text_stored_bytes"])
    write_json(results_dir() / "arms" / f"{args.name}.json", manifest)
    print(f"{args.name}: text params {b['text_params']:,} (excl. embedding {b['text_params_excl_embedding']:,}); "
          f"removed {manifest['removed']['text_params']:,} = {100 * manifest['removed']['text_params_frac']:.2f}%")


if __name__ == "__main__":
    main()
