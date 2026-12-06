"""Step 7: verify a built arm against its dense reference.

Checks:
  * the arm reloads with transformers and its tensor counts match the manifest
  * logit equivalence on fixed prefixes: reference (dense arm with the same edit) with the removed MLP
    channels zeroed vs. the compact arm, both in float32; for vocabulary-trimmed arms, compared on the
    kept token columns for prefixes that tokenize to identical strings
Passes when max |logit difference| <= --tol (default 1e-3).

Usage: python 07_verify_arm.py --arm compact_maxrank --reference dense
"""
import argparse

import torch

from pilot_common import (down_proj_modules, load_model, load_tokenizer, read_json, read_jsonl, results_dir,
                          work_dir, write_json)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--reference", required=True, help="dense arm with the same edit setting")
    ap.add_argument("--prefixes", default="data/verify_prefixes.jsonl")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    arm_dir, ref_dir = work_dir() / "arms" / args.arm, work_dir() / "arms" / args.reference
    man = read_json(results_dir() / "arms" / f"{args.arm}.json")
    ref = load_model(ref_dir, "float32", args.device)
    arm = load_model(arm_dir, "float32", args.device)
    tok_ref, tok_arm = load_tokenizer(ref_dir), load_tokenizer(arm_dir)

    if man.get("mask"):
        mask = read_json(man["mask"])
        downs = down_proj_modules(ref)
        with torch.no_grad():
            for l_str, keep in mask["layers"].items():
                w = downs[int(l_str)].weight
                removed = torch.ones(w.shape[1], dtype=torch.bool, device=w.device)
                removed[torch.tensor(keep, device=w.device)] = False
                w[:, removed] = 0

    old_for_new = None
    if man.get("vocab_rows"):
        old_for_new = torch.tensor(read_json(arm_dir / "vocab_map.json")["old_for_new_row"])
    texts = [r["text"] for r in read_jsonl(args.prefixes)][: args.n]
    max_diff, compared, skipped = 0.0, 0, 0
    with torch.no_grad():
        for t in texts:
            ids_ref = tok_ref(t, add_special_tokens=False)["input_ids"]
            ids_arm = tok_arm(t, add_special_tokens=False)["input_ids"]
            if tok_ref.convert_ids_to_tokens(ids_ref) != tok_arm.convert_ids_to_tokens(ids_arm):
                skipped += 1
                continue
            lr = ref(input_ids=torch.tensor([ids_ref], device=args.device)).logits[0]
            la = arm(input_ids=torch.tensor([ids_arm], device=args.device)).logits[0]
            if old_for_new is not None:
                real = (old_for_new >= 0).nonzero().flatten()
                lr = lr[:, old_for_new[real].to(lr.device)]
                la = la[:, real.to(la.device)]
            else:
                n = min(lr.shape[-1], la.shape[-1])
                lr, la = lr[:, :n], la[:, :n]
            max_diff = max(max_diff, float((lr - la).abs().max()))
            compared += 1

    sd = arm.state_dict()
    n_text = sum(v.numel() for k, v in sd.items()
                 if "language_model" in k and "lm_head" not in k)
    result = dict(arm=args.arm, reference=args.reference, prefixes_compared=compared,
                  prefixes_skipped_tokenization_differs=skipped, max_abs_logit_diff=max_diff, tol=args.tol,
                  passed=bool(compared > 0 and max_diff <= args.tol),
                  reloaded_text_params=n_text, manifest_text_params=man["params_after"]["text_params"])
    result["param_count_matches"] = n_text == man["params_after"]["text_params"]
    write_json(results_dir() / "verify" / f"{args.arm}.json", result)
    print(result)
    if not result["passed"]:
        raise SystemExit("verification FAILED")


if __name__ == "__main__":
    main()
