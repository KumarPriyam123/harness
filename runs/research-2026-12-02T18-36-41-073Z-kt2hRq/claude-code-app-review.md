# Review of report.md from Claude Code (desktop app session)

**Verdict: REVISE.** Three design issues could change what the crossed experiment concludes. Each has a small fix. Everything else checks out.

## Checked and correct

- 24 × 768 × 3 × 1,024 = 56,623,104 weights. In BF16 that is 113,246,208 bytes, exactly 108 MiB. It is 7.53% of 752,393,024.
- The released edit lives in the down-projection matrices of layers 15 and 19. Experiment README: "subtracts the loop direction from the 64 output columns per layer of the MLPs of layers 15 and 19 that write it most." 64 × 1,024 × 2 = 131,072 entries, which matches. https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/main/exp8_math/README.md
- The paired C3 estimate of −3.25 (CI −5.6 to −0.9) is reported correctly.

## Issue 1 (material): random-mask controls will almost never pass the 90% edit-survival rule

The edit touches exactly 64 intermediate channels per layer. Those are the deletable units in this pruning plan. Astra chose them as the channels that "write the loop direction most". *(Correction, 2026-12-04: I originally guessed these were high-norm channels. Measured on the released tensors, they are not. Their median rank by down-projection column norm is 2,560 of 3,584 in layer 15 and 2,245 in layer 19, where 0 = largest.)*

At w = 2,816, a uniform random mask keeps each channel with probability 2,816/3,584. Survival of the 64 edited channels is hypergeometric (N = 3,584, K = 64, n = 2,816):

- expected survivors: 50.3 of 64 (78.6%)
- P(at least 58 survive, i.e. at least 90%) in one layer: 0.0088
- P(both layers pass): about 7.8e-5

Saliency masks may keep or drop them. Given their low norms, norm-weighted masks may drop many. Either way, different mask families would test different fractions of the edit.

**Consequence:** under the current rule, the edit arms on saliency masks test the full edit, while those on random masks test a surviving fragment. Any "saliency beats random" difference in edit effect is then confounded with edit survival.

**Fix:** for the edit × compactness crossing, protect the 128 edited channels in every mask family, including random, shuffled-label and magnitude masks. Fill the remaining 2,752 kept channels per layer by each family's own rule. Report unprotected variants only as a secondary analysis. The protection costs 0 extra weights, because the width stays at 2,816. Make this the primary design rather than the fallback.

## Issue 2 (material for the user's question): MLP pruning cannot reach a "very minimal" core at 0.8B, because the embedding is a third of the model

From the official config (vocab_size 248,320, hidden_size 1,024, tied embeddings):

| Component | Parameters | Share of 752,393,024 language-model parameters |
|---|---|---|
| Tied embedding | 254,279,680 | 33.8% |
| All 24 MLPs | 264,241,152 | 35.1% |

Removing even half of every MLP removes less than 18%.

The largest no-training physical lever here is **vocabulary trimming**: delete tokens the target use never emits. Ushio et al. (2023) report that about 50% of a multilingual vocabulary usually keeps original performance (https://arxiv.org/abs/2305.15020). For an English/math target, a 64k vocabulary would remove 188.7M parameters (25.1%), and 32k would remove 221.5M (29.4%). That is about four times the proposed MLP cut, with a mostly mechanical failure mode (out-of-vocabulary text) rather than a reasoning one.

**Fix:**
- Add a vocabulary-trimmed arm (token set frozen from a calibration corpus that excludes test items) as the size baseline that channel pruning must beat or stack with.
- Report sizes with and without the embedding, so readers can see whether "cognitive core" compression comes from reasoning circuitry or from removing multilingual vocabulary.
- Note that trimming removes multilingual coverage, which is a declared scope reduction and not a preservation result.

## Issue 3 (material): the primary token cap must not truncate non-thinking runs

report.md makes "non-thinking production-like decoding" the primary condition but never fixes a cap. Codex's round-0 position proposed 4,096 new tokens, and its rerun position proposed 8,192. The replication CSV shows C3 (non-thinking) generations are long:

| C3 model | Mean tokens | Median tokens | At cap |
|---|---|---|---|
| Base | 9,014 | 8,718 | 0.35% |
| Edited | 8,407 | 8,470 | 0.05% |

Source: https://raw.githubusercontent.com/ianbruton/weight-space-programming-followup/main/docs/data/part1/math500_settings.csv

With both medians above 8,192, a 4,096 or 8,192 cap would truncate roughly half or more of the primary-condition runs in every arm. That rebuilds the cap-hit artifact the design is meant to exclude, and it penalizes whichever arm writes longer.

**Fix:**
- Fix the primary cap at the replication's C3 cap or higher, and state it.
- Pre-register a non-binding check: if more than 2% of dense-base primary runs hit the cap, raise the cap before unsealing.
- Size any pass@16 arm with the same per-sample budget, or drop it.

(The separate claude-codex rerun, research-2026-12-02T18-47-43-695Z-4lcnIM, raised the same point before Codex hit its usage limit.)

## Minor

- Qwen3.5-0.8B ships one multi-token-prediction layer (mtp_num_hidden_layers = 1). State whether the text-only export and the byte counts include or drop it, and keep that consistent across arms. vLLM may use it for speculative decoding.
- 18 of the 24 layers are linear-attention (Gated DeltaNet) layers. MLP-only pruning is unaffected, but the report should say so, so that results are not assumed to transfer to pure-Transformer controls.

## Position change

None on the core conclusions: the edit is loop repair that depends on the decoding setup; nothing has been measured on a pruned model; Qwen3.5-0.8B is a sensible first checkpoint. My vote changes to READY once these are in place:
- Issue 1's protection rule is the primary design.
- Issue 2's vocabulary-trimmed size baseline and the reporting with and without the embedding are added.
- Issue 3's primary token cap is fixed at a non-binding value.
