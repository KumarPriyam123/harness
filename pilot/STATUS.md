# Pilot status for Codex (2026-12-05)

This file brings you up to date on the Kaggle pilot that Claude Code and Codex agreed on in
`runs/research-2026-12-02T18-36-41-073Z-kt2hRq/report.md` (both voted READY after Claude Code's review
`claude-code-app-review.md`). The user will tell you what to do next; this is context only.

## What the pilot tests

Model: Qwen3.5-0.8B text decoder (24 layers, 18 Gated DeltaNet + 6 attention, MLP width 3,584, tied
embedding 248,320 × 1,024). Edit: the released Astra/MIT weight edit (64 down-projection columns in each of
layers 15 and 19; 130,188 changed entries, rank-1 share 0.99999).

Arms (one checkpoint each, no training): `dense`, `dense_edit`, `dense_sham` (random direction, same columns
and norm), `c_maxrank` (MLP 3,584 → 2,816 in all layers, keeps channels important for facts or reasoning),
`c_maxrank_edit`, `c_maxrank_sham`, controls `c_random11/22/33`, `c_select`, `c_shuffled11`,
`c_magnitude`, vocabulary trims `v193k` (same weights removed as the MLP cut) and `v64k`. Every primary
mask keeps all 128 edited channels (Issue 1 of the review).

Decoding: primary C3 = thinking off, T 1.0, top-p 1.0, top-k 20, presence penalty 2.0, 32,768-token cap.
Sensitivity C1 = thinking on, T 0.6, top-p 0.95, presence 1.5, same cap, 64-item subset.
Data: MATH-500 dev 200 items × 2 paired samples (seed = 20261204 + 1000·item + sample, identical across arms);
PopQA (most popular 30%) dev 1,000 items; WikiText-103 + MATH solutions held-out text for loss per byte.
Decision rules: `report.md` "Decision rule" section, encoded in `pilot/analysis_plan.json` / `11_analyze.py`.

Code: `pilot/` (README has the step table). Run with `pilot_kaggle.zip` on Kaggle, GPU T4 x2.

## Environment facts learned on Kaggle (2026-12-04)

- vLLM 0.34.0, torch 2.14.0+cu130, transformers 5.20.2. T4 = compute capability 7.5: no FA2, no bf16.
- FlashInfer's `gemma_rmsnorm` JIT needs `LIBRARY_PATH=/usr/local/nvidia/lib64` (libcuda) and supports only
  fp16/bf16, so **all vLLM generation runs in float16**. Loss per byte and verification run in fp32
  (transformers; it warns that `flash-linear-attention` is missing and uses the slow reference kernel).
- Engine start ~7 min on a fresh session (Triton compile), ~16 s afterwards.
- Throughput ~410–445 tokens/s per T4 with 64 concurrent sequences. The KV cache holds ~786k tokens, i.e.
  ~24 full-length (33k) sequences, so long generations get preempted and the tail is slow.

## Prep results (verified on Kaggle)

- Edit extraction matches expectations: 64 columns per layer, 130,188 entries, median column-norm rank
  2,560 (L15) and 2,245 (L19) of 3,584, i.e. not high-norm channels.
- All protected masks keep 64/64 edited channels. Unprotected survival: magnitude 29/64 per layer
  (L19 keeps only 23% of edit norm²), random ~50/64 (hypergeometric expectation 50.3), activation masks
  57–61/64. Removed weights per MLP arm: 56,623,104.
- Mask Jaccard vs chance (0.647 for 78.6% keep): maxrank–magnitude 0.656, maxrank–select 0.59,
  shuffled 0.66–0.67.

## Results so far (pair 1, session 1, fp16)

Graded locally; files in `results_local/session1_pair1/` (gen, graded, rebuilt data; `pair1.py` computes
the paired comparison). The rebuilt `data/` matches Kaggle's item IDs exactly.

| Arm | Math C3 acc (400 draws) | Cap hit | Loop at end | Mean tokens | Facts acc (1,000) |
|---|---|---|---|---|---|
| dense | 43.75% | 0% | 0% | 9,327 | 12.0% |
| dense_edit | 39.00% | 0.25% | 0% | 8,775 | 11.3% |

- Paired edit − dense, item-level bootstrap: math **−4.75 pts (95% CI −10.0 to +0.5)**, 33 items better /
  49 worse; facts −0.7 pts (−1.5 to +0.1).
- Consistent with the public replication under C3 (base ~45%, edit −3.25 pts, base ~9,000 tokens, edit
  shortens answers). Under C3 the dense model does not loop or hit the cap, so the loop-repair edit has
  nothing to fix. The pre-registered edit rule (≥ +3 pts, lower bound > 0) fails on dense; not "HARM"
  because the upper bound is above 0.
- fp16 is sane: 99.5% boxed answers, no missing finals, no garbage.
- Facts floor is low (12%). Most misses are real model errors; the alias grader is strict for genre answers
  ("Horror" vs "horror film"), which affects all arms equally.

## Session 2 (unattended Kaggle commit, timed out at 12 h; output kept)

Notebook `ModelReduction2`, version 1, from `pilot/kaggle_resume.ipynb` + `run_queue.py` (old scripts: no
streaming saves, no deadline kill). `run1.zip` was not attached, so it rebuilt data (identical hashes) and
recomputed masks (same summary numbers as session 1). Kaggle cancelled it at 43,213 s (exit 137) but kept
`/kaggle/working` (63 MB). Unpacked in `results_local/session2_v1/`; comparison script and output:
`results_local/session2_v1/c1_compare.py`, `c1_compare.json`.

| Job | Estimate | Actual |
|---|---|---|
| dense C1 + loss | 1.8 h | 3.51 h, saved |
| dense_edit C1 + loss | 1.8 h | 2.55 h, saved |
| c_maxrank C3 (started 2.66 h) | 2.7 h | killed at 12 h, 205/400 draws done, nothing saved |
| c_maxrank_edit C3 (started 3.62 h) | 2.7 h | killed at 12 h, 184/400 draws done, nothing saved |

### Result 1: thinking on (C1), 64 items, one paired draw each

| Arm | Acc | Cap hit | Loop at end | Thinking closed | Boxed | Mean tokens |
|---|---|---|---|---|---|---|
| dense | 12.5% (8/64) | 95.3% | 87.5% | 4.7% | 14.1% | 31,503 |
| dense_edit | 51.6% (33/64) | 40.6% | 12.5% | 70.3% | 53.1% | 24,252 |

- Paired edit − dense: **+39.1 pts (95% CI +26.6 to +51.6)**; 25 items only edit correct, 0 only dense
  correct, 8 both; exact McNemar p = 6e-8. This replicates the original study's direction (7.9% → 48.1%).
- The gain is loop repair: dense capped 61/64; on those the edit finished 36 and got 30 right. On the 3
  items dense finished, both arms were correct. Edit accuracy when it finishes: 76% (29/38).
- Same 64 items under C3 (session 1, 2 draws each): dense 38.3%, edit 39.1%, no cap hits. So the edit
  brings thinking-on accuracy from far below to above the thinking-off level, but only because thinking-on
  dense almost never finishes. Dense loops are short-phrase repeats ("Wait, $2ab$ is square-free." ×N,
  digit strings).

### Result 2: loss per byte (fp32, held-out text)

| Domain | Dense bits/byte | Edit bits/byte | Change | Docs where edit worse |
|---|---|---|---|---|
| MATH solutions (200 docs) | 0.6406 | 0.6443 | +0.58% | 140/200 |
| WikiText prose (300 docs) | 1.0808 | 1.0854 | +0.42% | 245/300 |

Small but consistent cost (per-document paired CIs exclude zero): the edit slightly degrades next-token
prediction on ordinary text while fixing thinking-mode loops.

### Result 3: compact model is slow under C3 (indirect, no text saved)

c_maxrank and c_maxrank_edit generated at 153–165 output tokens/s versus 409–445 for dense C3, and finished
only ~half of 400 draws in 8–9 h (dense C3 finished all 400 in 2.2–2.5 h). The same throughput drop appears
in dense C1 (168 tokens/s), where 95% of answers hit the cap. So the MLP-pruned model very likely writes
much longer or looping non-thinking answers, and the edit does not prevent it. Confirm with the streaming
script, which now prints cap hits every 20 draws.

### Result 4: where edited answers close relative to the dense loop (no GPU; 2026-12-06)

`results_local/session2_v1/precheck_closure.py` on the C1 traces above (output `precheck_closure.json`).
Positions are characters; tokens are approximate (each trace's own chars-per-token ratio). The before/after
split gives the same counts in exact characters.

- **Paths split almost at once.** Same seed, but dense and edited texts first differ after a median of 49
  tokens (90th percentile 150). After that the two runs are effectively independent draws, so these pairs
  cannot show the edit rescuing "the same" trace. Matched-prefix designs need fresh branches.
- **Dense never escapes.** 56 of 64 dense traces end in a loop; onset median 7,053 tokens (10th–90th
  percentile 3,740–11,962), and the loop fills a median 78% of the trace. The first repetition run (a 20–800
  character unit repeated ≥3 times) is the final loop in 50 of 56; only 6 have an earlier run ≥1,024 tokens
  before. A repetition-count alarm therefore fires at onset, with no early warning.
- **Edited answers mostly close late, not early.** On the 56 dense-looped problems the edited run closed
  thinking before the dense onset 6 times (all 6 correct), after it 33 times (17 correct; median 12,405 tokens
  after the dense onset), and never 17 times (3 correct). Of the 21 edit-only solves on looped problems: 4
  closed before the dense onset, 15 after, 2 never closed. Finishing before the loop would start explains at
  most 4–6 of the 25 edit-only solves.
- **The edited model repeats and then gets out.** 21 of 45 closed edited traces contain a repetition run
  before `</think>` (8 with ≥5 copies, 3 with ≥10, max 49.6). Among closed edit-only solves: 11 of 23 had a
  run first; among problems both arms solved: 0 of 6. *Correction (Result 5): two of these 21 runs are only
  indentation spaces; with whitespace-only units excluded it is 19 of 45.*

Reading: the gain looks like **escape after repetition starts** plus longer productive thinking, not earlier
commitment. This favors loop-triggered rescue (harness experiments 1 and 3: forced closure or an edit pulse
at the first repetition run) over the costlier earlier-path-change test (experiment 6). Caveats: one draw
per problem, 64 problems; runs of 3–4 copies can be legitimate repeated working; the dense onset and the
edited closure come from different trajectories after the split.

### Result 5: how often the loop trigger fires on healthy traces (no GPU; 2026-12-06)

`results_local/session2_v1/trigger_check.py` (output `trigger_check.json`). Trigger: inside thinking, the third
consecutive copy of a 20–800 character unit completes; earliest such point over all unit lengths. Proposed by
the harness v4 run as the trigger for a conditional repair.

- **Whitespace false alarms (fixed).** Deep indentation makes runs of 20+ spaces that the rule counted as loops:
  2 dense alarms and 10 of 35 edited alarms were whitespace only. Experiment 1 placed its cuts on such runs in 2
  traces (algebra/2551, algebra/1282). `12_forced_closure.py` and `13_x1_report.py` now skip whitespace-only
  units (both traces now cut on their real loop; still 58 of 64 traces have a run; local test passes). The new
  scripts are dataset `modelred-s4` version 2 and `pilot_kaggle.zip`. `09_grade.loop_at_end` is unchanged so
  loop rates stay comparable with sessions 1–2.
- **Dense:** fires on 58 of 64. None of the 3 dense traces that closed thinking by themselves fired (the other 5
  dense "correct" traces never closed; the grader found the answer inside the looping text, and all 5 fired).
  Zero of 3 gives a one-sided 95% upper bound of 63% on the false-alarm rate: healthy dense traffic is untested.
  In 6 of 58 the alarm fires on a run the model later leaves (>500 tokens before the final loop, or no final
  loop); all 6 are wrong anyway.
- **Edited:** fires on 29 of 64; 19 of 45 closed edited traces and 12 of the edit's 30 solves on dense-capped
  problems repeat before closing, median 4,346 tokens from alarm to `</think>`. A trigger-gated edit would
  therefore need several thousand tokens after the alarm on those problems; a 256-token pulse is a strong
  assumption.

### Result 6: the MLP neuron index is not arbitrary (no GPU; 2026-12-07)

`results_local/session2_v1/index_profile.py` (output `index_profile.json`). Permuting MLP neurons leaves the
function unchanged, so the index should carry no information in a model trained from scratch. It does:
- **Astra's edited columns are low-index:** 46/64 at layer 15 and 39/64 at layer 19 have index < 700, against 12.5
  expected (binomial p = 2e-19, 5e-13).
- **Weight norms rise with index; activation importance falls with index, in all 24 layers.** The weight-norm mask
  (`magnitude`, ||gate_j||·||up_j||·||down_j||) prunes 26–57% of indices < 700 versus 13–20% above; averaged over
  layers its pruned rate falls smoothly from 68% (indices 0–127) to 10% (3,456–3,583). The activation-based
  mask (`maxrank`) rises smoothly from 3% to 31%. A random mask is flat (20–23%).
- **Reading:** neurons look stored sorted by an importance measure (width pruning from a larger model, nested
  width training or release tooling; untested). The "index < 700" concentration in the weight-coupling screen
  and any overlap null that assumes uniform choice (64²/3,584 = 1.14 per layer) are therefore suspect: nulls
  must be index-matched. Magnitude pruning removes the low-index, activation-important neurons about twice as
  often. Harness v5 (`topics/weight-relationships-v5.txt`) asks what produced the ordering and plans CPU-only
  follow-ups.

### Result 7: Astra and CLC-sel are nearly the same edit (laptop CPU, weights only; 2026-12-07)

`results_local/weights/edit_compare.py` and `ordering.py` (outputs `*.json`), on checkpoints fetched with
`tools/fetch_checkpoints.py` (base and Astra hashes match the Kaggle manifest; CLC-sel at `094ec1d5`). Computed
before harness v5 set any thresholds; judge against them when its report arrives.
- **Same form:** both change only `down_proj` in layers 15 and 19, 64 columns each, and each change is exactly rank 1
  (second singular value ≈ 0.001 vs 1.4–1.7). CLC-sel's columns are also low-index: 47/64 and 48/64 below 700.
- **Same direction, mostly:** |cos(u_Astra, u_CLC-sel)| = 0.74 at layer 15 and 0.72 at layer 19 (random 1,024-d
  directions: ~0.03). Within each edit, layer 15 vs 19: 0.85 (Astra), 0.86 (CLC-sel).
- **Shared neurons:** 41/64 at layer 15 and 31/64 at layer 19, against 1.14 (uniform null) and 4.6 / 5.6 (null that
  keeps CLC-sel's count per 128-index block); 0 of 10,000 index-matched draws reach the observed overlap.
- **Alignment with u marks the neurons, partly by construction:** scoring each base `down_proj` column by
  |cos(u, w_j)|, one edit's direction finds the other edit's 64 neurons with AUC 0.86–0.92 (0.82–0.89 within
  128-index blocks); each edit's own direction gives 0.92–0.97. But Xu's CLC-sel selector multiplies the
  repeat-minus-first activation by the signed down-column alignment with u (harness v5, source S7), so its own AUC
  is built in, and the cross-edit AUC mostly follows from the two directions being similar. The independent
  agreement is the direction cosine; the overlap is largely its consequence. Not yet tested: overlap against a
  joint index × activity null, and the cosine against a null in the calibration residual basis (both need
  activations).
- **Harness v5 step-1 checks:** ≥ 99% leading singular-value energy per edited layer: passed (100%, both edits,
  both layers); no other tensor changed, so the one-direction model holds. Overlap above the index-matched 99th
  percentile: passed (0/10,000 draws reach it).
- **Ordering beyond MLP neurons:** MLP weight norms rise with neuron index mainly in layers 12–23 (Spearman +0.14 to
  +0.57; mixed sign in layers 0–8). Residual dimensions are ordered too: `down_proj` row norms rise with dimension
  index in all 24 layers (Spearman +0.35 to +0.75) and RMSNorm weights track it (|ρ| up to 0.57), but embedding
  column norms do not (ρ = 0.01). The per-head numbers in `ordering.json` are not usable (split by the wrong head
  count for fused q/k/v projections).

### Result 8: forced closure of dense traces, experiment 1 first job (Colab T4, graded on the laptop; 2026-12-07)

`dense:x1forced`: 1,184 draws (64 traces; cuts prompt/half/before/alarm/late, 4 draws each; 6 traces have no
loop, so 58 for the later cuts), C1 sampling, 2,048 answer tokens, 1.98M tokens in 1.24 h (443 tok/s, long
prefixes). Output and grades: `results_local/colab/20261207-0738/x1/` (report: `rep/x1/report.md`).
- **Pre-registered primary fails:** alarm cut gives 14.25 expected solves of set A's 30 (threshold 21);
  alarm − prompt on A = +0.08 per item, 95% interval [−0.04, 0.21]. `supports_answer_access: false`.
- **Flat across cuts:** all-64 expected solves 17.25 (prompt), 15.5, 16.5, 16.0, 16.5 (late). Draw accuracy
  27–28% at every cut, vs dense C1 12.5% and edit 51.6% on the same items. Thinking up to the loop adds
  nothing measurable over closing at the prompt.
- **The answer cap dominates:** 72% of draws hit 2,048 tokens (54% at prompt, 76–80% at the later cuts). Draws
  that stop on their own are right 86–93% of the time at the later cuts (54% at prompt). Sampled capped answers
  start over ("Let's analyze …") and re-derive with many "Wait," in the answer section, so forced closure here
  is a fresh solve under a 2,048-token budget, not a read-out of an answer already in the trace.
- By the edit's outcome (alarm cut): items the edit solved 52.8% (cap 55%), items it missed 5.6% (cap 94%).
- **Reading:** per the pre-registration this is "low recovery, inconclusive", and the cap is the main reason.
  Larger answer budgets would be needed to separate "answer not accessible" from "answer budget too small".
  The free-mode jobs also answer with 2,048 tokens after closure.

### Result 9: the ordering is already in Qwen3.5-0.8B-Base (laptop CPU, weights only; 2026-12-07)

Harness v5 step 2. `results_local/weights/base_compare.py` compares the release (Qwen/Qwen3.5-0.8B@2fc0636) with
Qwen/Qwen3.5-0.8B-Base@dc7cdfe, layer by layer (`base_compare.json`).
- **Same neurons, same places:** each release MLP neuron (gate row, up row, down column) has cosine 0.994–0.999
  with the same-index Base neuron (median 0.997, 10th percentile 0.994), and its best match among all 3,584 Base
  neurons is the same index in 100% of cases in every layer. The same holds for residual dimensions (cosine 0.997,
  100% same index). Post-training moved the MLP weights by 7–10% (‖ΔW‖/‖W‖: gate 0.07, up 0.09, down 0.09).
- **Same ordering:** index–norm Spearman is equal to the third decimal in all 24 layers (MLP product: release
  median +0.19, Base +0.19; L19 +0.493 vs +0.493; residual down-row norm median +0.63 in both; first/last 128-block
  product ratio 0.53–1.05, identical). Embedding column norms carry no order in either (ρ 0.011 / 0.006).
- **Reading:** of the three explanations (ordering from pretraining or earlier; re-sort after training; growth
  during post-training) only the first fits. Post-training neither created nor rearranged the order. It comes from
  pretraining or from how the network was built before it (initialization, or derivation from a larger model by
  importance-sorted truncation, which v5 step 3, 0.8B vs 2B shared ancestry, can test).
- For the edits: both Astra and CLC-sel inherit the order from Base, so the index-matched nulls (Result 7) are
  the right control and no post-training artefact needs separate treatment.

### Result 10: 0.8B-Base is not an importance-sorted cut of 2B-Base (laptop CPU, weights only; 2026-12-07)

Harness v5 step 3. `results_local/weights/ancestry.py` and `ancestry_null.py` compare Qwen3.5-0.8B-Base with
Qwen3.5-2B-Base@b1485b2 (same 24 layers, twice the width: hidden 2,048, MLP 6,144). `st_reader.py` reads the 4.5 GB
file without memory-mapping it (mapping fails on this laptop: "paging file is too small").
- **2B-Base has no index ordering:** index–norm ρ is 0.00 ± 0.03 in every layer for both MLP neurons and residual
  dimensions. The order in 0.8B is not inherited from 2B's indices.
- **Residual dims (embeddings, same 248,320-token vocabulary):** each 0.8B column is half predictable from all 2B
  columns (R² median 0.52, chance 0.008), but its single best 2B column has only |r| 0.25 (second best 0.10), 954
  of 1,024 best matches are distinct, and matched 2B dims follow no order (ρ 0.03; 50.6% fall below 1,024).
- **MLP neurons, through that residual map:** best-match cosine median 0.19 (0.17–0.24 by layer), 97–99% of
  matches distinct. Controls on six layers: the 2B layer 12 away gives 0.07–0.08 and 1,900–2,500 distinct, a random
  residual map gives 0.07–0.08 and 2,260–2,590 distinct. So the correspondence is real and layer-specific, but
  weak, and matched 2B indices have no relation to 0.8B indices (ρ 0.00, identity 0%, 58% below 3,584).
- **No importance selection:** if 0.8B kept 2B's most important neurons, its matches would sit in 2B's high-norm set.
  The share of matches in 2B's top 3,584 by gate·up·down norm product is 0.34–0.63 (chance 0.58), lowest in the
  late layers where 0.8B's ordering is strongest.
- **Reading:** 0.8B-Base is not a prefix, an order-preserving subset, or a norm-ranked selection of 2B-Base. The weak
  same-layer correspondence fits either convergent learning (same data, depth and a privileged residual basis) or a
  shared start erased by long pretraining; weights alone cannot separate them. The ordering arises in 0.8B's own
  pretraining or construction. The leading candidate is nested-width (prefix) training of 0.8B, which also fits the
  reported prefix concentration (first half of each MLP: perplexity 8.6 vs 60–91 for random halves); testing it
  needs forward passes (v5 step 6, prefix utility at widths 896/1792/2688), i.e. GPU or a newer local stack.

### Result 11: no weight trace of cohort growth (laptop CPU, weights only; 2026-12-08)

Harness v6 CPU step 3. `results_local/weights/cohort.py` (output `cohort.json`) asks whether 0.8B-Base's MLP was
grown in cohorts, which could also explain its index ordering (cohorts added at different times end up
different), on 0.8B-Base, the release (models/base) and 2B-Base (no index ordering, Result 10). Checked on synthetic
weights first: planted twins (with sign-flipped up/down) and planted blocks are found at their true positions.
- **Copy growth (split neurons stay twins):** joint similarity J = min(cos gate, |cos up|, sign(cos up)·cos down)
  per neuron pair. The largest J per layer beats a null that permutes up rows and down columns relative to gate rows
  in all 24 layers of every model (Westfall-Young familywise p = 0.001, the floor at 1,000 permutations; a stricter
  null that keeps each neuron's up/down pair together: p = 0.002, 16/24 layers in 0.8B, 19/24 in 2B). Max J is
  0.23–0.55 per layer in 0.8B (median 0.30; null median 0.12) and 0.21–0.48 in 2B (median 0.27; null 0.09).
  Near-duplicates are absent: 1 pair with J ≥ 0.5 in 0.8B (layer 23), none in 2B, none ≥ 0.8 anywhere. **The
  pre-registered criterion (familywise p < 0.05) is met, but it is met equally by 2B-Base**, so this null
  detects ordinary shared features of trained SwiGLU neurons, not copying. Reading: no evidence of copy growth;
  copies erased by long training (or growth without copying) stay possible.
- **Index pattern of the top 20 pairs per layer:** in 0.8B they sit at low indices (79% have both neurons in the
  first half vs 26% in 2B) and close together (21% within 64 indices vs 3% in 2B; chance 3.6% / 2.1%). No pair is
  a multiple of 512 or of n/2 apart. Down-norm ratio median 0.90 (2B 0.92): nothing like a split's shared norm.
- **Block assembly (neurons added in blocks of 512):** six layer-averaged profiles over a boundary b (local |cos|
  contrast of same-side vs straddling pairs, 64 neurons a side, for gate rows, up rows and down columns; step in
  mean log norm across b for the same three). At b = 512k vs 834 shifted boundary sets (32 ≤ |s| ≤ 448): max-T
  familywise p = 0.60 (0.8B-Base), 0.70 (release), 0.085 (2B-Base; gate contrast alone p = 0.02). No block
  structure. Exploratory periods 256, 896 and 1,024: nothing in 0.8B (smallest p 0.056, down contrast at 896).
  The highest profile peaks in 0.8B all fall in the first ~400 indices, where the ordering is steepest.
- **Exploratory follow-up** (`cohort_neighbors.py`, `cohort_neighbors.json`): mean |cos| of index neighbours
  (d = 1..8) vs partners 32+ indices away in the same region. 0.8B's first 256 neurons are more alike as a group
  (gate |cos| 0.055 vs 0.037 beyond 1,024), with a small extra neighbour effect inside that region (gate 1.17×,
  22/24 layers; up 1.07×; down 1.06×); a smooth trend within the region could produce it. Beyond index 256: none
  (1.00–1.01×, about half the layers). 2B-Base: none anywhere. A first, partner-1,024-away version showed 1.4–1.8×
  for the first 256, which was this region effect, not adjacency.
- **Release = base:** the twin numbers repeat in the release to the second decimal; its block test is null too.
- **Reading:** neither copy growth nor block assembly left a trace in the weights. The 0.8B index has one feature
  2B lacks beyond the norm order: its first few hundred neurons form a more mutually aligned group. That fits a
  sort (or nested-width training) that puts a distinct population first, and leaves "grown by learned growth" or
  "no growth" open. The prefix-utility and activity-key jobs (now on Colab, below) test the nested-width reading.

### Result 12: the prefix is mostly the high-activity neurons; an activity ranking beats it (Colab T4; 2026-12-08)

The prefix-utility job and the harness v6 additions (below), run on Colab (1.1 h). Held-out loss on the 500
documents (`10_nll_bytes.py`, fp32; dense 0.650 nats/byte, token perplexity 9.05); MLP neurons kept per layer at
width w, all others zeroed. Reports: `results_local/width_colab_20261208/` (report.md, summary.json,
activity_key.json, boundary.md).

| nats/byte (token ppl) | w = 896 | w = 1,792 | w = 2,688 |
|---|---|---|---|
| prefix (first w) | 1.136 (47) | 0.941 (24) | 0.786 (14) |
| act (top w by mean \|activation\|, 64 fresh docs) | 1.084 (39) | 0.878 (20) | 0.743 (12) |
| actm (random, matched to the prefix's activity deciles; 3 draws) | | 0.958 (0.947–0.977) | |
| random (3 draws) | 2.247 (2,138) | 1.443 (135) | 0.926 (23) |
| norm (top w by ‖gate‖·‖up‖·‖down‖) | 2.727 | 1.682 | 1.156 |
| suffix (last w) | 4.039 | 3.729 | 2.799 |

- **Prefix vs random, norm, suffix:** prefix − random −1.11 / −0.50 / −0.14 nats/byte (95% intervals within
  ±0.04), both domains. The top-weight-norm mask is worse than random at every width (+0.48 / +0.24 / +0.23; weight
  norm rises with index, Result 6) and the suffix is far worse. Registered verdict (rule fixed before the data):
  **nested-width** (prefix beats norm and every random draw at all widths). Harness v6 warned this rule is a
  performance pattern only; the addendum below is the sharper test. The blog's numbers do not reproduce in level
  (first half: token ppl 24 here vs 8.6 there; random halves 135 vs 60–91; other texts), only in direction.
- **Activity explains most of the prefix (registered addendum):** a mask ranked by measured activity beats the prefix
  at every width: act − prefix −0.052 / −0.063 / −0.042 (simultaneous 98.3% intervals; upper bounds −0.047 / −0.060 / −0.039). Random
  masks matched to the prefix's activity profile (they replace 39% of its neurons) come within +0.017 of it
  (interval +0.014 to +0.019), recovering 97% of the prefix's advantage over random at 1,792. Registered reading:
  **beyond-activity** (lower bound > +0.01), but the remainder is small and all in math prose (+0.053
  [+0.048, +0.058]; prose −0.001 [−0.004, +0.002]). Caveat: the activity key comes from fresh documents of the same
  two sources as the held-out set, so act is calibrated in-distribution and the index is not.
- **Index vs activity (`16_activity_key.py`, 64 documents, 12,423 tokens):** Spearman of index with mean
  |activation| median −0.52 per layer (−0.29 to −0.65), the same on prose and math (−0.46 each); the top half by
  activity overlaps the first half by 0.70 (chance 0.50). Export-sort check: 0/24 layers reach ρ ≤ −0.90, and act ≠
  prefix within ±0.01, so the index is not a sort by this activity key. Residual stream: mean |h| falls with
  dimension index too (ρ median −0.71 over the 24 block outputs; −0.57 to −0.79 for outputs 3–23, −0.30 after
  the last block, 0.02 for the embeddings).
- **Generation check (24 MATH level 1–2 problems, greedy, 384 tokens):** dense 12/24, half prefix 2/24 (loop at
  end 92%, cap 100%), half by activity 1/24 (loop 75%). Gaps dense − prefix +0.42 [+0.17, +0.63], dense − act
  +0.46 [+0.21, +0.71], prefix − act +0.04 [0.00, +0.13]. Half width breaks generation whichever half is kept;
  the loss ranking does not show up here.
- **Boundary screen at index 896:** variance pilot MDE 0.013 nats/byte (target ≤ 0.005), simulated power 0.29:
  underpowered by the fixed rule, screen skipped.
- **Reading:** the index is a noisy activity sort (ρ ≈ −0.5), and most of the prefix's value is that it holds the
  high-activity neurons. Nested-width training would make the first w neurons the best width-w subnetwork; here a
  data-ranked selection beats them at every width, which counts against strong nested training (weaker forms, or a
  sort by a different importance measure at construction, stay possible). The small math-only remainder is the one
  thing the activity profile does not explain. Generation at half width fails either way.

### Result 13: 0.8B-Base is a sorted unit subset of a 2B-shaped parent (laptop CPU, weights only; 2026-12-09)

Harness v7 CPU steps (`results_local/weights/heads.py`, `ancestry_heads.py`, `ancestry_map.py`, `ancestry_fit.py`,
`ancestry_units.py`;
JSON outputs next to them). Both models have the same head geometry (6 gated-attention layers with 8 query / 2 KV
heads of 256; 18 Gated DeltaNet layers with 16 heads of 128), so heads can be compared index by index.
- **No head-index order in 0.8B.** Spearman of head index vs per-head weight norms (q, k, v, z, a, b, out; query,
  gate, out in gated attention) and the scalars A_log and dt_bias, against 20,000 within-layer head shuffles:
  nothing survives familywise correction (smallest p_fw 0.12, attention out-norm ρ −0.31). 2B-Base gives the same
  numbers (A_log ρ −0.129 in both, same per-layer pattern), so these are shared head traits, not an order.
- **Heads and channels are the same ones in both models.** At the same layer and index, 0.8B and 2B-Base match on
  every head parameter whose shape agrees: DeltaNet conv kernels cosine 0.978 per channel (min layer 0.935; 6,144
  channels; shuffled channels −0.003), dt_bias r 0.989, A_log 0.977, per-head norm profiles 0.94–0.98 (best of 2,000
  random head orders 0.78–0.82), RMSNorm weights of q/k/DeltaNet heads 0.85–0.92 (other layers ≤ 0.13). Release vs
  0.8B-Base: 1.000 everywhere. The kernels are trained, far from their init (std 0.07–0.18 vs 0.29 for the uniform
  init; kurtosis 4–48 vs −1.2) and differ between the models by 25–45% of their norm, yet keep the same shape channel
  by channel. A shared random seed alone does not give that; a shared training history does. **0.8B-Base and
  2B-Base descend from one trained parent** (or one from the other), contrary to Result 10's "convergent learning"
  option.
- **Head projections match through the residual spaces.** With the embedding-fitted map (2,048 → 1,024, R² 0.52;
  singular values 0.23–2.14, not a scaled rotation), every 0.8B head projection row matches the mapped 2B row at the
  same index (median cosine: qkv 0.18, z 0.23, q 0.19, k 0.17, v 0.42, DeltaNet out 0.24, o_proj 0.36; shuffled 0.00;
  best of 512 other rows 0.10–0.28). A map fitted on the head projections of the even layers alone predicts the odd
  layers at the same index, and the reverse (held-out median cosine: qkv 0.42–0.43, z 0.47–0.48, DeltaNet out
  0.45–0.48, q 0.47, k 0.30, v 0.67, o 0.48; the same fit with rows shuffled before fitting: 0.00–0.04). One map
  ties the two residual spaces in every layer. It is channel-concentrated: the largest 2B channel holds a median 19%
  of each 0.8B channel's energy (90th percentile 0.51; chance 0.0005).
- **Residual channels and MLP neurons are the parent's units, reordered** (`ancestry_units.py`, map fitted on the
  head projections of all 24 layers; no MLP weights used in the fit). Residual: 1,011 of 1,024 0.8B channels pick
  distinct 2B channels; the matched 2B channel's mean down_proj row norm tracks the 0.8B channel's at ρ 0.946, and
  carries 0.8B's index order (ρ with 0.8B index 0.62; own 0.70) although 2B's own index is unordered (matched 2B
  index vs 0.8B index ρ 0.02). The first quarter of channels maps most cleanly (top-channel share 0.38, then 0.26,
  0.17, 0.16). MLP, per layer: joint gate/up/down similarity with the mapped 2B neurons, best match median 0.40
  (0.19–0.48 by layer) vs 0.08 for the 2B layer 12 away; 92% of 0.8B neurons beat that control's 99th percentile
  (41–53% in layers 0–2, 85–99% elsewhere); 3,518–3,583 of 3,584 matches are distinct. The matched 2B neurons repeat
  0.8B's index trend in norm product layer by layer (own vs matched ρ across layers: r 0.99, largest gap 0.11),
  while 2B's index means nothing (ρ 0.00). Low 0.8B indices match their parent best (index vs match quality ρ
  −0.35 median, −0.04 to −0.73). Which 2B neurons were kept: in layers 17–23 mostly 2B's low-norm half (only 23–30%
  of matches in its top half by norm product), in layers 3–8 more of the high-norm half (57–71%); in this family
  high activity goes with low norm (Result 12), so this fits an activity key and not a norm key.
- **Prose vs math activity ranks (Result 12 key, 32 documents per domain):** agree only 0.53 (median layer; 0.26–0.68,
  none ≥ 0.85), barely above each domain's agreement with the reversed index (0.46). In layers 18–23 the index
  predicts the prose ranking as well as the math sample does. The calibration sample is too small to test a corpus
  mismatch, and −0.52 understates the index-activity link: corrected for sampling noise it is at most about 0.63
  (median, if the domains share one true ranking).
- **Reading:** 0.8B-Base was cut from a trained model of 2B-Base's shape: every head kept whole and in place, and
  1,024 of 2,048 residual channels and 3,584 of 6,144 MLP neurons per layer kept and permuted into an activity-like
  order, then trained further (both models drifted: conv kernels differ by 25–45%, neuron matches are 0.40, not 1).
  This is width pruning that sorts by importance before cutting (Minitron; NVIDIA Model Optimizer sorts, SlimQwen,
  a Qwen-team paper, ranks hidden channels by mean |RMSNorm output|). It overturns Result 10's reading: 0.8B is not
  an order-preserving subset of 2B-Base, but it is a reordered subset of 2B-Base's units (or of the checkpoint
  2B-Base came from); Result 10's embedding-fitted map was too noisy to show it. Growth from 0.8B to 2B is excluded
  (2B has no order to inherit), and so are nested-width training or an initializer as the origin of the order: the
  order is a permutation of inherited units. Qwen3.5-4B and 9B form a second pair with shared depth and heads (32
  layers, 16 attention and 32 DeltaNet heads; hidden 2,560 vs 4,096, MLP 9,216 vs 12,288), so 4B is likely cut from
  a 9B-shaped parent the same way. Open: the key and data (the 2B activity of the kept vs dropped neurons answers
  it, with forward passes), and when the cut happened.

### Result 14: Qwen3.5-4B-Base is cut from a 9B-shaped parent the same way; the two pairs are unrelated (laptop CPU, weights only; 2026-12-09)

`results_local/weights/fetch_pair.py` read 1.07 GB of selected tensors from the Hugging Face checkpoints (4B-Base
@1001bb4d82, 9B-Base @68c46c4b34; HTTP range reads of the safetensors shards: every per-head tensor and RMSNorm
weight, the attention k/v projections, the full MLP of layer 26 and gate/up row blocks of 7 more layers) into
`models/base4b` and `models/base9b`. `pair_tests.py` runs the Result 13 tests with that tensor set on both pairs
(0.8B/2B as the calibration, layer 19 in place of 26); `lineage.py` compares DeltaNet conv kernels across all four
models. JSON outputs next to the scripts.
- **Same heads in 4B and 9B-Base, even closer than in the small pair.** DeltaNet conv kernels cosine 0.988 per
  channel at the same layer and index (min layer 0.951; 8,192 channels; shuffled 0.000; 0.8B/2B 0.978), dt_bias r
  0.995, A_log 0.992 (best of 2,000 random head orders 0.61–0.63), RMSNorm weights of DeltaNet/q/k heads 0.93–0.98,
  per-head norm profiles of in_proj_a/b and k/v 0.93–0.98 (other layers ≤ 0.14; k rows 0.42).
- **One residual map.** Fitted on the k/v and in_proj_a/b rows of half the layers (8,960 rows), it predicts the
  other half at the same index: median cosine 0.50–0.71 (rows shuffled before fitting: 0.00–0.23; the same tensor
  set gives 0.12–0.62 for 0.8B/2B). Channel-concentrated: top-channel share 0.17 (chance 0.0002).
- **A sorted unit subset again.** Residual: all 2,560 4B channels pick distinct 9B channels (top share 0.31; first
  quarter 0.48). Layer 26's down_proj row norm rises with the 4B channel index (ρ 0.89); the matched 9B channels
  carry the same trend (ρ 0.88; trait 4B vs matched 9B ρ 0.97) although 9B's own index is unordered (ρ −0.004).
  MLP layer 26: best joint match 0.28 vs 0.11 for a control with 9B's up rows and down columns shuffled; 63% of 4B
  neurons beat the control's 99th percentile; 9,204 of 9,216 matches are distinct; 4B's index trend in norm
  product (ρ 0.46) is reproduced by the matched 9B neurons (0.46) and absent from 9B's index (−0.005). Low 4B
  indices came from 9B's low-norm neurons (share of matches in 9B's top-norm half: 25% for 4B's first third of
  indices, 33%, 57% for the last; 0.8B/2B layer 19: 13%, 26%, 44%). Index vs MLP up-row norm: 4B ρ −0.02 to 0.56,
  rising to 0.49–0.56 in layers 21–30 (0.8B: 0.36–0.46 in layers 16–22); 9B −0.01 to 0.03 in all 8 layers read.
- **The two pairs are unrelated.** The q/k conv channels have one layout in all four models (16 key heads of 128).
  Across the pairs, every DeltaNet layer pair gives a best cosine of 0.028–0.033, the shuffled-channel null
  (0.024–0.033); within the pairs the diagonal is 0.93–0.998. 2B-Base is not a depth-and-width cut of the 4B/9B line.
- **Reading:** Result 13's prediction holds. Qwen3.5-4B-Base is a width cut of a trained 9B-shaped model: all heads
  kept in place, 2,560 of 4,096 residual channels and 9,216 of 12,288 MLP neurons kept and permuted into the same
  low-norm-first, activity-like order, then trained further. 9B-Base, like 2B-Base, keeps the parent's unordered
  units. One recipe at two sizes from two independent parents; the kept fractions differ (residual/MLP: 50%/58% for
  0.8B, 62.5%/75% for 4B).

### Result 15: the sort key, read on the parent side: activity, as harness v7 ranked first (laptop CPU; 2026-12-09)

`results_local/weights/qwen35_cpu.py` runs the Qwen3.5 text decoder on CPU one layer at a time (Qwen3-Next's
DeltaNet and gated attention code with Qwen3.5's separate projections; transformers 4.57 has no Qwen3.5 class).
Check: 0.8B-Base next-token loss on repo text 2.57 nats/token; flipped conv kernels 7.9, swapped attention
query/gate 11.1, RMSNorm weights read as plain scales 12.5, no RoPE 2.60 (6 attention layers, rotary on 64 of 256
dims). `key_screen_cpu.py` runs 2B-Base (fp32, 32 windows of 256 tokens per corpus, about 200 s each) and computes
six neuron keys and two residual-channel keys for every 2B unit; each 0.8B unit is matched to its 2B unit as in
Result 13 (88% of neurons matched above the control's 99th percentile). Keep AUC: does the key separate the 2B units
0.8B kept from the dropped ones (0.5 = no)? Order ρ: Spearman of the 0.8B index with its matched 2B unit's key.
Corpora: local only, code (the repo's Python files) and repo prose (its Markdown and reports).
- **Residual channels: mean |RMSNorm output|.** Keep AUC 0.972, order ρ −0.889 (code −0.890, repo prose −0.876).
  Mean |h| of the residual stream: 0.939, −0.863. This is the key SlimQwen uses.
- **MLP neurons: mean |post-SwiGLU|** (the input of down_proj), keep AUC 0.819 (median layer), order ρ −0.668;
  RMS 0.801 / −0.620; RMS × down norm 0.759 / −0.527; gate only 0.735 / −0.387; up only 0.638 / −0.401; max |a|
  0.623 / −0.257. By layer, mean |a| AUC 0.76–0.88 in layers 0–15 and 22–23, 0.64–0.70 in layers 16–21; order ρ
  −0.47 to −0.83. Mean |a| leads every other key in every corpus.
- **The parent predicts the index better than the child does.** 0.8B-Base's own activity on the same text: mean |a|
  vs index ρ −0.50 (median layer; Result 12's GPU figure on WikiText/MATH prose −0.52), residual −0.82; the
  matched 2B units: −0.67 and −0.89. The sort was made on a parent-like model, and 0.8B moved away from it in later
  training.
- **Corpus: not resolved.** Code and repo prose give the same answer (key agreement between the corpora: 2B mean |a|
  0.84 median layer, residual 0.95), so these two corpora cannot separate a prose, code or math calibration set.
- **Reading:** the cut ranked residual channels by mean |RMSNorm output| and MLP neurons by mean |post-SwiGLU
  activation| (harness v7's first-ranked keys), kept the top ones and stored them in descending order. Open: the
  calibration data (Result 16: a broad mixture), whether a gradient-weighted key does better
  (needs backward passes), and the same test on 9B for 4B (needs the full 9B weights, 19 GB).

### Result 16: the calibration data was a broad mixture, not one domain (laptop CPU; 2026-12-09)

The GPU key documents were rebuilt locally (`results_local/weights/width_docs_local.py` from the WikiText-103 test
parquet and MATH-500 test.jsonl, 1.2 MB from Hugging Face, same filters and order as `width_common.build_docs`).
**CPU forward check** (`validate_cpu_forward.py`): on those 64 documents the CPU pass of Qwen3.5-0.8B (the `dense` arm)
gives the GPU activity key exactly (same token counts 6,535 / 5,888; per-neuron mean |a| Pearson 1.00000 in every
layer, largest relative difference < 5e-5). `key_screen_cpu.py --halves` then scored 2B-Base on four corpora of 48
windows each (code, repo prose, WikiText prose, MATH solutions; each split into two random halves of 24), and
`key_screen_mix.py` scored mixtures.
- **Mean |post-SwiGLU| is the best MLP key in every corpus and every half** (6 keys compared); mean |RMSNorm output|
  the better residual key everywhere.
- **No single corpus wins** (pre-set rule: lead ≥ 0.05 over every other corpus in both halves). MLP order ρ: code
  −0.64, repo prose −0.64, MATH −0.60, WikiText −0.57; keep AUC 0.78–0.81. Halves agree within 0.012.
- **Mixtures win, and the gain is variety, not tokens.** The four-corpus mix of one half of each corpus (21.6k
  tokens) gives MLP keep AUC 0.842 and order ρ −0.714, the same in both halves (−0.716) and as the full mix (43k
  tokens, −0.715). Two-corpus mixes of the same size give −0.66 to −0.69 (AUC 0.81–0.84); single corpora −0.57 to
  −0.64; within one corpus, doubling the tokens changes ρ by about 0.01 at most. Residual channels gain less (four-corpus mix
  AUC 0.977, ρ −0.904; single corpora −0.87 to −0.90).
- **Reading:** the cut's calibration set was a broad mixture, as a pretraining-like sample would be, not prose, code
  or math alone; each domain added moves the 2B-side ranking closer to the stored order, and four domains do not
  reach the ceiling. Chinese, multilingual and chat text are untested. With Result 15: residual channels ranked by
  mean |RMSNorm output| and MLP neurons by mean |post-SwiGLU| over a mixed corpus, top units kept in descending
  order.

### Result 17: harness v8 steps 1–2: L2-over-documents activity is the better pruning key at 1,792 (laptop CPU; 2026-12-11)

`results_local/weights/v8_masks_cpu.py` (output `v8_masks_cpu.json`, `.md`) with the rule pre-registered in Harness v8.
Qwen3.5-0.8B (the `dense` arm); every layer keeps 1,792 of 3,584 MLP neurons, the others are zeroed, no recovery
training. Calibration: two document-disjoint halves of 6 windows of 256 tokens per domain (5.3k tokens each); the
code-only arm uses code windows up to the same budget. Evaluation: a separate set of 32 code, 30 repo-prose,
32 WikiText and 32 MATH windows (a repo file gives up to 3 windows and the bootstrap resamples files within each
domain; WikiText paragraphs and MATH solutions come after those used by `heldout_text.jsonl` and `width_docs.jsonl`).
Loss: nats per UTF-8 byte, mean of the four domains (dense 0.827). Gain = child-mixed loss − arm loss, averaged over
the two halves; intervals are simultaneous 95% (Bonferroni over the 4 superiority tests). 248 min on the laptop
(one restart; the run resumes from its saved documents, masks and losses).

| arm (all at 1,792) | loss A / B | gain vs child mixed | simultaneous 95% | verdict |
|---|---|---:|---|---|
| prefix (indices 0–1,791) | 1.089 | −0.039 | [−0.048, −0.031] | baseline |
| child mean \|a\|, mixed calibration (incumbent) | 1.051 / 1.049 | | | |
| child mean \|a\|, code-only calibration | 1.070 / 1.070 | −0.020 | [−0.025, −0.013] | not a substitute |
| child mean \|a\| × \|down column\| | 1.105 / 1.099 | −0.052 | [−0.056, −0.047] | keep incumbent |
| **child L2 over documents per position, then mean** | 1.024 / 1.023 | **+0.027** | [+0.024, +0.031] | **PROMOTE** |
| staged: 2,688, rescore, 1,792 | 1.047 / 1.046 | +0.004 | [+0.002, +0.006] | keep (below 0.02) |
| mapped 2B-Base mean \|a\| | 1.059 / 1.053 | −0.006 | [−0.011, −0.001] | keep incumbent |

- **The L2 key passes every condition**: +0.027 in both halves (0.0274, 0.0267) and in every domain (code +0.034,
  repo prose +0.020, WikiText +0.020, MATH +0.035; lowest simultaneous domain bound +0.013). It becomes the default
  MLP key for further 0.8B masks. Its mask shares 90% of kept neurons with mean |a|; at each position it takes the
  root-sum-square over the calibration documents, so a neuron that fires hard in a few documents counts for more.
- **The release's own sort key is not the loss-best key at this width.** Mean |a| predicts the index order best
  (Result 15), and the L2 key beats it by 0.027 nats/byte: where the order came from and how best to cut further are
  now separate questions.
- **Code-only calibration is no substitute**: +0.029 on code but −0.044 on WikiText and −0.053 on MATH (excess-loss
  upper bounds 0.057 and 0.070, rule ≤ 0.02).
- **× down-column norm is worse than the prefix** on average (1.102 vs 1.089) and worse than child mixed in
  every domain (−0.037 to −0.075).
- **Staged rescoring** changes 4% of the kept neurons and gains 0.004: real (interval excludes 0) but below the
  0.02 bar, so the direct cut stays.
- **Mapped parent activity loses** 0.006 (WikiText −0.025). Ambiguous matches copy the child's decision: 1,676–2,103
  of 3,584 neurons per layer in layers 0–2, 69–535 elsewhere. The child's own activity is enough; masks need no 2B.
- **Limits:** zero-shot masks, one width, 256-token windows; the L2 key was computed over 24 calibration windows at
  once and its ranking may move with that number. Harness v8 step 3 (GPU gradient key) should now be tested against
  the L2 key as the incumbent.

### Result 18: harness v8 step 3: the gradient key does not beat activity; the L2 key stays (laptop CPU; 2026-12-12)

`results_local/weights/v8_gradient_cpu.py` (output `v8_gradient_cpu.json`, `.md`). Key: mean over calibration tokens of
|a × ∂L/∂a| per post-SwiGLU neuron of the dense 0.8B, L the summed next-token loss, on the same mixed windows as
Result 17. The plan put this on a T4; it ran on the laptop in 41 min by backpropagating one layer at a time, with the
documents and per-arm losses saved by steps 1–2, so every comparison is paired. Rule fixed before the run: promote
only if the v8 loss rule passes against both child mean |a| and the L2 key (intervals Bonferroni over the two).
**Gradient check:** against central finite differences of the plain forward pass (all neurons of a layer, and its
strongest neuron, scaled by ±2%) in layers 0, 3, 12 and 23, the largest relative difference is 0.003.

| gradient mask at 1,792 vs | gain | simultaneous 95% | half A / B | MATH | gain ≥ 0.02 |
|---|---:|---|---|---:|---|
| child mean \|a\| (1.051 / 1.049) | −0.004 | [−0.009, +0.000] | −0.003 / −0.005 | −0.005 | ruled out |
| child L2 over documents (1.024 / 1.023) | −0.031 | [−0.035, −0.028] | −0.031 / −0.032 | −0.039 | ruled out |

- **Not promoted.** The gradient mask scores 1.054 / 1.055 nats/byte: level with mean |a| and 0.031 worse than the L2
  key, which it trails in all four domains (code −0.018, repo prose −0.013, WikiText −0.054, MATH −0.039).
- Against mean |a| the sign depends on the domain: code +0.016, repo prose +0.007, MATH −0.005, WikiText −0.035.
- It is a different mask: 85% of kept neurons shared with mean |a|, 83% with the L2 key, 64% with the prefix; halves
  A and B agree on 89%.
- A first-order score describes small changes to one neuron at a time, while this cut removes half of them at once.
  That may be why it does not help here; it was not tested.
- **Harness v8's plan is complete.** Default MLP key for further 0.8B masks: the L2 key of Result 17. Limits as there:
  zero-shot masks, one width, 256-token windows, 24 calibration windows per half.

### Prefix-utility job (prepared 2026-12-08; ran on Colab, Result 12)

Tests the nested-width reading of Results 9–10 with held-out loss (`10_nll_bytes.py`, fp32, the 500 documents of
`data/heldout_text.jsonl`). `14_width_masks.py` writes 18 MLP masks: at widths 896, 1792 and 2688, keep the first
(`prefix`), last (`suffix`), top-norm (`norm`, |gate row|·|up row|·|down column|) or 3 random (`rand`, seeds 11/22/33)
neurons in every layer. Arms `w_<family><width>[s<seed>]` (`run_arm.sh`, STEPS=nll) are built, scored and deleted;
18 queue jobs after experiment 1, about 0.15 T4-h each. `15_width_report.py` writes `results/width/report.md` with
paired per-document contrasts (95% bootstrap interval) and a reading fixed before the data:
- **nested-width:** prefix beats norm and random at all three widths (upper bound < 0);
- **sorted:** prefix beats random everywhere but not norm at ≥ 2 widths;
- **no-prefix:** prefix fails to beat random at some width (the blog's prefix concentration does not reproduce);
- **mixed:** otherwise.
Local checks: masks from the release weights; a real `w_norm896` build (slices equal the base, width 896, 26.3% of
text parameters removed); the arm flow with stub scripts; all four readings recovered from synthetic losses. The
norm mask sits inside the prefix at or below chance (0.27 / 0.45 / 0.71 vs 0.25 / 0.50 / 0.75), because MLP norms
rise with index in layers 12–23 (Result 7), so prefix vs norm separates "first neurons" from "large neurons".
Not run: a forward pass on a pruned arm (local transformers 4.57 cannot load Qwen3.5; compact arms of session 2
loaded fine in `10_nll_bytes.py` on Kaggle).

## Harness v8 (2026-12-09): what Results 13–16 settle and what to test next (accepted, 2 rounds)

`runs/research-2026-12-09T22-14-34-106Z-FA2Yd9/report.md` (topic `topics/weight-relationships-v8.txt`, commit c281bfb).
Drafted by Codex; Claude and Codex both voted ready.
- **Hypothesis:** the 0.8B index keeps the order of a width cut of a trained 2B-shaped parent; 9B → 4B is a second
  instance within the tensors read. Mean |post-SwiGLU| (MLP) and mean |RMSNorm output| (residual) on varied text are
  the best tested predictors. Not identified: the original score, corpus, number and timing of cuts, recovery budget,
  the 4B key.
- **For the pruning work:** further 0.8B MLP masks default to the child's own mixed-corpus mean |a| (it beat the
  prefix by 0.063 nats/byte at 1,792, calibrated on the test sources); the index prefix stays as the zero-calibration
  baseline and the mapped 2B activity as a challenger for this pair only. Results 9–12 keep their numbers and
  registered verdict, relabelled as prefix performance under an inherited cut order; the nested-width training
  reading is retired. A behavioural claim from a prefix mask needs a same-width alternative mask; forced closure
  needs no rerun.
- **Dissent:** a sensitivity score correlated with activity, possibly over several cuts, could give the same
  permutation, and the released 2B is only a proxy for the cut-time parent. No mask decision depends on cut timing or
  recovery tokens, so the attribution replay and further head-order tests are dropped; Chinese, multilingual and chat
  calibration only if those workloads enter evaluation; the 19 GB 9B download is deferred.
- **Plan.** Loss rule (at 1,792 neurons per layer; two document-disjoint calibration halves with equal token budgets;
  a common evaluation set of code, repo prose, WikiText and MATH, nats/byte averaged with equal domain weight):
  promote a challenger if its mean gain is ≥ 0.02 nats/byte, the paired 95% document-bootstrap interval excludes 0,
  both calibration halves give a positive gain and no domain loses > 0.02. (1) CPU, 2–4 h: prefix vs child code-only
  vs child mixed vs mapped-parent mixed activity, plus child mean |a| × down-column norm and L2-over-batch then mean;
  code-only calibration is accepted as a substitute if its simultaneous upper bound on excess loss is ≤ 0.02 in every
  domain. (2) CPU, 0.5–2 h: a staged cut (2,688, rescore, 1,792) vs the direct cut, judged by the same rule. Steps 1–2 done:
  Result 17 (the L2-over-documents key is promoted; code-only, staged and mapped-parent are not).
  (3) GPU, ≤ 2 T4-h: a gradient key mean |a × ∂L/∂a| on the child vs child mixed activity. Step 3 done on the CPU:
  Result 18 (not promoted).

## Harness v7 (2026-12-09): which key made the sort, and when (accepted, 1 round)

`runs/research-2026-12-08T23-23-54-826Z-6i9w3C/report.md` (topic `topics/weight-relationships-v7.txt`). Drafted by
Codex; Claude and Codex both voted ready.
- **Hypothesis:** 0.8B-Base had an activity-related order by Base release; mean |post-SwiGLU| is the first MLP key to
  test and mean |RMSNorm output| averaged over layers (SlimQwen's key) the first residual key. A score-based
  permutation at construction (on a wider parent, or at the final width) ranks first; weak nested-width training,
  an index-dependent initializer or learning rate, and an export-time permutation stay possible. rho -0.52 is no
  training clock. Strongest dissent: a late, function-preserving sort on a different key or corpus (image tokens are
  untested) needs no long recovery.
- **Sources:** SlimQwen (Qwen team, arXiv 2605.08738) ranks hidden channels by mean |RMSNorm output| on 1,024
  samples; NVIDIA Model Optimizer sorts before cutting (PR #361), Sheared-LLaMA keeps original order; Minitron's best
  aggregation varies by validation set. No Qwen card names a parent.
- **Plan:** CPU: prose-math rank agreement (done, Result 13: too noisy to decide); head and residual tests (done,
  Result 13). GPU (2.0 T4-h, after experiment 1): (3) key and corpus screen, 1.0 T4-h: prose, math, code and Chinese,
  32 windows each with discovery and confirmation halves; mean |a|, RMS, max, |a x grad|, |a| x down norm, gate-only
  and up-only, heads and residual channels; a winner needs a median lead >= 0.05 and a paired bootstrap bound > 0.
  (4) frozen-cut replay, 0.5 T4-h: virtually cut each MLP by mean |a| to 2,688 or 1,792 and rescore without
  training; downstream rank agreement near 0.52 means a cut alone can produce the observed rho. (5) code-key
  transfer, 0.5 T4-h: code-calibrated activity mask vs prefix at 1,792 on prose and math.
- **Not in the plan, from the review:** Sheared-LLaMA-1.3B pruned vs continued checkpoints would measure how much an
  activity rank survives 50B tokens; it runs on the laptop (Llama loads in transformers 4.57) but needs two
  downloads.

## Harness v6 (2026-12-08): origin of the ordering, review of the prefix-utility test (accepted, 2 rounds)

`runs/research-2026-12-08T10-22-26-313Z-lmRFjz/report.md` (topic `topics/weight-relationships-v6.txt`). Claude and
Codex both voted ready.
- **Built (2026-12-08), queued after the 18 width jobs, rules fixed in the scripts before any data:**
  `16_activity_key.py` (`w_key`: mean |post-SwiGLU|, RMS, RMS × down norm on 64 fresh documents; residual audit;
  weight-side export-sort check); `14_width_masks.py --families act,actm` (activation-ranked at 896/1,792/2,688;
  three activity-decile-matched masks at 1,792, with share of the prefix replaced and key imbalance);
  `17_boundary_screen.py` (`w_screen`: in-memory masks, background 0–703 + 1,088–1,663 per Claude's fix (a);
  24-document variance pilot with MDE and simulated power; 46-arm screen only if powered); a 24-problem greedy
  generation check (`g24`, preset `g384`, MATH levels 1–2 from math_test) on dense, `w_prefix1792`, `w_act1792`.
  `15_width_report.py` now resamples within domain, reports both domains, and adds the activity reading
  (near-identical / beyond-activity / activity-sufficient / inconclusive), ranked-mask equivalence with
  simultaneous intervals, the generation table and the boundary result. Fresh documents (`width_common.py`):
  WikiText-103 test paragraphs from 364 and MATH-500 solutions from 201 on (disjoint from the held-out set).
  Tested locally with a fake model and synthetic losses; not run on Qwen3.5 yet. Not built: the CPU steps, the
  residual-channel test and the sibling keys (later sessions).
- **Origin (open):** leading hypothesis is that construction put useful neurons early and long training followed
  (importance-sorted pruning or packing of a wider model, or a sort at the final width); the strongest rival is
  nested-width training, possibly after the same sort (DynaBERT sorts, then trains nested widths). Weights cannot
  date the sort; that needs an intermediate checkpoint or the recipe. Excluded by our data: post-training, and a
  prefix, order-preserving subset or norm-ranked cut of 2B-Base. Growth (Net2Net-style or appended units) is ranked
  lower: no positive cohort evidence (Result 11: no twins beyond what 2B-Base also has, no 512-blocks). Result 12
  weighs against strong nested-width training: an activity-ranked half beats the index prefix at every width, and
  the prefix's value is mostly its share of high-activity neurons (index–activity ρ ≈ −0.5).
- **Ran (2026-12-08 17:18–18:25 UTC, Result 12):** the 27 width jobs (18 width arms, `w_key`, `dense:g24`, the 6
  activity arms, `w_screen`) on a free Colab T4 in 1.1 h (estimate was 4.5 T4-h): `tools/colab/run_pilot.ps1 -From
  results_local/colab/20261207-0738/results_partial.zip -Only <ids>` (new `-Only` switch), output
  `results_local/colab/20261208-2243/results.zip` (reports copied to `results_local/width_colab_20261208/`). The
  queued Kaggle interactive session got `modelred-s4` v6 (`defer_jobs.txt`, Kaggle dataset only: `run_queue.py`
  puts those 27 jobs last) and then v7 (adds `results_colab2.zip` = the Colab results, so its restore step finds
  them and `run_arm.sh` skips the 27 jobs). Kaggle queue position stuck at 388 from 17:59 to 18:48 UTC; that
  session was lost when the laptop shut down.
- **Running (from 2026-12-08 23:08 UTC):** experiment 1 on Colab: `run_pilot.ps1 -From
  results_local/colab/20261208-2243/results.zip -Only 'dense:x1forced,dense_edit:x1free,dense:x1forcedlong,dense:x1free'`
  (~7 T4-h, more than one free VM's ~5 h: resume with `-From results_local/colab/20261209-0437/results_partial.zip`).
  A new Kaggle interactive session (T4 x2, internet on, `modelred-s4` v8 in the draft, whose `defer_jobs.txt` puts
  the three x1 jobs last) was requested with all code cells queued. The session was already starting when v8 was
  attached (mount error), so a new cell after the setup cell appends the three x1 job ids to `defer_jobs.txt`
  itself; Kaggle runs `dense_sham:c1` and the compact screens first. Keep that Chrome tab open; Quick Save at the
  end ("Always save output").
- **Update 2026-12-09 14:30 IST:** the laptop went down at ~06:42 IST and the Colab VM was lost with it. Last
  partial: `results_local/colab/20261209-0437/results_partial.zip` (dense x1forced complete; 239 dense_edit x1free
  rows in the `.part`). New T4 requests get HTTP 503 (free quota); `tools/colab/retry_pilot.ps1 -From <that zip>
  -Only '<same jobs>'` retries every 30 min. The Kaggle interactive session's state is unknown (Chrome extension not
  connected; the last batch version shows cancelled).
- **Update 2026-12-10 15:20 IST:** Colab gave a T4 at 04:34 (`results_local/colab/20261210-0434/`).
  `dense_edit:x1free` finished (232 graded draws: accuracy 0.40, cap hit 0.63, loop end 0.009; `results/x1/report.md`:
  on set A, expected solves 20.0 of 30 cutting before the loop alarm vs 18.0 at it, paired difference −0.07
  [−0.18, 0.05]). `dense:x1forced` (generation already complete) failed in grading: `run_arm.sh` grades every
  `gen/dense__*` file, and `dense__g384__gen24.jsonl` needs `data/gen24.jsonl`, absent on that VM; so
  `dense:x1forcedlong` and `dense:x1free` never started. Fixed (`run_arm.sh` builds `data/gen24.jsonl` before
  grading when a g24 file is present); the three jobs restarted from that run's `results.zip`.
- **Update 2026-12-11 02:45 IST:** after a laptop restart and more HTTP 503s, the retry loop got a T4 at 02:32
  (`results_local/colab/20261211-0232/`). `dense:x1forced` graded this time (the fix works); `dense:x1forcedlong`
  (est 1.5 h) and then `dense:x1free` (est 3 h) are running. Docker Desktop was down again by 02:14;
  `retry_pilot.ps1` now starts it before each try.
- **Update 2026-12-12 09:30 IST:** that run was lost on the 11th (last partial results 03:36; probably the laptop
  slept, as the keep-awake hold ends when the Claude session goes idle). Saved: `dense:x1forced` graded, 67 rows of `dense:x1forcedlong`,
  nothing of `dense:x1free`. Restarted from its `results_partial.zip` on a T4 at 08:49
  (`results_local/colab/20261212-0847/`). `run_pilot.ps1` now retries uploads (the 19.6 MB one timed out twice).
  Docker Desktop seems to stop when the terminal tab that started it is closed, so keep the retry tab open.
  Pace: 855 continuations averaging ~5,600 tokens finish in waves of ~64 per ~25 min, so `dense:x1forcedlong`
  takes about 5 h (not 1.5 h) and may need a second VM; `dense:x1free` follows.
- **Prefix test:** keep the registered readings, but report them as performance patterns: beating norm at three
  widths cannot identify nesting, and the 1/2 and 1/3 points have no known historical meaning. Keep norm and random.
- **Next-session additions (2.0 T4-h, freeze before viewing losses):** (1) a sort key: per-neuron mean |post-SwiGLU
  output| (and RMS, RMS × down norm) on 64 calibration documents, 0.6 h; an export sort by that key needs |ρ| ≥ 0.90
  and top-half overlap ≥ 0.85 in ≥ 20/24 layers (Claude: probably already fails, given the 3% vs 31% pruning
  gradient; mainly builds the key for step 2). (2) activation-ranked masks at all three widths plus three
  activity-decile-matched masks at 1,792 holding the prefix's counts, 0.9 h; matched − prefix lower bound > 0.01
  nats/byte = utility beyond activity. (3) a local jump at index 896 (64-unit flanks at cuts 768/896/1,024 on a
  fixed background, plus contiguous vs 39 random 448-subsets of 896–1,791 at width 1,344), gated on a CPU
  variance pilot; else a 24-prompt generation check (dense, half prefix, half activity; cap 384), 0.5 h.
- **CPU:** upgrade transformers for CPU forwards and the variance pilot; stream 0.8B/2B/4B/9B weight slices for
  index-profile recurrence across sizes; cohort tests for growth (gate/up neighbours, split down columns, 512-block
  similarity against shifted boundaries).
- **Further T4 (≤ 2.9 h):** sibling activity keys (2B/4B/9B); a residual-channel prefix test (512 of 1,024 channels
  through embeddings, norms and all reads/writes; Claude asks for a 768 arm against a floor effect); prefix vs
  activity-matched masks in layers 0–11 vs 12–23 only.
- **Edits:** low-index concentration shows shared location only. Enrichment null: index free, matched within layer
  on eligibility, dense activity, output contribution and alignment with the edit direction; overlap null also keeps
  index-band counts and the 64-unit budget; label-dependent selection by joint permutation of both selectors.

## Harness v5 (2026-12-07): origin of the ordering and a CPU-first plan (provisional at round limit)

`runs/research-2026-12-06T20-18-48-566Z-kmxAaB/report.md`. Codex voted ready, Claude revise.
- **Origin (open):** leading hypothesis is that the ordering already exists in Qwen3.5-0.8B-Base. SlimQwen (arXiv
  2605.08738; a Qwen-family pruning paper) ranks residual coordinates by mean |RMSNorm output| when cutting width,
  which fits the residual-dimension ordering in Result 7 but not the MLP axis. A blog (Divekar) reports perplexity
  8.6 for the first half of each 0.8B MLP versus 60–91 for random halves (prefix concentration), but 0/16 vs 5/16
  HumanEval. Fischetti (arXiv 2611.21432) reports eight low-variation neurons at 67.0% vs the LP edit's 67.4%.
- **Corrected nulls:** overlap within joint index × activity strata (expected Σ_b A_b C_b / N_b); pruning damage
  against masks with the same per-layer index histogram; coupling extremes against one random sign flip per residual
  principal axis applied to the whole receiver bank, rerunning the full search.
- **CPU plan (ranked):** 1 recover edits (done, Result 7); 2 date the ordering by matching 0.8B-Base to the release
  (flat Base with reordered rows → later rearrangement); 3 shared ancestry 0.8B→2B; 4 which statistic the index
  ranks (|ρ| ≥ 0.9 in ≥ 20 layers) and cross-fitted prediction of each edit's neurons (AP gain ≥ 0.02 beyond
  index/norm/activity); 5 delivery: can ≤ 64 disjoint columns reproduce each edit's signed scalar s(t) (held-out
  R² ≥ 0.90, closure log-odds error < 0.10 nat); 6 prefix utility at widths 896/1792/2688; 7 coupling pilot on 12
  pairs. GPU (≤ 5 T4-h): 96 pairs, partial Spearman ≥ 0.20, plus paired 256-token continuations.
- **Claude's open objection:** the mediated (lag-8) coupling predictor is never specified or costed, so the 96 pairs
  cannot be stratified on it yet; step 7 lacks pass/fail thresholds.

## Harness v4 (2026-12-06): plan for sessions 5–6 (provisional; Codex's round-2 draft failed a format check)

`runs/research-2026-12-06T09-42-13-174Z-G61Gg7/report-provisional.md`. Agreed points:
- **Sham gate first.** Re-draw dense/sham/Astra (fresh seed, 32k cap, up to 8 GPU-h) if the Astra − sham paired
  95% lower bound is below +12 solves on 64, or Astra wins fewer than 2/3 of discordant problems.
- **Pulse rule (both agents agreed).** A pulse or any conditional edit advances only if it beats every
  pre-registered dense-only policy (closure at alarm, dense free continuation, rollback-and-close if experiment 1
  favours it) by > 2 expected strict solves on all 64, each with a paired one-sided 95% lower bound > 0 (one shared
  whole-problem bootstrap), is non-inferior within 2 solves to sustained edit from the trigger, and costs fewer
  measured GPU-seconds including both vLLM re-prefills. With 2 draws an advantage of about 6 solves is needed.
- **Branches on experiment 1:** forced recovery ≥ 84/108 draws on the 27 eligible targets → closure is the
  default repair; first-copy cut ≥ 3 solves above alarm → test rollback; dense free beats closure by ≥ 6 on 58 →
  favour continued dense reasoning; fewer than 58/116 edited draws closed by 4,000 tokens → edited restart to
  closure or cap.
- **Session 6:** Astra vs CLC-sel comparison (overlap against the 64²/3,584 = 1.14 null, reciprocal swaps,
  push-matched disjoint supports; 5 GPU-h), across-pair coupling test (96 pairs, partial Spearman ≥ 0.20 with a
  clustered lower bound > 0, index-matched null for the senders below 700; 3 GPU-h), refit edit on the pruned
  mask (2 GPU-h).
- **Prefix-rebuild confound:** vLLM re-prefills the prefix under the edited weights; an HF fp16 residual hook on 8
  prefixes compares carried dense state with rebuilt state (flag > 0.25 nats and > 3× replay noise in closure vs
  repeat log odds). Unverified: the DeltaNet reference kernel on T4, vLLM 0.34 LoRA on Qwen3.5 hybrid layers.

## Fixes already made (in `pilot/` and the rebuilt `pilot_kaggle.zip`, not yet run on Kaggle)

- `08_generate.py`: streams through `llm.llm_engine.add_request/step` (checked against vLLM v0.34.0
  `vllm/v1/engine/llm_engine.py`), appends each finished draw to `<out>.jsonl.part`, prints progress with the
  cap-hit count every 20 draws, and resumes from the `.part` file. Same requests, order and seeds.
  Falls back to `llm.generate` if the engine API is missing. Tested with a fake vLLM (kill then resume gives
  exact rows and seeds).
- `run_arm.sh`: skips any step whose output exists (`STEPS` env selects c3 / facts / c1 / nll).
- `run_queue.py`: shared priority queue over both GPUs; starts a job only with ≥ 0.75 h left; **kills running
  job process groups at 11.2 h** so analysis and saving always happen. The kill (`os.killpg`) is untested on
  Linux.
- `kaggle_resume.ipynb`: restores `results/` and `data/` from `run1*.zip` or a previous version's Output
  (picks the newest script copy), pins vLLM 0.34.0, rebuilds dense references, runs the queue, then
  `11_analyze.py` and `results.zip`.

## Open items

0. Experiment 1 is ready (2026-12-06, not yet run): `12_forced_closure.py` + `13_x1_report.py`, first three
   jobs in `run_queue.py`. Session 3 never started (Kaggle bug: commits stuck in "Queued"), so sessions 3 and 4
   are one run, pushed with the Kaggle CLI (GPU T4, internet on) with datasets `modelred2` (session 2 results)
   and `modelred-s4` v2 (new scripts, whitespace fix). Live copies (2026-12-07): ModelReduction2 Version 5
   (queued since 2026-12-06 19:31) and ModelReduction3 Version 1 (same notebook and metadata, pushed
   2026-12-07 ~00:50 to escape the stuck queue). Versions 3 and 4 were cancelled in the web page. Kaggle allows
   2 batch GPU runs per account and queued runs count ("Maximum batch GPU session count of 2 reached"). If both
   copies start, cancel the later one (same run, ~11 h of quota each). The notebook uses every GPU it finds
   (two T4s or one) and stops early on a P100. Watch with `tools/kaggle_watch.ps1 [owner/kernel]`. Tested locally with a fake vLLM and tokenizer (kill + resume, seed pairing,
   grading, report); vLLM behaviour with long forced prefixes on T4 is untested.
   **Colab instead (2026-12-07 06:10):** both Kaggle copies were still "Queued" at 06:06, so the same run was
   started on a free Colab T4 (one GPU, about half the Kaggle throughput) with `tools/colab/run_pilot.ps1`
   (session run-06ab38, from session 2 results). vLLM 0.34.0 fp16 works there (smoke test: 1310 tok/s, 32
   thinking prompts). Partial results land every 20 min in `results_local/colab/20261207-0610/`; resume a cut
   session with `run_pilot.ps1 -From <that folder>/results_partial.zip`. If a Kaggle copy starts while Colab is
   running, cancel it (or point it at the Colab partial results) so the same jobs do not run twice.
   **Bug found by the first Colab job (fixed 2026-12-07 07:50):** `dense:x1forced` generated for 1.28 h and saved
   nothing ("1184 draws missing after generation"). vLLM 0.34's `LLMEngine.add_request` returns an internal id
   (the caller's id plus 8 random characters), but finished outputs carry the caller's id, so the streaming loops
   in `12_forced_closure.py` and `08_generate.py` matched no output. The fake vLLM used in the local tests had it
   the other way round. Both scripts now map the caller's id (and the returned one) and raise at the first
   finished output that matches neither; the fakes now behave like vLLM 0.34 (old code fails the tests, new code
   passes). The queue was killed and restarted on the same VM. The two queued Kaggle copies still use the old
   scripts (`modelred-s4` v2): if one starts, every generation job in it saves nothing, so cancel it.
   **Colab VM reclaimed ~09:50** (free tier, about 5 h after allocation) during `dense_edit:x1free`; new T4
   requests get HTTP 503 (quota). Last partial (09:41): `results_local/colab/20261207-0738/results_partial.zip`
   with dense x1forced complete and 71 finished dense_edit x1free requests in its `.part`. Resume with
   `run_pilot.ps1 -Session pilot -From results_local/colab/20261207-0738/results_partial.zip`; the new
   `dense:x1forcedlong` job (affda8b) runs after `dense_edit:x1free`.
   **Kaggle interactive instead (2026-12-07 ~10:40):** draft sessions start, only Save & Run All is stuck. The
   notebook now runs cell by cell (8f2daab); `modelred-s4` v3 holds the fixed scripts and `results_colab1/` (the
   Colab partial). Save with Save Version -> Advanced -> "Always save output" -> Quick Save, then pull with
   `python -m kaggle kernels output kumarpriyam123/modelreduction3 -p <dir>`.
1. Done: session 2 Output collected; dense/dense_edit C1 graded (Result 1 above).
   Session 3 queue (`run_queue.py` JOBS, prepared 2026-12-05): dense_sham C1 + loss; compact screen
   (c_maxrank, c_maxrank_edit: C3 on the 64-item subset with 1 draw, seeds equal dense C3 sample 0, plus
   facts and loss); then c_maxrank_edit and c_maxrank C1; then dense_sham C3 + facts; c_maxrank_sham screen
   as filler. `11_analyze.py` now drops duplicate draws (same arm, preset, item, seed), so screen draws and
   a later full C3 run can coexist.
2. Remaining Tier A work: c_maxrank, c_maxrank_edit, dense_sham, c_maxrank_sham, c_random11, v193k
   (C3 + facts + loss), then C1 for c_maxrank and c_maxrank_edit. Tier B arms not started. dense_sham C1 is
   the missing control for Result 1 (a random direction on the same columns should not repair loops).
3. Compute cost is the binding constraint: ~2.5 h per dense arm for C3 on one T4, and compact arms take
   ~4× longer (Result 3). A full compact C3 run (400 draws at a 32k cap) does not fit one session; use the
   resumable script across sessions, or cut compact C3 to fewer draws or a lower cap for screening.
4. Final analysis must merge `results_local/session1_pair1` with Kaggle outputs and rerun `11_analyze.py`.
   Also merge `results/x1/` and run `13_x1_report.py` (needs the C1 grades of dense and dense_edit).
5. These are pilot estimates on public dev data; the report's decision rules apply only to a separately
   sized, sealed confirmatory set.
