# Pilot: shrink Qwen3.5-0.8B and test the released weight edit

These scripts run the text-only pilot that Claude Code and Codex agreed on in
`runs/research-2026-12-02T18-36-41-073Z-kt2hRq/report.md`. They train nothing. Each **arm** is one
checkpoint variant:

| Arm | What it is |
|---|---|
| `dense` | Original model (reference for every comparison) |
| `dense_edit` | Original + the released MIT/Astra edit (layers 15 and 19) |
| `dense_sham` | Original + a random-direction edit with the same columns and norm |
| `c_maxrank` | MLP width 3,584 → 2,816 in all 24 layers, keeping channels important for facts **or** reasoning |
| `c_maxrank_edit`, `c_maxrank_sham` | The same compact model with the real edit or the sham |
| `c_select` | Same width, dropping the most fact-specific channels (selective trade-off test) |
| `c_shuffled11` | `c_select` recomputed with shuffled task labels (control) |
| `c_magnitude` | Same width, plain weight-magnitude ranking |
| `c_random11/22/33` | Same width, random channels (controls) |
| `v193k` | Vocabulary trimmed to 193,024 rows: removes exactly as many weights as the MLP cut |
| `v64k` | Vocabulary trimmed to 64,000 rows (about 25% of the language model) |

Every pruned mask keeps the 128 channels the released edit changed (64 in each of layers 15 and 19).
Unprotected masks are also written (`*_unprot.json`) for the secondary analysis.

## What each script does

| Step | Script | GPU? | Output |
|---|---|---|---|
| 1 | `01_fetch.py` | no | base and edited checkpoints at pinned revisions |
| 2 | `02_extract_edit.py` | no | edited columns, rank-1 check, `results/edit_meta.json` |
| 3 | `03_build_data.py` | no | calibration, dev/test sets, held-out text, vocabulary corpus in `data/` |
| 4 | `04_score_channels.py` | yes (CPU works, slower) | per-channel activation scores |
| 5 | `05_make_masks.py` | no | `results/masks/*.json`, edit survival, overlaps |
| 6 | `06_build_arm.py` | no | `<work>/arms/<arm>/` checkpoint and `results/arms/<arm>.json` sizes |
| 7 | `07_verify_arm.py` | yes | logit-equivalence check (max difference ≤ 1e-3) |
| 8 | `08_generate.py` | yes (vLLM) | `results/gen/*.jsonl`, every draw with paired seeds |
| 9 | `09_grade.py` | no | `results/graded/*.jsonl` (correct, cap hit, loop at end, no final answer) |
| 10 | `10_nll_bytes.py` | yes | held-out loss per UTF-8 byte |
| 11 | `11_analyze.py` | no | `results/analysis.md` with paired intervals and pass/fail checks |
| 12 | `12_forced_closure.py` | yes (vLLM) | experiment 1: answers from cut points of the saved dense C1 traces, `results/x1/gen/` |
| 13 | `13_x1_report.py` | no | `results/x1/report.md` and `report.json` for experiment 1 |

`run_arm.sh ARM GPU` runs steps 6–10 and 9 for one arm, then deletes the arm's weights to save disk.
The three dense references are kept.

## Run on Kaggle

1. Zip the `pilot` folder and upload it as a Kaggle Dataset (for example `pilot-scripts`).
2. Create a notebook. Under Settings, choose **Accelerator: GPU T4 x2** and turn **Internet on**. Add
   your dataset as input.
3. Run these cells:

```python
import glob, os
src = os.path.dirname(glob.glob('/kaggle/input/**/01_fetch.py', recursive=True)[0])
!cp -r {src} /kaggle/working/pilot
%cd /kaggle/working/pilot
!pip install -q -U vllm math-verify
%env PILOT_WORK=/tmp/pilot
%env PILOT_RESULTS=/kaggle/working/results
%env DTYPE=float16
# Kaggle has libcuda.so only in /usr/local/nvidia/lib64; FlashInfer's JIT link needs it on LIBRARY_PATH.
os.environ['LIBRARY_PATH'] = '/usr/local/nvidia/lib64:' + os.environ.get('LIBRARY_PATH', '')
```

Tested on Kaggle (2026-12-04, vLLM 0.34.0, T4): float32 fails in vLLM because FlashInfer's `gemma_rmsnorm`
supports only fp16/bf16, and the T4 has no bf16, so generation runs in **float16** for every arm. Engine
start-up takes about 7 minutes the first time (Triton kernel compilation). The smoke test ran 8 problems at
about 270 tokens/s with 8 parallel sequences, averaging about 8,000 tokens per answer, with no cap hits.

```python
!python 01_fetch.py            # about 3.5 GB download
!python 02_extract_edit.py     # expect 64 columns in layers 15 and 19, 130,188 changed entries
!python 03_build_data.py --facts-dev 1000
!python 04_score_channels.py
!python 05_make_masks.py       # primary masks keep 64/64 edited channels per layer
```

4. **Smoke test before spending GPU hours.** Check that answers are readable (fp16 can overflow into
   garbage) and note `tokens_per_sec` in the `.info.json` file:

```python
!python 06_build_arm.py --name dense
!CUDA_VISIBLE_DEVICES=0 python 08_generate.py --arm dense --data data/math_dev.jsonl --preset c3 --samples 1 --limit 8 --dtype float16
!head -c 1500 /kaggle/working/results/gen/dense__c3__math_dev.jsonl
```

   If vLLM fails on the T4, try `--enforce-eager`. Use the same dtype for every arm, and delete the
   smoke-test files in `results/gen/` and `results/graded/` before the real run.

5. Build the other dense references, then run arms two at a time (one per GPU):

```python
!python 06_build_arm.py --name dense_edit --edit real
!python 06_build_arm.py --name dense_sham --edit sham
# Tier A: the core comparisons
!bash run_arm.sh dense 0          & bash run_arm.sh dense_edit 1     ; wait
!bash run_arm.sh dense_sham 0     & bash run_arm.sh c_maxrank 1      ; wait
!bash run_arm.sh c_maxrank_edit 0 & bash run_arm.sh c_maxrank_sham 1 ; wait
!bash run_arm.sh c_random11 0     & bash run_arm.sh v193k 1          ; wait
# Tier B: selectivity and extra controls
!bash run_arm.sh c_select 0       & bash run_arm.sh c_shuffled11 1   ; wait
!bash run_arm.sh c_random22 0     & bash run_arm.sh c_random33 1     ; wait
!bash run_arm.sh c_magnitude 0    & bash run_arm.sh v64k 1           ; wait
!python 11_analyze.py
```

   Set `%env C1=1` before a pair to also run the 64-item thinking-on (C1) set for those arms. Do this at
   least for `dense`, `dense_edit`, `c_maxrank` and `c_maxrank_edit`.

   **Unattended resume (recommended after the first session):** `kaggle_resume.ipynb` restores `results/`
   and `data/` from the previous session's `results.zip` (the version's Output, downloaded with Download
   All) or `run1.zip`, rebuilds the dense references and runs the jobs in `run_queue.py` (`JOBS`, priority
   order) on both GPUs. Jobs still running at 11.2 h are stopped so `11_analyze.py` always runs before
   Kaggle's 12 h limit. `08_generate.py` saves every finished answer at once (`*.jsonl.part`) and resumes
   from it, and `run_arm.sh` skips outputs that already exist, so each session only does what is left.
   Upload `pilot_kaggle.zip` and the previous `results.zip` together as a new version of the scripts
   dataset, import the notebook with File → Import Notebook, choose GPU T4 x2 and Internet on, then
   Save Version → Save & Run All. A timed-out commit still keeps `/kaggle/working` (session 2).

   **Experiment 1 (session 4, first in `JOBS`).** Needs `results/gen/dense__c1__math_c1_subset.jsonl` from an
   earlier session (restored from `results.zip`). Each dense thinking-on trace is cut at five points relative
   to its first repetition run (a 20–800 character unit repeated ≥3 times): `prompt` (no thinking), `half`
   (halfway to the run), `before` (run start: loop removed), `alarm` (end of the third copy, the earliest a
   repetition-count alarm can fire) and `late` (1,024 tokens after the alarm). Readouts: `forced` closes
   thinking at the cut and answers (4 draws per cut, 2,048 answer tokens; job `dense:x1forced`); `free` keeps
   thinking for up to 8,192 tokens and forces closure only if needed (2 draws at `before` and `alarm`; jobs
   `dense:x1free` and `dense_edit:x1free`, paired by seed, so the second one switches the edit on at the cut).
   Outputs go to `results/x1/` (graded with `09_grade.py --out-dir`), outside `results/graded`, so
   `11_analyze.py` is unchanged. In the session 2 traces 58 of 64 have a repetition run (56 allow `late`);
   3 of the 30 target problems (dense capped, edit solved) have none, so at most 27 of 30 can count at
   `alarm`. Pre-registered: ≥21 of 30 expected solves at `alarm` and a paired interval above `prompt`
   supports answer access on failing traces. Estimated 4 GPU-hours (about 3.8 h on two T4s).

6. Use **Save Version → Save & Run All** for long runs. Kaggle stops a session after 12 hours, and
   `/kaggle/working/results` is the only folder kept. To continue in a new session, add the previous
   version's output as input and copy `results/` back before running more arms.

### Compute budget (estimate)

The replication's C3 outputs average about 9,000 tokens. With `SAMPLES=2` on 200 math items, one arm
generates about 3.6 million tokens. On one T4 in float16 this is roughly 1–1.5 hours plus about 15 minutes
of engine start-up (two vLLM starts per arm). Tier A is 8 arms (4 pairs, about 5–7 hours on two GPUs),
Tier B 6 arms. Check Kaggle's quota meter for the weekly GPU hours left.

Facts, held-out loss and verification add a few minutes per arm.

## Reading the results

`results/analysis.md` reports, for every arm, accuracy over **all** attempts, cap-hit, loop-at-end and
no-final-answer rates, and mean tokens. It then checks the pre-registered rules from the report:

- **Preservation:** compact minus dense, lower bound above −3 points in math and facts (Bonferroni), at
  least 5% fewer stored bytes, held-out loss-per-byte ratio upper bound below 1.05.
- **Edit:** at least +3 points over the same model without the edit, with lower bounds above 0 against
  both the unedited model and the sham. "HARM" means the upper bound is below 0.
- **Interaction:** (compact edited − compact) − (dense edited − dense).
- **Selective trade-off:** facts drop by more than 5 points while math stays within 3 points, and the gap
  exceeds the random-mask gap.

These are **pilot estimates on public dev data**. The report says the decision rules apply only to a
separately sized, sealed confirmatory set of newly written items. To run that, put new JSONL files in
`data/` with the same fields (`id, domain, grader, prompt, answer`) and set `MATH_DATA` / `FACTS_DATA`.

### Known limitations

- MATH-500 and PopQA are public, so the model may have seen them in training.
- Calibration pairs fact and reasoning prompts by prompt length only; topic and answer format differ.
- For vocabulary-trimmed arms, loss per byte drops slightly because removed tokens no longer take
  probability mass. Compare their task accuracy, not only the loss.
- The analysis treats random-mask controls as independent of the selective mask; with three seeds,
  that control is weak.
- Instruction following is not built in. Optional: `pip install "lm-eval[ifeval]"`, then
  `lm_eval --model vllm --model_args pretrained=$PILOT_WORK/arms/ARM,dtype=float16 --tasks ifeval --apply_chat_template`.

## Local tests (no GPU)

`tests/make_tiny.py` builds a tiny random Qwen3.5 model with the real tokenizer and a fake edit.
`tests/fake_generations.py` writes synthetic outputs. Together they exercise steps 2, 4–7 and 9–11 on
CPU. vLLM generation (step 8) and data download (steps 1 and 3) are only exercised on Kaggle.

```bash
export PILOT_WORK=/tmp/tw PILOT_RESULTS=/tmp/tr
python tests/make_tiny.py --tokenizer-dir <folder with Qwen3.5-0.8B tokenizer.json, tokenizer_config.json, chat_template.jinja, config.json>
python 02_extract_edit.py
python 04_score_channels.py --calibration data_tiny/calibration.jsonl
python 05_make_masks.py --width 72
```
