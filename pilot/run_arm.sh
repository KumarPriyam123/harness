#!/usr/bin/env bash
# Build (if needed), verify, generate, grade and score one arm on one GPU, then optionally delete it.
#
#   bash run_arm.sh ARM_NAME GPU_ID [--keep]
#
# Resume-safe: every step whose output already exists is skipped, so a rerun after an interrupted session
# only does the missing work. Dense references (dense, dense_edit, dense_sham) are always kept because
# compact arms are verified against them. Settings come from env vars:
#   PILOT_WORK, PILOT_RESULTS      storage (see README)
#   STEPS (default "c3 facts nll") which outputs to produce: c3, facts, c1, nll (grading always runs),
#                                  x1forced, x1free (experiment 1: 12_forced_closure.py on the dense C1 traces),
#                                  x1forcedlong (forced answers that hit 2,048 tokens continue to 8,192)
#   X1_FREE_TOKENS (default 8192)  thinking budget of the x1free readout before closure is forced
#   C1 (default 0)                 1 = add the 64-item thinking-on (C1) set to STEPS
#   SAMPLES (default 2)            draws per math item under C3
#   MATH_DATA (default data/math_dev.jsonl), FACTS_DATA (default data/facts_dev.jsonl)
#   Width-test arms w_<prefix|suffix|norm|rand|act|actm><width>[s<seed>] keep that MLP mask (14_width_masks.py
#   writes it on first use; act/actm need the activity key); run them with STEPS=nll, plus g24 for the 24-prompt
#   greedy generation check (also on dense). Pseudo-arms: w_key (16_activity_key.py), w_screen
#   (17_boundary_screen.py); both use the dense model and write to results/width/.
#   DTYPE (default float16)        vLLM's FlashInfer norm needs fp16/bf16; T4 has no bf16. Same dtype for every arm
set -euo pipefail
ARM="$1"; GPU="$2"; KEEP="${3:-}"
export CUDA_VISIBLE_DEVICES="$GPU"
case "$ARM" in  # width-test pseudo-arms: one script each, no arm of their own
  w_key)    [ -f "${PILOT_RESULTS:-results}/width/activity_key.pt" ] || python 16_activity_key.py; exit 0 ;;
  w_screen) [ -f "${PILOT_RESULTS:-results}/width/boundary.json" ] || python 17_boundary_screen.py; exit 0 ;;
esac
R="${PILOT_RESULTS:-results}"; W="${PILOT_WORK:-work}"
M="$R/masks"
SAMPLES="${SAMPLES:-2}"; DTYPE="${DTYPE:-float16}"
MATH_DATA="${MATH_DATA:-data/math_dev.jsonl}"; FACTS_DATA="${FACTS_DATA:-data/facts_dev.jsonl}"
STEPS="${STEPS:-c3 facts nll}"
if [ "${C1:-0}" = "1" ]; then STEPS="$STEPS c1"; fi

case "$ARM" in
  dense)           FLAGS="";                                   REF="" ;;
  dense_edit)      FLAGS="--edit real";                        REF="" ;;
  dense_sham)      FLAGS="--edit sham";                        REF="" ;;
  c_maxrank)       FLAGS="--mask $M/maxrank.json";             REF="dense" ;;
  c_maxrank_edit)  FLAGS="--edit real --mask $M/maxrank.json"; REF="dense_edit" ;;
  c_maxrank_sham)  FLAGS="--edit sham --mask $M/maxrank.json"; REF="dense_sham" ;;
  c_select)        FLAGS="--mask $M/select.json";              REF="dense" ;;
  c_magnitude)     FLAGS="--mask $M/magnitude.json";           REF="dense" ;;
  c_random*)       FLAGS="--mask $M/random${ARM#c_random}.json";     REF="dense" ;;
  c_shuffled*)     FLAGS="--mask $M/shuffled${ARM#c_shuffled}.json"; REF="dense" ;;
  v193k)           FLAGS="--vocab-rows 193024";                REF="dense" ;;
  v64k)            FLAGS="--vocab-rows 64000";                 REF="dense" ;;
  w_*)             FLAGS="--mask $M/$ARM.json";                REF="" ;;  # width test (14_width_masks.py), STEPS=nll
  *) echo "unknown arm $ARM"; exit 1 ;;
esac

has() { [[ " $STEPS " == *" $1 "* ]]; }
gen() {  # gen PRESET DATA SAMPLES
  local out="$R/gen/${ARM}__$1__$(basename "$2" .jsonl).jsonl"
  if [ -f "$out" ]; then
    echo "skip $out (exists)"
  else
    python 08_generate.py --arm "$ARM" --data "$2" --preset "$1" --samples "$3" --dtype "$DTYPE"
  fi
}

ARM_DIR="$W/arms/$ARM"
G24="$R/gen/${ARM}__g384__gen24.jsonl"
if [[ "$ARM" == w_* ]]; then  # width-test arms only score loss (and g24): skip the build when that is done
  if [ -f "$R/nll/$ARM.json" ] && { ! has g24 || [ -f "$G24" ]; }; then echo "skip $ARM (done)"; exit 0; fi
  if [ ! -f "$M/$ARM.json" ]; then
    if [[ "$ARM" == w_act* ]]; then python 14_width_masks.py --families act,actm
    else python 14_width_masks.py --families prefix,suffix,norm,rand; fi
  fi
fi
if [ ! -f "$ARM_DIR/model.safetensors" ]; then
  python 06_build_arm.py --name "$ARM" $FLAGS
fi
if [ -n "$REF" ] && [ ! -f "$R/verify/$ARM.json" ]; then
  [ -f "$W/arms/$REF/model.safetensors" ] || { echo "build $REF first"; exit 1; }
  python 07_verify_arm.py --arm "$ARM" --reference "$REF"
fi
if has c3; then gen c3 "$MATH_DATA" "$SAMPLES"; fi
if has facts; then gen facts "$FACTS_DATA" 1; fi
if has c1; then gen c1 data/math_c1_subset.jsonl 1; fi
if has g24; then [ -f data/gen24.jsonl ] || python width_common.py gen24; gen g384 data/gen24.jsonl 1; fi
if has x1forced; then python 12_forced_closure.py --arm "$ARM" --mode forced --dtype "$DTYPE"; fi
if has x1forcedlong; then python 12_forced_closure.py --arm "$ARM" --mode forcedlong --dtype "$DTYPE"; fi
if has x1free; then
  python 12_forced_closure.py --arm "$ARM" --mode free --dtype "$DTYPE" --free-tokens "${X1_FREE_TOKENS:-8192}"
fi
if has nll && [ ! -f "$R/nll/$ARM.json" ]; then python 10_nll_bytes.py --arm "$ARM"; fi
if [[ "$ARM" == w_* ]]; then python 15_width_report.py > /dev/null || echo "width report not written"; fi
shopt -s nullglob
FILES=("$R"/gen/"$ARM"__*.jsonl)
# the grader reads each file's item set from data/: a g24 file from an earlier run needs data/gen24.jsonl here too
for f in "${FILES[@]}"; do
  if [[ "$f" == *__gen24.jsonl ]]; then [ -f data/gen24.jsonl ] || python width_common.py gen24; break; fi
done
if [ "${#FILES[@]}" -gt 0 ]; then python 09_grade.py "${FILES[@]}"; fi
X1FILES=("$R"/x1/gen/"$ARM"__x1*.jsonl)
if [ "${#X1FILES[@]}" -gt 0 ]; then
  python 09_grade.py --out-dir "$R/x1/graded" "${X1FILES[@]}"
  python 13_x1_report.py > /dev/null || echo "x1 report not written (C1 grades missing?)"
fi
case "$ARM" in dense|dense_edit|dense_sham) KEEP="--keep" ;; esac
if [ "$KEEP" != "--keep" ]; then rm -rf "$ARM_DIR"; echo "deleted $ARM_DIR"; fi
echo "done: $ARM [$STEPS]"
