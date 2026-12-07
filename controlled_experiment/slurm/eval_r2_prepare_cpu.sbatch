#!/bin/bash
# R2 EVALUATION, CPU PREFLIGHT (no GPU, no model loaded, no generation). Run it on a BGU CPU node AFTER the full R2 training job 25101417 has finished. Submit with the CPU partition you used before:
#     mkdir -p eval_logs && sbatch --partition=<your CPU partition> controlled_experiment/slurm/eval_r2_prepare_cpu.sbatch
# Steps (each refuses to overwrite; the training run, the adapter, the R0 evaluation and the original data are only READ):
#   1. eval_r2_preflight.py identify -> proves the adapter is the final adapter of the clean COMPLETED full R2 job 25101417 (all training checks passing, checksums equal, 6250/695 rows, 1173 steps, aLoRA tokens
#                                       [100264, 78191, 100265], equal to the best checkpoint when present), differs from R0's, and the planned lm-eval command equals R0's recorded one. Writes
#                                       ~/ibm-benchson/eval_runs_r2/identity-r2-25101417.json (new file; a retry reuses it only if it matches exactly).
#   2. eval_r2_preflight.py prepare  -> R0's own evaluation preflight (published test files, June results / task hashes / protocol / embedded prompt code, derived TEST-only task directory, lm-eval 0.4.10
#                                       builds the 21 tasks, chat template = June's, base snapshot complete, revision pinned) with R0's adapter guard replaced in memory by the aLoRA-aware one.
#SBATCH --job-name=r2-eval-prep
#SBATCH --account=4th-year-proj
#SBATCH --qos=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=eval_logs/r2-eval-prep-%j.out
#SBATCH --open-mode=append

set -uo pipefail
umask 077
fail() { echo "R2 EVAL PREP ABORTED: $*" >&2; exit 10; }
[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
ROOT="$SLURM_SUBMIT_DIR"
SCRIPTS="$ROOT/controlled_experiment/scripts"
TRAIN_RUN_DIR="${TRAIN_RUN_DIR:-$HOME/ibm-benchson/r2_runs/r2-25101417-r0}"
ADAPTER_DIR="${ADAPTER_DIR:-$TRAIN_RUN_DIR/train_output}"
OUT_BASE="$HOME/ibm-benchson/eval_runs_r2"
IDENTITY_JSON="${IDENTITY_JSON:-$OUT_BASE/identity-r2-25101417.json}"
R0_EVAL_RUN="${R0_EVAL_RUN_DIR:-$HOME/ibm-benchson/eval_runs/eval-r0-25042347-r0}"
EVAL_VENV="${EVAL_VENV:-$HOME/.venvs/benchson-eval}"
PREP_DIR="$OUT_BASE/prep-r2-$SLURM_JOB_ID"
for f in eval_r2_preflight.py eval_r2_plan.py run_eval_r2.py r2_lm_eval_entry.py r2_retro_verify.py eval_r0_preflight.py; do [ -f "$SCRIPTS/$f" ] || fail "transfer root incomplete: $SCRIPTS/$f"; done
[ -f "$ROOT/lm_eval_tasks/utils.py" ] && [ -f "$ROOT/original_training/reference/results_v2.json" ] && [ -d "$ROOT/data_published" ] || fail "transfer root incomplete: $ROOT"
[ -f "$ADAPTER_DIR/adapter_model.safetensors" ] || fail "adapter missing (is the full R2 training finished?): $ADAPTER_DIR"
[ -e "$IDENTITY_JSON" ] && echo "NOTE: identity record exists ($IDENTITY_JSON): reused only if it matches the current run exactly, otherwise the job aborts (never overwritten)"
[ ! -e "$PREP_DIR" ] || fail "prep directory already exists: $PREP_DIR"
mkdir -p "$OUT_BASE" || fail "cannot create $OUT_BASE"
# shellcheck disable=SC1091
source "$EVAL_VENV/bin/activate" || fail "cannot activate $EVAL_VENV"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_DATASETS_CACHE="$OUT_BASE/.datasets_cache_prep_$SLURM_JOB_ID"
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is)"
echo "train run: $TRAIN_RUN_DIR ; adapter: $ADAPTER_DIR"

RETRO_ARGS=()
if [ -n "${R2_RETRO_RECORD:-}" ]; then
  # run 25101417 only: its status.json is FAILED_VERIFICATION (historical R2T05 clause). It is accepted ONLY with a retrospective verification record, which is rechecked independently here (full re-classification
  # of the frozen inputs with the pinned tokenizer) and again by the evaluation gate. Without the variable the run is refused as before.
  [ -f "$R2_RETRO_RECORD" ] || fail "R2_RETRO_RECORD does not exist: $R2_RETRO_RECORD"
  python "$SCRIPTS/r2_retro_verify.py" recheck --record "$R2_RETRO_RECORD" --run-dir "$TRAIN_RUN_DIR" --adapter-dir "$ADAPTER_DIR" --inputs-dir "${R1_INPUTS_DIR:-$HOME/ibm-benchson/r1_inputs_v1}" --cpu-check-summary "${R2_CPU_CHECK_SUMMARY:-$HOME/ibm-benchson/r2_cpu_check/25099573/summary.json}" || fail "the retrospective verification record does not recheck"
  RETRO_ARGS=(--retro-record "$R2_RETRO_RECORD")
fi
R0_ARGS=()
[ -f "$R0_EVAL_RUN/command.json" ] && R0_ARGS=(--r0-eval-run-dir "$R0_EVAL_RUN") || echo "NOTE: R0 evaluation run not found at $R0_EVAL_RUN: command equivalence is then covered by the local tests only"
python "$SCRIPTS/eval_r2_preflight.py" identify --train-run-dir "$TRAIN_RUN_DIR" --adapter-dir "$ADAPTER_DIR" --out "$IDENTITY_JSON" ${R0_ARGS[@]+"${R0_ARGS[@]}"} ${RETRO_ARGS[@]+"${RETRO_ARGS[@]}"} || fail "adapter identity failed"
python "$SCRIPTS/eval_r2_preflight.py" prepare --out-dir "$PREP_DIR" --adapter-dir "$ADAPTER_DIR" --default-snapshot --pin-revision --load-tasks --require-runtime --repo "$ROOT" || fail "evaluation preflight failed"
echo "finished OK at $(date -Is)"
