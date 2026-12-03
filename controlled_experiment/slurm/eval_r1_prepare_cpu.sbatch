#!/bin/bash
# R1 EVALUATION, CPU PREFLIGHT (no GPU, no model loaded, no generation). Run it on a BGU CPU node with the evaluation environment (lm-eval 0.4.10). Submit with the CPU partition you used before:
#     mkdir -p eval_logs && sbatch --partition=<your CPU partition> controlled_experiment/slurm/eval_r1_prepare_cpu.sbatch
# Steps (each refuses to overwrite; the training run, the adapter, the R0 evaluation and the original data are only READ):
#   1. eval_r1_preflight.py identify   -> freezes the R1 final adapter (sha256 of every file), proves it is the final adapter of the completed full R1 job 25046669, and (when the R0 evaluation run is
#                                         present) that the planned lm-eval command equals R0's recorded command. Writes ~/ibm-benchson/eval_runs_r1/identity-r1-25046669.json (new file); on a retry an existing record is reused only if it matches exactly.
#   2. eval_r0_preflight.py prepare    -> R0's own preflight: published test files = manifest (3 x 150 rows), June results / task hashes / protocol / embedded prompt code, derived TEST-only task directory,
#                                         lm-eval 0.4.10 builds the 21 tasks with June's per-task document counts, tokenizer chat template = June's, adapter is plain LoRA, base snapshot complete (revision pinned, as R0).
#SBATCH --job-name=r1-eval-prep
#SBATCH --account=4th-year-proj
#SBATCH --qos=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=eval_logs/r1-eval-prep-%j.out
#SBATCH --open-mode=append

set -uo pipefail
umask 077
fail() { echo "R1 EVAL PREP ABORTED: $*" >&2; exit 10; }
[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
ROOT="$SLURM_SUBMIT_DIR"
SCRIPTS="$ROOT/controlled_experiment/scripts"
TRAIN_RUN_DIR="${TRAIN_RUN_DIR:-$HOME/ibm-benchson/r1_runs/r1-25046669-r0}"
ADAPTER_DIR="${ADAPTER_DIR:-$TRAIN_RUN_DIR/train_output}"
OUT_BASE="$HOME/ibm-benchson/eval_runs_r1"
IDENTITY_JSON="${IDENTITY_JSON:-$OUT_BASE/identity-r1-25046669.json}"
R0_EVAL_RUN="${R0_EVAL_RUN_DIR:-$HOME/ibm-benchson/eval_runs/eval-r0-25042347-r0}"
EVAL_VENV="${EVAL_VENV:-$HOME/.venvs/benchson-eval}"
PREP_DIR="$OUT_BASE/prep-r1-$SLURM_JOB_ID"
[ -f "$SCRIPTS/eval_r1_preflight.py" ] && [ -f "$SCRIPTS/eval_r0_preflight.py" ] && [ -f "$ROOT/lm_eval_tasks/utils.py" ] && [ -f "$ROOT/original_training/reference/results_v2.json" ] && [ -d "$ROOT/data_published" ] || fail "transfer root incomplete: $ROOT"
[ -f "$ADAPTER_DIR/adapter_model.safetensors" ] || fail "adapter missing: $ADAPTER_DIR"
[ -e "$IDENTITY_JSON" ] && echo "NOTE: identity record exists ($IDENTITY_JSON): it is reused only if it matches the current run exactly, otherwise the job aborts (never overwritten)"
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

R0_ARGS=()
[ -f "$R0_EVAL_RUN/command.json" ] && R0_ARGS=(--r0-eval-run-dir "$R0_EVAL_RUN") || echo "NOTE: R0 evaluation run not found at $R0_EVAL_RUN: command equivalence is then covered by the local tests only"
python "$SCRIPTS/eval_r1_preflight.py" identify --train-run-dir "$TRAIN_RUN_DIR" --adapter-dir "$ADAPTER_DIR" --out "$IDENTITY_JSON" ${R0_ARGS[@]+"${R0_ARGS[@]}"} || fail "adapter identity failed"
python "$SCRIPTS/eval_r0_preflight.py" prepare --out-dir "$PREP_DIR" --adapter-dir "$ADAPTER_DIR" --default-snapshot --pin-revision --load-tasks --require-runtime --repo "$ROOT" || fail "evaluation preflight failed"
echo "finished OK at $(date -Is)"
