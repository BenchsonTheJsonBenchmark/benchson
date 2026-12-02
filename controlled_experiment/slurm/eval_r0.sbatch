#!/bin/bash
# R0 benchmark evaluation (EVALUATION ONLY: no training, the adapter directory is read-only input). Original Benchson protocol, `lm_eval --tasks benchson_tiers`, TEST split.
# Submit ONLY with explicit approval, from the transfer root that holds controlled_experiment/, lm_eval_tasks/, original_training/ and data_published/:
#     mkdir -p eval_logs && sbatch controlled_experiment/slurm/eval_r0.sbatch
# Preflight only (no model is loaded, no generation):
#     sbatch --time=00:20:00 --export=ALL,EVAL_PREFLIGHT_ONLY=1 controlled_experiment/slurm/eval_r0.sbatch
# Base-model control (same protocol, no adapter):
#     sbatch --export=ALL,EVAL_MODE=base controlled_experiment/slurm/eval_r0.sbatch
# Smoke (NOT comparable to June; N rows per task):  --export=ALL,EVAL_SMOKE_LIMIT=5
# Environment: EVAL_VENV (default ~/.venvs/benchson-eval, must hold lm_eval 0.4.10, torch, transformers, peft, jsonschema, deepdiff; installing it is a separate, approved step),
#              ADAPTER_DIR (default the R0 job 24563938 train_output), SNAPSHOT_DIR (optional override; default = the HF cache snapshot of the pinned revision, checked for completeness and refs/main, never downloaded).
#              PIN_REVISION=1 adds revision=<sha> to model_args if refs/main is absent (a documented deviation from June's 'main').
# Every attempt writes to a NEW run directory; nothing is deleted, resumed or overwritten. The time limit is a cautious bound: June's v2 evaluation took 2901 s on an A100 80GB.
#SBATCH --job-name=r0-eval
#SBATCH --account=4th-year-proj
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=eval_logs/r0-eval-%j.out
#SBATCH --open-mode=append

set -uo pipefail
umask 077
fail() { echo "R0 EVAL JOB ABORTED: $*" >&2; exit 10; }

[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
[[ "$SLURM_JOB_ID" =~ ^[1-9][0-9]*$ ]] || fail "invalid job id"
MODE="${EVAL_MODE:-r0}"
[[ "$MODE" =~ ^(r0|base)$ ]] || fail "EVAL_MODE must be r0 or base"
SMOKE="${EVAL_SMOKE_LIMIT:-}"
if [ -n "$SMOKE" ]; then [[ "$SMOKE" =~ ^[1-9][0-9]{0,2}$ ]] || fail "invalid EVAL_SMOKE_LIMIT"; fi
RUN_ID="eval-${MODE}-${SLURM_JOB_ID}-r${SLURM_RESTART_COUNT:-0}${SMOKE:+-smoke$SMOKE}"
ROOT="$SLURM_SUBMIT_DIR"
SCRIPTS="$ROOT/controlled_experiment/scripts"
ADAPTER_DIR="${ADAPTER_DIR:-$HOME/ibm-benchson/r0_runs/r0-24563938-r0/train_output}"
EVAL_VENV="${EVAL_VENV:-$HOME/.venvs/benchson-eval}"
OUT_BASE="$HOME/ibm-benchson/eval_runs"
[ -f "$SCRIPTS/run_eval_r0.py" ] && [ -f "$ROOT/lm_eval_tasks/utils.py" ] && [ -f "$ROOT/original_training/reference/results_v2.json" ] && [ -d "$ROOT/data_published" ] || fail "transfer root incomplete: $ROOT"
[ "$MODE" = "base" ] || [ -f "$ADAPTER_DIR/adapter_model.safetensors" ] || fail "adapter missing: $ADAPTER_DIR"
mkdir -p "$OUT_BASE" || fail "cannot create $OUT_BASE"
[ ! -e "$OUT_BASE/$RUN_ID" ] || fail "run directory already exists: $OUT_BASE/$RUN_ID"

# shellcheck disable=SC1091
source "$EVAL_VENV/bin/activate" || fail "cannot activate $EVAL_VENV"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_DATASETS_CACHE="$OUT_BASE/.datasets_cache_$RUN_ID"

echo "job $SLURM_JOB_ID run $RUN_ID mode $MODE on $(hostname) at $(date -Is)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv || echo "nvidia-smi failed"
python -c "import sys; print(sys.version)"
python -m pip freeze > "$OUT_BASE/pip-freeze-$RUN_ID.txt" 2>/dev/null || echo "pip freeze unavailable"

ARGS=(--mode "$MODE" --out-base "$OUT_BASE" --run-id "$RUN_ID" --repo "$ROOT")
[ "$MODE" = "r0" ] && ARGS+=(--adapter-dir "$ADAPTER_DIR")
[ -n "${SNAPSHOT_DIR:-}" ] && ARGS+=(--snapshot-dir "$SNAPSHOT_DIR")
[ "${PIN_REVISION:-0}" = "1" ] && ARGS+=(--pin-revision)
[ -n "$SMOKE" ] && ARGS+=(--smoke-limit "$SMOKE")
[ "${EVAL_PREFLIGHT_ONLY:-0}" = "1" ] && ARGS+=(--preflight-only)
# GPU memory/utilisation sample every 30 s (evidence for the resource estimate; written outside the run directory, which must not pre-exist)
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 30 > "$OUT_BASE/gpu-$RUN_ID.csv" 2>/dev/null &
MON=$!
python "$SCRIPTS/run_eval_r0.py" "${ARGS[@]}"
RC=$?
kill "$MON" 2>/dev/null
echo "finished with exit code $RC at $(date -Is)"
exit "$RC"
