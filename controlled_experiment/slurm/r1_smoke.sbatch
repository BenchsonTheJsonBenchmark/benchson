#!/bin/bash
# R1 BOUNDED GPU SMOKE (one RTX PRO 6000, about 27 real optimizer steps). An engineering check, NOT a result: never mix its outputs with R0 / R1 results.
# It runs the SAME protocol as the full R1 run (original train_lora.py unmodified, corrected ZeroSafeTrainer via R1Trainer, adamw_torch, 3 epochs, batch 2 x 8, LR 2e-4, max length 2048) on the
# 160-row smoke file made by `r1_smoke.py prepare-smoke`; the bound is the FILE SIZE, there is no step/epoch/LR override (see r1_smoke.py). The full 1173-step run cannot start from here.
# Submit ONLY with explicit approval, after the GPU preflight passed, from the transfer root (~/ibm-benchson/r1_root):
#     mkdir -p r1_logs && sbatch controlled_experiment/slurm/r1_smoke.sbatch
# Cheap pre-check of the smoke inputs on the GPU node (trains nothing):
#     sbatch --time=00:15:00 --export=ALL,R1_PREFLIGHT_ONLY=1 controlled_experiment/slurm/r1_smoke.sbatch
# Inputs: $R1_SMOKE_INPUTS_DIR (default ~/ibm-benchson/r1_smoke_inputs_v1) and its parent $R1_INPUTS_DIR (default ~/ibm-benchson/r1_inputs_v1).
# Outputs: ~/ibm-benchson/r1_smoke_runs/r1smoke-<job>-r<attempt>/ ONLY (never r1_runs, never R0 directories). Nothing is deleted, resumed or overwritten; every attempt is a NEW directory.
#SBATCH --job-name=r1-gpu-smoke
#SBATCH --account=4th-year-proj
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=r1_logs/r1-smoke-%j.out
#SBATCH --open-mode=append

set -uo pipefail
umask 077
fail() { echo "R1 SMOKE JOB ABORTED: $*" >&2; exit 10; }

[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
[[ "$SLURM_JOB_ID" =~ ^[1-9][0-9]*$ ]] || fail "invalid job id"
ATTEMPT="${SLURM_RESTART_COUNT:-0}"
[[ "$ATTEMPT" =~ ^(0|[1-9][0-9]{0,5})$ ]] || fail "invalid restart count"
RUN_ID="r1smoke-${SLURM_JOB_ID}-r${ATTEMPT}"
ROOT="$SLURM_SUBMIT_DIR"
SCRIPTS="$ROOT/controlled_experiment/scripts"
INPUTS="${R1_INPUTS_DIR:-$HOME/ibm-benchson/r1_inputs_v1}"                      # the FULL inputs the smoke rows were taken from (read only)
SMOKE_INPUTS="${R1_SMOKE_INPUTS_DIR:-$HOME/ibm-benchson/r1_smoke_inputs_v1}"
[ -f "$SCRIPTS/run_r1.py" ] && [ -f "$SCRIPTS/r1_smoke.py" ] && [ -f "$ROOT/original_training/scripts/train_lora.py" ] || fail "transfer root incomplete: $ROOT"
[ -f "$INPUTS/r1_manifest.json" ] || fail "prepared R1 inputs not found in $INPUTS (set R1_INPUTS_DIR)"
[ -f "$SMOKE_INPUTS/r1_manifest.json" ] && ls "$SMOKE_INPUTS"/r1_smoke_*.jsonl >/dev/null 2>&1 || fail "smoke inputs not found in $SMOKE_INPUTS (run r1_smoke.py prepare-smoke on a CPU node first)"

OUT_BASE="$HOME/ibm-benchson/r1_smoke_runs"
PRE_BASE="$HOME/ibm-benchson/r1_preflight_runs"
if [ "${R1_PREFLIGHT_ONLY:-0}" = "1" ]; then
    mkdir -p "$PRE_BASE" || fail "cannot create $PRE_BASE"
    REC_BASE="$PRE_BASE"
else
    REC_BASE="$OUT_BASE"
    mkdir -p "$OUT_BASE" || fail "cannot create $OUT_BASE"
    [ ! -e "$OUT_BASE/$RUN_ID" ] || fail "run directory already exists: $OUT_BASE/$RUN_ID"
fi

# shellcheck disable=SC1091
source "$HOME/.venvs/benchson-train/bin/activate" || fail "cannot activate the benchson-train environment"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_DATASETS_CACHE="$REC_BASE/.datasets_cache_$RUN_ID"

echo "job $SLURM_JOB_ID attempt $ATTEMPT run $RUN_ID on $(hostname) at $(date -Is)"
echo "smoke inputs: $SMOKE_INPUTS ; parent inputs: $INPUTS"; sha256sum "$SMOKE_INPUTS/r1_manifest.json" "$INPUTS/r1_manifest.json"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv || echo "nvidia-smi failed"
python -c "import sys; print(sys.version)"
python -m pip freeze > "$REC_BASE/pip-freeze-$RUN_ID.txt" 2>/dev/null || echo "pip freeze unavailable"

if [ "${R1_PREFLIGHT_ONLY:-0}" = "1" ]; then
    python "$SCRIPTS/r1_preflight.py" check --mode smoke --inputs-dir "$SMOKE_INPUTS" --parent-inputs-dir "$INPUTS" --gpu --json "$PRE_BASE/smoke-preflight-only-$RUN_ID.json"
    RC=$?
else
    python "$SCRIPTS/run_r1.py" --mode smoke --inputs-dir "$SMOKE_INPUTS" --parent-inputs-dir "$INPUTS" --out-base "$OUT_BASE" --run-id "$RUN_ID"
    RC=$?
fi
echo "finished with exit code $RC at $(date -Is)"
exit "$RC"
