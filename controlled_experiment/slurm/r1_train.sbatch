#!/bin/bash
# R1: controlled scale-only run = the R0 recipe (original train_lora.py, corrected zero-target loss, adamw_torch) on R0's data + new rows.
# Data and split come from r1_inputs_v1/ (made by `r1_preflight.py prepare`; see controlled_experiment/R1_PLAN.md). NOT the A/B split, NOT the Test set.
# FULL run (1173 optimizer steps). Submit ONLY with explicit approval, ONLY after the GPU preflight AND the bounded GPU smoke passed, from the transfer root (~/ibm-benchson/r1_root) that holds
# controlled_experiment/ and original_training/. The prepared inputs are NOT inside the root: they are read from $R1_INPUTS_DIR, default ~/ibm-benchson/r1_inputs_v1 (print and manifest sha256 below).
#     mkdir -p r1_logs && sbatch --export=ALL,R1_SMOKE_RUN_DIR=$HOME/ibm-benchson/r1_smoke_runs/<r1smoke-JOB-r0> controlled_experiment/slurm/r1_train.sbatch
# The runner refuses to start unless R1_SMOKE_RUN_DIR is a COMPLETED smoke run made from this manifest with the same scripts (r1_smoke.gate_problems). Nothing is created when it refuses.
# GPU PREFLIGHT (checks only, trains nothing; no smoke run needed):
#     sbatch --time=00:15:00 --export=ALL,R1_PREFLIGHT_ONLY=1 controlled_experiment/slurm/r1_train.sbatch
# Every attempt writes to a NEW run directory (job id + restart count); nothing is deleted, resumed or overwritten by this script. No node-local scratch is used.
# The time limit is an ESTIMATE, not a measurement: R0 trained 507 steps in 2151 s wall on this GPU; R1 has 1173 steps (x2.31) on rows that are on average shorter, plus three
# validations of about 695 rows. Expected roughly 1.3-1.6 h; the limit leaves a wide margin. Check `train_runtime` in observations.json afterwards.
#SBATCH --job-name=r1-lora-scale
#SBATCH --account=4th-year-proj
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=r1_logs/r1-train-%j.out
#SBATCH --open-mode=append

set -uo pipefail
umask 077
fail() { echo "R1 JOB ABORTED: $*" >&2; exit 10; }

[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
[[ "$SLURM_JOB_ID" =~ ^[1-9][0-9]*$ ]] || fail "invalid job id"
ATTEMPT="${SLURM_RESTART_COUNT:-0}"
[[ "$ATTEMPT" =~ ^(0|[1-9][0-9]{0,5})$ ]] || fail "invalid restart count"
RUN_ID="r1-${SLURM_JOB_ID}-r${ATTEMPT}"
ROOT="$SLURM_SUBMIT_DIR"
SCRIPTS="$ROOT/controlled_experiment/scripts"
INPUTS="${R1_INPUTS_DIR:-$HOME/ibm-benchson/r1_inputs_v1}"
[ -f "$SCRIPTS/run_r1.py" ] && [ -f "$SCRIPTS/r1_smoke.py" ] && [ -f "$ROOT/original_training/scripts/train_lora.py" ] || fail "transfer root incomplete: $ROOT"
[ -f "$INPUTS/r1_manifest.json" ] && ls "$INPUTS"/r1_train_*.jsonl >/dev/null 2>&1 || fail "prepared R1 inputs not found in $INPUTS (set R1_INPUTS_DIR)"
SMOKE_RUN="${R1_SMOKE_RUN_DIR:-}"
if [ "${R1_PREFLIGHT_ONLY:-0}" != "1" ]; then
    [ -n "$SMOKE_RUN" ] && [ -f "$SMOKE_RUN/status.json" ] || fail "full training needs R1_SMOKE_RUN_DIR = a completed smoke run directory (run the GPU smoke first)"
fi

OUT_BASE="$HOME/ibm-benchson/r1_runs"
PRE_BASE="$HOME/ibm-benchson/r1_preflight_runs"      # GPU-preflight records never go into r1_runs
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
export HF_DATASETS_CACHE="$OUT_BASE/.datasets_cache_$RUN_ID"

echo "job $SLURM_JOB_ID attempt $ATTEMPT run $RUN_ID on $(hostname) at $(date -Is)"
echo "inputs: $INPUTS"; sha256sum "$INPUTS/r1_manifest.json"; echo "smoke run (gate): ${SMOKE_RUN:-none}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv || echo "nvidia-smi failed"
python -c "import sys; print(sys.version)"
python -m pip freeze > "$REC_BASE/pip-freeze-$RUN_ID.txt" 2>/dev/null || echo "pip freeze unavailable"

if [ "${R1_PREFLIGHT_ONLY:-0}" = "1" ]; then
    python "$SCRIPTS/r1_preflight.py" check --mode full --inputs-dir "$INPUTS" --gpu --json "$PRE_BASE/preflight-only-$RUN_ID.json"
    RC=$?
else
    python "$SCRIPTS/run_r1.py" --mode full --inputs-dir "$INPUTS" --smoke-run-dir "$SMOKE_RUN" --out-base "$OUT_BASE" --run-id "$RUN_ID"
    RC=$?
fi
echo "finished with exit code $RC at $(date -Is)"
exit "$RC"
