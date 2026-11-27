#!/bin/bash
# R0 GPU ENGINEERING SMOKE TEST (one RTX PRO 6000, bounded). Not a scientific experiment: never mix its outputs with R0 / A/B results.
# Submit ONLY with explicit approval, from the transfer root (~/ibm-benchson/r0_smoke) that holds controlled_experiment/, original_training/
# and smoke_inputs_v1/ (see controlled_experiment/SMOKE_TEST_R0.md):
#     mkdir -p r0_smoke_logs && sbatch controlled_experiment/slurm/smoke_r0_gpu.sbatch
# Cheap pre-check (same allocation rules, runs only the preflight, trains nothing):
#     sbatch --time=00:15:00 --export=ALL,R0_SMOKE_PREFLIGHT_ONLY=1 controlled_experiment/slurm/smoke_r0_gpu.sbatch
# Run directories are new per attempt (job id + restart count) and nothing is ever deleted or overwritten by this script.
#SBATCH --job-name=r0-gpu-smoke
#SBATCH --account=4th-year-proj
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=r0_smoke_logs/r0-gpu-smoke-%j.out
#SBATCH --open-mode=append

set -uo pipefail
umask 077
fail() { echo "SMOKE JOB ABORTED: $*" >&2; exit 10; }

[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
[[ "$SLURM_JOB_ID" =~ ^[1-9][0-9]*$ ]] || fail "invalid job id"
ATTEMPT="${SLURM_RESTART_COUNT:-0}"
[[ "$ATTEMPT" =~ ^(0|[1-9][0-9]{0,5})$ ]] || fail "invalid restart count"
RUN_ID="smoke-${SLURM_JOB_ID}-r${ATTEMPT}"
ROOT="$SLURM_SUBMIT_DIR"
SCRIPTS="$ROOT/controlled_experiment/scripts"
INPUTS="$ROOT/smoke_inputs_v1"
[ -f "$SCRIPTS/run_smoke.py" ] && [ -f "$ROOT/original_training/scripts/train_lora.py" ] && [ -f "$INPUTS/smoke_manifest.json" ] || fail "transfer root incomplete: $ROOT"

# job-private outputs: a NEW directory per attempt under a base we create (never an inherited path that we would clean up)
OUT_BASE="$HOME/ibm-benchson/smoke_runs"
mkdir -p "$OUT_BASE" || fail "cannot create $OUT_BASE"
[ ! -e "$OUT_BASE/$RUN_ID" ] || fail "run directory already exists: $OUT_BASE/$RUN_ID"

# shellcheck disable=SC1091
source "$HOME/.venvs/benchson-train/bin/activate" || fail "cannot activate the benchson-train environment"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_DATASETS_CACHE="$OUT_BASE/.datasets_cache_$RUN_ID"

echo "job $SLURM_JOB_ID attempt $ATTEMPT run $RUN_ID on $(hostname) at $(date -Is)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv || echo "nvidia-smi failed"
python -c "import sys; print(sys.version)"

if [ "${R0_SMOKE_PREFLIGHT_ONLY:-0}" = "1" ]; then
    python "$SCRIPTS/smoke_preflight.py" --inputs-dir "$INPUTS" --json "$OUT_BASE/preflight-only-$RUN_ID.json"
    RC=$?
else
    python "$SCRIPTS/run_smoke.py" --inputs-dir "$INPUTS" --out-base "$OUT_BASE" --run-id "$RUN_ID"
    RC=$?
fi
echo "finished with exit code $RC at $(date -Is)"
exit "$RC"
