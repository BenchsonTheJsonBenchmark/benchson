#!/bin/bash
# R0: reproduction baseline of the ORIGINAL IBM LoRA run (original 3,000 rows, original split 2700/300, original train_lora.py, corrected zero-target loss).
# NOT the controlled 3K-vs-7K comparison. Submit ONLY with explicit approval, from the transfer root (~/ibm-benchson/r0_smoke) that holds
# controlled_experiment/, original_training/ and r0_inputs_v2/ (made by `r0_preflight.py prepare`; see controlled_experiment/R0_READINESS.md):
#     mkdir -p r0_logs && sbatch controlled_experiment/slurm/r0_train.sbatch
# Cheap pre-check inside the same allocation rules (trains nothing):
#     sbatch --time=00:15:00 --export=ALL,R0_PREFLIGHT_ONLY=1 controlled_experiment/slurm/r0_train.sbatch
# Every attempt writes to a NEW run directory (job id + restart count); nothing is deleted, resumed or overwritten by this script. No node-local scratch is used.
# The time limit is a cautious bound, not a measurement: the June run took 2851 s of training on an A100 80GB; no R0-length run has been timed on this GPU.
#SBATCH --job-name=r0-lora-3k
#SBATCH --account=4th-year-proj
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=r0_logs/r0-train-%j.out
#SBATCH --open-mode=append

set -uo pipefail
umask 077
fail() { echo "R0 JOB ABORTED: $*" >&2; exit 10; }

[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
[[ "$SLURM_JOB_ID" =~ ^[1-9][0-9]*$ ]] || fail "invalid job id"
ATTEMPT="${SLURM_RESTART_COUNT:-0}"
[[ "$ATTEMPT" =~ ^(0|[1-9][0-9]{0,5})$ ]] || fail "invalid restart count"
RUN_ID="r0-${SLURM_JOB_ID}-r${ATTEMPT}"
ROOT="$SLURM_SUBMIT_DIR"
SCRIPTS="$ROOT/controlled_experiment/scripts"
INPUTS="$ROOT/r0_inputs_v2"
[ -f "$SCRIPTS/run_r0.py" ] && [ -f "$ROOT/original_training/scripts/train_lora.py" ] && [ -f "$INPUTS/r0_manifest.json" ] && [ -f "$INPUTS/r0_train_3000.jsonl" ] || fail "transfer root incomplete: $ROOT"

OUT_BASE="$HOME/ibm-benchson/r0_runs"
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
python -m pip freeze > "$OUT_BASE/pip-freeze-$RUN_ID.txt" 2>/dev/null || echo "pip freeze unavailable"

if [ "${R0_PREFLIGHT_ONLY:-0}" = "1" ]; then
    python "$SCRIPTS/r0_preflight.py" check --inputs-dir "$INPUTS" --gpu --json "$OUT_BASE/preflight-only-$RUN_ID.json"
    RC=$?
else
    python "$SCRIPTS/run_r0.py" --inputs-dir "$INPUTS" --out-base "$OUT_BASE" --run-id "$RUN_ID"
    RC=$?
fi
echo "finished with exit code $RC at $(date -Is)"
exit "$RC"
