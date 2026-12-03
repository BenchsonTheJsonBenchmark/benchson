#!/bin/bash
#SBATCH --job-name=r2-s02-diag
#SBATCH --account=4th-year-proj
#SBATCH --qos=normal
#SBATCH --partition=gpu
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=r2_logs/r2-s02-diag-%j.out
# READ-ONLY diagnosis of the S02 failure of an existing R2 smoke run. No training. Writes ONLY a new directory ~/ibm-benchson/r2_smoke_diag/s02-<job>; the smoke run is only read.
# Submit from the transfer root:  mkdir -p r2_logs && R2_SMOKE_RUN_ID=r2smoke-25099974-r0 sbatch controlled_experiment/slurm/r2_s02_diagnose.sbatch
set -uo pipefail
umask 077
fail() { echo "R2 S02 DIAGNOSIS ABORTED: $*" >&2; exit 10; }
[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
[[ "${R2_SMOKE_RUN_ID:-}" =~ ^r2smoke-[1-9][0-9]*-r(0|[1-9][0-9]{0,5})$ ]] || fail "set R2_SMOKE_RUN_ID=r2smoke-<job>-r<n>"
ROOT="$SLURM_SUBMIT_DIR"
SCRIPTS="$ROOT/controlled_experiment/scripts"
RUN_DIR="$HOME/ibm-benchson/r2_smoke_runs/$R2_SMOKE_RUN_ID"
SMOKE_INPUTS="${R2_SMOKE_INPUTS_DIR:-$HOME/ibm-benchson/r2_smoke_inputs_v1}"
OUT="$HOME/ibm-benchson/r2_smoke_diag/s02-${SLURM_JOB_ID}"
TRAIN_VENV="${TRAIN_VENV:-$HOME/.venvs/benchson-train}"
[ -f "$SCRIPTS/r2_s02_diagnose.py" ] && [ -f "$ROOT/original_training/scripts/train_lora.py" ] || fail "transfer root incomplete: $ROOT"
[ -d "$RUN_DIR" ] || fail "smoke run not found: $RUN_DIR"
[ -f "$SMOKE_INPUTS/r2_smoke_manifest.json" ] || fail "smoke inputs not found: $SMOKE_INPUTS"
[ ! -e "$OUT" ] || fail "output exists: $OUT"
mkdir -p "$HOME/ibm-benchson/r2_smoke_diag" || fail "cannot create the diagnosis base directory"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
echo "job $SLURM_JOB_ID diagnosing $RUN_DIR on $(hostname) at $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv || echo "nvidia-smi failed"
source "$TRAIN_VENV/bin/activate" || fail "cannot activate $TRAIN_VENV"
python "$SCRIPTS/r2_s02_diagnose.py" --run-dir "$RUN_DIR" --inputs-dir "$SMOKE_INPUTS" --out-dir "$OUT"
RC=$?
echo "diagnosis finished with exit code $RC at $(date -Is)"
exit "$RC"
