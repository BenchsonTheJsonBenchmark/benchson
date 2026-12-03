#!/bin/bash
# R2 aLoRA SMOKE INPUTS (CPU only, no GPU, no training). Builds the 54 + 6 row smoke file from REAL rows of the R1 data file (byte-identical copies) and its manifest.
# Submit with the CPU partition you used for the R1 preparation jobs, from the transfer root:
#     mkdir -p r2_logs && sbatch --partition=<your CPU partition> controlled_experiment/slurm/r2_smoke_prepare_cpu.sbatch
# Reads only: ~/ibm-benchson/r1_inputs_v1 (R1 manifest + data file), the pinned tokenizer snapshot, original_training/scripts/train_lora.py.
# Writes only: ~/ibm-benchson/r2_smoke_inputs_v1/ (a NEW directory; the job refuses if it exists). Nothing of R0 / R1 is modified.
#SBATCH --job-name=r2-smoke-prep
#SBATCH --account=4th-year-proj
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=r2_logs/r2-smoke-prep-%j.out
#SBATCH --open-mode=append

set -uo pipefail
umask 077
fail() { echo "R2 SMOKE PREP ABORTED: $*" >&2; exit 10; }
[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
ROOT="$SLURM_SUBMIT_DIR"
SCRIPTS="$ROOT/controlled_experiment/scripts"
R1_INPUTS="${R1_INPUTS_DIR:-$HOME/ibm-benchson/r1_inputs_v1}"
OUT="${R2_SMOKE_INPUTS_DIR:-$HOME/ibm-benchson/r2_smoke_inputs_v1}"
VENV="${TRAIN_VENV:-$HOME/.venvs/benchson-train}"
[ -f "$SCRIPTS/r2_smoke.py" ] && [ -f "$SCRIPTS/r2_alora_cpu_check.py" ] && [ -f "$SCRIPTS/r1_plan.py" ] && [ -f "$ROOT/original_training/scripts/train_lora.py" ] || fail "transfer root incomplete: $ROOT"
[ -f "$R1_INPUTS/r1_manifest.json" ] || fail "R1 inputs not found: $R1_INPUTS"
[ ! -e "$OUT" ] || fail "output directory already exists: $OUT"
# shellcheck disable=SC1091
source "$VENV/bin/activate" || fail "cannot activate $VENV"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=""
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is)"
python "$SCRIPTS/r2_smoke.py" prepare --r1-inputs-dir "$R1_INPUTS" --out-dir "$OUT" --repo "$ROOT"
RC=$?
echo "finished with exit code $RC at $(date -Is)"
exit "$RC"
