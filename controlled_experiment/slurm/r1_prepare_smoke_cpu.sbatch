#!/bin/bash
# R1 CPU PREPARATION OF THE SMOKE INPUTS (BGU CPU node, training environment, no GPU, nothing trained). Submit with the CPU partition you used for `prepare`:
#     mkdir -p r1_logs && sbatch --partition=<your CPU partition> controlled_experiment/slurm/r1_prepare_smoke_cpu.sbatch
# Steps (each refuses to overwrite; the full R1 inputs are only READ):
#   1. record-script-update  -> writes ~/ibm-benchson/r1_inputs_v1.script_update.json (a NEW sibling file; the manifest and the data stay byte-identical) once, if r1_preflight.py / run_r1.py were updated after `prepare`
#   2. prepare-smoke         -> creates the NEW directory ~/ibm-benchson/r1_smoke_inputs_v1 (160 rows + manifest)
#   3. checks (CPU)          -> r1_preflight.py check --mode full and --mode smoke
#SBATCH --job-name=r1-prepare-smoke
#SBATCH --account=4th-year-proj
#SBATCH --qos=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=r1_logs/r1-prepare-smoke-%j.out
#SBATCH --open-mode=append

set -uo pipefail
umask 077
fail() { echo "R1 PREPARE-SMOKE ABORTED: $*" >&2; exit 10; }
[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
ROOT="$SLURM_SUBMIT_DIR"
SCRIPTS="$ROOT/controlled_experiment/scripts"
INPUTS="${R1_INPUTS_DIR:-$HOME/ibm-benchson/r1_inputs_v1}"
SMOKE_INPUTS="${R1_SMOKE_INPUTS_DIR:-$HOME/ibm-benchson/r1_smoke_inputs_v1}"
[ -f "$SCRIPTS/r1_smoke.py" ] && [ -f "$ROOT/original_training/scripts/train_lora.py" ] || fail "transfer root incomplete: $ROOT"
[ -f "$INPUTS/r1_manifest.json" ] || fail "prepared R1 inputs not found in $INPUTS"
[ ! -e "$SMOKE_INPUTS" ] || fail "smoke inputs already exist: $SMOKE_INPUTS (nothing is overwritten)"
# shellcheck disable=SC1091
source "$HOME/.venvs/benchson-train/bin/activate" || fail "cannot activate the benchson-train environment"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is)"; sha256sum "$INPUTS/r1_manifest.json"
if [ ! -e "${INPUTS%/}.script_update.json" ]; then
    python "$SCRIPTS/r1_smoke.py" record-script-update --inputs-dir "$INPUTS" || fail "record-script-update failed"
else
    echo "script update record already present: ${INPUTS%/}.script_update.json"
fi
python "$SCRIPTS/r1_smoke.py" prepare-smoke --inputs-dir "$INPUTS" --out-dir "$SMOKE_INPUTS" || fail "prepare-smoke failed"
python "$SCRIPTS/r1_preflight.py" check --mode full --inputs-dir "$INPUTS" || fail "full inputs check failed"
python "$SCRIPTS/r1_preflight.py" check --mode smoke --inputs-dir "$SMOKE_INPUTS" --parent-inputs-dir "$INPUTS" || fail "smoke inputs check failed"
echo "finished OK at $(date -Is)"
