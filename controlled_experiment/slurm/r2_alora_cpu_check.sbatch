#!/bin/bash
# R2 (aLoRA) READ-ONLY CPU VERIFICATION. No GPU, no model weights loaded (safetensors headers only), no training, no download, no package installation.
# Submit with the CPU partition you used for the R1 preparation jobs, from the transfer root (the directory that contains controlled_experiment/, lm_eval_tasks/, data_published/, original_training/):
#     mkdir -p r2_logs && sbatch --partition=<your CPU partition> controlled_experiment/slurm/r2_alora_cpu_check.sbatch
# Reads only: the pinned Granite 4.1 3B snapshot in the local HF cache (revision c0650403...), the prepared R1 inputs, the R1 final adapter header (optional), original_training/scripts/train_lora.py,
# lm_eval_tasks/utils.py, data_published/ and the recorded prompt hashes of the 450 evaluation examples. Writes exactly one new directory: ~/ibm-benchson/r2_cpu_check/<jobid>/ (summary.json, console.txt).
#SBATCH --job-name=r2-alora-cpu-check
#SBATCH --account=4th-year-proj
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=r2_logs/r2-alora-cpu-check-%j.out
#SBATCH --open-mode=append

set -uo pipefail
umask 077
fail() { echo "R2 CPU CHECK ABORTED: $*" >&2; exit 10; }
[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only (never on the login node)"
ROOT="$SLURM_SUBMIT_DIR"
SCRIPT="$ROOT/controlled_experiment/scripts/r2_alora_cpu_check.py"
INPUTS_DIR="${INPUTS_DIR:-$HOME/ibm-benchson/r1_inputs_v1}"
ADAPTER_DIR="${ADAPTER_DIR:-$HOME/ibm-benchson/r1_runs/r1-25046669-r0/train_output}"
EVAL_PREDICTIONS="${EVAL_PREDICTIONS:-$ROOT/controlled_experiment/r1_results/r0_predictions.jsonl}"
CHECK_VENV="${CHECK_VENV:-$HOME/.venvs/benchson-eval}"
OUT_DIR="$HOME/ibm-benchson/r2_cpu_check/$SLURM_JOB_ID"
OUT_JSON="$OUT_DIR/summary.json"
[ -f "$SCRIPT" ] && [ -f "$ROOT/lm_eval_tasks/utils.py" ] && [ -f "$ROOT/original_training/scripts/train_lora.py" ] && [ -d "$ROOT/data_published" ] || fail "transfer root incomplete: $ROOT"
[ -f "$INPUTS_DIR/r1_manifest.json" ] || fail "prepared R1 inputs missing: $INPUTS_DIR"
[ -f "$EVAL_PREDICTIONS" ] || fail "recorded evaluation predictions missing: $EVAL_PREDICTIONS"
[ ! -e "$OUT_JSON" ] || fail "output already exists: $OUT_JSON"
mkdir -p "$OUT_DIR" || fail "cannot create $OUT_DIR"
# shellcheck disable=SC1091
source "$CHECK_VENV/bin/activate" || fail "cannot activate $CHECK_VENV"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is)"
ADAPTER_ARGS=()
[ -f "$ADAPTER_DIR/adapter_model.safetensors" ] && ADAPTER_ARGS=(--adapter-dir "$ADAPTER_DIR") || echo "NOTE: R1 adapter not found at $ADAPTER_DIR: its header check is skipped"
python "$SCRIPT" --repo "$ROOT" --inputs-dir "$INPUTS_DIR" --eval-predictions "$EVAL_PREDICTIONS" --out "$OUT_JSON" ${ADAPTER_ARGS[@]+"${ADAPTER_ARGS[@]}"} 2>&1 | tee "$OUT_DIR/console.txt"
RC=${PIPESTATUS[0]}
echo "finished at $(date -Is) with exit code $RC; summary: $OUT_JSON"
exit "$RC"
