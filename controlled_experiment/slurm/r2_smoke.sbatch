#!/bin/bash
# R2 aLoRA BOUNDED GPU SMOKE (one RTX PRO 6000, about 12 real optimizer steps + diagnostics + a 2-document lm-eval probe). An engineering check, NOT a result.
# There is no full-training mode: the bound is the FILE SIZE (54 + 6 rows made by r2_smoke_prepare_cpu.sbatch); there is no step / epoch / LR override anywhere.
# Submit ONLY with explicit approval, after r2_smoke_prepare_cpu.sbatch succeeded, from the transfer root:
#     mkdir -p r2_logs && sbatch controlled_experiment/slurm/r2_smoke.sbatch
# Steps: (1) run_r2_smoke.py in the TRAINING environment (train, verify, diagnose, save/reload); (2) r2_lmeval_probe.py in the EVALUATION environment on the adapter step 1 saved (skipped when step 1 failed).
# Inputs: $R2_SMOKE_INPUTS_DIR (default ~/ibm-benchson/r2_smoke_inputs_v1) and the full R1 inputs $R1_INPUTS_DIR (default ~/ibm-benchson/r1_inputs_v1), both read only.
# Outputs: ~/ibm-benchson/r2_smoke_runs/r2smoke-<job>-r<attempt>/ ONLY (never r0_runs, r1_runs or r1_smoke_runs). Nothing is deleted, resumed or overwritten; every attempt is a NEW directory.
#SBATCH --job-name=r2-alora-smoke
#SBATCH --account=4th-year-proj
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=r2_logs/r2-smoke-%j.out
#SBATCH --open-mode=append

set -uo pipefail
umask 077
fail() { echo "R2 SMOKE JOB ABORTED: $*" >&2; exit 10; }
[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
[[ "$SLURM_JOB_ID" =~ ^[1-9][0-9]*$ ]] || fail "invalid job id"
ATTEMPT="${SLURM_RESTART_COUNT:-0}"
[[ "$ATTEMPT" =~ ^(0|[1-9][0-9]{0,5})$ ]] || fail "invalid restart count"
RUN_ID="r2smoke-${SLURM_JOB_ID}-r${ATTEMPT}"
ROOT="$SLURM_SUBMIT_DIR"
SCRIPTS="$ROOT/controlled_experiment/scripts"
R1_INPUTS="${R1_INPUTS_DIR:-$HOME/ibm-benchson/r1_inputs_v1}"
SMOKE_INPUTS="${R2_SMOKE_INPUTS_DIR:-$HOME/ibm-benchson/r2_smoke_inputs_v1}"
OUT_BASE="$HOME/ibm-benchson/r2_smoke_runs"
TRAIN_VENV="${TRAIN_VENV:-$HOME/.venvs/benchson-train}"
EVAL_VENV="${EVAL_VENV:-$HOME/.venvs/benchson-eval}"
[ -f "$SCRIPTS/run_r2_smoke.py" ] && [ -f "$SCRIPTS/r2_smoke.py" ] && [ -f "$SCRIPTS/r2_smoke_trainer.py" ] && [ -f "$SCRIPTS/r2_lmeval_probe.py" ] && [ -f "$ROOT/original_training/scripts/train_lora.py" ] && [ -d "$ROOT/data_published" ] || fail "transfer root incomplete: $ROOT"
[ -f "$R1_INPUTS/r1_manifest.json" ] || fail "R1 inputs not found in $R1_INPUTS"
[ -f "$SMOKE_INPUTS/r2_smoke_manifest.json" ] && [ -f "$SMOKE_INPUTS/r2_smoke_data.jsonl" ] || fail "R2 smoke inputs not found in $SMOKE_INPUTS (run r2_smoke_prepare_cpu.sbatch first)"
mkdir -p "$OUT_BASE" || fail "cannot create $OUT_BASE"
[ ! -e "$OUT_BASE/$RUN_ID" ] || fail "run directory already exists: $OUT_BASE/$RUN_ID"

export HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_DATASETS_CACHE="$OUT_BASE/.datasets_cache_$RUN_ID"
echo "job $SLURM_JOB_ID attempt $ATTEMPT run $RUN_ID on $(hostname) at $(date -Is)"
sha256sum "$SMOKE_INPUTS/r2_smoke_manifest.json" "$R1_INPUTS/r1_manifest.json"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv || echo "nvidia-smi failed"

# shellcheck disable=SC1091
source "$TRAIN_VENV/bin/activate" || fail "cannot activate $TRAIN_VENV"
python -m pip freeze > "$OUT_BASE/pip-freeze-train-$RUN_ID.txt" 2>/dev/null || echo "pip freeze unavailable"
python "$SCRIPTS/run_r2_smoke.py" --inputs-dir "$SMOKE_INPUTS" --parent-inputs-dir "$R1_INPUTS" --out-base "$OUT_BASE" --run-id "$RUN_ID"
RC=$?
deactivate 2>/dev/null || true
echo "smoke run finished with exit code $RC at $(date -Is)"
if [ "$RC" -eq 0 ] || [ "$RC" -eq 4 ]; then
    ADAPTER="$OUT_BASE/$RUN_ID/train_output"
    if [ -f "$ADAPTER/adapter_model.safetensors" ]; then
        # shellcheck disable=SC1091
        source "$EVAL_VENV/bin/activate" || fail "cannot activate $EVAL_VENV"
        python -m pip freeze > "$OUT_BASE/pip-freeze-eval-$RUN_ID.txt" 2>/dev/null || echo "pip freeze unavailable"
        python "$SCRIPTS/r2_lmeval_probe.py" --repo "$ROOT" --adapter-dir "$ADAPTER" --out-dir "$OUT_BASE/$RUN_ID/lmeval_probe"
        PRC=$?
        echo "lm-eval probe exit code $PRC at $(date -Is)"
        [ "$RC" -eq 0 ] && RC=$PRC
    else
        echo "no adapter saved: probe skipped"
    fi
else
    echo "smoke run did not train: probe skipped"
fi
exit "$RC"
