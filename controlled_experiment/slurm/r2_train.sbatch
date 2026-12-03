#!/bin/bash
# R2: FULL aLoRA training = the R1 recipe on the frozen R1 inputs with ONE change: alora_invocation_tokens=[100264, 78191, 100265] (1173 optimizer steps, 3 epochs).
# Submit ONLY with explicit approval, ONLY after the gate (r2_gate_cpu.sbatch) printed "R2 FULL GATE PASS", from the transfer root that holds controlled_experiment/ and original_training/:
#     mkdir -p r2_logs && sbatch --export=ALL,R2_SMOKE_RUN_DIR=$HOME/ibm-benchson/r2_smoke_runs/r2smoke-25100700-r0 controlled_experiment/slurm/r2_train.sbatch
# Inputs (all read only): $R1_INPUTS_DIR (default ~/ibm-benchson/r1_inputs_v1), $R2_SMOKE_INPUTS_DIR (default ~/ibm-benchson/r2_smoke_inputs_v1),
# $R2_CPU_CHECK_SUMMARY (default ~/ibm-benchson/r2_cpu_check/25099573/summary.json). The runner re-evaluates the full gate itself and creates nothing when it refuses.
# Output: ~/ibm-benchson/r2_runs/r2-<job>-r<attempt>/ (new; never r0_runs / r1_runs / r2_smoke_runs). Nothing is deleted, resumed or overwritten. Training only: NO evaluation on the Test set.
# Resources are ESTIMATES, not measurements: R0 peaked at 36.7 GiB allocated / 58.2 GiB reserved (RTX PRO 6000, 95 GiB); R1 estimate 1.3-1.6 h for 1173 steps; aLoRA masked indexing and the
# per-forward audit may add overhead; the limit leaves a wide margin. Read `train_runtime` and peak_cuda_memory_* in observations.json afterwards.
#SBATCH --job-name=r2-alora-full
#SBATCH --account=4th-year-proj
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --no-requeue
#SBATCH --output=r2_logs/r2-train-%j.out
#SBATCH --open-mode=append

set -uo pipefail
umask 077
fail() { echo "R2 JOB ABORTED: $*" >&2; exit 10; }

[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
[[ "$SLURM_JOB_ID" =~ ^[1-9][0-9]*$ ]] || fail "invalid job id"
ATTEMPT="${SLURM_RESTART_COUNT:-0}"
[[ "$ATTEMPT" =~ ^(0|[1-9][0-9]{0,5})$ ]] || fail "invalid restart count"
RUN_ID="r2-${SLURM_JOB_ID}-r${ATTEMPT}"
ROOT="$SLURM_SUBMIT_DIR"
SCRIPTS="$ROOT/controlled_experiment/scripts"
R1_INPUTS="${R1_INPUTS_DIR:-$HOME/ibm-benchson/r1_inputs_v1}"
SMOKE_INPUTS="${R2_SMOKE_INPUTS_DIR:-$HOME/ibm-benchson/r2_smoke_inputs_v1}"
CPU_SUMMARY="${R2_CPU_CHECK_SUMMARY:-$HOME/ibm-benchson/r2_cpu_check/25099573/summary.json}"
SMOKE_RUN="${R2_SMOKE_RUN_DIR:-}"
[ -f "$SCRIPTS/run_r2.py" ] && [ -f "$SCRIPTS/r2_full.py" ] && [ -f "$SCRIPTS/r2_trainer.py" ] && [ -f "$ROOT/original_training/scripts/train_lora.py" ] || fail "transfer root incomplete: $ROOT"
[ -f "$R1_INPUTS/r1_manifest.json" ] || fail "R1 inputs not found in $R1_INPUTS"
[ -n "$SMOKE_RUN" ] && [ -f "$SMOKE_RUN/status.json" ] || fail "R2_SMOKE_RUN_DIR must be the completed R2 smoke run directory"

OUT_BASE="$HOME/ibm-benchson/r2_runs"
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
echo "R1 inputs: $R1_INPUTS"; sha256sum "$R1_INPUTS/r1_manifest.json" "$SMOKE_INPUTS/r2_smoke_manifest.json" "$CPU_SUMMARY"
echo "smoke run (gate): $SMOKE_RUN"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv || echo "nvidia-smi failed"
python -c "import sys; print(sys.version)"
python -m pip freeze > "$OUT_BASE/pip-freeze-$RUN_ID.txt" 2>/dev/null || echo "pip freeze unavailable"

python "$SCRIPTS/run_r2.py" --inputs-dir "$R1_INPUTS" --smoke-run-dir "$SMOKE_RUN" --smoke-inputs-dir "$SMOKE_INPUTS" --cpu-check-summary "$CPU_SUMMARY" --out-base "$OUT_BASE" --run-id "$RUN_ID"
RC=$?
echo "finished with exit code $RC at $(date -Is)"
exit "$RC"
