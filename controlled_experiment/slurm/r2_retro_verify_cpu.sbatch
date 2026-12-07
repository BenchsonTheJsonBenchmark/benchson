#!/bin/bash
# R2 RETROSPECTIVE VERIFICATION of full training run 25101417 (CPU only, READ ONLY: no GPU, no model weights loaded, no training, no evaluation, no historical artifact written).
# The run's status.json says FAILED_VERIFICATION because the essential check R2T05 carried an unconditional "any row without an activation offset fails" clause (see historical/job25101417/README.md). This job
# re-derives the facts from the run's own artifacts and an independent row-level classification of all 6,945 frozen inputs and writes ONE NEW record; it refuses if its output directory exists.
# Submit only with explicit approval, from the transfer root (it contains controlled_experiment/, original_training/), with the CPU partition you used before:
#     mkdir -p r2_logs && sbatch --partition=<your CPU partition> controlled_experiment/slurm/r2_retro_verify_cpu.sbatch
# Reads: ~/ibm-benchson/r2_runs/r2-25101417-r0 (all of it, read only), ~/ibm-benchson/r1_inputs_v1, ~/ibm-benchson/r2_cpu_check/25099573/summary.json, the pinned tokenizer snapshot (HF cache, never downloaded).
# Writes: ~/ibm-benchson/r2_retro/retro-<jobid>/{r2_retro_verification.json,console.txt} (new directory; never inside the run directory).
#SBATCH --job-name=r2-retro-verify
#SBATCH --account=4th-year-proj
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=r2_logs/r2-retro-verify-%j.out
#SBATCH --open-mode=append

set -uo pipefail
umask 077
fail() { echo "R2 RETRO VERIFY ABORTED: $*" >&2; exit 10; }
[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
ROOT="$SLURM_SUBMIT_DIR"
SCRIPTS="$ROOT/controlled_experiment/scripts"
RUN_DIR="${R2_TRAIN_RUN_DIR:-$HOME/ibm-benchson/r2_runs/r2-25101417-r0}"
INPUTS_DIR="${R1_INPUTS_DIR:-$HOME/ibm-benchson/r1_inputs_v1}"
CPU_SUMMARY="${R2_CPU_CHECK_SUMMARY:-$HOME/ibm-benchson/r2_cpu_check/25099573/summary.json}"
VENV="${CHECK_VENV:-$HOME/.venvs/benchson-eval}"
OUT_DIR="$HOME/ibm-benchson/r2_retro/retro-$SLURM_JOB_ID"
for f in r2_retro_verify.py r2_alora_cpu_check.py r2_full.py r2_smoke.py smoke_plan.py; do [ -f "$SCRIPTS/$f" ] || fail "transfer root incomplete: $SCRIPTS/$f"; done
[ -f "$ROOT/controlled_experiment/historical/job25101417/r2_full.py" ] && [ -f "$ROOT/original_training/scripts/train_lora.py" ] || fail "transfer root incomplete (historical copy or original script missing)"
[ -f "$RUN_DIR/status.json" ] && [ -f "$RUN_DIR/train_output/adapter_model.safetensors" ] || fail "training run directory incomplete: $RUN_DIR"
[ -f "$INPUTS_DIR/r1_manifest.json" ] && [ -f "$CPU_SUMMARY" ] || fail "R1 inputs or the CPU check summary missing"
[ ! -e "$OUT_DIR" ] || fail "output directory exists: $OUT_DIR"
mkdir -p "$HOME/ibm-benchson/r2_retro" || fail "cannot create the output base"
# shellcheck disable=SC1091
source "$VENV/bin/activate" || fail "cannot activate $VENV"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=""
SNAP_ARGS=()
[ -n "${SNAPSHOT_DIR:-}" ] && SNAP_ARGS=(--snapshot-dir "$SNAPSHOT_DIR")
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is); run: $RUN_DIR"
sha256sum "$RUN_DIR/status.json" "$RUN_DIR/checks.json" "$RUN_DIR/observations.json" "$RUN_DIR/train_output/adapter_model.safetensors"
python "$SCRIPTS/r2_retro_verify.py" verify --run-dir "$RUN_DIR" --adapter-dir "$RUN_DIR/train_output" --inputs-dir "$INPUTS_DIR" --cpu-check-summary "$CPU_SUMMARY" --out-dir "$OUT_DIR" ${SNAP_ARGS[@]+"${SNAP_ARGS[@]}"}
RC=$?
[ -d "$OUT_DIR" ] && cp "$SLURM_SUBMIT_DIR/r2_logs/r2-retro-verify-$SLURM_JOB_ID.out" "$OUT_DIR/console.txt" 2>/dev/null
echo "finished at $(date -Is) with exit code $RC; record: $OUT_DIR/r2_retro_verification.json"
exit "$RC"
