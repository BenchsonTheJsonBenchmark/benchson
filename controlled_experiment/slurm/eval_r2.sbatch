#!/bin/bash
# R2 (aLoRA) benchmark evaluation (EVALUATION ONLY: no training; the adapter directory is read-only input). The R0/R1 evaluation protocol, unchanged: `lm_eval --tasks benchson_tiers`, TEST split, 21 tasks /
# 450 rows, zero-shot, greedy, 2048 new tokens, 4x-newline stop, chat template, batch 8, bf16, lm-eval 0.4.10, base-model revision pinned exactly as R0/R1 ran it. Adapter = the FINAL adapter of the full R2 job 25101417.
# lm-eval is started through r2_lm_eval_entry.py (= `python -m lm_eval`, same arguments) which counts the offsets PEFT passes to the aLoRA variant; the run fails (exit 4) unless every prefill row and every
# decode step carried offsets [3].
# Submit ONLY with explicit approval, after the full R2 training COMPLETED and eval_r2_prepare_cpu.sbatch succeeded, from the transfer root:
#     mkdir -p eval_logs && sbatch controlled_experiment/slurm/eval_r2.sbatch
# GPU preflight = R0's preflight (loads no model) PLUS the batch-8 activation probe (production command restricted to 2 documents per task = 42 documents: observed run, plain run, base-model control, fault injection; it
# DOES load the model three times and generates for 92 documents, so it needs a longer limit; an engineering check, no result):
#     sbatch --time=01:30:00 --export=ALL,EVAL_PREFLIGHT_ONLY=1 controlled_experiment/slurm/eval_r2.sbatch
# The full evaluation is refused unless BATCH_PROBE_JSON names a PASS probe of THIS adapter made with the current instrumentation code (<preflight run dir>/batch_probe/batch_probe.json):
#     sbatch --export=ALL,BATCH_PROBE_JSON=$HOME/ibm-benchson/eval_runs_r2/eval-r2-<preflight job>-r0/batch_probe/batch_probe.json controlled_experiment/slurm/eval_r2.sbatch
# Inputs (overridable): TRAIN_RUN_DIR (default ~/ibm-benchson/r2_runs/r2-25101417-r0), ADAPTER_DIR (default $TRAIN_RUN_DIR/train_output), IDENTITY_JSON (default ~/ibm-benchson/eval_runs_r2/identity-r2-25101417.json),
#              EVAL_VENV (default ~/.venvs/benchson-eval), SNAPSHOT_DIR (optional; default the pinned HF cache snapshot, never downloaded).
# Outputs: ~/ibm-benchson/eval_runs_r2/eval-r2-<job>-r<attempt>/ ONLY (never eval_runs, eval_runs_r1, r0_runs, r1_runs, r2_runs). Every attempt is a NEW directory; nothing is deleted, resumed or overwritten.
# Time limit 03:00:00 is the one R1's evaluation used; aLoRA masked indexing and the counter may add overhead (estimate, not a measurement).
#SBATCH --job-name=r2-eval
#SBATCH --account=4th-year-proj
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=eval_logs/r2-eval-%j.out
#SBATCH --open-mode=append

set -uo pipefail
umask 077
fail() { echo "R2 EVAL JOB ABORTED: $*" >&2; exit 10; }

[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
[[ "$SLURM_JOB_ID" =~ ^[1-9][0-9]*$ ]] || fail "invalid job id"
ATTEMPT="${SLURM_RESTART_COUNT:-0}"
[[ "$ATTEMPT" =~ ^(0|[1-9][0-9]{0,5})$ ]] || fail "invalid restart count"
RUN_ID="eval-r2-${SLURM_JOB_ID}-r${ATTEMPT}"
ROOT="$SLURM_SUBMIT_DIR"
SCRIPTS="$ROOT/controlled_experiment/scripts"
TRAIN_RUN_DIR="${TRAIN_RUN_DIR:-$HOME/ibm-benchson/r2_runs/r2-25101417-r0}"
ADAPTER_DIR="${ADAPTER_DIR:-$TRAIN_RUN_DIR/train_output}"
OUT_BASE="$HOME/ibm-benchson/eval_runs_r2"
IDENTITY_JSON="${IDENTITY_JSON:-$OUT_BASE/identity-r2-25101417.json}"
EVAL_VENV="${EVAL_VENV:-$HOME/.venvs/benchson-eval}"
for f in run_eval_r2.py eval_r2_plan.py eval_r2_preflight.py r2_lm_eval_entry.py r2_eval_batch_probe.py r2_lmeval_probe.py r2_retro_verify.py run_eval_r0.py; do [ -f "$SCRIPTS/$f" ] || fail "transfer root incomplete: $SCRIPTS/$f"; done
[ -f "$ROOT/lm_eval_tasks/utils.py" ] && [ -f "$ROOT/original_training/reference/results_v2.json" ] && [ -d "$ROOT/data_published" ] || fail "transfer root incomplete: $ROOT"
[ -f "$ADAPTER_DIR/adapter_model.safetensors" ] || fail "adapter missing: $ADAPTER_DIR"
[ -f "$IDENTITY_JSON" ] || fail "adapter identity record missing: $IDENTITY_JSON (run eval_r2_prepare_cpu.sbatch first)"
mkdir -p "$OUT_BASE" || fail "cannot create $OUT_BASE"
[ ! -e "$OUT_BASE/$RUN_ID" ] || fail "run directory already exists: $OUT_BASE/$RUN_ID"

# shellcheck disable=SC1091
source "$EVAL_VENV/bin/activate" || fail "cannot activate $EVAL_VENV"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_DATASETS_CACHE="$OUT_BASE/.datasets_cache_$RUN_ID"

echo "job $SLURM_JOB_ID run $RUN_ID on $(hostname) at $(date -Is)"
echo "train run: $TRAIN_RUN_DIR ; adapter: $ADAPTER_DIR ; identity: $IDENTITY_JSON"
sha256sum "$ADAPTER_DIR/adapter_model.safetensors" "$ADAPTER_DIR/adapter_config.json" "$IDENTITY_JSON"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv || echo "nvidia-smi failed"
python -c "import sys; print(sys.version)"
python -m pip freeze > "$OUT_BASE/pip-freeze-$RUN_ID.txt" 2>/dev/null || echo "pip freeze unavailable"

ARGS=(--train-run-dir "$TRAIN_RUN_DIR" --adapter-dir "$ADAPTER_DIR" --identity-json "$IDENTITY_JSON" --out-base "$OUT_BASE" --run-id "$RUN_ID" --repo "$ROOT")
[ -n "${SNAPSHOT_DIR:-}" ] && ARGS+=(--snapshot-dir "$SNAPSHOT_DIR")
[ -n "${R2_RETRO_RECORD:-}" ] && ARGS+=(--retro-record "$R2_RETRO_RECORD")     # run 25101417 only (historical R2T05 clause); rechecked by the gate, see r2_retro_verify_cpu.sbatch
if [ "${EVAL_PREFLIGHT_ONLY:-0}" = "1" ]; then
  ARGS+=(--preflight-only)
else
  [ -n "${BATCH_PROBE_JSON:-}" ] && [ -f "$BATCH_PROBE_JSON" ] || fail "a full evaluation needs BATCH_PROBE_JSON = batch_probe.json of a PASS GPU preflight of this adapter"
  ARGS+=(--batch-probe-json "$BATCH_PROBE_JSON")
fi
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 30 > "$OUT_BASE/gpu-$RUN_ID.csv" 2>/dev/null &
MON=$!
python "$SCRIPTS/run_eval_r2.py" "${ARGS[@]}"
RC=$?
kill "$MON" 2>/dev/null
echo "finished with exit code $RC at $(date -Is)"
exit "$RC"
