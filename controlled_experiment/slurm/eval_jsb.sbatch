#!/bin/bash
# JSONSchemaBench external evaluation (EVALUATION ONLY: no training; adapters are read-only input). ONE job = one model x one generation budget over the 1,531 official lm-eval JSB test
# examples (or the 24-example smoke set). Submit ONLY with explicit approval, from the JSB transfer root (~/ibm-benchson/jsb_eval_root), AFTER the CPU preparation job passed:
#   KIND=r1 BUDGET=4096 SMOKE=1 sbatch --time=00:45:00 controlled_experiment/slurm/eval_jsb.sbatch      # GPU smoke test (24 examples)
#   KIND=r1 BUDGET=4096 sbatch --time=04:00:00 controlled_experiment/slurm/eval_jsb.sbatch               # full run; KIND = base | r0 | r1; BUDGET = 256 | 4096
#   KIND=r1 BUDGET=4096 JSB_PREFLIGHT_ONLY=1 sbatch --time=00:30:00 controlled_experiment/slurm/eval_jsb.sbatch   # GPU preflight only (loads no model, generates nothing)
# Defaults per kind are the BGU locations recorded in the repository (r0: ~/ibm-benchson/r0_runs/r0-24563938-r0; r1: r1_runs/r1-25046669-r0 + eval_runs_r1/identity-r1-25046669.json).
# Inputs: JSB_DIR (default $ROOT/jsb/jsb_full_5bd0f46), MANIFEST_DIR (default $ROOT/controlled_experiment/jsb_eval/frozen), SNAPSHOT_DIR, EVAL_VENV, JSB_NO_FEWSHOT_MULTITURN=1 (demonstrations in one user turn).
# Outputs: ~/ibm-benchson/eval_runs_jsb/jsb[smoke]-<kind>-b<budget>-<job>-r<attempt>/ ONLY (a new directory per attempt) and the identity-bound response cache
#          ~/ibm-benchson/eval_runs_jsb/response_cache/<kind>-<identity>/ (separate per model, dataset revision + manifest, prompt configuration and budget; one writer at a time).
#SBATCH --job-name=jsb-eval
#SBATCH --account=4th-year-proj
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=eval_logs/jsb-eval-%j.out
#SBATCH --open-mode=append

set -uo pipefail
umask 077
fail() { echo "JSB EVAL JOB ABORTED: $*" >&2; exit 10; }

[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
[[ "$SLURM_JOB_ID" =~ ^[1-9][0-9]*$ ]] || fail "invalid job id"
KIND="${KIND:-}"
case "$KIND" in base|r0|r1) ;; *) fail "KIND must be base, r0 or r1 (r2/aLoRA is out of scope)";; esac
BUDGET="${BUDGET:-}"
case "$BUDGET" in 256|4096) ;; *) fail "BUDGET must be 256 or 4096";; esac
ATTEMPT="${SLURM_RESTART_COUNT:-0}"
[[ "$ATTEMPT" =~ ^(0|[1-9][0-9]{0,5})$ ]] || fail "invalid restart count"
SMOKE="${SMOKE:-0}"
PFX=jsb; [ "$SMOKE" = 1 ] && PFX=jsbsmoke
RUN_ID="${PFX}-${KIND}-b${BUDGET}-${SLURM_JOB_ID}-r${ATTEMPT}"
ROOT="$SLURM_SUBMIT_DIR"
ATTEMPT_LOG="$ROOT/eval_logs/jsb-eval-${SLURM_JOB_ID}-r${ATTEMPT}.out"
echo "attempt $ATTEMPT of job $SLURM_JOB_ID: per-attempt log $ATTEMPT_LOG"
[ ! -e "$ATTEMPT_LOG" ] || fail "attempt log already exists: $ATTEMPT_LOG"
exec >> "$ATTEMPT_LOG" 2>&1
SCRIPTS="$ROOT/controlled_experiment/scripts"
JSB_DIR="${JSB_DIR:-$ROOT/jsb/jsb_full_5bd0f46}"
MANIFEST_DIR="${MANIFEST_DIR:-$ROOT/controlled_experiment/jsb_eval/frozen}"
case "$KIND" in
  r0) ADAPTER_DIR="${ADAPTER_DIR:-$HOME/ibm-benchson/r0_runs/r0-24563938-r0/train_output}";;
  r1) TRAIN_RUN_DIR="${TRAIN_RUN_DIR:-$HOME/ibm-benchson/r1_runs/r1-25046669-r0}"; ADAPTER_DIR="${ADAPTER_DIR:-$TRAIN_RUN_DIR/train_output}"; IDENTITY_JSON="${IDENTITY_JSON:-$HOME/ibm-benchson/eval_runs_r1/identity-r1-25046669.json}";;
esac
[ "$KIND" = base ] || [ -f "${ADAPTER_DIR:-/nonexistent}/adapter_model.safetensors" ] || fail "adapter missing: ${ADAPTER_DIR:-unset}"
{ [ "$KIND" = base ] || [ "$KIND" = r0 ] || [ -f "${IDENTITY_JSON:-/nonexistent}" ]; } || fail "identity record missing: ${IDENTITY_JSON:-unset}"
(cd "$MANIFEST_DIR" && sha256sum -c SHA256SUMS.txt >/dev/null) || fail "frozen manifest checksums do not match: $MANIFEST_DIR"
OUT_BASE="$HOME/ibm-benchson/eval_runs_jsb"
EVAL_VENV="${EVAL_VENV:-$HOME/.venvs/benchson-eval}"
[ -f "$SCRIPTS/run_eval_jsb.py" ] && [ -f "$JSB_DIR/SHA256SUMS_jsb_5bd0f46.txt" ] || fail "transfer root or JSB directory incomplete: $ROOT / $JSB_DIR"
mkdir -p "$OUT_BASE" || fail "cannot create $OUT_BASE"
[ ! -e "$OUT_BASE/$RUN_ID" ] || fail "run directory already exists: $OUT_BASE/$RUN_ID"

# shellcheck disable=SC1091
source "$EVAL_VENV/bin/activate" || fail "cannot activate $EVAL_VENV"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_DATASETS_CACHE="$OUT_BASE/.datasets_cache_$RUN_ID"

echo "job $SLURM_JOB_ID run $RUN_ID kind $KIND budget $BUDGET smoke $SMOKE on $(hostname) at $(date -Is)"
sha256sum "$MANIFEST_DIR/manifest.jsonl" "$MANIFEST_DIR/populations.json"
[ -n "${ADAPTER_DIR:-}" ] && sha256sum "$ADAPTER_DIR/adapter_model.safetensors" "$ADAPTER_DIR/adapter_config.json"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv || echo "nvidia-smi failed"
python -m pip freeze > "$OUT_BASE/pip-freeze-$RUN_ID.txt" 2>/dev/null || echo "pip freeze unavailable"
free -g | head -2

ARGS=(--kind "$KIND" --budget "$BUDGET" --jsb-dir "$JSB_DIR" --manifest-dir "$MANIFEST_DIR" --out-base "$OUT_BASE" --run-id "$RUN_ID")
[ -n "${ADAPTER_DIR:-}" ] && ARGS+=(--adapter-dir "$ADAPTER_DIR")
[ -n "${TRAIN_RUN_DIR:-}" ] && ARGS+=(--train-run-dir "$TRAIN_RUN_DIR")
[ -n "${IDENTITY_JSON:-}" ] && ARGS+=(--identity-json "$IDENTITY_JSON")
[ -n "${SNAPSHOT_DIR:-}" ] && ARGS+=(--snapshot-dir "$SNAPSHOT_DIR")
[ "$SMOKE" = 1 ] && ARGS+=(--smoke)
[ "${JSB_NO_FEWSHOT_MULTITURN:-0}" = 1 ] && ARGS+=(--no-fewshot-as-multiturn)
if [ "${JSB_PREFLIGHT_ONLY:-0}" = "1" ]; then ARGS+=(--preflight-only); else ARGS+=(--response-cache-base "$OUT_BASE/response_cache"); fi
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 30 > "$OUT_BASE/gpu-$RUN_ID.csv" 2>/dev/null &
MON=$!
# peak host memory of this job (kB, resident set of all its processes), sampled every 30 s
( while true; do ps -u "$USER" -o rss= 2>/dev/null | awk -v t="$(date +%s)" '{s+=$1} END {print t","s}'; sleep 30; done ) > "$OUT_BASE/hostmem-$RUN_ID.csv" &
MEM=$!
# SIGTERM (preemption, requeue) is forwarded so that the evaluator records the attempt and releases the cache lock before the grace period ends
python "$SCRIPTS/run_eval_jsb.py" "${ARGS[@]}" &
PY=$!
trap 'echo "SIGTERM received at $(date -Is); forwarding to the evaluator"; kill -TERM "$PY" 2>/dev/null' TERM
wait "$PY"; RC=$?
while kill -0 "$PY" 2>/dev/null; do wait "$PY"; RC=$?; done
kill "$MON" "$MEM" 2>/dev/null
echo "finished with exit code $RC at $(date -Is)"
exit "$RC"
