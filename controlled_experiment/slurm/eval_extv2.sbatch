#!/bin/bash
# Extended Test Set V2 evaluation (EVALUATION ONLY: no training; adapters are read-only input). Protocol = R0/R1/R2 with the approved V2 generation budget max_gen_toks 4096 (historical 2048); test files = frozen V2 dataset (2,100 rows).
# Submit ONLY with explicit approval, from the transfer root that holds controlled_experiment/, lm_eval_tasks/ and the extracted dataset, AFTER the CPU dry run passed:
#   KIND=r1 sbatch --time=04:00:00 controlled_experiment/slurm/eval_extv2.sbatch          # r0 | r1 | base: 04:00:00 (requeue + response cache: a preempted job is requeued by Slurm, PreemptMode=REQUEUE)
#   KIND=r2 sbatch --no-requeue --time=08:00:00 controlled_experiment/slurm/eval_extv2.sbatch   # r2: NO response cache (activation audit), so it must be submitted with --no-requeue; the job refuses to run otherwise
# GPU preflight only (loads no model, generates nothing):  KIND=r1 EVAL_PREFLIGHT_ONLY=1 sbatch --time=00:30:00 controlled_experiment/slurm/eval_extv2.sbatch
# Inputs: KIND (base|r0|r1|r2). Defaults per kind are the BGU locations recorded in the repository (r0: ~/ibm-benchson/r0_runs/r0-24563938-r0; r1: r1_runs/r1-25046669-r0 + eval_runs_r1/identity-r1-25046669.json;
#         r2: r2_runs/r2-25101417-r0 + eval_runs_r2/identity-r2-25101417.json); the job aborts if a file is missing. DATASET_DIR (default $ROOT/extv2/dataset), GROUPS_DIR (default $ROOT/extv2/groups_frozen_472c60324c2b),
#         TOKEN_VERIFICATION_JSON (full run; from extv2_verify_tokens.py), BATCH_PROBE_JSON (r2 full run), EVAL_PROBE_LONGEST=N (longest-example GPU probe instead of an evaluation), EVAL_VENV, SNAPSHOT_DIR.
# Outputs: ~/ibm-benchson/eval_runs_extv2/extv2-<kind>-<job>-r<attempt>/ ONLY (a new directory per attempt; nothing deleted or overwritten) plus, for base/r0/r1, the identity-bound response cache
#          ~/ibm-benchson/eval_runs_extv2/response_cache/<kind>-<identity>/ (reused by requeued attempts and by manual resubmissions; one writer at a time). Per-attempt job log: eval_logs/extv2-eval-<job>-r<attempt>.out
#SBATCH --job-name=extv2-eval
#SBATCH --account=4th-year-proj
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=eval_logs/extv2-eval-%j.out
#SBATCH --open-mode=append

set -uo pipefail
umask 077
fail() { echo "EXTV2 EVAL JOB ABORTED: $*" >&2; exit 10; }

[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
[[ "$SLURM_JOB_ID" =~ ^[1-9][0-9]*$ ]] || fail "invalid job id"
KIND="${KIND:-}"
case "$KIND" in base|r0|r1|r2) ;; *) fail "KIND must be base, r0, r1 or r2";; esac
ATTEMPT="${SLURM_RESTART_COUNT:-0}"
[[ "$ATTEMPT" =~ ^(0|[1-9][0-9]{0,5})$ ]] || fail "invalid restart count"
RUN_ID="extv2-${KIND}-${SLURM_JOB_ID}-r${ATTEMPT}"
ROOT="$SLURM_SUBMIT_DIR"
ATTEMPT_LOG="$ROOT/eval_logs/extv2-eval-${SLURM_JOB_ID}-r${ATTEMPT}.out"
echo "attempt $ATTEMPT of job $SLURM_JOB_ID: per-attempt log $ATTEMPT_LOG"
[ ! -e "$ATTEMPT_LOG" ] || fail "attempt log already exists: $ATTEMPT_LOG"
exec >> "$ATTEMPT_LOG" 2>&1
if [ "$KIND" = r2 ]; then
  JOBREC=$(scontrol show job "$SLURM_JOB_ID") || fail "cannot read the job record to check the requeue setting"
  echo "$JOBREC" | grep -q "Requeue=0" || fail "r2 has no response cache (its activation audit needs real forward passes): submit it with --no-requeue"
fi
SCRIPTS="$ROOT/controlled_experiment/scripts"
DATASET_DIR="${DATASET_DIR:-$ROOT/extv2/dataset}"
GROUPS_DIR="${GROUPS_DIR:-$ROOT/extv2/groups_frozen_472c60324c2b}"
case "$KIND" in
  r0) ADAPTER_DIR="${ADAPTER_DIR:-$HOME/ibm-benchson/r0_runs/r0-24563938-r0/train_output}";;
  r1) TRAIN_RUN_DIR="${TRAIN_RUN_DIR:-$HOME/ibm-benchson/r1_runs/r1-25046669-r0}"; ADAPTER_DIR="${ADAPTER_DIR:-$TRAIN_RUN_DIR/train_output}"; IDENTITY_JSON="${IDENTITY_JSON:-$HOME/ibm-benchson/eval_runs_r1/identity-r1-25046669.json}";;
  r2) TRAIN_RUN_DIR="${TRAIN_RUN_DIR:-$HOME/ibm-benchson/r2_runs/r2-25101417-r0}"; ADAPTER_DIR="${ADAPTER_DIR:-$TRAIN_RUN_DIR/train_output}"; IDENTITY_JSON="${IDENTITY_JSON:-$HOME/ibm-benchson/eval_runs_r2/identity-r2-25101417.json}";;
esac
[ "$KIND" = base ] || [ -f "${ADAPTER_DIR:-/nonexistent}/adapter_model.safetensors" ] || fail "adapter missing: ${ADAPTER_DIR:-unset}"
{ [ "$KIND" = base ] || [ "$KIND" = r0 ] || [ -f "${IDENTITY_JSON:-/nonexistent}" ]; } || fail "identity record missing: ${IDENTITY_JSON:-unset}"
[ -f "$GROUPS_DIR/groups.jsonl" ] && [ -f "$GROUPS_DIR/groups_manifest.json" ] && [ -f "$GROUPS_DIR/features.jsonl" ] || fail "frozen groups directory incomplete: $GROUPS_DIR"
(cd "$GROUPS_DIR" && sha256sum -c SHA256SUMS.txt >/dev/null) || fail "frozen groups checksums do not match: $GROUPS_DIR"
OUT_BASE="$HOME/ibm-benchson/eval_runs_extv2"
EVAL_VENV="${EVAL_VENV:-$HOME/.venvs/benchson-eval}"
[ -f "$SCRIPTS/run_eval_extv2.py" ] && [ -f "$ROOT/lm_eval_tasks/utils.py" ] && [ -f "$DATASET_DIR/manifest.json" ] || fail "transfer root or dataset incomplete: $ROOT / $DATASET_DIR"
[ -f "$ROOT/original_training/reference/results_v2.json" ] && [ -d "$ROOT/data_published" ] || fail "historical reference files missing (the shared preflight modules read them)"
mkdir -p "$OUT_BASE" || fail "cannot create $OUT_BASE"
[ ! -e "$OUT_BASE/$RUN_ID" ] || fail "run directory already exists: $OUT_BASE/$RUN_ID"

# shellcheck disable=SC1091
source "$EVAL_VENV/bin/activate" || fail "cannot activate $EVAL_VENV"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_DATASETS_CACHE="$OUT_BASE/.datasets_cache_$RUN_ID"

echo "job $SLURM_JOB_ID run $RUN_ID kind $KIND on $(hostname) at $(date -Is)"
echo "dataset: $DATASET_DIR"; sha256sum "$DATASET_DIR/manifest.json"
[ -n "${ADAPTER_DIR:-}" ] && sha256sum "$ADAPTER_DIR/adapter_model.safetensors" "$ADAPTER_DIR/adapter_config.json"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv || echo "nvidia-smi failed"
python -m pip freeze > "$OUT_BASE/pip-freeze-$RUN_ID.txt" 2>/dev/null || echo "pip freeze unavailable"

ARGS=(--kind "$KIND" --dataset-dir "$DATASET_DIR" --out-base "$OUT_BASE" --run-id "$RUN_ID" --repo "$ROOT")
[ -n "${ADAPTER_DIR:-}" ] && ARGS+=(--adapter-dir "$ADAPTER_DIR")
[ -n "${TRAIN_RUN_DIR:-}" ] && ARGS+=(--train-run-dir "$TRAIN_RUN_DIR")
[ -n "${IDENTITY_JSON:-}" ] && ARGS+=(--identity-json "$IDENTITY_JSON")
ARGS+=(--groups-jsonl "$GROUPS_DIR/groups.jsonl" --groups-manifest "$GROUPS_DIR/groups_manifest.json")
[ -n "${TOKEN_VERIFICATION_JSON:-}" ] && ARGS+=(--token-verification-json "$TOKEN_VERIFICATION_JSON")
[ -n "${EVAL_PROBE_LONGEST:-}" ] && ARGS+=(--probe-longest "$EVAL_PROBE_LONGEST" --features-jsonl "$GROUPS_DIR/features.jsonl")
[ -n "${SNAPSHOT_DIR:-}" ] && ARGS+=(--snapshot-dir "$SNAPSHOT_DIR")
[ -n "${BATCH_PROBE_JSON:-}" ] && ARGS+=(--batch-probe-json "$BATCH_PROBE_JSON")
# persistent response cache: full evaluations of base, r0 and r1 only (never r2, never a probe or preflight)
if [ "$KIND" != r2 ] && [ -z "${EVAL_PROBE_LONGEST:-}" ] && [ "${EVAL_PREFLIGHT_ONLY:-0}" != "1" ]; then ARGS+=(--response-cache-base "$OUT_BASE/response_cache"); fi
[ "${EVAL_PREFLIGHT_ONLY:-0}" = "1" ] && ARGS+=(--preflight-only)
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 30 > "$OUT_BASE/gpu-$RUN_ID.csv" 2>/dev/null &
MON=$!
# SIGTERM (preemption, requeue) is forwarded so that the evaluator records the attempt and releases the cache lock before the grace period ends
python "$SCRIPTS/run_eval_extv2.py" "${ARGS[@]}" &
PY=$!
trap 'echo "SIGTERM received at $(date -Is); forwarding to the evaluator"; kill -TERM "$PY" 2>/dev/null' TERM
wait "$PY"; RC=$?
while kill -0 "$PY" 2>/dev/null; do wait "$PY"; RC=$?; done
kill "$MON" 2>/dev/null
echo "finished with exit code $RC at $(date -Is)"
exit "$RC"
