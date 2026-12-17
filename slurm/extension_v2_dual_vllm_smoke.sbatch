#!/bin/bash
# Technical smoke test for the dual local vLLM setup (same resources, short). Not a benchmark build: its run directory is
# separate, named per job, and its rows are never part of the dataset. See src/smoke_extension_servers.py for the checks.
#
#   MODEL_CACHE_DIR=<dir with both models> bash slurm/extension_v2_dual_vllm_smoke.sbatch --preflight cluster
#   MODEL_CACHE_DIR=<dir> sbatch slurm/extension_v2_dual_vllm_smoke.sbatch
#   exit codes: 0 all checks passed | 1 a check failed (see logs/extv2-smoke-<run>.json) | 10 preflight | 11 vLLM/model
#SBATCH --job-name=benchson-extv2-smoke
#SBATCH --partition=main
#SBATCH --account=4th-year-proj
#SBATCH --qos=normal
#SBATCH --gpus=rtx_pro_6000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --tmp=30G
#SBATCH --time=01:30:00
#SBATCH --output=logs/extv2-smoke-%j.out
#SBATCH --open-mode=append

set -uo pipefail
umask 077
if [ "$#" -eq 2 ] && [ "$1" = "--preflight" ] && [[ "$2" = local || "$2" = cluster ]]; then
    MODE="$2"; cd "$(dirname "${BASH_SOURCE[0]}")/.." || { echo "PREFLIGHT FAILED: cannot enter checkout" >&2; exit 10; }
elif [ "$#" -eq 0 ] && [ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    MODE=job; cd "$SLURM_SUBMIT_DIR" || { echo "PREFLIGHT FAILED: cannot enter Slurm submission directory" >&2; exit 10; }
else
    echo "PREFLIGHT FAILED: use --preflight local|cluster outside Slurm" >&2; exit 10
fi
source slurm/lib_extension_v2_dual.sh || { echo "cannot load slurm/lib_extension_v2_dual.sh" >&2; exit 10; }

JOB="${SLURM_JOB_ID:-$$}"
[[ "$JOB" =~ ^[1-9][0-9]*$ ]] || edv_fail "invalid job ID"
ATTEMPT="${SLURM_RESTART_COUNT:-0}"
[[ "$ATTEMPT" =~ ^(0|[1-9][0-9]{0,5})$ ]] || edv_fail "invalid SLURM_RESTART_COUNT"
RUN_ID="${JOB}-r${ATTEMPT}"
CONFIG="${EXT_CONFIG:-configs/test_extension_v2_bgu_vllm.json}"
SMOKE_RUN_DIR="outputs/extended_test_v2/smoke_${RUN_ID}"
SMOKE_REPORT="logs/extv2-smoke-${RUN_ID}.json"
SMOKE_CANDIDATES="${SMOKE_CANDIDATES:-6}"
DRAIN_SEC=60
MEM_PID=""; GEN_PID=""; VAL_PID=""; WORK_PID=""; WATCHDOG_PID=""; TERMED=0; JOB_SCRATCH=""; SCRATCH_INODE=""; SCRATCH_PARENT=""

echo "=== Smoke preflight ($MODE) job=$JOB attempt=$ATTEMPT run=$RUN_ID ==="
edv_prepare
if [ "$MODE" != job ]; then echo "Smoke preflight ($MODE) passed. Nothing was started."; exit 0; fi
mkdir -p logs || edv_fail "cannot create logs"
for path in "$SMOKE_RUN_DIR" "$SMOKE_REPORT"; do [[ ! -e "$path" && ! -L "$path" ]] || edv_fail "job path already exists: $path"; done
trap edv_cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap edv_on_term TERM

echo "=== GPU ==="; nvidia-smi || exit 11
edv_start_everything
edv_abort_if_termed "server startup"
[ "$(edv_scratch_state)" = ok ] || { edv_scratch_diag "before worker"; echo "scratch lost before the worker could start" >&2; exit 11; }
echo "=== Smoke checks ==="
setsid "$BENCHSON_PYTHON" src/smoke_extension_servers.py --config "$CONFIG" --report "$SMOKE_REPORT" \
    --run-dir "$SMOKE_RUN_DIR" --candidates "$SMOKE_CANDIDATES" &
WORK_PID=$!
[ "$TERMED" -eq 0 ] || kill -TERM -- "-$WORK_PID" 2>/dev/null || true   # TERM landed between launch and WORK_PID: forward it
edv_wait_worker
RC=$?
WORK_PID=""
edv_gpu_report "after smoke"
echo "smoke exit code: $RC (report: $SMOKE_REPORT)"
exit "$RC"
