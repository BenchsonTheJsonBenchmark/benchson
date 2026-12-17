#!/bin/bash
# Benchson V2 extended test set: GENERATION AND VALIDATION on BGU, two independent vLLM servers in ONE job:
#   generator  openai/gpt-oss-120b            on the first allocated GPU
#   validator  Qwen/Qwen3.5-35B-A3B-FP8       on the second allocated GPU   (deviation from the original 397B validator)
# The pipeline is unchanged (src/run_test_extension.py -> ExtensionRun, frozen manifests, all gates). One persistent run
# directory is shared by every job and every requeue; ExtensionRun resumes from its ledger, so no row is duplicated or lost.
# Attempt-specific files (logs, call logs) are named by RUN_ID=<job>-r<attempt>; the ledger location never changes.
#
#   MODEL_CACHE_DIR=<dir with both models> bash slurm/extension_v2_dual_vllm.sbatch --preflight cluster     (CPU only)
#   MODEL_CACHE_DIR=<dir> sbatch slurm/extension_v2_dual_vllm.sbatch        (submit one job; repeat until the run reports complete)
# Optional: --time=<hh:mm:ss> on sbatch (default below), SCRATCH_DIR, MAX_LLM_CALLS, DRAIN_SEC, RETRY_INTERRUPTED=1,
#   GEN_ATTENTION_BACKEND (generator only, default TRITON_ATTN; FlashInfer failed in the BGU smoke job 25600705),
#   GEN_VLLM_EXTRA_ARGS / VAL_VLLM_EXTRA_ARGS (other extra `vllm serve` flags; GEN must not repeat the attention backend),
#   VLLM_ENGINE_READY_TIMEOUT_S (vLLM engine-core startup wait, default 1800), READY_TIMEOUT_SEC (outer readiness loop, default 3600, at least engine + 600),
#   GEN_GPU_MEMORY_UTILIZATION (0.85) / VAL_GPU_MEMORY_UTILIZATION (0.60), MAX_NUM_SEQS (16).
#   exit codes: 0 run COMPLETE | 2 not complete yet (submit another job) | 3 technical | 10 preflight | 11 vLLM/model
#
# Resources: 2 GPUs (one per server). 8 CPUs: the two servers need a few busy threads each while loading, the runner is
# I/O bound. 40G RAM is a deliberately modest start (the one-model historical job ran in 32G; a second engine adds its own
# CUDA context and loading buffers, and the weights are mmap-ed page cache that the kernel can reclaim). It is MEASURED, not
# assumed: every job logs cgroup memory (logs/extv2-<run>-memory.log, "cgroup memory.peak" lines) and `sacct` shows MaxRSS;
# size --mem from the smoke job's peak (e.g. peak + 25%) with `sbatch --mem=...`. --time 06:00:00 is a starting point, not a
# requirement: the run is resumable at any point and --signal makes the runner drain 10 minutes before the limit.
#SBATCH --job-name=benchson-extv2
#SBATCH --partition=main
#SBATCH --account=4th-year-proj
#SBATCH --qos=normal
#SBATCH --gpus=rtx_pro_6000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --tmp=30G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@600
#SBATCH --output=logs/extv2-%j.out
#SBATCH --open-mode=append

set -uo pipefail
umask 077
HERE_SCRIPT="${BASH_SOURCE[0]}"
if [ "$#" -eq 2 ] && [ "$1" = "--preflight" ] && [[ "$2" = local || "$2" = cluster ]]; then
    MODE="$2"; cd "$(dirname "$HERE_SCRIPT")/.." || { echo "PREFLIGHT FAILED: cannot enter checkout" >&2; exit 10; }
elif [ "$#" -eq 0 ] && [ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    MODE=job; cd "$SLURM_SUBMIT_DIR" || { echo "PREFLIGHT FAILED: cannot enter Slurm submission directory" >&2; exit 10; }
else
    echo "PREFLIGHT FAILED: use --preflight local|cluster outside Slurm" >&2; exit 10
fi
# shellcheck source=slurm/lib_extension_v2_dual.sh
source slurm/lib_extension_v2_dual.sh || { echo "cannot load slurm/lib_extension_v2_dual.sh" >&2; exit 10; }

JOB="${SLURM_JOB_ID:-$$}"
[[ "$JOB" =~ ^[1-9][0-9]*$ ]] || edv_fail "invalid job ID"
ATTEMPT="${SLURM_RESTART_COUNT:-0}"
[[ "$ATTEMPT" =~ ^(0|[1-9][0-9]{0,5})$ ]] || edv_fail "invalid SLURM_RESTART_COUNT"
RUN_ID="${JOB}-r${ATTEMPT}"
CONFIG="${EXT_CONFIG:-configs/test_extension_v2_bgu_vllm.json}"
RUN_DIR="${EXT_RUN_DIR:-outputs/extended_test_v2/run1}"        # persistent: the same for every job and attempt
CALLS_DIR="${RUN_DIR}_calls"
MAX_LLM_CALLS="${MAX_LLM_CALLS:-200000}"                        # local inference costs nothing; this is only a runaway guard per job
DRAIN_SEC="${DRAIN_SEC:-480}"
[[ "$MAX_LLM_CALLS" =~ ^[1-9][0-9]*$ ]] || edv_fail "invalid MAX_LLM_CALLS"
[[ "$DRAIN_SEC" =~ ^[1-9][0-9]*$ ]] && [ "$DRAIN_SEC" -lt 580 ] || edv_fail "DRAIN_SEC must be 1-579 (the Slurm signal arrives 600 s before the limit)"
MEM_PID=""; GEN_PID=""; VAL_PID=""; WORK_PID=""; WATCHDOG_PID=""; TERMED=0; JOB_SCRATCH=""; SCRATCH_INODE=""; SCRATCH_PARENT=""

echo "=== Preflight ($MODE) job=$JOB attempt=$ATTEMPT run=$RUN_ID ==="
edv_prepare
"$BENCHSON_PYTHON" src/run_test_extension.py --config "$CONFIG" --run-dir "$RUN_DIR" > "/dev/null" 2>&1 || edv_fail "dry run of the extension runner failed"
if [ "$MODE" != job ]; then echo "Preflight ($MODE) passed. Windows: generator=$GEN_MAX_MODEL_LEN validator=$VAL_MAX_MODEL_LEN. Nothing was started."; exit 0; fi

mkdir -p logs "$RUN_DIR" "$CALLS_DIR" || edv_fail "cannot create output directories"
trap edv_cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap edv_on_term TERM

# ---- stale run.lock: a killed/preempted attempt leaves it behind. It is MOVED aside (never deleted), and only when the
# recorded owner is provably dead: the same job id (a requeue means the old attempt is gone) or a job squeue no longer lists.
OWNER_FILE="$RUN_DIR/slurm_owner"
if [ -e "$RUN_DIR/run.lock" ]; then
    OLD_JOB=$(awk '{print $1}' "$OWNER_FILE" 2>/dev/null || true)
    if [[ "$OLD_JOB" =~ ^[1-9][0-9]*$ ]] && { [ "$OLD_JOB" = "$JOB" ] || [ -z "$(squeue -h -j "$OLD_JOB" -o %T 2>/dev/null | grep -E 'RUNNING|PENDING|COMPLETING')" ]; }; then
        mv -- "$RUN_DIR/run.lock" "$RUN_DIR/run.lock.stale-${RUN_ID}" || edv_fail "cannot move the stale lock aside"
        echo "stale run.lock (owner job $OLD_JOB is not running) moved to run.lock.stale-${RUN_ID}"
    else
        edv_fail "run.lock exists and its owner (${OLD_JOB:-unknown}) may still be running; nothing was touched"
    fi
fi
echo "$JOB $ATTEMPT $(hostname) $(date -u +%FT%TZ)" > "$OWNER_FILE" || edv_fail "cannot write $OWNER_FILE"

echo "=== GPU ==="; nvidia-smi || exit 11
edv_start_everything

edv_abort_if_termed "server startup"
[ "$(edv_scratch_state)" = ok ] || { edv_scratch_diag "before worker"; echo "scratch lost before the worker could start" >&2; exit 11; }
RETRY_ARGS=(); [ "${RETRY_INTERRUPTED:-0}" = 1 ] && RETRY_ARGS=(--retry-interrupted)
echo "=== Running extension generation (persistent run dir $RUN_DIR, max ${MAX_LLM_CALLS} calls this job) ==="
setsid "$BENCHSON_PYTHON" src/run_test_extension.py --config "$CONFIG" --run-dir "$RUN_DIR" --execute \
    --max-llm-calls "$MAX_LLM_CALLS" --record-calls "$CALLS_DIR/calls_${RUN_ID}.jsonl" ${RETRY_ARGS[@]+"${RETRY_ARGS[@]}"} &
WORK_PID=$!
[ "$TERMED" -eq 0 ] || kill -TERM -- "-$WORK_PID" 2>/dev/null || true   # TERM landed between launch and WORK_PID: forward it
edv_wait_worker
RC=$?
WORK_PID=""
edv_gpu_report "after generation"
echo "run_test_extension.py exit code: $RC (0 = complete, 2 = not complete yet, other = technical failure)"
case "$RC" in 0|2) exit "$RC" ;; *) exit 3 ;; esac
