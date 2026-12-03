#!/bin/bash
# R2 full-training prerequisite GATE on a CPU node (reads only, trains nothing, writes one small JSON record). Run it BEFORE r2_train.sbatch, from the transfer root:
#     mkdir -p r2_logs && sbatch --partition=<your CPU partition> --export=ALL,R2_SMOKE_RUN_DIR=$HOME/ibm-benchson/r2_smoke_runs/r2smoke-25100700-r0 controlled_experiment/slurm/r2_gate_cpu.sbatch
# Prints "R2 FULL GATE PASS" only when: the R1 manifest is the full one, the CPU check PASSed for it, the smoke run is COMPLETED with all checks passing and the same scripts, and the lm-eval
# activation probe of that smoke run PASSed (re-checked from its raw summary and bound to the smoke adapter). It is the same function the full runner calls before creating anything.
#SBATCH --job-name=r2-gate
#SBATCH --account=4th-year-proj
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=r2_logs/r2-gate-%j.out
set -uo pipefail
umask 077
fail() { echo "R2 GATE JOB ABORTED: $*" >&2; exit 10; }
[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
ROOT="$SLURM_SUBMIT_DIR"
R1_INPUTS="${R1_INPUTS_DIR:-$HOME/ibm-benchson/r1_inputs_v1}"
SMOKE_INPUTS="${R2_SMOKE_INPUTS_DIR:-$HOME/ibm-benchson/r2_smoke_inputs_v1}"
CPU_SUMMARY="${R2_CPU_CHECK_SUMMARY:-$HOME/ibm-benchson/r2_cpu_check/25099573/summary.json}"
SMOKE_RUN="${R2_SMOKE_RUN_DIR:-}"
[ -n "$SMOKE_RUN" ] && [ -d "$SMOKE_RUN" ] || fail "R2_SMOKE_RUN_DIR must be the smoke run directory"
OUT_DIR="$HOME/ibm-benchson/r2_gate_records"
mkdir -p "$OUT_DIR" || fail "cannot create $OUT_DIR"
python3 "$ROOT/controlled_experiment/scripts/r2_full.py" gate --inputs-dir "$R1_INPUTS" --smoke-run-dir "$SMOKE_RUN" --smoke-inputs-dir "$SMOKE_INPUTS" --cpu-check-summary "$CPU_SUMMARY" --json "$OUT_DIR/gate-$SLURM_JOB_ID.json"
RC=$?
echo "gate exit code $RC; record $OUT_DIR/gate-$SLURM_JOB_ID.json"
exit "$RC"
