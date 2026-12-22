#!/bin/bash
# JSONSchemaBench evaluation: CPU-only preparation on BGU (loads no model, no GPU, no network): frozen-manifest and JSB-file checks, a dry run of every kind x budget (adapter identity,
# derived task directory, cache identity, exact lm-eval command), and the response-cache filesystem check on the JSB cache base. Writes ONLY to ~/ibm-benchson/eval_runs_jsb/prep-<job>/.
# Submit from the JSB transfer root:   mkdir -p eval_logs && sbatch controlled_experiment/slurm/eval_jsb_prepare_cpu.sbatch
#SBATCH --job-name=jsb-prep
#SBATCH --account=4th-year-proj
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=eval_logs/jsb-prep-%j.out

set -uo pipefail
umask 077
fail() { echo "JSB PREP ABORTED: $*" >&2; exit 10; }
[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
ROOT="$SLURM_SUBMIT_DIR"; SCRIPTS="$ROOT/controlled_experiment/scripts"
JSB_DIR="${JSB_DIR:-$ROOT/jsb/jsb_full_5bd0f46}"
MANIFEST_DIR="${MANIFEST_DIR:-$ROOT/controlled_experiment/jsb_eval/frozen}"
EVAL_VENV="${EVAL_VENV:-$HOME/.venvs/benchson-eval}"
SNAPSHOT_DIR="${SNAPSHOT_DIR:-$HOME/.cache/huggingface/hub/models--ibm-granite--granite-4.1-3b/snapshots/c0650403e44e78ec0262dab1c90914c65b196c4e}"
H="$HOME/ibm-benchson"; OUT="$H/eval_runs_jsb/prep-$SLURM_JOB_ID"
[ -d "$SNAPSHOT_DIR" ] || fail "base-model snapshot missing: $SNAPSHOT_DIR"
(cd "$MANIFEST_DIR" && sha256sum -c SHA256SUMS.txt) || fail "frozen manifest checksums"
mkdir -p "$H/eval_runs_jsb" && mkdir "$OUT" || fail "cannot create $OUT"
# shellcheck disable=SC1091
source "$EVAL_VENV/bin/activate" || fail "cannot activate $EVAL_VENV"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
R0A="$H/r0_runs/r0-24563938-r0/train_output"
R1RUN="$H/r1_runs/r1-25046669-r0"; R1ID="$H/eval_runs_r1/identity-r1-25046669.json"
python - <<'PYEOF' | tee "$OUT/runtime_versions.txt"
import importlib.metadata as m
for p in ("lm_eval", "transformers", "peft", "torch", "jsonschema", "datasets", "pyarrow", "pyyaml", "rfc3339-validator", "rfc3987", "idna", "jsonpointer", "uri-template", "webcolors", "isoduration", "fqdn"):
    try: print(p, m.version(p))
    except m.PackageNotFoundError: print(p, "NOT INSTALLED")
PYEOF
CRC=0; python "$SCRIPTS/extv2_cache.py" --dir "$H/eval_runs_jsb/response_cache" > "$OUT/response_cache_fs_check.json" 2> "$OUT/response_cache_fs_check.err" || CRC=$?
echo "response cache filesystem check exit code $CRC on $H/eval_runs_jsb/response_cache"
FAIL=0
for B in 256 4096; do for K in base r0 r1; do
  ARGS=(--kind $K --budget $B --jsb-dir "$JSB_DIR" --manifest-dir "$MANIFEST_DIR" --out-base "$H/eval_runs_jsb" --run-id "jsb-$K-b$B-$SLURM_JOB_ID-r0" --snapshot-dir "$SNAPSHOT_DIR" --response-cache-base "$H/eval_runs_jsb/response_cache" --dry-run)
  case $K in r0) ARGS+=(--adapter-dir "$R0A");; r1) ARGS+=(--adapter-dir "$R1RUN/train_output" --train-run-dir "$R1RUN" --identity-json "$R1ID");; esac
  python "$SCRIPTS/run_eval_jsb.py" "${ARGS[@]}" > "$OUT/dry_run_${K}_b$B.json" 2> "$OUT/dry_run_${K}_b$B.err"; DR=$?
  echo "dry run $K budget $B exit code $DR"
  [ $DR -eq 0 ] || { FAIL=1; cat "$OUT/dry_run_${K}_b$B.err"; }
done; done
echo "SUMMARY: cache_fs_rc=$CRC failed_dry_runs=$FAIL"
echo "outputs in $OUT"
[ $CRC -eq 0 ] && [ $FAIL -eq 0 ] && { echo "JSB PREP PASSED"; exit 0; }
echo "JSB PREP FAILED"; exit 1
