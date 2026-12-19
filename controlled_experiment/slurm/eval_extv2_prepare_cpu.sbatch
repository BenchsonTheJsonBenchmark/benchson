#!/bin/bash
# Extended Test Set V2: CPU-only preparation on BGU (loads no model, no GPU, no network): token verification with the ACTUAL evaluation tokenizer and chat template, context-window check, and a dry run
# of every evaluation kind. Writes ONLY to ~/ibm-benchson/eval_runs_extv2/prep-<job>/ (new directory). Submit from the evaluation transfer root:
#     mkdir -p eval_logs && sbatch controlled_experiment/slurm/eval_extv2_prepare_cpu.sbatch
#SBATCH --job-name=extv2-prep
#SBATCH --account=4th-year-proj
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=eval_logs/extv2-prep-%j.out

set -uo pipefail
umask 077
fail() { echo "EXTV2 PREP ABORTED: $*" >&2; exit 10; }
[ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ] || fail "run through sbatch only"
ROOT="$SLURM_SUBMIT_DIR"; SCRIPTS="$ROOT/controlled_experiment/scripts"
DATASET_DIR="${DATASET_DIR:-$ROOT/extv2/dataset}"
GROUPS_DIR="${GROUPS_DIR:-$ROOT/extv2/groups_frozen_472c60324c2b}"
EVAL_VENV="${EVAL_VENV:-$HOME/.venvs/benchson-eval}"
SNAPSHOT_DIR="${SNAPSHOT_DIR:-$HOME/.cache/huggingface/hub/models--ibm-granite--granite-4.1-3b/snapshots/c0650403e44e78ec0262dab1c90914c65b196c4e}"
OUT="$HOME/ibm-benchson/eval_runs_extv2/prep-$SLURM_JOB_ID"
[ -d "$SNAPSHOT_DIR" ] || fail "base-model snapshot missing: $SNAPSHOT_DIR"
(cd "$GROUPS_DIR" && sha256sum -c SHA256SUMS.txt) || fail "frozen groups checksums"
mkdir -p "$HOME/ibm-benchson/eval_runs_extv2" && mkdir "$OUT" || fail "cannot create $OUT"
# shellcheck disable=SC1091
source "$EVAL_VENV/bin/activate" || fail "cannot activate $EVAL_VENV"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
H="$HOME/ibm-benchson"
R0A="$H/r0_runs/r0-24563938-r0/train_output"
R1RUN="$H/r1_runs/r1-25046669-r0"; R1ID="$H/eval_runs_r1/identity-r1-25046669.json"
R2RUN="$H/r2_runs/r2-25101417-r0";  R2ID="$H/eval_runs_r2/identity-r2-25101417.json"
R2RETRO="${R2_RETRO_RECORD:-$H/r2_retro/retro-25128435/r2_retro_verification.json}"
R2PROBE="${BATCH_PROBE_JSON:-$H/eval_runs_r2/eval-r2-25128555-r0/batch_probe/batch_probe.json}"
# every historical input that the four variants need must exist (a missing one is a hard failure, not a skipped check)
MISSING=0
for f in "$SNAPSHOT_DIR/config.json" "$SNAPSHOT_DIR/tokenizer.json" "$SNAPSHOT_DIR/tokenizer_config.json" \
         "$R0A/adapter_model.safetensors" "$R0A/adapter_config.json" \
         "$R1RUN/train_output/adapter_model.safetensors" "$R1RUN/train_output/adapter_config.json" "$R1ID" \
         "$R2RUN/train_output/adapter_model.safetensors" "$R2RUN/train_output/adapter_config.json" "$R2ID" "$R2RETRO" "$R2PROBE" \
         "$R2RUN/status.json" "$R2RUN/run_metadata.json" "$R2RUN/checks.json" "$R2RUN/checksums.json" "$R2RUN/gate.json"; do
  if [ -f "$f" ]; then echo "present: $f"; else echo "MISSING: $f"; MISSING=1; fi
done
sha256sum "$R0A/adapter_model.safetensors" "$R1RUN/train_output/adapter_model.safetensors" "$R2RUN/train_output/adapter_model.safetensors" "$R1ID" "$R2ID" "$R2RETRO" "$R2PROBE" 2>&1 | tee "$OUT/input_sha256.txt"
grep -E "max_position_embeddings" "$SNAPSHOT_DIR/config.json" | tee "$OUT/snapshot_config_context.txt"
python - <<'PYEOF' | tee "$OUT/runtime_versions.txt"
import lm_eval, transformers, peft
print("lm_eval", lm_eval.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
PYEOF
python "$SCRIPTS/extv2_verify_tokens.py" --dataset-dir "$DATASET_DIR" --features-jsonl "$GROUPS_DIR/features.jsonl" --groups-manifest "$GROUPS_DIR/groups_manifest.json" \
  --snapshot-dir "$SNAPSHOT_DIR" --repo "$ROOT" --out "$OUT/token_verification.json"; RC=$?
echo "token verification exit code $RC"
python "$SCRIPTS/extv2_cache.py" --dir "$H/eval_runs_extv2/response_cache" > "$OUT/response_cache_fs_check.json" 2> "$OUT/response_cache_fs_check.err"; CRC=$?
echo "response cache filesystem check exit code $CRC (sqlite write/commit/reopen, SIGKILL recovery, O_EXCL lock) on $H/eval_runs_extv2/response_cache"
FAIL=0
[ $CRC -eq 0 ] || FAIL=1
for K in base r0 r1 r2; do
  ARGS=(--kind $K --dataset-dir "$DATASET_DIR" --out-base "$H/eval_runs_extv2" --run-id "extv2-$K-$SLURM_JOB_ID-r0" --repo "$ROOT" --groups-jsonl "$GROUPS_DIR/groups.jsonl" --snapshot-dir "$SNAPSHOT_DIR" --dry-run)
  [ $K = r2 ] || ARGS+=(--response-cache-base "$H/eval_runs_extv2/response_cache")
  case $K in
    r0) ARGS+=(--adapter-dir "$R0A");;
    r1) ARGS+=(--adapter-dir "$R1RUN/train_output" --train-run-dir "$R1RUN" --identity-json "$R1ID");;
    r2) ARGS+=(--adapter-dir "$R2RUN/train_output" --train-run-dir "$R2RUN" --identity-json "$R2ID" --retro-record "$R2RETRO" --batch-probe-json "$R2PROBE");;
  esac
  python "$SCRIPTS/run_eval_extv2.py" "${ARGS[@]}" > "$OUT/dry_run_$K.json" 2> "$OUT/dry_run_$K.err"; DR=$?
  echo "dry run $K exit code $DR (adapter location/identity/training-run records$([ $K = r2 ] && echo ", retro record and batch-probe binding") verified when 0)"
  [ $DR -eq 0 ] || { FAIL=1; cat "$OUT/dry_run_$K.err"; }
  if [ $K != r2 ]; then python -c "import json,sys; r=json.load(open(sys.argv[1])); sys.exit(0 if (r.get('response_cache') or {}).get('identity_sha256') else 1)" "$OUT/dry_run_$K.json" || { echo "no response cache identity for $K"; FAIL=1; }; fi
done
echo "SUMMARY: cache_fs_rc=$CRC token_verification_rc=$RC missing_inputs=$MISSING failed_dry_runs=$FAIL"
echo "outputs in $OUT"
[ $RC -eq 0 ] && [ $MISSING -eq 0 ] && [ $FAIL -eq 0 ] && { echo "EXTV2 PREP PASSED"; exit 0; }
echo "EXTV2 PREP FAILED"; exit 1
