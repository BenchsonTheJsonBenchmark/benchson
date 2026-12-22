#!/bin/bash
# Stage and copy the isolated JSONSchemaBench evaluation root to BGU. Run on the Mac from anywhere inside the repository. Creates ONLY ~/ibm-benchson/jsb_eval_root on BGU (refuses if it exists).
# Touches no other root (eval_root, r1_root, extv2_root), no result directory, no adapter, no model cache. Does NOT submit jobs. Needs: ssh access to BGU.
# STAGE_ONLY=<new empty dir> stages and verifies locally without any ssh (used by the tests and for review).
set -euo pipefail
cd "$(dirname "$0")" && cd "$(git rev-parse --show-toplevel)"
M=controlled_experiment/deploy/jsb
STAGE="${STAGE_ONLY:-$(mktemp -d /tmp/jsb_eval_root.XXXXXX)}"
[ -z "${STAGE_ONLY:-}" ] || { [ -d "$STAGE" ] && [ -z "$(ls -A "$STAGE")" ] || { echo "STAGE_ONLY must be an existing empty directory"; exit 1; }; }
# 1. code, derived-task sources, frozen manifests from the working tree; the three JSB subsets from outputs/ (renamed jsb/...)
grep -v '^jsb/' "$M/FILES.txt" > "$STAGE/code_files.txt"
COPYFILE_DISABLE=1 tar -cf - -T "$STAGE/code_files.txt" | tar -xf - -C "$STAGE"
mkdir -p "$STAGE/jsb"
grep '^jsb/' "$M/FILES.txt" | while read -r f; do mkdir -p "$STAGE/$(dirname "$f")"; cp "outputs/${f#jsb/}" "$STAGE/$f"; done
# 2. the staged tree must equal the reviewed manifest exactly
( cd "$STAGE" && find . -type f -not -name code_files.txt | sed 's|^\./||' | sort > "$STAGE/../jsb_stage_files.$$" )
diff <(sort "$M/FILES.txt") "$STAGE/../jsb_stage_files.$$" && echo "file list identical to FILES.txt"
( cd "$STAGE" && shasum -a 256 -c "$OLDPWD/$M/SHA256SUMS.txt" > "$STAGE/../jsb_stage_check.$$" ) || { grep -v ': OK$' "$STAGE/../jsb_stage_check.$$"; echo "checksum mismatch"; exit 1; }
echo "all staged files match SHA256SUMS.txt"
( cd "$STAGE/jsb/jsb_full_5bd0f46" && shasum -a 256 -c SHA256SUMS_jsb_5bd0f46.txt 2>&1 | grep -E "Github_(easy|medium|hard)/" | grep -v ': OK$' ) && { echo "JSB checksum mismatch"; exit 1; } || echo "JSB parquet files match the pinned revision's checksums"
if grep -E 'safetensors|\.pt$|r[012]_results|publication_staging|discordant|\.idea|claude/|\.env|predictions' "$STAGE/../jsb_stage_files.$$"; then echo "excluded pattern present"; exit 1; fi
echo "no excluded patterns"
rm -f "$STAGE/code_files.txt" "$STAGE/../jsb_stage_files.$$" "$STAGE/../jsb_stage_check.$$"
[ -z "${STAGE_ONLY:-}" ] || { echo "staged in $STAGE (no transfer)"; exit 0; }
BGU="${BGU_SSH:?set BGU_SSH to your BGU login as user@host}"
# 3. transfer (fails if the target exists)
ssh "$BGU" 'set -e; [ ! -e ~/ibm-benchson/jsb_eval_root ] || { echo "jsb_eval_root already exists"; exit 1; }; mkdir -p ~/ibm-benchson/jsb_eval_root'
( cd "$STAGE" && COPYFILE_DISABLE=1 tar -cf - . ) | ssh "$BGU" 'tar -xf - -C ~/ibm-benchson/jsb_eval_root'
scp "$M/SHA256SUMS.txt" "$BGU":ibm-benchson/jsb_eval_root/SHA256SUMS.jsb_root
ssh "$BGU" 'cd ~/ibm-benchson/jsb_eval_root && sha256sum -c SHA256SUMS.jsb_root | grep -vc ": OK$"; find . -type f | wc -l'     # expect 0 and the FILES.txt count + 1
ssh "$BGU" 'cd ~/ibm-benchson/jsb_eval_root && chmod -R a-w controlled_experiment lm_eval_tasks jsb && mkdir -p eval_logs && echo read-only code, manifests and JSB data; ls'
rm -rf "$STAGE"
