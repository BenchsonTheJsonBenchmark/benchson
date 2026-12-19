#!/bin/bash
# Stage and copy the isolated V2 evaluation root to BGU. Run on the Mac from the repository root. Creates ONLY ~/ibm-benchson/extv2_eval_root on BGU
# (refuses if it exists). Touches no historical root (eval_root, r1_root, extv2_root), no historical result directory, no adapter, no model cache.
# Does NOT submit jobs. Needs: ssh access to BGU, the local archive below.
set -euo pipefail
cd "$(dirname "$0")" && cd "$(git rev-parse --show-toplevel)"
BGU="${BGU_SSH:?set BGU_SSH to your BGU login as user@host}"
M=controlled_experiment/deploy/extv2
ARCH=outputs/extended_test_v2/backup/benchson_extv2_472c60324c2b.tar.gz
ARCH_SHA=c865bcf97c4af0b9d8355b80778bc04c60ece149ed0788356767f4ac7395db07
STAGE=$(mktemp -d /tmp/extv2_eval_root.XXXXXX)

# 1. the archive is the reference copy of the frozen dataset
[ "$(shasum -a 256 "$ARCH" | cut -d' ' -f1)" = "$ARCH_SHA" ] || { echo "archive sha256 mismatch"; exit 1; }

# 2. stage: code + task files from the working tree, dataset from the archive, frozen groups
grep -v '^extv2/' "$M/FILES.txt" > "$STAGE/code_files.txt"
COPYFILE_DISABLE=1 tar -cf - -T "$STAGE/code_files.txt" | tar -xf - -C "$STAGE"
mkdir -p "$STAGE/extv2"
tar -xzf "$ARCH" -C "$STAGE/extv2" dataset            # only dataset/, not run1/
mkdir -p "$STAGE/extv2/groups_frozen_472c60324c2b"
cp outputs/extended_test_v2/groups_frozen_472c60324c2b/{features.jsonl,groups.jsonl,groups_manifest.json,summary.json,SHA256SUMS.txt} "$STAGE/extv2/groups_frozen_472c60324c2b/"

# 3. the staged tree must equal the reviewed manifest exactly
( cd "$STAGE" && find . -type f -not -name code_files.txt | sed 's|^\./||' | sort > /tmp/extv2_stage_files.txt )
diff <(sort "$M/FILES.txt") /tmp/extv2_stage_files.txt && echo "file list identical to FILES.txt"
( cd "$STAGE" && shasum -a 256 -c "$OLDPWD/$M/SHA256SUMS.txt" > /tmp/extv2_stage_check.out ) || { grep -v ': OK$' /tmp/extv2_stage_check.out; echo "checksum mismatch"; exit 1; }
echo "all staged files match SHA256SUMS.txt"
( cd "$STAGE/extv2/dataset" && shasum -a 256 -c SHA256SUMS.txt > /tmp/extv2_stage_check2.out ) || { grep -v ': OK$' /tmp/extv2_stage_check2.out; echo "dataset checksum mismatch"; exit 1; }
echo "dataset matches its own SHA256SUMS.txt"
if grep -E 'safetensors|\.pt$|r[012]_results|publication_staging|discordant|\.idea|claude/|\.env' /tmp/extv2_stage_files.txt; then echo "excluded pattern present"; exit 1; fi
echo "no excluded patterns"

# 4. transfer (fails if the target exists)
ssh "$BGU" 'set -e; [ ! -e ~/ibm-benchson/extv2_eval_root ] || { echo "extv2_eval_root already exists"; exit 1; }; mkdir -p ~/ibm-benchson/extv2_eval_root'
( cd "$STAGE" && COPYFILE_DISABLE=1 tar -cf - $(cat /tmp/extv2_stage_files.txt) ) | ssh "$BGU" 'tar -xf - -C ~/ibm-benchson/extv2_eval_root'
scp "$M/SHA256SUMS.txt" "$BGU":ibm-benchson/extv2_eval_root/SHA256SUMS.extv2_root
ssh "$BGU" 'cd ~/ibm-benchson/extv2_eval_root && sha256sum -c SHA256SUMS.extv2_root | grep -vc ": OK$"; find . -type f | wc -l'   # expect 0 and 73
ssh "$BGU" 'cd ~/ibm-benchson/extv2_eval_root/extv2/dataset && sha256sum -c SHA256SUMS.txt | grep -vc ": OK$"; cd ../groups_frozen_472c60324c2b && sha256sum -c SHA256SUMS.txt | grep -vc ": OK$"'   # expect 0 and 0
ssh "$BGU" 'cd ~/ibm-benchson/extv2_eval_root && chmod -R a-w controlled_experiment lm_eval_tasks extv2 && mkdir -p eval_logs && echo read-only code, dataset and groups; ls'
rm -rf "$STAGE"
