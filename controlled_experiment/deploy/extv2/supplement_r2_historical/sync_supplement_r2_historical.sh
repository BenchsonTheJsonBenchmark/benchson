#!/bin/bash
# Add the historical files that the R2 retrospective-verification gate and the evaluation job guard need to the EXISTING isolated root ~/ibm-benchson/extv2_eval_root.
# Adds 14 new files only (refuses if any already exists); never changes a file of the first deployment, the dataset or the frozen groups; does not weaken any gate. Run on the Mac from anywhere.
set -euo pipefail
cd "$(dirname "$0")" && cd "$(git rev-parse --show-toplevel)"
BGU="${BGU_SSH:?set BGU_SSH to your BGU login as user@host}"
S=controlled_experiment/deploy/extv2/supplement_r2_historical
RETRO='$HOME/ibm-benchson/r2_retro/retro-25128435/r2_retro_verification.json'

# 1. local: exactly the reviewed files, byte for byte, and the 10 retro-gate scripts equal the hashes the BGU record states
shasum -a 256 -c "$S/SHA256SUMS.txt"
[ "$(wc -l < "$S/FILES.txt" | tr -d ' ')" = 14 ] || { echo "unexpected file list"; exit 1; }
if grep -E 'safetensors|\.pt$|\.env|claude/|r[012]_results|publication_staging|discordant' "$S/FILES.txt"; then echo "excluded pattern"; exit 1; fi

# 2. remote pre-check: the first deployment is intact and none of the 14 targets exists
scp "$S/SHA256SUMS.txt" "$BGU":ibm-benchson/extv2_eval_root/SHA256SUMS.supplement_r2_historical.tmp
ssh "$BGU" 'bash -s' <<'REMOTE'
set -euo pipefail
cd ~/ibm-benchson/extv2_eval_root
[ ! -e SHA256SUMS.supplement_r2_historical ] || { echo "supplement already installed"; exit 1; }
sha256sum -c SHA256SUMS.extv2_root > /tmp/extv2_root_check.$$ || { grep -v ': OK$' /tmp/extv2_root_check.$$; echo "FIRST DEPLOYMENT NOT INTACT"; exit 1; }
echo "first deployment intact: $(grep -c ': OK$' /tmp/extv2_root_check.$$) files OK"
awk '{print $2}' SHA256SUMS.supplement_r2_historical.tmp | while read -r f; do [ ! -e "$f" ] || { echo "target exists: $f"; exit 1; }; done
echo "none of the 14 targets exists"
REMOTE

# 3. transfer: new files only
COPYFILE_DISABLE=1 tar -cf - -T "$S/FILES.txt" > /tmp/extv2_supplement.tar
ssh "$BGU" 'bash -s' <<'REMOTE'
set -euo pipefail
cd ~/ibm-benchson/extv2_eval_root
chmod u+w . controlled_experiment controlled_experiment/scripts      # the first deployment made these read-only
mkdir -p controlled_experiment/historical/job25101417 original_training/reference data_published/7962b0947f7d
REMOTE
ssh "$BGU" 'tar -xf - -C ~/ibm-benchson/extv2_eval_root' < /tmp/extv2_supplement.tar
ssh "$BGU" 'bash -s' <<REMOTE
set -euo pipefail
cd ~/ibm-benchson/extv2_eval_root
mv SHA256SUMS.supplement_r2_historical.tmp SHA256SUMS.supplement_r2_historical
# 4. verify on BGU: supplement checksums, first deployment unchanged, and the retro gate's own record
sha256sum -c SHA256SUMS.supplement_r2_historical | grep -vc ': OK\$' || true
sha256sum -c SHA256SUMS.extv2_root | grep -vc ': OK\$' || true
\$HOME/.venvs/benchson-eval/bin/python - <<'PY'
import hashlib, json, os
rec = json.load(open(os.path.expanduser("~/ibm-benchson/r2_retro/retro-25128435/r2_retro_verification.json")))["content"]["code"]["recorded_script_sha256"]
root = os.path.expanduser("~/ibm-benchson/extv2_eval_root/controlled_experiment")
bad = []
for n, h in sorted(rec.items()):
    p = os.path.join(root, "historical/job25101417/r2_full.py" if n == "r2_full.py" else "scripts/" + n)
    ok = os.path.isfile(p) and hashlib.sha256(open(p, "rb").read()).hexdigest() == h
    print("OK " if ok else "BAD", n)
    if not ok: bad.append(n)
print("retro-record script hashes:", "ALL MATCH" if not bad else "MISMATCH " + str(bad))
PY
# 5. lock again
chmod -R a-w controlled_experiment original_training data_published
find . -type f | wc -l
REMOTE
rm -f /tmp/extv2_supplement.tar
