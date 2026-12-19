#!/bin/bash
# Replace exactly one file (run_eval_extv2.py) in the isolated root ~/ibm-benchson/extv2_eval_root and record the change in its integrity list. Run on the Mac.
set -euo pipefail
cd "$(dirname "$0")" && cd "$(git rev-parse --show-toplevel)"
BGU="${BGU_SSH:?set BGU_SSH to your BGU login as user@host}"
P=controlled_experiment/deploy/extv2/patches/probe_fix
F=controlled_experiment/scripts/run_eval_extv2.py
OLD=b052da5fa4138e18cc4b98b96ca0e5fb695714ff1ff4032edc2280ac14c4809e
NEW=$(cut -d' ' -f1 "$P/SHA256SUMS.txt")
shasum -a 256 -c "$P/SHA256SUMS.txt"
scp "$F" "$BGU":ibm-benchson/extv2_eval_root/run_eval_extv2.py.new
ssh "$BGU" "OLD=$OLD NEW=$NEW bash -s" <<'REMOTE'
set -euo pipefail
trap 'echo "PATCH STOPPED at line $LINENO: the root may be partially updated; read PATCH_LOG.txt (it starts with a BEGIN line)" >&2' ERR
cd ~/ibm-benchson/extv2_eval_root
F=controlled_experiment/scripts/run_eval_extv2.py
[ "$(sha256sum $F | cut -d' ' -f1)" = "$OLD" ] || { echo "deployed file is not the expected old version"; exit 1; }
[ "$(sha256sum run_eval_extv2.py.new | cut -d' ' -f1)" = "$NEW" ] || { echo "uploaded file hash mismatch"; exit 1; }
sha256sum -c SHA256SUMS.extv2_root > /tmp/extv2_p1.$$ || { grep -v ': OK$' /tmp/extv2_p1.$$; echo "FIRST DEPLOYMENT NOT INTACT"; exit 1; }
# the new list is built and checked BEFORE anything is changed (exact line match; no sed, so no delimiter problem with the "/" of the path)
awk -v old="$OLD  $F" -v new="$NEW  $F" '$0==old{print new; c++; next}{print} END{exit c!=1}' SHA256SUMS.extv2_root > /tmp/extv2_p1_list.$$
printf '%s  BEGIN probe fix %s -> %s\n' "$(date -u +%FT%TZ)" "$OLD" "$NEW" >> PATCH_LOG.txt
chmod u+w . controlled_experiment/scripts
cp -p $F run_eval_extv2.py.old_$OLD
mv run_eval_extv2.py.new $F
chmod a-w $F controlled_experiment/scripts
cp -p SHA256SUMS.extv2_root SHA256SUMS.extv2_root.before_probe_fix
chmod u+w SHA256SUMS.extv2_root
cat /tmp/extv2_p1_list.$$ > SHA256SUMS.extv2_root
chmod a-w SHA256SUMS.extv2_root
printf '%s  DONE %s  replaced %s (R0 probe fix, job 25672742); previous list: SHA256SUMS.extv2_root.before_probe_fix\n' "$(date -u +%FT%TZ)" "$NEW" "$OLD" >> PATCH_LOG.txt
rm -f /tmp/extv2_p1.$$ /tmp/extv2_p1_list.$$
sha256sum -c SHA256SUMS.extv2_root | grep -vc ': OK$' || true
sha256sum -c SHA256SUMS.supplement_r2_historical | grep -vc ': OK$' || true
sha256sum $F
REMOTE
