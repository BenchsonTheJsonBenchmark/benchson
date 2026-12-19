#!/bin/bash
# RECOVERY for the incomplete bookkeeping of the run_eval_extv2.py probe fix (2026-12-19): the corrected file was installed but sync_patch.sh stopped at its sed command (the "/" in the path ended the
# s/// expression), so SHA256SUMS.extv2_root still lists the old hash and PATCH_LOG.txt was never written. This script changes ONLY the integrity list and the patch log, and only after every check below passed.
# Nothing is bypassed: the other listed files are verified against the unchanged list, and the installed runner is verified against the approved probe-fix hash recorded in THIS PATCH'S OWN records (SHA256SUMS.txt and
# CHANGES.md in this directory), not against the BGU list and NOT against the working-tree file of the repository, which has moved on (it now contains the response-cache changes) and is deliberately not compared.
# The runner is additionally re-derived on BGU: the kept backup (old hash) with the two documented one-line edits must hash to the approved value. Run on the Mac.
set -euo pipefail
cd "$(dirname "$0")" && cd "$(git rev-parse --show-toplevel)"
BGU="${BGU_SSH:?set BGU_SSH to your BGU login as user@host}"
P=controlled_experiment/deploy/extv2/patches/probe_fix
OLD=b052da5fa4138e18cc4b98b96ca0e5fb695714ff1ff4032edc2280ac14c4809e
NEW=$(cut -d' ' -f1 "$P/SHA256SUMS.txt")
[ "$NEW" = 1f4c784e1350d74f126e51577704ddf2db3d4495222dbc504873c5c2a68bea91 ] || { echo "approved hash record changed"; exit 1; }
grep -q "$NEW" "$P/CHANGES.md" && grep -q "$OLD" "$P/CHANGES.md" || { echo "CHANGES.md does not record both approved hashes"; exit 1; }
[ "$(cut -d' ' -f3 "$P/SHA256SUMS.txt")" = controlled_experiment/scripts/run_eval_extv2.py ] && [ "$(wc -l < "$P/SHA256SUMS.txt" | tr -d ' ')" = 1 ] || { echo "unexpected patch record"; exit 1; }
echo "approved probe-fix hash (patch record): $NEW"; echo "old hash (patch record):                $OLD"
ssh "$BGU" "OLD=$OLD NEW=$NEW bash -s" <<'REMOTE'
set -euo pipefail
trap 'echo "RECOVERY STOPPED at line $LINENO; the integrity list and PATCH_LOG.txt are untouched unless this message came after the repair step" >&2' ERR
cd ~/ibm-benchson/extv2_eval_root
F=controlled_experiment/scripts/run_eval_extv2.py
echo "1. state is exactly the one diagnosed"
[ ! -e PATCH_LOG.txt ] && [ ! -e SHA256SUMS.extv2_root.before_recovery ] || { echo "PATCH_LOG.txt or a recovery backup already exists: not the diagnosed state"; exit 1; }
[ -f SHA256SUMS.extv2_root.before_probe_fix ] && [ -f run_eval_extv2.py.old_$OLD ] || { echo "backup files of the probe-fix patch are missing"; exit 1; }
cmp SHA256SUMS.extv2_root SHA256SUMS.extv2_root.before_probe_fix              # the list is byte-identical to the one saved when the patch started
[ "$(grep -cFx "$OLD  $F" SHA256SUMS.extv2_root)" = 1 ]
[ "$(sha256sum run_eval_extv2.py.old_$OLD | cut -d' ' -f1)" = "$OLD" ]         # the kept backup is the old version
echo "2. the installed runner is the approved probe-fix version (hash from the patch record), and is the kept old file plus exactly the two documented edits"
[ "$(sha256sum $F | cut -d' ' -f1)" = "$NEW" ] || { echo "runner is NOT the approved version"; exit 1; }
[ "$(sed '177s/probe = json.load/batch_probe = json.load/;180s/probe_binding_problems(probe,/probe_binding_problems(batch_probe,/' run_eval_extv2.py.old_$OLD | sha256sum | cut -d' ' -f1)" = "$NEW" ] || { echo "installed runner is not the kept old file plus the two documented edits"; exit 1; }
echo "3. every other listed file matches the unchanged list"
grep -vFx "$OLD  $F" SHA256SUMS.extv2_root > /tmp/extv2_others.$$
echo "   files checked: $(wc -l < /tmp/extv2_others.$$)"
sha256sum -c /tmp/extv2_others.$$ > /tmp/extv2_others_check.$$ || { grep -v ': OK$' /tmp/extv2_others_check.$$; echo "OTHER DEPLOYED FILES DO NOT MATCH"; exit 1; }
sha256sum -c SHA256SUMS.supplement_r2_historical > /dev/null || { echo "SUPPLEMENT DOES NOT MATCH"; exit 1; }
echo "4. repair (new list built and checked first, then installed; the old list is kept)"
awk -v old="$OLD  $F" -v new="$NEW  $F" '$0==old{print new; c++; next}{print} END{exit c!=1}' SHA256SUMS.extv2_root > /tmp/extv2_newlist.$$
[ "$(wc -l < /tmp/extv2_newlist.$$)" = "$(wc -l < SHA256SUMS.extv2_root)" ]
INSTALLED=$(date -u -d "$(stat -c %y $F)" +%FT%TZ)
cp -p SHA256SUMS.extv2_root SHA256SUMS.extv2_root.before_recovery
chmod u+w SHA256SUMS.extv2_root
cat /tmp/extv2_newlist.$$ > SHA256SUMS.extv2_root
chmod a-w SHA256SUMS.extv2_root
{ printf '%s  replaced %s: %s -> %s (R0 probe fix after job 25672742). RECORDED RETROACTIVELY: the file was installed at this time (file mtime); sync_patch.sh stopped at its sed command before updating this list. Old file kept as run_eval_extv2.py.old_%s; list before the patch: SHA256SUMS.extv2_root.before_probe_fix\n' "$INSTALLED" "$F" "$OLD" "$NEW" "$OLD"
  printf '%s  integrity list repaired by recover_bookkeeping.sh after verifying the other %s listed files and the runner against the approved hash; list before the repair: SHA256SUMS.extv2_root.before_recovery\n' "$(date -u +%FT%TZ)" "$(wc -l < /tmp/extv2_others.$$)"; } >> PATCH_LOG.txt
rm -f /tmp/extv2_others.$$ /tmp/extv2_others_check.$$ /tmp/extv2_newlist.$$
echo "5. result"
echo "mismatches in the integrity list (expect 0):"; sha256sum -c SHA256SUMS.extv2_root | grep -vc ': OK$' || true
echo "files listed (expect 71):"; wc -l < SHA256SUMS.extv2_root
echo "mismatches in the supplement list (expect 0):"; sha256sum -c SHA256SUMS.supplement_r2_historical | grep -vc ': OK$' || true
cat PATCH_LOG.txt | cut -c1-160
REMOTE
