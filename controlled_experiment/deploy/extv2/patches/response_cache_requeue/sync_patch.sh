#!/bin/bash
# Install the V2 response-cache + requeue change into the EXISTING isolated root ~/ibm-benchson/extv2_eval_root: 1 new file (extv2_cache.py) and 3 replaced files, each replaced only if it is exactly the expected
# previous version. Replaced files are kept in ~/ibm-benchson/extv2_eval_root_backups/; the integrity list is updated and the previous list kept. Run on the Mac.
set -euo pipefail
cd "$(dirname "$0")" && cd "$(git rev-parse --show-toplevel)"
BGU="${BGU_SSH:?set BGU_SSH to your BGU login as user@host}"
P=controlled_experiment/deploy/extv2/patches/response_cache_requeue
shasum -a 256 -c "$P/SHA256SUMS.txt"
ssh "$BGU" 'mkdir ~/ibm-benchson/extv2_patch_stage_cache'                      # refuses if a previous staging directory exists
awk '{print $2}' "$P/SHA256SUMS.txt" | COPYFILE_DISABLE=1 tar -cf - -T - | ssh "$BGU" 'tar -xf - -C ~/ibm-benchson/extv2_patch_stage_cache'
scp "$P/SHA256SUMS.txt" "$P/OLD_SHA256SUMS.txt" "$BGU":ibm-benchson/extv2_patch_stage_cache/
ssh "$BGU" 'bash -s' <<'REMOTE'
set -euo pipefail
trap 'echo "PATCH STOPPED at line $LINENO: the root may be partially updated; read PATCH_LOG.txt (BEGIN without DONE) and the backups" >&2' ERR
S=~/ibm-benchson/extv2_patch_stage_cache
R=~/ibm-benchson/extv2_eval_root
cd $S
sha256sum -c SHA256SUMS.txt > /tmp/extv2_pc.$$ || { grep -v ': OK$' /tmp/extv2_pc.$$; echo "uploaded files do not match"; exit 1; }
cd $R
sha256sum -c SHA256SUMS.extv2_root > /tmp/extv2_pc0.$$ || { grep -v ': OK$' /tmp/extv2_pc0.$$; echo "FIRST DEPLOYMENT NOT INTACT"; exit 1; }
sha256sum -c SHA256SUMS.supplement_r2_historical > /tmp/extv2_pc1.$$ || { echo "SUPPLEMENT NOT INTACT"; exit 1; }
sed 's#  # #' $S/OLD_SHA256SUMS.txt | while read -r h f; do [ "$(sha256sum $f | cut -d' ' -f1)" = "$h" ] || { echo "not the expected previous version: $f"; exit 1; }; done
[ ! -e controlled_experiment/scripts/extv2_cache.py ] || { echo "extv2_cache.py already installed"; exit 1; }
B=~/ibm-benchson/extv2_eval_root_backups/cache_requeue_$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $B
while read -r h f; do cp -p $f $B/$(basename $f).old_${h:0:12}; done < $S/OLD_SHA256SUMS.txt
# the new list is built and checked BEFORE anything is changed: exact line replacement (no sed), every old line must match exactly once, the new file is appended
cp SHA256SUMS.extv2_root /tmp/extv2_pc_list.$$
while read -r h f; do
  nh=$(grep -F "  $f" $S/SHA256SUMS.txt | cut -d' ' -f1)
  awk -v old="$h  $f" -v new="$nh  $f" '$0==old{print new; c++; next}{print} END{exit c!=1}' /tmp/extv2_pc_list.$$ > /tmp/extv2_pc_list2.$$
  mv /tmp/extv2_pc_list2.$$ /tmp/extv2_pc_list.$$
done < <(sed 's#  # #' $S/OLD_SHA256SUMS.txt)
grep -F "  controlled_experiment/scripts/extv2_cache.py" $S/SHA256SUMS.txt >> /tmp/extv2_pc_list.$$
printf '%s  BEGIN response cache + requeue (backups %s)\n' "$(date -u +%FT%TZ)" "$B" >> PATCH_LOG.txt
chmod u+w . controlled_experiment/scripts controlled_experiment/slurm
for f in controlled_experiment/scripts/run_eval_extv2.py controlled_experiment/slurm/eval_extv2.sbatch controlled_experiment/slurm/eval_extv2_prepare_cpu.sbatch; do chmod u+w $f; done
awk '{print $2}' $S/SHA256SUMS.txt | while read -r f; do cp $S/$f $f; chmod a-w $f; done
cp -p SHA256SUMS.extv2_root SHA256SUMS.extv2_root.before_cache_requeue
chmod u+w SHA256SUMS.extv2_root
cat /tmp/extv2_pc_list.$$ > SHA256SUMS.extv2_root
chmod a-w SHA256SUMS.extv2_root
rm -f /tmp/extv2_pc_list.$$
printf '%s  DONE response cache + requeue installed (new extv2_cache.py; replaced run_eval_extv2.py, eval_extv2.sbatch, eval_extv2_prepare_cpu.sbatch); previous list SHA256SUMS.extv2_root.before_cache_requeue\n' "$(date -u +%FT%TZ)" >> PATCH_LOG.txt
chmod a-w controlled_experiment/scripts controlled_experiment/slurm
echo "mismatches in the integrity list (expect 0):"; sha256sum -c SHA256SUMS.extv2_root | grep -vc ': OK$' || true
echo "files listed (expect 72):"; wc -l < SHA256SUMS.extv2_root
echo "mismatches in the supplement list (expect 0):"; sha256sum -c SHA256SUMS.supplement_r2_historical | grep -vc ': OK$' || true
echo "requeue directives in eval_extv2.sbatch (expect 1):"; grep -c "^#SBATCH --requeue" controlled_experiment/slurm/eval_extv2.sbatch || true
mkdir -p ~/ibm-benchson/eval_runs_extv2
rm -rf $S
REMOTE
