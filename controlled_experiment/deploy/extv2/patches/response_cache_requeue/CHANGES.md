# Patch: persistent response cache + requeue for the V2 evaluation (2026-12-19, after the preemption of jobs 25674449 and 25674450)

Cause: both jobs were preempted (partition gpu PreemptMode=REQUEUE) and the sbatch said --no-requeue; lm-eval writes samples only at the end, so inference was lost (R0 had reached 9/2100 requests).
New file: controlled_experiment/scripts/extv2_cache.py (identity-bound sqlite cache directories, single-writer lock, integrity check, filesystem check).
Replaced (previous hashes in OLD_SHA256SUMS.txt; the replaced files are kept in ~/ibm-benchson/extv2_eval_root_backups/): run_eval_extv2.py, eval_extv2.sbatch, eval_extv2_prepare_cpu.sbatch.
Unchanged: every historical script (eval_r0_plan.py etc.), the frozen dataset and groups, adapters, scientific parameters, validation gates. R2: the cache flag is refused and the sbatch refuses to run r2 with requeue enabled.
New hashes: SHA256SUMS.txt in this directory.
