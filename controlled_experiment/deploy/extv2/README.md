# Extended Test V2: evaluation deployment tooling (BGU)

Reproducible way to build the isolated BGU evaluation root `~/ibm-benchson/extv2_eval_root`. Tracked here: scripts, file lists and checksums only. NOT tracked (and never to be committed): the frozen dataset and its archive, frozen group files,
per-example artifacts, adapters, model weights, response caches, predictions, logs, credentials, private notes.

Files
- `FILES.txt` / `SHA256SUMS.txt`: the 72 paths of the root as it is deployed now (code, lm-eval task files, the extracted frozen dataset, the frozen groups directory) and their sha256. The code entries must equal the working tree
  (`test_extv2_cache.DeploymentScripts.test_working_tree_code_equals_the_deployment_manifest`); change code -> regenerate this list and redeploy, never while jobs are queued or running.
- `stage_and_sync_extv2_eval_root.sh`: stages a NEW root from the working tree, the dataset archive and the frozen groups, verifies every file against `SHA256SUMS.txt`, refuses if the target exists and copies it with `tar` over ssh.
  Local inputs that are not in git: `outputs/extended_test_v2/backup/benchson_extv2_472c60324c2b.tar.gz` (sha256 c865bcf9...) and `outputs/extended_test_v2/groups_frozen_472c60324c2b/`.
- `supplement_r2_historical/`: 14 historical files (R2 retrospective-verification inputs, historical reference results, published manifest) that the R2 gate and the GPU job's guard need. Apply after the stage script on a fresh root.
- `patches/probe_fix`, `patches/response_cache_requeue`: records (`CHANGES.md`, old and new checksums) and the scripts that updated the already deployed root in place on 2026-12-19. A fresh root built from the current lists already contains these
  changes and needs neither patch. `probe_fix/recover_bookkeeping.sh` repaired the integrity list after the first patch stopped at a `sed` command (incident described in `probe_fix/CHANGES.md`).

Use (Mac, from anywhere inside the repository); the ssh login is not stored in the repository:
    export BGU_SSH=<user>@<bgu login host>
    bash controlled_experiment/deploy/extv2/stage_and_sync_extv2_eval_root.sh
    bash controlled_experiment/deploy/extv2/supplement_r2_historical/sync_supplement_r2_historical.sh
Then, on BGU, `sbatch controlled_experiment/slurm/eval_extv2_prepare_cpu.sbatch` from the root (CPU preparation) before any GPU job.
