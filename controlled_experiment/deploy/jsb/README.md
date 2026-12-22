# JSONSchemaBench external evaluation: deployment tooling (BGU)

Builds the isolated root `~/ibm-benchson/jsb_eval_root` (code, frozen manifests, upstream task files, the three JSB subsets of the pinned revision). Separate from `extv2_eval_root`;
nothing there is touched. Tracked here: file list, checksums and the staging script only.

- `FILES.txt` / `SHA256SUMS.txt`: root-relative paths and sha256 (the `jsb/...` entries come from `outputs/jsb_full_5bd0f46/`). Regenerate after any code change, never while jobs are queued.
- `stage_and_sync_jsb_eval_root.sh`: stages, verifies against the list and the pinned JSB checksums, refuses if the target exists. `STAGE_ONLY=<empty dir>` stages locally without ssh.
- Use: `export BGU_SSH=<user>@<login host>; bash controlled_experiment/deploy/jsb/stage_and_sync_jsb_eval_root.sh`, then `sbatch controlled_experiment/slurm/eval_jsb_prepare_cpu.sbatch` on BGU.
See `docs/jsb_external_evaluation.md` for the protocol.
