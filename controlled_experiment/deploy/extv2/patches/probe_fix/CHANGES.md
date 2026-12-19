# Patch: run_eval_extv2.py (2026-12-19, after R0 probe job 25672742)

Defect: in main(), the batch-probe JSON of the r2 gate was bound to a local named probe, which made the later call probe(...) of the module-level function an UnboundLocalError (the job failed after 5 s, before any model loading).
Change: two lines only (177, 180): local renamed to batch_probe. Nothing else in the file changed.
Old sha256: b052da5fa4138e18cc4b98b96ca0e5fb695714ff1ff4032edc2280ac14c4809e (deployed in the first deployment, and in the main SHA256SUMS.txt before this patch)
New sha256: 1f4c784e1350d74f126e51577704ddf2db3d4495222dbc504873c5c2a68bea91
Tests: +2 (shadowing guard; real main() r0 probe dispatch with mocked inference), both fail on the old file.
No dataset, groups, adapter, historical file or evaluation parameter was touched.

## Incident record (2026-12-19, found by the pre-checks of the response-cache patch)
sync_patch.sh installed the corrected runner and saved the old file and the old list, then stopped at its sed command: the s/// expression used "/" as delimiter and the file path contains "/" (sed: unknown option to `s'),
so SHA256SUMS.extv2_root kept the old hash and PATCH_LOG.txt was never written. The next patch refused to start (FIRST DEPLOYMENT NOT INTACT), which is the intended behaviour of its pre-check.
Recovery: recover_bookkeeping.sh (verifies the state, the other listed files and the runner against the approved hash recorded in this repository, then repairs the list and writes the log retroactively).
Prevention: sync_patch.sh (here and in patch_response_cache_requeue) now builds and checks the new list with an exact-line awk replacement before changing anything, writes BEGIN to PATCH_LOG.txt first and DONE last, and traps errors;
tests (test_extv2_cache.DeploymentScripts) reject slash-delimited sed on variables and require BEGIN, trap and the awk replacement.
Second incident (same day): the first version of recover_bookkeeping.sh compared the repository working-tree runner with the probe-fix hash, but that file had meanwhile received the response-cache changes, so the check failed
before any remote step ran (nothing on BGU was touched). The recovery now takes the approved hash from this patch's own records and re-derives the BGU runner from the kept old file plus the two documented edits;
the working-tree file is not compared. The recovery and the cache patch were then run together against an assembled tree built from the current local files (see docs/test_extension.md).
