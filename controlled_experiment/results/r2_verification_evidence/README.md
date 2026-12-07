# R2 retrospective verification: published evidence

Files:

- `r2_retro_verification.json`: the ORIGINAL PASS record of job 25128435, published **byte-identical** (sha256 `88b95fd4e2d9dad81a75468e21b217bdc5f62d9759fe403e66c7e188f64a633d`, which is the hash the R2 evaluation identity binds). It contains no private paths. Its internal self-hash `record_sha256` is `9f815251cc7b29f18d914403e61e2972b70ed7b8ce6d061dd4e1ca9b950fece4`; the two hashes are distinct and both valid.
- `verification_evidence_summary.json`: a SEPARATE derived summary produced by `scripts/summarize_r2_verification.py` from the record and the R2 evaluation's `status.json`, `r2_context.json`, `r2_observer.json` (job 25174979), with private paths removed.

What this evidence is:

- [V] the record re-validates with `r2_retro_verify.record_problems`; its audit counters (261 evaluation and 9,375 training forward passes; 20,835 rows, 15,816 supervised, 5,010 without activation offset, 0 violating passes) are arithmetically consistent; the adapter hashes in the record equal those of the evaluated adapter; the evaluation passed 30/30 checks (25 essential), the activation audit was ok, and the observer saw 59 call groups (57 prefill, 2 decode) with activation offset 3 only.
- The training run's own status stays FAILED_VERIFICATION (exit 4, historical R2T05 clause); it is accepted only through this record.

What this evidence is not:

- The derived summary is **not an independently valid verification certificate**; a hash binding is not a signature, and the summary can be edited without detection. Full re-derivation needs the BGU run directory and `r2_retro_verify.py recheck`.
- The record is aggregate evidence (counters, not row identifiers).
- [R] The successful recheck (job 25128497), the CPU preparation (25128534) and the GPU preflight (25128555) were reported by the user; no artifact of them is in this repository.
