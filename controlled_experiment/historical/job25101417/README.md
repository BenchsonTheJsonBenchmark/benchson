# Historical code of full R2 training job 25101417

`r2_full.py` here is a byte-identical copy of `scripts/r2_full.py` as it ran in job 25101417 (sha256 `5a669bc8030858e3093ffe705d008800944c5073c932956df992985046cbebd6`, the value recorded in that run's
`run_metadata.json` and `gate.json`). `scripts/r2_trainer.py` (`0d1e9e50...3045`) and `scripts/run_r2.py` (`39920867...551c`) are unchanged and still equal the recorded hashes.

It is kept only so that the code identity of the historical run stays verifiable (`scripts/r2_retro_verify.py`). Do not import, edit or run it.

## The one difference between the historical and the current `scripts/r2_full.py`

Only `ForwardAudit` and `audit_problems` differ (a test compares the syntax trees of everything else).

* Historical `audit_problems`: failed on ANY row without an activation offset (`rows.without_activation_offset > 0`). Wrong: a row whose invocation sequence was removed by the 2048-token truncation has no supervised
  token, so aLoRA is correctly inactive for it. In job 25101417 this made the essential check R2T05 fail with "5010 row(s) had no activation offset", although every per-pass check (280 modules, offsets equal to
  the independent ones, supervised tokens inside the active window) passed with zero violations.
* Current `audit_problems`: `ForwardAudit` additionally counts `supervised_without_activation_offset` (rows WITH supervised tokens and no offset), which must be 0; the inactivity count may not exceed the number
  of rows without supervised tokens. Per-forward verification (`r2_smoke.forward_record_problems`) is unchanged and still rejects every supervised row without activation, wrong offsets, a module that did not run and
  more than one offset list per pass.

Runs made with the current code are judged by the current code. Run 25101417 is certified only through `scripts/r2_retro_verify.py`; its original `status.json` (FAILED_VERIFICATION, exit 4) is never rewritten.
