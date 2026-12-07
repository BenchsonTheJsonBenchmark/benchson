#!/usr/bin/env python3
"""R2 aLoRA FULL training: pure helpers (stdlib only) and the PREREQUISITE GATE. The gate is the single place that decides whether the full R2 run may start; run_r2.py calls it before it creates anything,
and `python3 r2_full.py gate ...` (CPU only, see slurm/r2_gate_cpu.sbatch) evaluates the very same function without training.

The full run is R1 with ONE intended change: alora_invocation_tokens=[100264, 78191, 100265] in the LoraConfig. Everything else (frozen R1 inputs 6250 + 695 rows, split, tokenizer, model revision, original
train_lora.py, ZeroSafeTrainer protocol, 3 epochs, 1173 optimizer steps, LR 2e-4, effective batch 16, r=16, alpha=32, dropout 0.05, seven target modules, 280 adapted modules, 31,129,600 trainable parameters)
is the R1 protocol, checked by the R1 verification functions that are reused unchanged.

The gate requires ALL of:
  1. the frozen FULL R1 manifest (6250 / 695 / 1173 steps), never a smoke manifest;
  2. the read-only CPU check (job summary.json) with verdict PASS made from this very R1 manifest;
  3. a bounded GPU smoke run with status COMPLETED (no warnings, exit 0), every one of the 29 recorded checks present and passing, made from the 54/6 rows of THIS R1 manifest and with the scripts that are
     present now (hash by hash);
  4. the lm-eval activation probe OF THAT SAME smoke run: lmeval_probe.json verdict PASS, its raw summary re-checked here (the verdict label alone is not trusted), and bound to the smoke run through the sha256 of the
     adapter_config.json that the probe evaluated.
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r0_plan as R  # noqa: E402
import r1_smoke as RS  # noqa: E402  (stdlib only: full_manifest_problems, FULL_* constants)
import r2_smoke as S  # noqa: E402
import smoke_plan as P  # noqa: E402

PURPOSE = "r2_alora_full"
FULL_OUT_DIRNAME = "r2_runs"
FORBIDDEN_DIRS = ("r0_runs", "r1_runs", "r1_smoke_runs", "r2_smoke_runs", "r2_smoke_diag", "r1_preflight_runs")
RUN_ID_RE = re.compile(r"^r2-[1-9][0-9]*-r(0|[1-9][0-9]{0,5})$")
TRAINER_SPEC = "r2_trainer:R2Trainer"
INVOCATION_IDS = S.INVOCATION_IDS
MAX_OBSERVER_VIOLATIONS = 5          # the training observer records violations and aborts after this many (a single odd row is recorded and fails the verification at the end)
NEW_SCRIPTS = ("r2_full.py", "r2_trainer.py", "run_r2.py")
ALLOWED_FLAGS = ("--data_path", "--output_dir", "--model_name")
# the 27 check codes that run_r2_smoke.py names statically (T07/T08 are generated, so they are covered by the count below, not by name)
REQUIRED_SMOKE_CHECKS = ("T01", "T02", "T03", "T04", "T05", "T06", "T09", "T10", "T11", "T12", "D01", "D02", "D03", "G01", "G02", "G03", "G04", "S01",
                         "S02", "S02a", "S02b", "S02c", "S02d", "S02e", "S02f", "S02g", "S02h")
MIN_SMOKE_CHECKS = 29


# ------------------------------------------------------------------ run location, argv
def run_location_problems(out_base, run_id):
    probs = []
    base = os.path.abspath(out_base)
    if os.path.basename(base) != FULL_OUT_DIRNAME:
        probs.append(f"the output base must be a directory named {FULL_OUT_DIRNAME}: {base}")
    parts = base.split(os.sep)
    for bad in FORBIDDEN_DIRS:
        if bad in parts:
            probs.append(f"output under {bad} is forbidden (R0, R1 and the R2 smoke artifacts are protected)")
    if not RUN_ID_RE.match(run_id or ""):
        probs.append(f"run id {run_id!r} does not match r2-<job>-r<attempt>")
    return probs


def wrapper_argv(snapshot_dir, data_path, output_dir, report_json):
    """ONLY data path, output dir and model path reach the original train_lora.py (identical to R0/R1); the corrected protocol; trainer class R2Trainer."""
    return ["--protocol", "corrected", "--trainer-class", TRAINER_SPEC, "--report-json", report_json, "--", "--data_path", data_path, "--output_dir", output_dir, "--model_name", snapshot_dir]


def argv_problems(argv):
    probs = []
    if argv[:4] != ["--protocol", "corrected", "--trainer-class", TRAINER_SPEC]:
        probs.append(f"the wrapper must start with --protocol corrected --trainer-class {TRAINER_SPEC}")
    if "--" not in argv:
        return probs + ["no `--` separator: nothing is passed to the original script"]
    forwarded = argv[argv.index("--") + 1:]
    flags = [a for a in forwarded if a.startswith("--")]
    if sorted(flags) != sorted(ALLOWED_FLAGS):
        probs.append(f"only {ALLOWED_FLAGS} may reach the original script, found {flags}")
    return probs


def full_inputs_problems(m):
    probs = list(RS.full_manifest_problems(m))
    if m.get("epochs") != R.EPOCHS:
        probs.append(f"the manifest must say {R.EPOCHS} epochs, found {m.get('epochs')}")
    return probs


# ------------------------------------------------------------------ gate components (pure)
def cpu_check_problems(summary, full_manifest_sha256):
    s = summary or {}
    probs = []
    if s.get("verdict") != "PASS" or s.get("failed_checks"):
        probs.append(f"the R2 CPU check is not a clean PASS (verdict {s.get('verdict')!r}, failed {s.get('failed_checks')})")
    if (s.get("inputs_sha256") or {}).get("r1_manifest.json") != full_manifest_sha256:
        probs.append("the CPU check was made from a different R1 manifest than the one about to be trained")
    pinned = s.get("pinned") or {}
    if pinned.get("invocation_ids") != INVOCATION_IDS:
        probs.append(f"the CPU check verified invocation ids {pinned.get('invocation_ids')}, expected {INVOCATION_IDS}")
    return probs


def smoke_checks_problems(checks):
    """checks.json of the smoke run: every required check present exactly once, every one passed (also the informational ones: no warnings), the mandatory ones recorded as essential."""
    probs = []
    if not isinstance(checks, list) or not checks:
        return ["the smoke run recorded no checks"]
    by = {}
    for c in checks:
        by.setdefault(str(c.get("name", "")).split(" ")[0], []).append(c)
    for code in REQUIRED_SMOKE_CHECKS:
        got = by.get(code, [])
        if len(got) != 1:
            probs.append(f"smoke check {code} appears {len(got)} times (expected once)")
            continue
        if got[0].get("ok") is not True:
            probs.append(f"smoke check {code} did not pass: {got[0].get('detail')}")
    if len(checks) < MIN_SMOKE_CHECKS:
        probs.append(f"the smoke run recorded {len(checks)} checks, expected at least {MIN_SMOKE_CHECKS}")
    failed = [c.get("name") for c in checks if c.get("ok") is not True]
    if failed:
        probs.append(f"{len(failed)} smoke check(s) did not pass: {failed[:4]}")
    return probs


def smoke_run_problems(status, meta, smoke_manifest, smoke_manifest_sha256, full_manifest, full_manifest_sha256, hashes_now, run_dir_name):
    probs = []
    st, meta = status or {}, meta or {}
    if not S.RUN_ID_RE.match(run_dir_name or ""):
        probs.append(f"the smoke run directory name {run_dir_name!r} is not r2smoke-<job>-r<n>")
    if st.get("run_id") != run_dir_name:
        probs.append(f"status.json belongs to run {st.get('run_id')!r}, not to {run_dir_name!r}")
    if st.get("purpose") != S.PURPOSE:
        probs.append(f"not an R2 smoke run (purpose {st.get('purpose')!r})")
    if st.get("status") != "COMPLETED" or st.get("exit_code") != 0:
        probs.append(f"the smoke run is not COMPLETED with exit 0 (status {st.get('status')!r}, exit {st.get('exit_code')!r}); warnings are not accepted for the gate")
    if st.get("warnings"):
        probs.append(f"the smoke run reported warnings: {st.get('warnings')}")
    if not isinstance(st.get("phases"), dict) or any(st["phases"].values()):
        probs.append(f"a smoke phase failed: {st.get('phases')}")
    if st.get("manifest_sha256") != smoke_manifest_sha256 or meta.get("manifest_sha256") != smoke_manifest_sha256:
        probs.append("the smoke run used a different smoke manifest than the one on disk")
    probs += [f"smoke manifest: {p}" for p in S.manifest_problems(smoke_manifest)]
    par = (smoke_manifest or {}).get("parent") or {}
    if par.get("manifest_sha256") != full_manifest_sha256:
        probs.append("the smoke rows were taken from a different R1 manifest than the one about to be trained")
    if par.get("data_sha256") != (full_manifest or {}).get("data_sha256"):
        probs.append("the smoke rows were taken from a different R1 data file than the one about to be trained")
    if meta.get("invocation_ids") != INVOCATION_IDS:
        probs.append(f"the smoke run used invocation ids {meta.get('invocation_ids')}")
    rec = meta.get("script_sha256") or {}
    for n in S.SCRIPTS_HASHED:
        if n not in rec:
            probs.append(f"the smoke run recorded no hash for {n}")
        elif n in hashes_now and rec[n] != hashes_now[n]:
            probs.append(f"{n} changed since the smoke run: the smoke did not test this code")
        elif n not in hashes_now:
            probs.append(f"{n} is missing now")
    return probs


def probe_problems(probe, smoke_run_id, adapter_config_sha256):
    """The lm-eval activation probe of THIS smoke run. The raw summary is re-checked with the same function the probe used; a bare verdict label is not trusted."""
    if not isinstance(probe, dict) or "summary" not in probe:
        return ["no lm-eval probe result (lmeval_probe.json missing or malformed)"]
    probs = []
    if probe.get("verdict") != "PASS" or probe.get("problems"):
        probs.append(f"the lm-eval activation probe did not PASS (verdict {probe.get('verdict')!r}, problems {str(probe.get('problems'))[:200]})")
    try:
        again = S.probe_problems(probe["summary"])
    except (KeyError, TypeError) as e:
        again = [f"probe summary unreadable: {e!r}"]
    if again:
        probs.append(f"the probe summary fails the activation criteria when re-checked here: {again[:3]}")
    if probe.get("adapter_config_sha256") != adapter_config_sha256:
        probs.append("the probe evaluated a different adapter_config.json than the one of this smoke run")
    if smoke_run_id not in str(probe.get("model_args_adapter", "")):
        probs.append("the probe's model_args do not point at this smoke run's adapter")
    return probs


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def current_hashes():
    out = dict(S.current_hashes())
    for n in NEW_SCRIPTS:
        p = os.path.join(HERE, n)
        if os.path.exists(p):
            out[n] = P.sha256_file(p)
    return out


def gate(inputs_dir, smoke_run_dir, smoke_inputs_dir, cpu_summary_path):
    """-> (problems, facts). Reads files only; creates nothing."""
    probs, facts = [], {}
    try:
        man_path = os.path.join(inputs_dir, "r1_manifest.json")
        full = _load(man_path)
        full_sha = P.sha256_file(man_path)
        facts["full_manifest_sha256"] = full_sha
        probs += full_inputs_problems(full)
        data_path = os.path.join(inputs_dir, full.get("data_file", "r1_train_test.jsonl"))
        if not os.path.isfile(data_path):
            probs.append(f"R1 data file not found: {data_path}")
        else:
            dsha = P.sha256_file(data_path)
            facts["r1_data_sha256"] = dsha
            if dsha != full.get("data_sha256"):
                probs.append("the R1 data file differs from its manifest (data_sha256)")
        probs += cpu_check_problems(_load(cpu_summary_path), full_sha)
        facts["cpu_check_summary_sha256"] = P.sha256_file(cpu_summary_path)
        run = os.path.abspath(smoke_run_dir)
        run_name = os.path.basename(run)
        smoke_man_path = os.path.join(smoke_inputs_dir, "r2_smoke_manifest.json")
        smoke_man = _load(smoke_man_path)
        smoke_sha = P.sha256_file(smoke_man_path)
        probs += smoke_run_problems(_load(os.path.join(run, "status.json")), _load(os.path.join(run, "run_metadata.json")), smoke_man, smoke_sha, full, full_sha, S.current_hashes(), run_name)
        probs += smoke_checks_problems(_load(os.path.join(run, "checks.json")))
        cfg_path = os.path.join(run, "train_output", "adapter_config.json")
        if not os.path.isfile(os.path.join(run, "train_output", "adapter_model.safetensors")) or not os.path.isfile(cfg_path):
            probs.append("the smoke run has no saved adapter")
        probe_path = os.path.join(run, "lmeval_probe", "lmeval_probe.json")
        if not os.path.isfile(probe_path):
            probs.append("the smoke run has no lmeval_probe/lmeval_probe.json: the lm-eval activation probe has not produced a result")
        else:
            probs += probe_problems(_load(probe_path), run_name, P.sha256_file(cfg_path) if os.path.isfile(cfg_path) else "")
            facts["probe_sha256"] = P.sha256_file(probe_path)
        facts.update({"smoke_run": run_name, "smoke_manifest_sha256": smoke_sha})
    except (OSError, ValueError, KeyError, TypeError) as e:
        probs.append(f"cannot read the prerequisites: {type(e).__name__}: {e}")
    return probs, facts


# ------------------------------------------------------------------ per-forward audit used during the real training (pure; torch-free so it is unit-testable)
class ForwardAudit:
    """Aggregates the verification of EVERY real forward pass (training and evaluation) without keeping raw token ids: each pass is checked with r2_smoke.forward_record_problems
    (280 aLoRA calls, one offset list, offsets equal to the independently computed ones, supervised tokens inside the active window). Only counters and the first violations are kept."""

    def __init__(self, max_violations=MAX_OBSERVER_VIOLATIONS):
        self.max_violations = max_violations
        self.counts = {"train": 0, "eval": 0}
        self.rows = {"with_supervision": 0, "without_supervision": 0, "without_activation_offset": 0, "supervised_without_activation_offset": 0, "total": 0}
        self.violations = []
        self.n_violations = 0

    def add(self, training, ids, labels, calls):
        """ids / labels: lists of per-row lists; calls: [(module id, batch, length, offsets or None), ...] as recorded by the variant wrapper. Returns the problems of this pass."""
        first_off = calls[0][3] if calls and calls[0][3] is not None else []
        first_sup = [next((i for i, l in enumerate(row) if l != -100), None) for row in labels]
        rec = {"T": len(ids[0]), "B": len(ids), "n_calls": len(calls), "offsets": first_off, "distinct_offset_lists": len({repr(c[3]) for c in calls}) if calls else 0,
               "input_ids": ids, "first_supervised": first_sup}
        probs = S.forward_record_problems(rec)
        self.counts["train" if training else "eval"] += 1
        self.rows["total"] += len(ids)
        self.rows["with_supervision"] += sum(1 for x in first_sup if x is not None)
        self.rows["without_supervision"] += sum(1 for x in first_sup if x is None)
        self.rows["without_activation_offset"] += sum(1 for x in first_off if x is None)
        offs = list(first_off) + [None] * (len(ids) - len(first_off))
        self.rows["supervised_without_activation_offset"] += sum(1 for s, o in zip(first_sup, offs) if s is not None and o is None)
        if probs:
            self.n_violations += 1
            if len(self.violations) < 20:
                self.violations.append({"pass_index": sum(self.counts.values()), "training": bool(training), "problems": probs[:4]})
        return probs

    def exhausted(self):
        return self.n_violations >= self.max_violations

    def summary(self):
        return {"train_forwards": self.counts["train"], "eval_forwards": self.counts["eval"], "rows": dict(self.rows), "n_violating_passes": self.n_violations, "first_violations": list(self.violations)}


def audit_problems(summary, n_train, n_val, micro_batch=2):
    """After training: nothing violated, and the audit was not vacuous (every training micro-batch of every epoch and every validation batch was seen)."""
    probs = []
    if summary["n_violating_passes"]:
        probs.append(f"{summary['n_violating_passes']} forward pass(es) violated the aLoRA activation criteria: {summary['first_violations'][:2]}")
    if summary["train_forwards"] < n_train * R.EPOCHS // micro_batch:
        probs.append(f"only {summary['train_forwards']} training forwards were audited, expected at least {n_train * R.EPOCHS // micro_batch}")
    if summary["eval_forwards"] < 1:
        probs.append("no evaluation forward pass was audited")
    # CORRECTED 2026-12-04 (see controlled_experiment/historical/job25101417/README.md). The first version of this function failed on ANY row without an activation offset. That is wrong: a row whose invocation
    # sequence was cut away by the 2048-token truncation has no supervised token (the original masking gives it all -100 labels), so aLoRA is correctly inactive for it. What must never happen is a row WITH
    # supervised tokens and no activation, which ForwardAudit.add counts exactly and forward_record_problems already rejects pass by pass; both stay mandatory here.
    rows = summary.get("rows") or {}
    sup_no_off = rows.get("supervised_without_activation_offset")
    if sup_no_off is None:
        probs.append("the audit summary lacks the supervised_without_activation_offset counter (a summary of the historical run 25101417 is verified by r2_retro_verify, not here)")
    elif sup_no_off:
        probs.append(f"{sup_no_off} row(s) WITH supervised tokens had no activation offset: aLoRA was inactive where it must be active")
    inactive, unsupervised = rows.get("without_activation_offset"), rows.get("without_supervision")
    if inactive is None or unsupervised is None or inactive > unsupervised:
        probs.append(f"rows without an activation offset ({inactive}) exceed rows without supervised tokens ({unsupervised}): inactivity is only acceptable for rows without supervision")
    return probs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate", help="evaluate the full-R2 prerequisite gate (reads only)")
    g.add_argument("--inputs-dir", required=True, help="the frozen FULL R1 inputs (r1_inputs_v1)")
    g.add_argument("--smoke-run-dir", required=True)
    g.add_argument("--smoke-inputs-dir", required=True)
    g.add_argument("--cpu-check-summary", required=True)
    g.add_argument("--json", default=None, help="NEW file for the gate record (refused if it exists)")
    a = ap.parse_args(argv)
    probs, facts = gate(a.inputs_dir, a.smoke_run_dir, a.smoke_inputs_dir, a.cpu_check_summary)
    rec = {"purpose": "R2 full-training prerequisite gate", "verdict": "PASS" if not probs else "REFUSED", "problems": probs, "facts": facts, "script_sha256": current_hashes()}
    if a.json:
        if os.path.exists(a.json):
            print(f"refused: {a.json} already exists", file=sys.stderr)
            return 2
        with open(a.json, "x") as f:
            json.dump(rec, f, indent=1, sort_keys=True)
            f.write("\n")
    if probs:
        print("R2 FULL GATE REFUSED:\n  " + "\n  ".join(probs), file=sys.stderr)
        return 2
    print("R2 FULL GATE PASS: CPU check, smoke run, all 29 smoke checks and the lm-eval probe verified for", facts["smoke_run"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
