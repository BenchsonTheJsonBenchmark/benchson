"""Regression tests: R2 retrospective verification of run 25101417 and its acceptance by the evaluation gate. CPU only, synthetic run directory, no tokenizer download, no GPU."""
import ast
import copy
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "scripts")
sys.path.insert(0, SCRIPTS)
import eval_r2_plan as Q  # noqa: E402
import r2_full as F  # noqa: E402
import r2_retro_verify as R  # noqa: E402

INV = R.INV
RUN = "r2-25101417-r0"


def cls_block(tr, va):
    def one(rows, pres_sup, pres_nosup, absent):
        return {"rows": rows, "classes": {"invocation_present_supervised": pres_sup, "invocation_present_no_supervision": pres_nosup, "invocation_absent_supervised": 0, "invocation_absent_no_supervision": absent},
                "supervised_rows": pres_sup, "unsupervised_rows": pres_nosup + absent, "supervised_tokens": 1000, "inactive_rows": absent, "cut_by_truncation_rows": absent, "never_present_rows": 0, "by_task": {}}
    return {"train": one(*tr), "val": one(*va), "digest": "d" * 64, "protocol_mismatches": 0, "first_protocol_mismatches": [], "rows_classified": 6945}


GOOD_CL = cls_block((6250, 4750, 3, 1497), (695, 522, 0, 173))


def good_audit():
    return {"train_forwards": 9375, "eval_forwards": 261, "n_violating_passes": 0, "first_violations": [],
            "rows": {"total": 20835, "with_supervision": 15816, "without_supervision": 5019, "without_activation_offset": 5010, "supervised_without_activation_offset": 0}}


def good_checks():
    cs = [{"name": f"{c} check", "ok": True, "essential": True, "detail": ""} for c in R.REQUIRED_CODES if c != "R2T05"]
    cs.append({"name": "R2T05 forward audit", "ok": False, "essential": True, "detail": "5010 row(s) had no activation offset (aLoRA inactive for them)"})
    return cs


def good_status():
    return {"purpose": F.PURPOSE, "status": "FAILED_VERIFICATION", "exit_code": 4, "evaluated": False, "warnings": [], "n_train": 6250, "n_val": 695, "total_steps": 1173,
            "phases": {"preflight": "", "training": "", "verification": "1 essential check(s) failed: R2T05 forward audit"}}


def _jl(p):
    with open(p) as f:
        return json.load(f)


class RunDir:
    def __init__(self):
        self.d = tempfile.mkdtemp()
        self.run = os.path.join(self.d, RUN)
        os.makedirs(os.path.join(self.run, "train_output", "checkpoint-1173"))
        for e in (1, 2, 3):
            os.makedirs(os.path.join(self.run, "epoch_snapshots", f"epoch-{e}"))
        self.w("train_output/adapter_model.safetensors", "adapter-bytes")
        self.w("train_output/checkpoint-1173/adapter_model.safetensors", "adapter-bytes")
        self.w("train_output/adapter_config.json", json.dumps({"r": 1}))
        for e in (1, 2, 3):
            self.w(f"epoch_snapshots/epoch-{e}/adapter_model.safetensors", f"e{e}")
        self.j("status.json", good_status())
        self.j("checks.json", good_checks())
        self.j("observations.json", {"aLoRA_forward_audit": good_audit(), "global_step": 1173, "best_model_checkpoint": "x/checkpoint-1173", "best_metric": 0.00612383015441955,
                                      "eval_metrics_history": [{"eval_loss": 0.006215244468516768}, {"eval_loss": 0.0061735691128094825}, {"eval_loss": 0.00612383015441955}],
                                      "epoch_adapter_snapshots": ["a", "b", "c"]})
        self.j("run_metadata.json", {"script_sha256": dict(R.HISTORICAL_SHA256), "original_train_lora_sha256": R.C.ORIGINAL_TRAIN_SHA256})
        self.j("gate.json", {"script_sha256": dict(R.HISTORICAL_SHA256)})
        self.sums()

    def w(self, rel, text):
        with open(os.path.join(self.run, rel), "w") as f:
            f.write(text)

    def j(self, rel, obj):
        self.w(rel, json.dumps(obj))

    def sums(self):
        rec = {}
        for root, _, fs in os.walk(self.run):
            for n in fs:
                rel = os.path.relpath(os.path.join(root, n), self.run)
                if rel != "checksums.json":
                    rec[rel] = R.sha(os.path.join(root, n))
        self.j("checksums.json", {"sha256": rec})

    def content(self, cl=None):
        ad = os.path.join(self.run, "train_output")
        return {"pattern_id": R.PATTERN_ID, "train_job": R.TRAIN_JOB, "verdict": "PASS", "problems": [], "classification": cl or GOOD_CL, "artifact_sha256": R.artifact_digests(self.run, ad),
                "verifier_sha256": R.verifier_hashes(), "limitations": list(R.LIMITATIONS)}

    def record(self, **kw):
        return R.make_record(self.content(**kw))

    def cleanup(self):
        shutil.rmtree(self.d, ignore_errors=True)


class Base(unittest.TestCase):
    def setUp(self):
        self.r = RunDir()
        self.addCleanup(self.r.cleanup)
        self.ad = os.path.join(self.r.run, "train_output")


class TestPattern(Base):
    def test_historical_pattern_accepted(self):
        self.assertEqual(R.pattern_problems(good_status(), good_checks(), good_audit()), [])

    def test_other_failed_check_rejected(self):
        cs = good_checks()
        cs[0]["ok"] = False
        self.assertTrue(R.pattern_problems(good_status(), cs, good_audit()))

    def test_other_detail_rejected(self):
        cs = good_checks()
        cs[-1]["detail"] = "3 pass(es) violated the aLoRA contract; 5010 row(s) had no activation offset (aLoRA inactive for them)"
        self.assertTrue(R.pattern_problems(good_status(), cs, good_audit()))

    def test_detail_count_must_equal_audit(self):
        a = good_audit()
        a["rows"]["without_activation_offset"] = 5009
        self.assertTrue(R.pattern_problems(good_status(), good_checks(), a))

    def test_non_essential_or_completed_or_warnings(self):
        cs = good_checks()
        cs[-1]["essential"] = False
        self.assertTrue(R.pattern_problems(good_status(), cs, good_audit()))
        st = good_status()
        st["status"] = "COMPLETED"
        self.assertTrue(R.pattern_problems(st, good_checks(), good_audit()))
        st = good_status()
        st["warnings"] = ["x"]
        self.assertTrue(R.pattern_problems(st, good_checks(), good_audit()))


class TestAuditAndReconciliation(Base):
    def test_good(self):
        self.assertEqual(R.audit_integrity_problems(good_audit()) + R.reconcile_problems(good_audit(), GOOD_CL) + R.classification_problems(GOOD_CL), [])

    def test_exact_expected_counters(self):
        e = R.expected_counters(GOOD_CL)
        self.assertEqual((e["train_forwards"], e["eval_forwards"], e["total"], e["with_supervision"], e["without_supervision"], e["without_activation_offset"], e["active_but_unsupervised"]),
                         (9375, 261, 20835, 15816, 5019, 5010, 9))

    def test_nonzero_violations_rejected(self):
        a = good_audit()
        a["n_violating_passes"] = 1
        a["first_violations"] = [{"x": 1}]
        self.assertTrue(R.audit_integrity_problems(a))

    def test_counter_mismatches_rejected(self):
        for path, v in (("train_forwards", 9374), ("eval_forwards", 260)):
            a = good_audit()
            a[path] = v
            self.assertTrue(R.reconcile_problems(a, GOOD_CL), path)
        for k, v in (("total", 20834), ("with_supervision", 15815), ("without_supervision", 5018), ("without_activation_offset", 5011)):
            a = good_audit()
            a["rows"][k] = v
            self.assertTrue(R.reconcile_problems(a, GOOD_CL), k)

    def test_supervised_row_without_offset_in_classification_rejected(self):
        cl = copy.deepcopy(GOOD_CL)
        cl["train"]["classes"]["invocation_absent_supervised"] = 1
        self.assertTrue(R.classification_problems(cl))

    def test_protocol_mismatch_and_row_count_rejected(self):
        cl = copy.deepcopy(GOOD_CL)
        cl["protocol_mismatches"] = 2
        self.assertTrue(R.classification_problems(cl))
        cl = copy.deepcopy(GOOD_CL)
        cl["val"]["rows"] = 694
        self.assertTrue(R.classification_problems(cl))


HISTORICAL_CHECK_CODES = ("R2T01", "R2T02", "R2T03", "R2T04", "R2T05", "R2T06", "R2T07", "R2T08", "D01", "D02", "D03", "G01", "G02", "S01", "S02", "S02a", "S02b", "S02c", "S02h")


class TestRequiredCheckIdentifiers(unittest.TestCase):
    """Job 25127985 failed with "required checks missing: ['R2T00']": the historical run has R2T01..R2T08 and no R2T00."""

    def test_required_list_equals_the_actual_historical_identifiers(self):
        self.assertEqual(tuple(R.REQUIRED_CODES), HISTORICAL_CHECK_CODES)
        self.assertEqual(tuple(Q.REQUIRED_TRAIN_CHECKS), HISTORICAL_CHECK_CODES)
        self.assertNotIn("R2T00", R.REQUIRED_CODES)

    def test_r2t_identifiers_are_exactly_those_emitted_by_the_training_wrapper(self):
        import re
        with open(os.path.join(SCRIPTS, "run_r2.py"), encoding="utf-8") as f:
            emitted = sorted(set(re.findall(r'chk\(f?"(R2T[0-9]+) ', f.read())))
        self.assertEqual(emitted, [c for c in HISTORICAL_CHECK_CODES if c.startswith("R2T")])
        self.assertEqual([c for c in R.REQUIRED_CODES if c.startswith("R2T")], emitted)

    def test_real_identifier_set_passes_and_each_genuine_code_is_still_required(self):
        def checks(codes):
            cs = [{"name": f"{c} x", "ok": True, "essential": True, "detail": ""} for c in codes if c != "R2T05"]
            cs.append({"name": "R2T05 forward audit", "ok": False, "essential": True, "detail": "5010 row(s) had no activation offset (aLoRA inactive for them)"})
            return cs
        self.assertEqual(R.pattern_problems(good_status(), checks(HISTORICAL_CHECK_CODES), good_audit()), [])
        for c in (x for x in HISTORICAL_CHECK_CODES if x != "R2T05"):    # R2T05 is the one recorded failure itself
            rest = [x for x in HISTORICAL_CHECK_CODES if x != c]
            self.assertTrue(any(c in p for p in R.pattern_problems(good_status(), checks(rest), good_audit())), c)

    def test_gate_required_check_message_unchanged_for_missing_genuine_code(self):
        cs = [c for c in good_checks() if not c["name"].startswith("D02 ")]
        self.assertTrue(any("D02" in p for p in R.pattern_problems(good_status(), cs, good_audit())))


class TestIndependentClassification(unittest.TestCase):
    def ids(self, body, tail):
        return list(body) + INV + list(tail)

    def test_four_cases(self):
        c = R.classify_independent(self.ids([1, 2], [7, 8, 9]), max_len=100)
        self.assertEqual((c["class"], c["start"], c["supervised"]), ("invocation_present_supervised", 2, 3))
        c = R.classify_independent(self.ids([1, 2], []), max_len=100)
        self.assertEqual((c["class"], c["supervised"]), ("invocation_present_no_supervision", 0))
        c = R.classify_independent(self.ids([1] * 10, [7, 8]), max_len=6)            # invocation cut away
        self.assertEqual((c["class"], c["start"], c["cut_by_truncation"]), ("invocation_absent_no_supervision", None, True))
        c = R.classify_independent(self.ids([1] * 3, [7, 8]), max_len=7)            # invocation kept, target cut to 1 token
        self.assertEqual(c["supervised"], 1)

    def test_last_invocation_wins(self):
        ids = self.ids([1], [5]) + INV + [6, 6]
        c = R.classify_independent(ids, max_len=100)
        self.assertEqual((c["start"], c["supervised"]), (len(ids) - 2 - 3, 2))

    def test_protocol_agreement_detects_wrong_offsets(self):
        ids = self.ids([1, 2], [7, 8])
        rec = R.classify_independent(ids, 100)
        good = [-100] * 5 + [7, 8]
        self.assertEqual(R.protocol_agreement_problems(rec, ids, good), [])
        shifted = [-100] * 4 + [INV[-1], 7, 8]
        self.assertTrue(R.protocol_agreement_problems(rec, ids, shifted))
        self.assertTrue(R.protocol_agreement_problems(rec, ids[:-1], good[:-1]))


class TestArtifactsAndRecord(Base):
    def test_valid_record_rechecks(self):
        self.assertEqual(R.recheck_problems(self.r.record(), self.r.run, self.ad), [])

    def test_modified_historical_artifacts_rejected(self):
        for rel in ("status.json", "checks.json", "observations.json", "train_output/adapter_model.safetensors", "train_output/adapter_config.json"):
            r = RunDir()
            try:
                rec = r.record()
                with open(os.path.join(r.run, rel), "a") as f:
                    f.write(" ")
                self.assertTrue(R.recheck_problems(rec, r.run, os.path.join(r.run, "train_output")), rel)
            finally:
                r.cleanup()

    def test_checksums_json_mismatch_and_missing(self):
        rec = self.r.record()
        os.remove(os.path.join(self.r.run, "epoch_snapshots", "epoch-2", "adapter_model.safetensors"))
        self.assertTrue(R.recheck_problems(rec, self.r.run, self.ad))

    def test_invalid_records(self):
        rec = self.r.record()
        bad = copy.deepcopy(rec)
        bad["content"]["verdict"] = "FAIL"
        self.assertTrue(R.record_problems(bad))
        bad = copy.deepcopy(rec)
        bad["content"]["pattern_id"] = "x"
        self.assertTrue(R.record_problems(bad))                              # content changed, hash no longer matches
        bad = copy.deepcopy(rec)
        bad["record_sha256"] = "0" * 64
        self.assertTrue(R.record_problems(bad))
        c = self.r.content()
        c["verdict"] = "FAIL"
        c["problems"] = ["x"]
        self.assertTrue(R.record_problems(R.make_record(c)))                  # self consistent but not PASS
        c = self.r.content()
        c["limitations"] = []
        self.assertTrue(R.record_problems(R.make_record(c)))
        self.assertTrue(R.record_problems({}))
        self.assertTrue(R.record_problems(None))

    def test_record_for_other_content_rejected(self):
        rec = self.r.record()
        a = good_audit()
        a["rows"]["without_activation_offset"] = 5011
        obs = _jl(os.path.join(self.r.run, "observations.json"))
        obs["aLoRA_forward_audit"] = a
        self.r.j("observations.json", obs)
        self.r.sums()
        self.assertTrue(R.recheck_problems(rec, self.r.run, self.ad))

    def test_genuine_missing_activation_with_supervision_stays_fatal(self):
        # prospective code: a supervised row without an activation offset is a problem again
        s = {"train_forwards": 9375, "eval_forwards": 261, "n_violating_passes": 0, "first_violations": [],
             "rows": {"total": 20835, "with_supervision": 15816, "without_supervision": 5019, "without_activation_offset": 5010, "supervised_without_activation_offset": 1}}
        self.assertTrue(any("supervised" in p for p in F.audit_problems(s, 6250, 695)))
        # retrospective: a violating pass recorded by the run's own audit cannot be certified
        a2 = good_audit()
        a2["n_violating_passes"] = 2
        a2["first_violations"] = [{"pass": 1}]
        self.assertTrue(R.audit_integrity_problems(a2))

    def test_code_identity(self):
        meta = {"script_sha256": dict(R.HISTORICAL_SHA256), "original_train_lora_sha256": R.C.ORIGINAL_TRAIN_SHA256}
        self.assertEqual(R.code_identity_problems(meta, meta), [])
        for n in R.HISTORICAL_SHA256:
            m = copy.deepcopy(meta)
            m["script_sha256"][n] = "0" * 64
            self.assertTrue(R.code_identity_problems(m, {"script_sha256": m["script_sha256"]}), n)
        self.assertTrue(R.code_identity_problems(meta, {"script_sha256": {}}))
        m = copy.deepcopy(meta)
        m["original_train_lora_sha256"] = "0" * 64
        self.assertTrue(R.code_identity_problems(m, m))

    def test_provenance(self):
        obs = _jl(os.path.join(self.r.run, "observations.json"))
        sums = _jl(os.path.join(self.r.run, "checksums.json"))
        self.assertEqual(R.provenance_problems(obs, sums, good_status()), [])
        o = copy.deepcopy(obs)
        o["best_model_checkpoint"] = "x/checkpoint-782"
        self.assertTrue(R.provenance_problems(o, sums, good_status()))
        s = copy.deepcopy(sums)
        s["sha256"]["train_output/checkpoint-1173/adapter_model.safetensors"] = "1" * 64
        self.assertTrue(R.provenance_problems(obs, s, good_status()))

    def test_cli_refuses_wrong_adapter_and_inside_run(self):
        self.assertEqual(R.main(["verify", "--run-dir", self.r.run, "--adapter-dir", self.r.d, "--inputs-dir", self.r.d, "--cpu-check-summary", self.r.d, "--out-dir", os.path.join(self.r.d, "o")]), 3)
        self.assertEqual(R.main(["verify", "--run-dir", self.r.run, "--adapter-dir", self.ad, "--inputs-dir", self.r.d, "--cpu-check-summary", self.r.d, "--out-dir", os.path.join(self.r.run, "o")]), 3)
        self.assertFalse(os.path.exists(os.path.join(self.r.run, "o")))


class TestHistoricalArchive(unittest.TestCase):
    def test_archive_hash_pinned(self):
        self.assertEqual(R.sha(R.ARCHIVE), R.HISTORICAL_SHA256["r2_full.py"])

    def test_only_forwardaudit_and_audit_problems_differ(self):
        def defs(path):
            with open(path, encoding="utf-8") as f:
                tree = ast.parse(f.read())
            return {(type(n).__name__, getattr(n, "name", None) or ast.dump(n)): ast.dump(n) for n in tree.body}
        old, new = defs(R.ARCHIVE), defs(os.path.join(SCRIPTS, "r2_full.py"))
        changed = sorted(k[1] for k in set(old) | set(new) if old.get(k) != new.get(k))
        self.assertEqual(changed, ["ForwardAudit", "audit_problems"])

    def test_untouched_historical_scripts(self):
        for n in ("r2_trainer.py", "run_r2.py"):
            self.assertEqual(R.sha(os.path.join(SCRIPTS, n)), R.HISTORICAL_SHA256[n], n)


class TestGateIntegration(Base):
    def call(self, retro, run=None, status=None, checks=None):
        run = run or self.r.run
        j = lambda n: _jl(os.path.join(run, n))  # noqa: E731
        files = Q.E.adapter_snapshot(os.path.join(run, "train_output")) if hasattr(Q, "E") else {}
        return Q.train_run_problems(status or j("status.json"), j("run_metadata.json"), checks or j("checks.json"), j("checksums.json"), files, os.path.join(run, "train_output"), os.path.basename(run), j("gate.json"), retro, run)

    def test_failed_run_without_record_refused(self):
        self.assertTrue(self.call(None))

    def test_invalid_record_refused_and_valid_does_not_hide_other_failures(self):
        rec = self.r.record()
        bad = copy.deepcopy(rec)
        bad["record_sha256"] = "0" * 64
        self.assertTrue(any("retrospective" in p for p in self.call(bad)))
        cs = good_checks()
        cs[0]["ok"] = False
        self.assertTrue(self.call(rec, checks=cs))
        st = good_status()
        st["exit_code"] = 1
        self.assertTrue(any("status" in p for p in self.call(rec, status=st)))

    def test_identity_requires_bound_record(self):
        ident = {"train_status": {"status": "FAILED_VERIFICATION"}, "retro_verification": {"record_sha256": "a" * 64}}
        self.assertTrue(any("retrospective" in p for p in Q.identity_problems(ident, {}, self.ad, None)))
        self.assertTrue(any("retrospective" in p for p in Q.identity_problems(ident, {}, self.ad, "b" * 64)))


if __name__ == "__main__":
    unittest.main()
