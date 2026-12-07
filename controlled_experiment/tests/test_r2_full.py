"""Local tests for the full R2 aLoRA pipeline (no torch, transformers, peft, GPU or network). The GPU-only code (run_r2.py main, R2Trainer) cannot run here: it is covered by pure-function tests of
the gate and of the per-forward audit, by static cross-reference checks, and by checks that no hashed smoke script / R0 / R1 file is touched.
Run (from controlled_experiment/): python3 -m unittest tests.test_r2_full"""
import ast
import copy
import json
import os
import re
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CE = os.path.dirname(HERE)
SCRIPTS = os.path.join(CE, "scripts")
SLURM = os.path.join(CE, "slurm")
sys.path.insert(0, SCRIPTS)
import r2_full as F  # noqa: E402
import r2_smoke as S  # noqa: E402
import smoke_plan as P  # noqa: E402

INV = S.INVOCATION_IDS
RUN = "r2smoke-25100700-r0"


def probe_summary():
    pre = [{"T": 700, "B": 1, "offsets": [3], "prompt_tokens": 700}, {"T": 650, "B": 1, "offsets": [3], "prompt_tokens": 650}]
    return {"adapter": {"docs": 2, "prefill_records": 2, "prefill": pre, "decode_passes": 60, "decode_calls_with_offset": 60, "decode_offsets_not_3": 0, "variant_calls": 280 * 62}, "base": {"variant_calls": 0}}


def smoke_checks():
    names = list(F.REQUIRED_SMOKE_CHECKS) + ["T07 every real TRAINING forward pass", "T08 every real EVALUATION forward pass"]
    return [{"name": f"{n} something", "ok": True, "essential": True, "detail": ""} for n in names]


class Fixture:
    def __init__(self):
        self.d = tempfile.mkdtemp()
        self.inputs = os.path.join(self.d, "r1_inputs_v1")
        self.sinputs = os.path.join(self.d, "r2_smoke_inputs_v1")
        self.run = os.path.join(self.d, "r2_smoke_runs", RUN)
        for p in (self.inputs, self.sinputs, os.path.join(self.run, "train_output"), os.path.join(self.run, "lmeval_probe")):
            os.makedirs(p)
        with open(os.path.join(self.inputs, "r1_train_test.jsonl"), "w") as f:
            f.write("{}\n")
        dsha = P.sha256_file(os.path.join(self.inputs, "r1_train_test.jsonl"))
        self.full = {"data_file": "r1_train_test.jsonl", "data_sha256": dsha, "n_train": 6250, "n_val": 695, "total_steps": 1173, "epochs": 3}
        self.w(os.path.join(self.inputs, "r1_manifest.json"), self.full)
        self.fsha = P.sha256_file(os.path.join(self.inputs, "r1_manifest.json"))
        n_t, n_v = S.SMOKE_N_TRAIN, S.SMOKE_N_VAL
        sm = {"smoke": True, "mode": S.PURPOSE, "data_file": "r2_smoke_data.jsonl", "n_train": n_t, "n_val": n_v, "epochs": 3, **S.smoke_steps(), "model": S.P.MODEL, "revision": S.P.REVISION,
              "overrides": {}, "invocation_ids": list(INV), "test_rows_used": False, "r1_artifacts_modified": False,
              "parent": {"manifest_sha256": self.fsha, "data_sha256": dsha, "selection": {"train_file_rows": list(range(n_t)), "val_file_rows": list(range(6250, 6250 + n_v))},
                         "selected_row_sha256": ["a" * 64] * (n_t + n_v)}}
        self.w(os.path.join(self.sinputs, "r2_smoke_manifest.json"), sm)
        ssha = P.sha256_file(os.path.join(self.sinputs, "r2_smoke_manifest.json"))
        self.w(os.path.join(self.run, "status.json"), {"status": "COMPLETED", "exit_code": 0, "phases": {"training": None, "verification": None}, "warnings": [], "run_id": RUN, "purpose": S.PURPOSE, "manifest_sha256": ssha})
        self.w(os.path.join(self.run, "run_metadata.json"), {"manifest_sha256": ssha, "invocation_ids": list(INV), "script_sha256": S.current_hashes()})
        self.w(os.path.join(self.run, "checks.json"), smoke_checks())
        with open(os.path.join(self.run, "train_output", "adapter_model.safetensors"), "wb") as f:
            f.write(b"x")
        with open(os.path.join(self.run, "train_output", "adapter_config.json"), "w") as f:
            f.write("{}")
        csha = P.sha256_file(os.path.join(self.run, "train_output", "adapter_config.json"))
        self.w(os.path.join(self.run, "lmeval_probe", "lmeval_probe.json"), {"verdict": "PASS", "problems": [], "summary": probe_summary(), "adapter_config_sha256": csha,
                                                                              "model_args_adapter": f"pretrained=x,peft=/h/ibm-benchson/r2_smoke_runs/{RUN}/train_output"})
        self.cpu = os.path.join(self.d, "summary.json")
        self.w(self.cpu, {"verdict": "PASS", "failed_checks": [], "inputs_sha256": {"r1_manifest.json": self.fsha}, "pinned": {"invocation_ids": list(INV)}})

    @staticmethod
    def w(path, obj):
        with open(path, "w") as f:
            json.dump(obj, f)

    def r(self, path):
        with open(path) as f:
            return json.load(f)

    def mod(self, path, fn):
        o = self.r(path)
        fn(o)
        self.w(path, o)

    def gate(self):
        return F.gate(self.inputs, self.run, self.sinputs, self.cpu)

    def cleanup(self):
        shutil.rmtree(self.d, ignore_errors=True)


class TestGate(unittest.TestCase):
    def setUp(self):
        self.x = Fixture()

    def tearDown(self):
        self.x.cleanup()

    def refused(self, needle=None):
        probs, _ = self.x.gate()
        self.assertTrue(probs, "the gate must refuse")
        if needle:
            self.assertTrue(any(needle in p for p in probs), probs)

    def test_pass(self):
        probs, facts = self.x.gate()
        self.assertEqual(probs, [])
        self.assertEqual(facts["smoke_run"], RUN)

    def test_smoke_subset_refused_as_training_input(self):
        shutil.copy(os.path.join(self.x.sinputs, "r2_smoke_manifest.json"), os.path.join(self.x.inputs, "r1_manifest.json"))
        self.refused("SMOKE manifest")

    def test_cpu_check(self):
        self.x.mod(self.x.cpu, lambda o: o.update(verdict="FAIL"))
        self.refused("CPU check")

    def test_cpu_check_other_manifest(self):
        self.x.mod(self.x.cpu, lambda o: o["inputs_sha256"].update({"r1_manifest.json": "0" * 64}))
        self.refused("different R1 manifest")

    def test_smoke_not_completed(self):
        for st, ex in (("FAILED_VERIFICATION", 4), ("COMPLETED_WITH_WARNINGS", 0), ("FAILED_TRAINING", 3)):
            self.x.mod(os.path.join(self.x.run, "status.json"), lambda o: o.update(status=st, exit_code=ex, warnings=["x"] if "WARN" in st else []))
            self.refused("not COMPLETED")

    def test_smoke_warnings_refused(self):
        self.x.mod(os.path.join(self.x.run, "status.json"), lambda o: o.update(warnings=["S02e"]))
        self.refused("warnings")

    def test_smoke_phase_failed(self):
        self.x.mod(os.path.join(self.x.run, "status.json"), lambda o: o["phases"].update(verification="failed"))
        self.refused("phase failed")

    def test_smoke_run_name_mismatch(self):
        self.x.mod(os.path.join(self.x.run, "status.json"), lambda o: o.update(run_id="r2smoke-1-r0"))
        self.refused("belongs to run")

    def test_script_drift(self):
        self.x.mod(os.path.join(self.x.run, "run_metadata.json"), lambda o: o["script_sha256"].update({"r2_smoke.py": "0" * 64}))
        self.refused("changed since the smoke run")

    def test_smoke_from_other_parent(self):
        p = os.path.join(self.x.sinputs, "r2_smoke_manifest.json")
        self.x.mod(p, lambda o: o["parent"].update(manifest_sha256="1" * 64))
        ssha = P.sha256_file(p)
        for n in ("status.json", "run_metadata.json"):
            self.x.mod(os.path.join(self.x.run, n), lambda o: o.update(manifest_sha256=ssha))
        self.refused("different R1 manifest")

    def test_checks_missing_or_failed(self):
        cp = os.path.join(self.x.run, "checks.json")
        self.x.mod(cp, lambda o: o.pop(3))
        self.refused("appears 0 times")
        self.x.w(cp, smoke_checks())
        self.x.mod(cp, lambda o: o[5].update(ok=False))
        self.refused("did not pass")
        self.x.w(cp, smoke_checks()[:20])
        self.refused()

    def test_probe_missing(self):
        os.remove(os.path.join(self.x.run, "lmeval_probe", "lmeval_probe.json"))
        self.refused("activation probe has not produced a result")

    def test_probe_failed_verdict(self):
        self.x.mod(os.path.join(self.x.run, "lmeval_probe", "lmeval_probe.json"), lambda o: o.update(verdict="FAIL", problems=["x"]))
        self.refused("did not PASS")

    def test_probe_label_not_trusted(self):
        def bad(o):
            o["summary"]["base"]["variant_calls"] = 7
        self.x.mod(os.path.join(self.x.run, "lmeval_probe", "lmeval_probe.json"), bad)
        self.refused("re-checked here")

    def test_probe_of_another_adapter(self):
        self.x.mod(os.path.join(self.x.run, "lmeval_probe", "lmeval_probe.json"), lambda o: o.update(adapter_config_sha256="2" * 64))
        self.refused("different adapter_config")
        self.x.mod(os.path.join(self.x.run, "lmeval_probe", "lmeval_probe.json"), lambda o: o.update(adapter_config_sha256=P.sha256_file(os.path.join(self.x.run, "train_output", "adapter_config.json")),
                                                                                                model_args_adapter="pretrained=x,peft=/h/other/r2smoke-1-r0/train_output"))
        self.refused("do not point at this smoke run")

    def test_missing_files_refused_not_crash(self):
        shutil.rmtree(os.path.join(self.x.run, "train_output"))
        self.refused()
        os.remove(self.x.cpu)
        self.refused("cannot read")

    def test_data_file_must_match_manifest(self):
        with open(os.path.join(self.x.inputs, "r1_train_test.jsonl"), "a") as f:
            f.write("{}\n")
        self.refused("differs from its manifest")

    def test_cli(self):
        rc = F.main(["gate", "--inputs-dir", self.x.inputs, "--smoke-run-dir", self.x.run, "--smoke-inputs-dir", self.x.sinputs, "--cpu-check-summary", self.x.cpu, "--json", os.path.join(self.x.d, "g.json")])
        self.assertEqual(rc, 0)
        self.assertEqual(self.x.r(os.path.join(self.x.d, "g.json"))["verdict"], "PASS")
        rc = F.main(["gate", "--inputs-dir", self.x.inputs, "--smoke-run-dir", self.x.run, "--smoke-inputs-dir", self.x.sinputs, "--cpu-check-summary", self.x.cpu, "--json", os.path.join(self.x.d, "g.json")])
        self.assertEqual(rc, 2)                                           # an existing record is never overwritten


class TestGuards(unittest.TestCase):
    def test_location(self):
        self.assertEqual(F.run_location_problems("/h/ibm-benchson/r2_runs", "r2-123-r0"), [])
        for base, rid in (("/h/ibm-benchson/r1_runs", "r2-1-r0"), ("/h/r2_smoke_runs", "r2-1-r0"), ("/h/x/r2_runs", "r1-1-r0"), ("/h/r1_runs/r2_runs", "r2-1-r0"), ("/h/r2_runs", "r2-0-r0"), ("/h/r2_runs", "r2-1-r01")):
            self.assertTrue(F.run_location_problems(base, rid), (base, rid))

    def test_argv(self):
        a = F.wrapper_argv("/snap", "/d.jsonl", "/o", "/r.json")
        self.assertEqual(F.argv_problems(a), [])
        self.assertTrue(F.argv_problems(a + ["--num_train_epochs", "1"]))
        self.assertTrue(F.argv_problems(a + ["--learning_rate", "1e-3"]))
        self.assertTrue(F.argv_problems(["--protocol", "plain"] + a[2:]))
        self.assertTrue(F.argv_problems([x for x in a if x != "--"]))


class TestAudit(unittest.TestCase):
    def batch(self, rows):
        T = max(len(r) for r in rows)
        ids = [r + [0] * (T - len(r)) for r in rows]
        return ids, T

    def row(self):
        ids = [5, 6] + list(INV) + [7, 8, 9]
        labels = [-100] * (2 + len(INV) + 0) + [7, 8, 9]
        return ids, labels

    def test_good_pass_and_violations(self):
        ids, labels = self.row()
        T = len(ids)
        off = T - ids.index(INV[0], 0)
        a = F.ForwardAudit()
        calls = [(i, 1, T, [off]) for i in range(280)]
        self.assertEqual(a.add(True, [ids], [labels], calls), [])
        self.assertTrue(a.add(True, [ids], [labels], calls[:279]))          # one module without aLoRA
        self.assertTrue(a.add(False, [ids], [labels], [(i, 1, T, [off + 1]) for i in range(280)]))   # wrong offset
        self.assertTrue(a.add(True, [ids], [labels], [(i, 1, T, None) for i in range(280)]))         # activation missing
        s = a.summary()
        self.assertEqual((s["train_forwards"], s["eval_forwards"], s["n_violating_passes"]), (3, 1, 3))
        self.assertNotIn("input_ids", json.dumps(s))                         # no raw ids are kept

    def test_abort_threshold(self):
        ids, labels = self.row()
        a = F.ForwardAudit(max_violations=2)
        bad = [(i, 1, len(ids), None) for i in range(280)]
        a.add(True, [ids], [labels], bad)
        self.assertFalse(a.exhausted())
        a.add(True, [ids], [labels], bad)
        self.assertTrue(a.exhausted())

    def good_summary(self, **rows):
        r = {"with_supervision": 15816, "without_supervision": 5019, "without_activation_offset": 5010, "supervised_without_activation_offset": 0, "total": 20835}
        r.update(rows)
        return {"n_violating_passes": 0, "first_violations": [], "train_forwards": 9375, "eval_forwards": 261, "rows": r}

    def test_audit_problems(self):
        s = self.good_summary()
        self.assertEqual(F.audit_problems(s, 6250, 695), [])
        for k, v in (("n_violating_passes", 1), ("train_forwards", 10), ("eval_forwards", 0)):
            self.assertTrue(F.audit_problems({**s, k: v}, 6250, 695), k)

    def test_corrected_condition_accepts_inactive_unsupervised_rows_only(self):
        # historical bug: 5010 inactive rows (no invocation after truncation, no supervised token) made R2T05 fail. They are expected and must not fail now ...
        self.assertEqual(F.audit_problems(self.good_summary(), 6250, 695), [])
        # ... but a row WITH supervised tokens and no activation must fail, and so must inactivity beyond the rows without supervision
        self.assertTrue(any("WITH supervised tokens" in p for p in F.audit_problems(self.good_summary(supervised_without_activation_offset=1), 6250, 695)))
        self.assertTrue(any("exceed rows without supervised" in p for p in F.audit_problems(self.good_summary(without_activation_offset=5020), 6250, 695)))
        # a summary written by the historical code lacks the new counter: refused here (it is judged by r2_retro_verify)
        old = self.good_summary()
        del old["rows"]["supervised_without_activation_offset"]
        self.assertTrue(any("lacks" in p for p in F.audit_problems(old, 6250, 695)))
        self.assertTrue(F.audit_problems({**self.good_summary(), "n_violating_passes": 1, "first_violations": [{"x": 1}]}, 6250, 695))

    def test_truncated_row_without_invocation_is_inactive_not_a_violation(self):
        ids, labels = [5, 6, 7, 8, 9], [-100] * 5                            # the invocation was cut away: no supervised token, no offset expected
        a = F.ForwardAudit()
        self.assertEqual(a.add(True, [ids], [labels], [(i, 1, len(ids), [None]) for i in range(280)]), [])
        s = a.summary()["rows"]
        self.assertEqual((s["without_activation_offset"], s["without_supervision"], s["supervised_without_activation_offset"]), (1, 1, 0))
        # the same row with a supervised token but no activation is a per-pass violation AND is counted
        sup_ids, sup_labels = [5, 6, 7, 8, 9], [-100, -100, -100, 8, 9]
        b = F.ForwardAudit()
        self.assertTrue(b.add(True, [sup_ids], [sup_labels], [(i, 1, 5, [None]) for i in range(280)]))
        self.assertEqual(b.summary()["rows"]["supervised_without_activation_offset"], 1)


class TestStatic(unittest.TestCase):
    FILES = ("r2_full.py", "r2_trainer.py", "run_r2.py")

    def src(self, n):
        with open(os.path.join(SCRIPTS, n)) as f:
            return f.read()

    def test_parse_and_no_forbidden_calls(self):
        for n in self.FILES:
            ast.parse(self.src(n))
            self.assertIsNone(re.search(r"subprocess|os\.system|shutil\.rmtree|os\.remove|os\.unlink|requests|urllib", self.src(n)), n)

    def test_new_scripts_are_not_in_the_smoke_hash_set(self):
        for n in self.FILES:
            self.assertNotIn(n, S.SCRIPTS_HASHED)

    def test_runner_wiring(self):
        s = self.src("run_r2.py")
        for needle in ("F.gate(", "F.run_location_problems", "RP.run_checks(A.inputs_dir, snapshot, gpu=True, mode=\"full\")", "Q.verify_r1_run", "SM.diagnostics(", "RT.install_lora_config_patch()", "F.wrapper_argv"):
            self.assertIn(needle, s)
        self.assertLess(s.index("F.gate("), s.index("P.create_run_dir"), "the gate must run before anything is created")
        self.assertNotIn("test", re.findall(r"data_path = [^\n]*", s)[0].lower())
        self.assertEqual(F.TRAINER_SPEC, "r2_trainer:R2Trainer")

    def test_only_r2_runs_and_no_overrides(self):
        for n in ("r2_train.sbatch", "r2_gate_cpu.sbatch"):
            with open(os.path.join(SLURM, n)) as f:
                t = f.read()
            self.assertNotRegex(t, r"\bpip install\b|\bcurl\b|\bwget\b|\bgit (push|commit|pull)\b|\brm -")
            self.assertNotRegex(t, r"--(num_train_epochs|learning_rate|max_seq_length|per_device|lora_r|lora_alpha|seed)")
        with open(os.path.join(SLURM, "r2_train.sbatch")) as f:
            t = f.read()
        self.assertIn('OUT_BASE="$HOME/ibm-benchson/r2_runs"', t)
        for bad in ("r1_runs\"", "r0_runs\"", "r2_smoke_runs\""):
            self.assertNotIn("OUT_BASE=\"$HOME/ibm-benchson/" + bad, t)
        for needle in ("HF_HUB_OFFLINE=1", "--no-requeue", "--gpus=rtx_pro_6000:1", "R2_SMOKE_RUN_DIR", "run_r2.py", "--smoke-run-dir"):
            self.assertIn(needle, t)

    def test_trainer(self):
        s = self.src("r2_trainer.py")
        self.assertIn("class R2Trainer(R1Trainer)", s)
        self.assertIn("RT.install_recorder()", s)
        self.assertIn("ForwardAudit", s)

    def test_train_lora_untouched(self):
        import hashlib
        p = os.path.join(os.path.dirname(CE), "original_training", "scripts", "train_lora.py")
        self.assertTrue(hashlib.sha256(open(p, "rb").read()).hexdigest().startswith("da2fb654291706e5"))


if __name__ == "__main__":
    unittest.main()
