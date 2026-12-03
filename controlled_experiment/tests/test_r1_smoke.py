"""Torch-free, network-free, weight-free regression tests for the R1 path resolution, the bounded GPU smoke mode, smoke / full isolation, the smoke-before-full gate, the ZeroSafeTrainer identity
checks and the recorded script update. They never touch the datasets, the Test set, R0 artifacts or the original scripts. Not covered here (BGU/GPU only): the smoke training itself."""
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CE = os.path.abspath(os.path.join(HERE, ".."))
SCRIPTS = os.path.join(CE, "scripts")
SLURM = os.path.join(CE, "slurm")
sys.path.insert(0, SCRIPTS)
import r1_plan as Q  # noqa: E402
import r1_smoke as S  # noqa: E402
import smoke_plan as P  # noqa: E402


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def parent_lines():
    return [json.dumps({"messages": [{"role": "user", "content": f"row {i}"}], "task_type": "create"}).encode() for i in range(S.FULL_N_TRAIN + S.FULL_N_VAL)]


def smoke_manifest(lines):
    tr, va = S.select_smoke_rows(S.FULL_N_TRAIN, S.FULL_N_VAL)
    sel = [lines[i] for i in tr + va]
    steps = Q.steps_for(len(tr))
    return {"mode": "smoke", "smoke": True, "overrides": {}, "model": P.MODEL, "revision": P.REVISION, "epochs": Q.EPOCHS, "n_train": len(tr), "n_val": len(va), **steps,
            "ab_split_used": False, "test_rows_used": False, "data_sha256": S.sha_lines(sel),
            "parent": {"manifest_sha256": "a" * 64, "data_sha256": S.sha_lines(lines), "selection": {"train_file_rows": tr, "val_file_rows": va}}}, sel


def full_manifest():
    return {"n_train": 6250, "n_val": 695, "total_steps": 1173}


class TestSelection(unittest.TestCase):
    def test_bounded_size_and_steps(self):
        tr, va = S.select_smoke_rows(6250, 695)
        self.assertEqual((len(tr), len(va)), (144, 16))
        s = Q.steps_for(144)
        self.assertEqual((s["steps_per_epoch"], s["total_steps"]), (9, 27))
        self.assertLessEqual(s["total_steps"], S.SMOKE_MAX_STEPS)
        self.assertLess(s["total_steps"], S.FULL_TOTAL_STEPS)
        self.assertEqual(int(0.9 * (144 + 16)), 144)

    def test_rows_in_range_unique_deterministic(self):
        tr, va = S.select_smoke_rows(6250, 695)
        self.assertEqual(len(set(tr)), 144)
        self.assertEqual(len(set(va)), 16)
        self.assertTrue(all(0 <= i < 6250 for i in tr))
        self.assertTrue(all(6250 <= i < 6945 for i in va))
        self.assertEqual((tr, va), S.select_smoke_rows(6250, 695))

    def test_full_constants(self):
        s = Q.steps_for(S.FULL_N_TRAIN)
        self.assertEqual((s["steps_per_epoch"], s["total_steps"]), (391, S.FULL_TOTAL_STEPS))


class TestManifestSeparation(unittest.TestCase):
    def setUp(self):
        self.lines = parent_lines()
        self.m, self.sel = smoke_manifest(self.lines)

    def test_valid_smoke(self):
        self.assertEqual(S.smoke_manifest_problems(self.m, self.m["data_sha256"]), [])
        self.assertEqual(S.smoke_data_problems(self.sel, self.m, self.lines), [])

    def test_full_runner_refuses_smoke_manifest(self):
        self.assertTrue(S.full_manifest_problems(self.m))
        self.assertEqual(S.full_manifest_problems(full_manifest()), [])

    def test_smoke_runner_refuses_full_manifest(self):
        self.assertTrue(S.smoke_manifest_problems(full_manifest()))

    def test_any_override_is_refused(self):
        for ov in ({"max_steps": 5}, {"learning_rate": 1e-4}, {"num_train_epochs": 1}):
            m = copy.deepcopy(self.m)
            m["overrides"] = ov
            self.assertTrue(S.smoke_manifest_problems(m, m["data_sha256"]), ov)

    def test_changed_protocol_or_size_is_refused(self):
        for k, v in (("epochs", 1), ("n_train", 150), ("total_steps", 1173), ("test_rows_used", True), ("model", "x")):
            m = copy.deepcopy(self.m)
            m[k] = v
            self.assertTrue(S.smoke_manifest_problems(m, m["data_sha256"]), k)

    def test_data_tamper_detected(self):
        bad = list(self.sel)
        bad[3] = bad[3].replace(b"row", b"RoW")
        self.assertTrue(S.smoke_data_problems(bad, self.m, self.lines))
        self.assertTrue(S.smoke_data_problems(self.sel[:-1], self.m, self.lines))
        m = copy.deepcopy(self.m)
        self.assertTrue(S.smoke_manifest_problems(m, "0" * 64))

    def test_parent_unchanged_checked(self):
        other = list(self.lines)
        other[0] = other[0] + b" "
        self.assertTrue(S.smoke_data_problems(self.sel, self.m, other))


class TestIsolation(unittest.TestCase):
    def test_locations(self):
        self.assertEqual(S.run_location_problems("full", "/h/ibm-benchson/r1_runs", "r1-123-r0"), [])
        self.assertEqual(S.run_location_problems("smoke", "/h/ibm-benchson/r1_smoke_runs", "r1smoke-123-r0"), [])

    def test_cross_use_refused(self):
        self.assertTrue(S.run_location_problems("smoke", "/h/ibm-benchson/r1_runs", "r1smoke-1-r0"))
        self.assertTrue(S.run_location_problems("full", "/h/ibm-benchson/r1_smoke_runs", "r1-1-r0"))
        self.assertTrue(S.run_location_problems("smoke", "/h/ibm-benchson/r1_smoke_runs", "r1-1-r0"))
        self.assertTrue(S.run_location_problems("full", "/h/ibm-benchson/r1_runs", "r1smoke-1-r0"))

    def test_r0_locations_refused(self):
        for mode in ("full", "smoke"):
            self.assertTrue(S.run_location_problems(mode, "/h/ibm-benchson/r0_runs", "r0-24563938-r0"))
            self.assertTrue(S.run_location_problems(mode, "/h/ibm-benchson/r0_runs", "r1-1-r0"))
        self.assertTrue(S.run_location_problems("other", "/x/r1_runs", "r1-1-r0"))


def ok_status(sha="s" * 64):
    return {"mode": "smoke", "status": "COMPLETED", "exit_code": 0, "parent_manifest_sha256": sha}


def ok_meta():
    return {"script_sha256": {n: "h" + n for n in ("run_r1.py", "r1_preflight.py", "r1_smoke.py", "r1_plan.py", "r1_trainer.py")}}


class TestGate(unittest.TestCase):
    def cur(self):
        return dict(ok_meta()["script_sha256"])

    def test_passes(self):
        self.assertEqual(S.gate_problems(ok_status(), ok_meta(), "s" * 64, self.cur()), [])
        self.assertEqual(S.gate_problems({**ok_status(), "status": "COMPLETED_WITH_WARNINGS"}, ok_meta(), "s" * 64, self.cur()), [])

    def test_fails(self):
        c = self.cur()
        for st in ({**ok_status(), "status": "FAILED"}, {**ok_status(), "exit_code": 3}, {**ok_status(), "mode": "full"}, {}, None):
            self.assertTrue(S.gate_problems(st, ok_meta(), "s" * 64, c))
        self.assertTrue(S.gate_problems(ok_status(), ok_meta(), "t" * 64, c))                       # another manifest
        self.assertTrue(S.gate_problems(ok_status(), ok_meta(), "s" * 64, {**c, "run_r1.py": "x"}))  # scripts changed since the smoke
        self.assertTrue(S.gate_problems(ok_status(), {"script_sha256": {}}, "s" * 64, c))


class TestTrainerIdentity(unittest.TestCase):
    def good(self):
        return ({"class": "r1_trainer:R1Trainer", "mro": ["r1_trainer.R1Trainer", "r0_trainer.R0Trainer", "smoke_trainer.SmokeTrainer", "zero_safe_trainer.ZeroSafeTrainer"], "instances": 1,
                 "zero_target_report": {"windows": 0}}, {"protocol": "corrected", "trainer_class": "r1_trainer:R1Trainer"})

    def test_pass(self):
        facts, wr = self.good()
        self.assertTrue(all(c["ok"] if isinstance(c, dict) else c[0] for c in S.trainer_identity_checks(facts, wr)))

    def test_each_failure_detected(self):
        def n_bad(facts, wr):
            return sum(1 for c in S.trainer_identity_checks(facts, wr) if not (c["ok"] if isinstance(c, dict) else c[0]))
        f, w = self.good()
        self.assertEqual(n_bad(f, {**w, "protocol": "original"}), 1)
        self.assertGreaterEqual(n_bad(f, {**w, "trainer_class": "transformers:Trainer"}), 1)
        self.assertGreaterEqual(n_bad({**f, "class": "transformers.trainer:Trainer", "mro": ["transformers.trainer.Trainer"]}, w), 1)
        self.assertEqual(n_bad({**f, "instances": 0}, w), 1)
        self.assertEqual(n_bad({**f, "zero_target_report": {}}, w), 1)
        self.assertGreater(n_bad({}, {}), 0)


class TestScriptUpdate(unittest.TestCase):
    def manifest(self):
        return {"script_sha256": {"r1_plan.py": "p" * 64, "r1_preflight.py": "a" * 64, "run_r1.py": "b" * 64, "r1_trainer.py": "c" * 64}}

    def test_data_logic_hash_never_superseded(self):
        m = self.manifest()
        cur = {**m["script_sha256"], "r1_plan.py": "q" * 64}
        _, probs = S.build_script_update(m, "m" * 64, cur)
        self.assertTrue(probs)
        _, probs = S.build_script_update(m, "m" * 64, {**m["script_sha256"], "r1_trainer.py": "q" * 64})
        self.assertTrue(probs)

    def test_allowed_update_and_effective_hashes(self):
        m = self.manifest()
        cur = {**m["script_sha256"], "run_r1.py": "d" * 64, "r1_preflight.py": "e" * 64}
        upd, probs = S.build_script_update(m, "m" * 64, cur)
        self.assertEqual(probs, [])
        self.assertIn("r1_plan.py", upd["unchanged_verified"])
        exp, probs = S.effective_script_hashes(m, "m" * 64, upd)
        self.assertEqual((probs, exp["run_r1.py"], exp["r1_plan.py"]), ([], "d" * 64, "p" * 64))
        self.assertEqual(S.effective_script_hashes(m, "m" * 64, None), (m["script_sha256"], []))

    def test_forged_update_rejected(self):
        m = self.manifest()
        upd, _ = S.build_script_update(m, "m" * 64, {**m["script_sha256"], "run_r1.py": "d" * 64})
        self.assertTrue(S.effective_script_hashes(m, "n" * 64, upd)[1])                          # other manifest
        forged = copy.deepcopy(upd)
        forged["changed"]["r1_plan.py"] = {"previous": "p" * 64, "current": "f" * 64}
        self.assertTrue(S.effective_script_hashes(m, "m" * 64, forged)[1])                       # data-logic script
        forged = copy.deepcopy(upd)
        forged["changed"]["run_r1.py"]["previous"] = "0" * 64
        self.assertTrue(S.effective_script_hashes(m, "m" * 64, forged)[1])                       # does not start from the prepared hash

    def test_update_file_is_sibling_not_inside_inputs(self):
        self.assertEqual(S.update_path("/h/ibm-benchson/r1_inputs_v1/"), "/h/ibm-benchson/r1_inputs_v1.script_update.json")


class TestStaticSafety(unittest.TestCase):
    def test_full_sbatch_path_and_gate(self):
        s = read(os.path.join(SLURM, "r1_train.sbatch"))
        self.assertIn('INPUTS="${R1_INPUTS_DIR:-$HOME/ibm-benchson/r1_inputs_v1}"', s)
        self.assertNotIn('INPUTS="$ROOT/r1_inputs_v1"', s)
        self.assertIn("R1_SMOKE_RUN_DIR", s)
        self.assertIn("--mode full", s)
        self.assertIn("--smoke-run-dir", s)
        self.assertNotIn("r1_smoke_runs", s.replace("# ", "").split("OUT_BASE=")[1].split("\n")[0])
        self.assertIn('OUT_BASE="$HOME/ibm-benchson/r1_runs"', s)
        self.assertIn("r1_preflight_runs", s)
        self.assertRegex(s, r"#SBATCH --time=0[34]:00:00")

    def test_smoke_sbatch_isolated_and_bounded(self):
        s = read(os.path.join(SLURM, "r1_smoke.sbatch"))
        self.assertIn('OUT_BASE="$HOME/ibm-benchson/r1_smoke_runs"', s)
        self.assertIn('RUN_ID="r1smoke-', s)
        self.assertIn("--mode smoke", s)
        self.assertNotIn("--mode full", s)
        self.assertNotIn("r1_runs", s.split("OUT_BASE=")[1])
        self.assertRegex(s, r"#SBATCH --time=00:[1-5]\d:00")
        self.assertIn("$HOME/ibm-benchson/r1_smoke_inputs_v1", s)
        self.assertIn("$HOME/ibm-benchson/r1_inputs_v1", s)

    def test_no_dangerous_commands_or_overrides(self):
        for name in ("r1_train.sbatch", "r1_smoke.sbatch", "r1_prepare_smoke_cpu.sbatch"):
            s = read(os.path.join(SLURM, name))
            for bad in ("rm -", "scancel", "git push", "git commit", "pip install", "huggingface-cli", "snapshot_download", "--resume", "run_r0.py", "r0_runs", "--max_steps", "max_steps"):
                self.assertNotIn(bad, s, f"{name}: {bad}")
        for name in ("run_r1.py", "r1_smoke.py", "r1_preflight.py", "r1_trainer.py"):
            s = read(os.path.join(SCRIPTS, name))
            self.assertNotIn("--max_steps", s, name)
            self.assertNotRegex(s, r"max_steps\s*=\s*\d", name)
            self.assertNotIn("TrainingArguments(", s, name)

    def test_runner_requires_mode_and_checks_trainer(self):
        s = read(os.path.join(SCRIPTS, "run_r1.py"))
        self.assertRegex(s, r'"--mode", required=True')
        self.assertIn("trainer_identity_checks", s)
        self.assertIn("Q.r1_wrapper_argv", s)
        plan = read(os.path.join(SCRIPTS, "r1_plan.py"))                     # the unchanged wrapper argv: corrected protocol + R1Trainer
        self.assertIn("--protocol", plan)
        self.assertIn("corrected", plan)
        self.assertIn("--trainer-class", plan)
        self.assertIn("r1_trainer:R1Trainer", plan)
        self.assertIn("run_location_problems", s)
        self.assertIn("gate_problems", s)

    def test_prepare_sbatch_never_overwrites(self):
        s = read(os.path.join(SLURM, "r1_prepare_smoke_cpu.sbatch"))
        self.assertIn('[ ! -e "$SMOKE_INPUTS" ]', s)
        self.assertNotIn("#SBATCH --partition", s)
        self.assertNotIn("--gpus", s)


class TestRunnerRefusals(unittest.TestCase):
    """The real CLI refuses before anything is created (no torch needed: refusal happens right after argument parsing)."""

    def run_cli(self, *args):
        return subprocess.run([sys.executable, os.path.join(SCRIPTS, "run_r1.py"), *args], capture_output=True, text=True, timeout=60)

    def test_mode_is_required(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_cli("--inputs-dir", d, "--out-base", os.path.join(d, "r1_runs"), "--run-id", "r1-1-r0")
            self.assertNotEqual(r.returncode, 0)
            self.assertEqual(os.listdir(d), [])

    def test_full_without_smoke_gate_refused_and_nothing_created(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "r1_runs")
            r = self.run_cli("--mode", "full", "--inputs-dir", d, "--out-base", out, "--run-id", "r1-1-r0")
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("REFUSED", r.stderr)
            self.assertFalse(os.path.exists(out))

    def test_full_with_smoke_manifest_and_smoke_in_full_location_refused(self):
        lines = parent_lines()
        m, _ = smoke_manifest(lines)
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "r1_manifest.json"), "w") as f:
                json.dump(m, f)
            sr = os.path.join(d, "smokerun")
            os.mkdir(sr)
            for n, v in (("status.json", ok_status()), ("run_metadata.json", ok_meta())):
                with open(os.path.join(sr, n), "w") as f:
                    json.dump(v, f)
            out = os.path.join(d, "r1_runs")
            r = self.run_cli("--mode", "full", "--inputs-dir", d, "--smoke-run-dir", sr, "--out-base", out, "--run-id", "r1-1-r0")
            self.assertEqual(r.returncode, 2)
            self.assertIn("SMOKE manifest", r.stderr)
            r = self.run_cli("--mode", "smoke", "--inputs-dir", d, "--parent-inputs-dir", d, "--out-base", out, "--run-id", "r1smoke-1-r0")
            self.assertEqual(r.returncode, 2)
            self.assertIn("r1_smoke_runs", r.stderr)
            self.assertFalse(os.path.exists(out))


if __name__ == "__main__":
    unittest.main()
