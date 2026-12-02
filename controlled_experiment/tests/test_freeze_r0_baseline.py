"""Regression tests for freeze_r0_baseline.py: manifest provenance is resolved from the training input recorded by the job (the BGU layout: run directory and r0_inputs_v2 are different
directories, the run directory holds NO r0_manifest.json) and verified by hash; missing or contradictory provenance fails clearly. Stdlib only, temp directories only, no R0 artifact is modified."""
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CE = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(CE, ".."))
sys.path.insert(0, os.path.join(CE, "scripts"))
import freeze_r0_baseline as F  # noqa: E402

REAL_RUN = os.path.join(REPO, "r0_results", "r0-24563938-r0")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


def run_main(argv):
    err, out = io.StringIO(), io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
        code = F.main(argv)
    return code, err.getvalue()


class BguLayout(unittest.TestCase):
    """~/ibm-benchson/r0_smoke/r0_inputs_v2/{r0_train_3000.jsonl,r0_manifest.json} and ~/ibm-benchson/r0_runs/r0-24563938-r0/ (without r0_manifest.json)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.home = os.path.join(self.tmp, "ibm-benchson")
        self.inputs = os.path.join(self.home, "r0_smoke", "r0_inputs_v2")
        self.run = os.path.join(self.home, "r0_runs", "r0-24563938-r0")
        self.data = os.path.join(self.inputs, "r0_train_3000.jsonl")
        os.makedirs(self.inputs)
        os.makedirs(os.path.join(self.run, "train_output"))
        with open(self.data, "wb") as f:
            f.write(b'{"a": 1}\n{"a": 2}\n')
        self.script_sha = "d" * 64
        self.man = {"data_file": "r0_train_3000.jsonl", "data_sha256": sha(open(self.data, "rb").read()), "n_train": 2700, "n_eval": 300, "total_steps": 507, "original_train_lora_sha256": self.script_sha}
        self.man_path = os.path.join(self.inputs, "r0_manifest.json")
        write(self.man_path, self.man)
        argv = ["--protocol", "corrected", "--", "--data_path", self.data, "--output_dir", os.path.join(self.run, "train_output"), "--model_name", "/m"]
        write(os.path.join(self.run, "run_metadata.json"), {"data_sha256": self.man["data_sha256"], "manifest_sha256": sha(open(self.man_path, "rb").read()), "wrapper_argv": argv,
                                                            "env": {"SLURM_JOB_ID": "24563938"}, "run_id": "r0-24563938-r0"})
        write(os.path.join(self.run, "wrapper_report.json"), {"train_lora_args": argv[argv.index("--") + 1:], "train_script_sha256": self.script_sha})
        write(os.path.join(self.run, "observations.json"), {"dataset_sizes": {"train": 2700, "eval": 300}, "global_step": 507, "eval_metrics_history": [{"eval_loss": 0.1}]})
        write(os.path.join(self.run, "status.json"), {"run_id": "r0-24563938-r0", "status": "COMPLETED", "exit_code": 0})
        write(os.path.join(self.run, "checks.json"), [{"name": "x", "essential": True, "ok": True}])
        self.out = os.path.join(self.tmp, "frozen.json")
        self.before = self.listing()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def listing(self):
        return sorted((os.path.relpath(os.path.join(d, n), self.home), sha(open(os.path.join(d, n), "rb").read())) for d, _, ns in os.walk(self.home) for n in ns)

    def freeze(self, *extra):
        return run_main(["--r0-run-dir", self.run, "--out", self.out, "--repo", self.tmp, *extra])

    def test_manifest_is_found_next_to_the_training_input_not_in_the_run_dir(self):
        self.assertFalse(os.path.exists(os.path.join(self.run, "r0_manifest.json")))
        code, err = self.freeze()
        self.assertEqual((code, err), (0, ""))
        rec = json.load(open(self.out))
        p = rec["training_run"]["manifest_provenance"]
        self.assertEqual((p["manifest_path"], p["manifest_source"], p["training_input_path"], p["training_input_sha256_recomputed"]), (self.man_path, "data_dir", self.data, True))
        self.assertEqual(p["manifest_sha256"], sha(open(self.man_path, "rb").read()))
        self.assertTrue(all(c["ok"] for c in p["checks"]))
        self.assertEqual(rec["training_run"]["facts"]["data_sha256"], self.man["data_sha256"])
        self.assertEqual(rec["slurm_job_ids"]["training"], "24563938")
        self.assertEqual(self.listing(), self.before)                                  # nothing in the run or inputs directories changed or was added
        self.assertFalse(os.path.exists(os.path.join(self.run, "r0_manifest.json")))   # no manifest was copied

    def test_explicit_manifest_override(self):
        moved = os.path.join(self.tmp, "elsewhere", "r0_manifest.json")
        os.makedirs(os.path.dirname(moved))
        shutil.move(self.man_path, moved)
        self.assertEqual(self.freeze()[0], 2)                                          # not next to the input any more: fails, does not guess
        code, _ = self.freeze("--manifest", moved)
        self.assertEqual(code, 0)
        self.assertEqual(json.load(open(self.out))["training_run"]["manifest_provenance"]["manifest_source"], "override")

    def test_missing_manifest_fails_clearly_and_writes_nothing(self):
        os.remove(self.man_path)
        code, err = self.freeze()
        self.assertEqual(code, 2)
        self.assertIn("no manifest", err)
        self.assertIn("--manifest", err)
        self.assertFalse(os.path.exists(self.out))

    def test_altered_manifest_is_rejected(self):
        write(self.man_path, dict(self.man, n_train=2701))
        code, err = self.freeze()
        self.assertEqual(code, 2)
        self.assertIn("sha256 equals the one the job recorded", err)

    def test_manifest_of_another_dataset_is_rejected_even_with_matching_manifest_hash(self):
        other = dict(self.man, data_sha256="e" * 64)
        write(self.man_path, other)
        meta = json.load(open(os.path.join(self.run, "run_metadata.json")))
        meta["manifest_sha256"] = sha(open(self.man_path, "rb").read())
        write(os.path.join(self.run, "run_metadata.json"), meta)
        code, err = self.freeze()
        self.assertEqual(code, 2)
        self.assertIn("data_sha256", err)

    def test_training_input_changed_on_disk_is_rejected(self):
        with open(self.data, "ab") as f:
            f.write(b'{"a": 3}\n')
        code, err = self.freeze()
        self.assertEqual(code, 2)
        self.assertIn("training input file sha256", err)

    def test_wrapper_and_metadata_disagreeing_on_the_input_is_rejected(self):
        w = json.load(open(os.path.join(self.run, "wrapper_report.json")))
        w["train_lora_args"][w["train_lora_args"].index("--data_path") + 1] = "/elsewhere/r0_train_3000.jsonl"
        write(os.path.join(self.run, "wrapper_report.json"), w)
        code, err = self.freeze()
        self.assertEqual(code, 2)
        self.assertIn("disagree", err)

    def test_missing_recorded_hash_is_rejected(self):
        meta = json.load(open(os.path.join(self.run, "run_metadata.json")))
        del meta["manifest_sha256"]
        write(os.path.join(self.run, "run_metadata.json"), meta)
        code, err = self.freeze()
        self.assertEqual(code, 2)
        self.assertIn("manifest_sha256", err)

    def test_script_hash_contradiction_is_rejected(self):
        w = json.load(open(os.path.join(self.run, "wrapper_report.json")))
        w["train_script_sha256"] = "0" * 64
        write(os.path.join(self.run, "wrapper_report.json"), w)
        self.assertEqual(self.freeze()[0], 2)

    def test_observations_contradicting_the_manifest_are_rejected(self):
        o = json.load(open(os.path.join(self.run, "observations.json")))
        o["global_step"] = 1173
        write(os.path.join(self.run, "observations.json"), o)
        code, err = self.freeze()
        self.assertEqual(code, 2)
        self.assertIn("contradict", err)

    def test_existing_output_is_never_overwritten(self):
        self.assertEqual(self.freeze()[0], 0)
        with self.assertRaises(FileExistsError):
            self.freeze()


class RealLocalCopy(unittest.TestCase):
    def setUp(self):
        if not os.path.isfile(os.path.join(REAL_RUN, "run_metadata.json")):
            self.skipTest("NOT VERIFIED: local r0_results copy absent")

    def test_real_run_resolves_through_its_hash_checked_copy(self):
        tmp = tempfile.mkdtemp()
        try:
            out = os.path.join(tmp, "x.json")
            self.assertEqual(run_main(["--r0-run-dir", REAL_RUN, "--out", out])[0], 0)
            p = json.load(open(out))["training_run"]["manifest_provenance"]
            self.assertTrue(p["manifest_source"].startswith("run_dir_copy"))
            self.assertEqual(p["manifest_sha256"], "9adafeb98a4d9da59e9150ad6304cd7284cec66302d71c38061763cf75ff85cc")
            self.assertEqual(p["training_input_path"], "/home/elhayanb/ibm-benchson/r0_smoke/r0_inputs_v2/r0_train_3000.jsonl")
            self.assertFalse(p["training_input_sha256_recomputed"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_a_copy_with_a_different_hash_is_refused(self):
        tmp = tempfile.mkdtemp()
        try:
            run = os.path.join(tmp, "r0-24563938-r0")
            os.makedirs(run)
            for n in ("run_metadata.json", "wrapper_report.json", "observations.json", "status.json", "checks.json"):
                shutil.copy(os.path.join(REAL_RUN, n), run)
            m = json.load(open(os.path.join(REAL_RUN, "r0_manifest.json")))
            m["n_train"] += 1
            write(os.path.join(run, "r0_manifest.json"), m)
            code, err = run_main(["--r0-run-dir", run, "--out", os.path.join(tmp, "x.json")])
            self.assertEqual(code, 2)
            self.assertIn("sha256 equals the one the job recorded", err)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
