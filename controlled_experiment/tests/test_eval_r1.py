"""Torch-free, network-free, weight-free tests for the R1 evaluation preparation (eval_r1_plan / eval_r1_preflight / run_eval_r1 / compare_r1 / eval_r1*.sbatch).
They run against the real June results and the frozen R0 evaluation record in the repo when present (skipped, and reported as skipped, when absent) but never modify anything.
Not covered here (BGU/GPU only): lm-eval running, the adapter identity of the real job-25046669 files, task-hash equality of the real R1 run."""
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
CE = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(CE, ".."))
SCRIPTS = os.path.join(CE, "scripts")
SLURM = os.path.join(CE, "slurm")
sys.path.insert(0, SCRIPTS)
import compare_r1 as C  # noqa: E402
import eval_r0_plan as E  # noqa: E402
import eval_r1_plan as Q  # noqa: E402
import eval_r1_preflight as PRE  # noqa: E402
import run_eval_r1 as RUN  # noqa: E402
import smoke_plan as P  # noqa: E402

JUNE = os.path.join(REPO, "original_training", "reference", "results_v2.json")
R0_EVAL = os.path.join(REPO, "r0_results", "eval-25042347")


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def make_run(base, name="r1-25046669-r0", files=None):
    run = os.path.join(base, "r1_runs", name)
    out = os.path.join(run, "train_output")
    os.makedirs(out)
    files = files or {"adapter_model.safetensors": b"R1-ADAPTER-WEIGHTS", "adapter_config.json": json.dumps({"r": 16}).encode()}
    for n, b in files.items():
        with open(os.path.join(out, n), "wb") as f:
            f.write(b)
    return run, out


def good_status(name="r1-25046669-r0"):
    return {"mode": "full", "status": "COMPLETED", "exit_code": 0, "phases": {"preflight": None, "training": None, "verification": None}, "run_id": name,
            "n_train": 6250, "n_val": 695, "total_steps": 1173}


def good_meta(out, name="r1-25046669-r0"):
    return {"mode": "full", "run_id": name, "wrapper_argv": ["--data_path", "x", "--output_dir", out, "--model_name", "m"], "manifest_sha256": "a" * 64, "data_sha256": "b" * 64}


class TestAdapterLocation(unittest.TestCase):
    def test_final_adapter_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            run, out = make_run(d)
            self.assertEqual(Q.adapter_location_problems(out, run), [])

    def test_wrong_adapters_refused(self):
        with tempfile.TemporaryDirectory() as d:
            run, out = make_run(d)
            for sub in ("checkpoint-1173", "checkpoint-782", os.path.join("..", "epoch_snapshots", "epoch_3")):
                p = os.path.join(out, sub)
                os.makedirs(p, exist_ok=True)
                self.assertTrue(Q.adapter_location_problems(p, run), sub)
            self.assertTrue(Q.adapter_location_problems(run, run))                       # the run directory itself
            smoke = os.path.join(d, "r1_smoke_runs", "r1smoke-25046669-r0", "train_output")
            os.makedirs(smoke)
            self.assertTrue(Q.adapter_location_problems(smoke, os.path.dirname(smoke)))
            r0 = os.path.join(d, "r0_runs", "r0-24563938-r0", "train_output")
            os.makedirs(r0)
            self.assertTrue(Q.adapter_location_problems(r0, os.path.dirname(r0)))
            other, oout = make_run(os.path.join(d, "x"), "r1-25046670-r0")                # another job id
            self.assertTrue(Q.adapter_location_problems(oout, other))
            self.assertEqual(Q.adapter_location_problems(oout, other, job="25046670"), [])

    def test_train_run_checks(self):
        with tempfile.TemporaryDirectory() as d:
            run, out = make_run(d)
            n = os.path.basename(run)
            self.assertEqual(Q.train_run_problems(good_status(), good_meta(out), out, n), [])
            for k, v in (("mode", "smoke"), ("status", "FAILED"), ("exit_code", 3), ("n_train", 144), ("total_steps", 27), ("run_id", "other")):
                s = {**good_status(), k: v}
                self.assertTrue(Q.train_run_problems(s, good_meta(out), out, n), k)
            self.assertTrue(Q.train_run_problems({**good_status(), "phases": {"training": "boom"}}, good_meta(out), out, n))
            self.assertTrue(Q.train_run_problems(good_status(), {**good_meta(out), "mode": "smoke"}, out, n))
            self.assertTrue(Q.train_run_problems(good_status(), good_meta(os.path.join(d, "elsewhere")), out, n))
            self.assertTrue(Q.train_run_problems(None, None, out, n))
            self.assertEqual(Q.train_run_problems({**good_status(), "status": "COMPLETED_WITH_WARNINGS"}, good_meta(out), out, n), [])


class TestIdentity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run, self.out = make_run(self.tmp.name)
        self.files = E.adapter_snapshot(self.out)
        self.ident = Q.build_identity(self.run, self.out, self.files, {"r": 16, "lora_alpha": 32}, good_status(), good_meta(self.out), {"best_model_checkpoint": "x/checkpoint-1173", "best_metric": 0.1, "global_step": 1173}, ["epoch_1"])

    def tearDown(self):
        self.tmp.cleanup()

    def test_accepts_unchanged_adapter(self):
        self.assertEqual(Q.identity_problems(self.ident, E.adapter_snapshot(self.out), self.out), [])
        self.assertEqual(self.ident["best_model_checkpoint"], "x/checkpoint-1173")

    def test_detects_change_added_file_other_dir(self):
        with open(os.path.join(self.out, "adapter_model.safetensors"), "ab") as f:
            f.write(b"x")
        self.assertTrue(Q.identity_problems(self.ident, E.adapter_snapshot(self.out), self.out))
        with open(os.path.join(self.out, "adapter_model.safetensors"), "wb") as f:
            f.write(b"R1-ADAPTER-WEIGHTS")
        with open(os.path.join(self.out, "extra.bin"), "wb") as f:
            f.write(b"1")
        self.assertTrue(Q.identity_problems(self.ident, E.adapter_snapshot(self.out), self.out))
        other = os.path.join(self.tmp.name, "other")
        os.makedirs(other)
        self.assertTrue(Q.identity_problems(self.ident, self.files, other))

    def test_r0_adapter_refused(self):
        files = {**self.files, "adapter_model.safetensors": Q.R0_ADAPTER_SHA256}
        ident = Q.build_identity(self.run, self.out, files, {}, good_status(), good_meta(self.out), {}, [])
        self.assertFalse(ident["differs_from_r0_adapter"])
        self.assertTrue(Q.identity_problems(ident, files, self.out))

    def test_malformed_records_refused(self):
        for bad in (None, {}, {**self.ident, "format": "x"}, {**self.ident, "train_job": "1"}, {**self.ident, "adapter_files_sha256": {"adapter_model.safetensors": "zz"}},
                    {**self.ident, "train_status": {"total_steps": 27}}):
            self.assertTrue(Q.identity_problems(bad, self.files, self.out))


class TestEvalLocation(unittest.TestCase):
    def test_ok_and_refused(self):
        self.assertEqual(Q.eval_location_problems("/h/ibm-benchson/eval_runs_r1", "eval-r1-123-r0"), [])
        for base, rid in (("/h/ibm-benchson/eval_runs", "eval-r1-123-r0"), ("/h/ibm-benchson/r1_runs", "eval-r1-123-r0"), ("/h/ibm-benchson/eval_runs_r1", "eval-r0-123-r0"),
                          ("/h/ibm-benchson/eval_runs_r1", "eval-r1-x-r0"), ("/h/ibm-benchson/eval_runs_r1", "r1-123-r0")):
            self.assertTrue(Q.eval_location_problems(base, rid), (base, rid))
        self.assertTrue(P.RUN_ID_RE.match("eval-r1-25050000-r0"))


class TestProtocolEqualsR0(unittest.TestCase):
    def r0_cmd(self):
        p = os.path.join(R0_EVAL, "eval_command.json")
        if not os.path.isfile(p):
            self.skipTest("NOT VERIFIED: frozen R0 evaluation command not present (r0_results/eval-25042347/eval_command.json)")
        return json.loads(read(p))["cmd"]

    def test_planned_argv_equals_frozen_r0_command(self):
        argv = Q.r1_lm_eval_argv("/h/ibm-benchson/r1_runs/r1-25046669-r0/train_output", "/t/tasks", "/o/out")
        self.assertEqual(Q.protocol_problems(argv, self.r0_cmd()), [])

    def test_any_protocol_deviation_detected(self):
        r0 = self.r0_cmd()
        argv = Q.r1_lm_eval_argv("/a", "/t", "/o")
        mutations = {"limit": argv + ["--limit", "5"], "batch": [("16" if x == "8" else x) for x in argv], "no chat template": [x for x in argv if x != "--apply_chat_template"],
                     "no log_samples": [x for x in argv if x != "--log_samples"], "unpinned": [x.replace(",revision=" + P.REVISION, "") for x in argv],
                     "other tasks": [("benchson_hard" if x == "benchson_tiers" else x) for x in argv], "gen kwargs": argv + ["--gen_kwargs", "temperature=0.7"],
                     "fewshot": argv + ["--num_fewshot", "5"], "other model": [x.replace("granite-4.1-3b", "granite-4.1-8b") for x in argv]}
        for name, m in mutations.items():
            self.assertTrue(Q.protocol_problems(m, r0), name)
        self.assertTrue(Q.protocol_problems(argv, ["python", "x"]))

    def test_r0_recorded_settings_are_the_pinned_ones(self):
        cmd = self.r0_cmd()
        ma = cmd[cmd.index("--model_args") + 1]
        self.assertIn(f"revision={P.REVISION}", ma)
        self.assertIn(f"pretrained={P.MODEL}", ma)
        self.assertEqual(E.LM_EVAL_VERSION, "0.4.10")
        self.assertEqual((E.GEN_KWARGS["max_gen_toks"], E.GEN_KWARGS["until"], E.GEN_KWARGS["do_sample"], E.BATCH_SIZE), (2048, ["\n\n\n\n"], False, "8"))

    def test_r0_evaluation_code_is_reused_unchanged(self):
        for name in ("eval_r0_plan.py", "eval_r0_preflight.py", "run_eval_r0.py", "verify_eval_run.py"):
            path = os.path.join(SCRIPTS, name)
            try:
                head = subprocess.run(["git", "-C", REPO, "rev-parse", f"HEAD:controlled_experiment/scripts/{name}"], capture_output=True, text=True, timeout=30)
                cur = subprocess.run(["git", "-C", REPO, "hash-object", path], capture_output=True, text=True, timeout=30)
            except (OSError, subprocess.SubprocessError):
                self.skipTest("NOT VERIFIED: git unavailable")
            if head.returncode != 0 or cur.returncode != 0:
                self.skipTest("NOT VERIFIED: not a git checkout with the R0 commit")
            self.assertEqual(head.stdout.strip(), cur.stdout.strip(), f"{name} differs from the committed R0 version")


class TestIdentifyCli(unittest.TestCase):
    def run_identify(self, d, adapter_ok=True, status=None, name="r1-25046669-r0"):
        run, out = make_run(d, name)
        for n, o in (("status.json", status or good_status(name)), ("run_metadata.json", good_meta(out, name))):
            with open(os.path.join(run, n), "w") as f:
                json.dump(o, f)
        dest = os.path.join(d, "eval_runs_r1", "identity.json")
        os.makedirs(os.path.dirname(dest))
        with mock.patch.object(E, "adapter_problems", return_value=[] if adapter_ok else ["bad"]):
            return PRE.identify(run, out, dest), dest

    def test_writes_new_identity_when_everything_checks(self):
        with tempfile.TemporaryDirectory() as d:
            (rep, ident), dest = self.run_identify(d)
            self.assertTrue(rep["ok"], rep)
            on_disk = json.loads(read(dest))
            self.assertEqual(on_disk["adapter_model_sha256"], hashlib.sha256(b"R1-ADAPTER-WEIGHTS").hexdigest())
            self.assertTrue(on_disk["differs_from_r0_adapter"])

    def test_refuses_and_writes_nothing_on_any_failure(self):
        with tempfile.TemporaryDirectory() as d:
            (rep, ident), dest = self.run_identify(d, adapter_ok=False)
            self.assertFalse(rep["ok"])
            self.assertFalse(os.path.exists(dest))
        with tempfile.TemporaryDirectory() as d:
            (rep, ident), dest = self.run_identify(d, status={**good_status(), "mode": "smoke"})
            self.assertFalse(rep["ok"])
            self.assertFalse(os.path.exists(dest))


class TestIdentityRetry(unittest.TestCase):
    """The CPU preflight can be submitted again after a later step failed: an existing identity record is reused only if it matches exactly, and is never overwritten or deleted."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        self.run, self.out = make_run(d)
        for n, o in (("status.json", good_status()), ("run_metadata.json", good_meta(self.out)), ("observations.json", {"best_model_checkpoint": "x/checkpoint-1173", "best_metric": 0.1, "global_step": 1173})):
            with open(os.path.join(self.run, n), "w") as f:
                json.dump(o, f)
        self.dest = os.path.join(d, "eval_runs_r1", "identity.json")
        os.makedirs(os.path.dirname(self.dest))

    def tearDown(self):
        self.tmp.cleanup()

    def identify(self):
        with mock.patch.object(E, "adapter_problems", return_value=[]):
            return PRE.identify(self.run, self.out, self.dest)

    def snapshot(self):
        st = os.stat(self.dest)
        return read(self.dest), st.st_mtime_ns, st.st_ino

    def test_first_run_creates_and_retry_reuses_without_rewriting(self):
        rep, _ = self.identify()
        self.assertTrue(rep["ok"])
        before = self.snapshot()
        rep2, ident2 = self.identify()
        self.assertTrue(rep2["ok"], rep2)
        self.assertEqual(self.snapshot(), before)                                    # same bytes, same mtime, same inode: not rewritten
        self.assertTrue(any("reused" in c["name"] and c["ok"] for c in rep2["checks"]))
        self.assertEqual(json.loads(before[0])["adapter_model_sha256"], ident2["adapter_model_sha256"])

    def test_cli_retry_exit_codes(self):
        argv = ["identify", "--train-run-dir", self.run, "--adapter-dir", self.out, "--out", self.dest]
        with mock.patch.object(E, "adapter_problems", return_value=[]), mock.patch("builtins.print"):
            self.assertEqual(PRE.main(argv), 0)
            self.assertEqual(PRE.main(argv), 0)
            with open(os.path.join(self.out, "adapter_model.safetensors"), "ab") as f:
                f.write(b"!")
            self.assertEqual(PRE.main(argv), 2)

    def assert_aborts_and_keeps(self, expect_in_detail=None):
        before = self.snapshot()
        rep, _ = self.identify()
        self.assertFalse(rep["ok"])
        self.assertEqual(self.snapshot(), before)                                    # never overwritten
        if expect_in_detail:
            self.assertIn(expect_in_detail, " ".join(c["detail"] for c in rep["checks"] if not c["ok"]))

    def test_mismatched_record_aborts_for_each_kind_of_change(self):
        self.identify()
        orig = json.loads(read(self.dest))
        for field, value in (("adapter_model_sha256", "0" * 64), ("train_manifest_sha256", "c" * 64), ("train_data_sha256", "d" * 64), ("best_model_checkpoint", "x/checkpoint-782"),
                             ("global_step", 782), ("train_job", "25046670"), ("adapter_dir", "/elsewhere/train_output"), ("planned_lm_eval_argv_normalised", ["--model", "hf"]),
                             ("adapter_files_sha256", {**orig["adapter_files_sha256"], "adapter_config.json": "e" * 64}), ("train_status", {**orig["train_status"], "total_steps": 27})):
            with open(self.dest, "w") as f:
                json.dump({**orig, field: value}, f)
            self.assert_aborts_and_keeps(field)
        extra = {**orig, "unexpected": 1}
        with open(self.dest, "w") as f:
            json.dump(extra, f)
        self.assert_aborts_and_keeps("unexpected")
        missing = {k: v for k, v in orig.items() if k != "train_manifest_sha256"}
        with open(self.dest, "w") as f:
            json.dump(missing, f)
        self.assert_aborts_and_keeps("train_manifest_sha256")

    def test_adapter_changed_after_freezing_aborts(self):
        self.identify()
        with open(os.path.join(self.out, "adapter_model.safetensors"), "wb") as f:
            f.write(b"A-DIFFERENT-ADAPTER")
        self.assert_aborts_and_keeps("adapter_model_sha256")

    def test_corrupted_record_aborts_and_is_kept(self):
        self.identify()
        good = read(self.dest)
        for bad in ("", "{", good[: len(good) // 2], "[]", "null", "42", '"text"', "\x00\x01", json.dumps({"format": "other"})):
            with open(self.dest, "w") as f:
                f.write(bad)
            self.assert_aborts_and_keeps()

    def test_unreadable_record_aborts(self):
        os.makedirs(self.dest)                                                       # a directory where the record should be
        rep, _ = self.identify()
        self.assertFalse(rep["ok"])
        self.assertTrue(os.path.isdir(self.dest))

    def test_pure_comparison(self):
        fresh = {"format": Q.IDENTITY_FORMAT, "a": 1, "b": [1, 2]}
        self.assertEqual(Q.existing_identity_problems(dict(fresh), fresh), [])
        for bad in (None, [], "x", {}, {**fresh, "a": 2}, {**fresh, "c": 1}, {"format": Q.IDENTITY_FORMAT, "a": 1}):
            self.assertTrue(Q.existing_identity_problems(bad, fresh))


class TestRunnerGuard(unittest.TestCase):
    def setup_world(self, d):
        run, out = make_run(d)
        ident = Q.build_identity(run, out, E.adapter_snapshot(out), {}, good_status(), good_meta(out), {}, [])
        idp = os.path.join(d, "identity.json")
        with open(idp, "w") as f:
            json.dump(ident, f)
        base = os.path.join(d, "eval_runs_r1")
        os.makedirs(base)
        return run, out, idp, base

    def args(self, run, out, idp, base, rid="eval-r1-9-r0"):
        return ["--train-run-dir", run, "--adapter-dir", out, "--identity-json", idp, "--out-base", base, "--run-id", rid, "--repo", "/nonexistent"]

    def test_passes_exactly_r0_settings_to_the_r0_runner(self):
        with tempfile.TemporaryDirectory() as d:
            run, out, idp, base = self.setup_world(d)
            seen = {}

            def fake(a):
                seen["a"] = a
                os.mkdir(os.path.join(base, "eval-r1-9-r0"))
                return 0
            with mock.patch.object(RUN.R, "main", side_effect=fake):
                self.assertEqual(RUN.main(self.args(run, out, idp, base)), 0)
            a = seen["a"]
            self.assertEqual(a[a.index("--mode") + 1], "r0")
            self.assertEqual(a[a.index("--adapter-dir") + 1], out)
            self.assertIn("--pin-revision", a)
            for forbidden in ("--smoke-limit", "--limit", "--preflight-only"):
                self.assertNotIn(forbidden, a)
            ctx = json.loads(read(os.path.join(base, "eval-r1-9-r0", "r1_context.json")))
            self.assertEqual(ctx["identity"]["train_job"], "25046669")

    def test_refusals_create_nothing_and_never_call_the_r0_runner(self):
        with tempfile.TemporaryDirectory() as d:
            run, out, idp, base = self.setup_world(d)
            r0base = os.path.join(d, "eval_runs")
            os.makedirs(r0base)
            cases = {"R0 results dir": self.args(run, out, idp, r0base),
                     "wrong run id": self.args(run, out, idp, base, "eval-r0-9-r0"),
                     "checkpoint adapter": self.args(run, os.path.join(out, "checkpoint-1173"), idp, base),
                     "missing identity": self.args(run, out, os.path.join(d, "nope.json"), base)}
            with open(os.path.join(out, "adapter_model.safetensors"), "ab") as f:                 # adapter changed after the identity was frozen
                f.write(b"!")
            cases["adapter changed"] = self.args(run, out, idp, base)
            for name, a in cases.items():
                with mock.patch.object(RUN.R, "main") as m:
                    self.assertEqual(RUN.main(a), 2, name)
                    m.assert_not_called()
            self.assertEqual(os.listdir(base), [])
            self.assertEqual(os.listdir(r0base), [])

    def test_cli_exit_code_and_no_output(self):
        with tempfile.TemporaryDirectory() as d:
            run, out, idp, base = self.setup_world(d)
            r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "run_eval_r1.py"), *self.args(run, out, idp, os.path.join(d, "eval_runs"))], capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 2)
            self.assertIn("REFUSED", r.stderr)


def agg_from_r0():
    p = os.path.join(R0_EVAL, "eval_r0_aggregates.json")
    if not (os.path.isfile(p) and os.path.isfile(JUNE)):
        raise unittest.SkipTest("NOT VERIFIED: frozen R0 aggregates / June results not present")
    return json.loads(read(p)), json.loads(read(JUNE))


def fake_r1(r0, deltas):
    r1 = copy.deepcopy(r0)
    for t, dk in deltas.items():
        r1["per_task"][f"benchson_{t}"]["k"] += dk
    return r1


def fake_preds(agg, seed):
    rows = []
    for t, v in agg["per_task"].items():
        for i in range(v["n"]):
            rows.append({"task": t, "doc_id": i, "exact_match": 1.0 if i < v["k"] else 0.0, "doc_hash": f"d{t}{i}", "prompt_hash": f"p{t}{i}", "target_hash": f"t{t}{i}"})
    return rows


class TestCompare(unittest.TestCase):
    def test_numbers_reproduce_the_frozen_r0_and_june_headlines(self):
        r0, june = agg_from_r0()
        rep = C.build_report(june, r0, copy.deepcopy(r0))
        a = rep["aggregates"]
        self.assertAlmostEqual(a["june"]["hard9_unweighted_mean"], 0.6838357067599413, 12)
        self.assertAlmostEqual(a["r0"]["hard9_unweighted_mean"], 0.6705850670692394, 12)
        self.assertAlmostEqual(a["june"]["all21_rowweighted"], 0.7711111111111111, 12)
        self.assertAlmostEqual(a["r0"]["all21_rowweighted"], 0.7488888888888889, 12)
        for f, v in {"create": 0.4738728750923873, "fix": 0.7718253968253969, "modify": 0.8058088483620397}.items():
            self.assertAlmostEqual(a["june"]["hard9_unweighted_family"][f], v, 12)
        self.assertEqual(a["r1"]["rows"], 450)
        self.assertEqual(len(rep["per_task"]), 21)
        self.assertAlmostEqual(rep["diff_r1_minus_r0_pp"]["hard9_unweighted_mean"], 0.0, 9)
        self.assertAlmostEqual(rep["diff_r1_minus_june_pp"]["hard9_unweighted_mean"], (0.6705850670692394 - 0.6838357067599413) * 100, 9)

    def test_differences_in_percentage_points(self):
        r0, june = agg_from_r0()
        r1 = fake_r1(r0, {"modify_schemas": 1, "fix_Github_hard": -2})
        rep = C.build_report(june, r0, r1)
        self.assertAlmostEqual(rep["diff_r1_minus_r0_pp"]["all21_rowweighted"], 100 * (1 - 2) / 450, 9)
        row = {r["task"]: r for r in rep["per_task"]}["benchson_modify_schemas"]
        self.assertAlmostEqual(row["r1_minus_r0_pp"], 100 / row["n"], 9)
        md = C.markdown(rep)
        self.assertIn("percentage points", md)
        self.assertIn("hard-9 unweighted mean", md)
        self.assertEqual(md.count("| Create,") + md.count("| Fix,") + md.count("| Modify,"), 9)

    def test_incomparable_runs_stop(self):
        r0, june = agg_from_r0()
        bad = copy.deepcopy(r0)
        bad["per_task"]["benchson_create_schemas"]["n"] += 1
        with self.assertRaises(SystemExit):
            C.build_report(june, r0, bad)
        short = copy.deepcopy(r0)
        short["per_task"].pop("benchson_fix_Snowplow")
        with self.assertRaises(SystemExit):
            C.build_report(june, r0, short)

    def test_gate_requires_verified_complete_run_with_task_hashes(self):
        h = "task_hashes equal June's (same test docs, rendered prompts and targets)"
        ok = {"status": "COMPLETED", "smoke_limit": None, "phases": {}, "checks": [{"name": h, "ok": True, "essential": False}]}
        self.assertEqual(C.run_gate(ok), [])
        for bad in ({**ok, "status": "FAILED_VERIFICATION"}, {**ok, "smoke_limit": 5}, {**ok, "phases": {"evaluation": "x"}}, {**ok, "checks": []},
                    {**ok, "checks": [{"name": h, "ok": False, "essential": False}]},                                   # promoted to essential: a warning for R0, a failure for R1
                    {**ok, "checks": ok["checks"] + [{"name": "other", "ok": False, "essential": True}]}):
            self.assertTrue(C.run_gate(bad))
        self.assertTrue(Q.promote_task_hash_check(ok["checks"])[0]["essential"])
        self.assertFalse(ok["checks"][0]["essential"])                                                                   # input not mutated

    def test_row_level_paired_analysis(self):
        r0, june = agg_from_r0()
        r1 = fake_r1(r0, {"modify_schemas": -1, "create_Github_hard": 2})
        rep = C.build_report(june, r0, r1, fake_preds(r0, 0), fake_preds(r1, 1))
        o = rep["row_level_r1_vs_r0"]["overall"]
        self.assertEqual((o["only_r1_correct"], o["only_r0_correct"], o["rows"]), (2, 1, 450))
        self.assertTrue(rep["row_level_r1_vs_r0"]["identical_documents_prompts_targets"])
        self.assertIn("mean", rep["paired_bootstrap_hard9_r1_minus_r0"])
        self.assertAlmostEqual(C.sign_test(2, 1), 1.0)
        self.assertAlmostEqual(C.sign_test(10, 0), 2 * 1 / 1024)
        # a different document under the same id, or a predictions file disagreeing with its aggregate, stops the comparison
        p1 = fake_preds(r1, 1)
        p1[5]["prompt_hash"] = "changed"
        with self.assertRaises(SystemExit):
            C.build_report(june, r0, r1, fake_preds(r0, 0), p1)
        with self.assertRaises(SystemExit):
            C.build_report(june, r0, r1, fake_preds(r0, 0), fake_preds(r0, 1))

    def test_cli_writes_new_files_only(self):
        r0, june = agg_from_r0()
        h = "task_hashes equal June's (same test docs, rendered prompts and targets)"
        with tempfile.TemporaryDirectory() as d:
            r1d = os.path.join(d, "r1")
            os.makedirs(r1d)
            with open(os.path.join(r1d, "status.json"), "w") as f:
                json.dump({"status": "COMPLETED", "smoke_limit": None, "phases": {}, "checks": [{"name": h, "ok": True, "essential": False}]}, f)
            with open(os.path.join(r1d, "r0_aggregates.json"), "w") as f:
                json.dump(fake_r1(r0, {"fix_schemas": 1}), f)
            out = os.path.join(d, "report")
            argv = ["--r1-dir", r1d, "--r0-dir", R0_EVAL, "--june-results", JUNE, "--out-dir", out]
            with mock.patch("builtins.print"):
                self.assertEqual(C.main(argv), 0)
                self.assertEqual(sorted(os.listdir(out)), ["comparison.md", "per_task.csv", "r1_vs_r0_vs_june.json"])
                with self.assertRaises(FileExistsError):
                    C.main(argv)                                                                                    # never overwrites
            self.assertEqual(len(read(os.path.join(out, "per_task.csv")).strip().splitlines()), 22)


class TestSlurmFiles(unittest.TestCase):
    def test_gpu_eval_sbatch(self):
        s = read(os.path.join(SLURM, "eval_r1.sbatch"))
        code = "\n".join(l for l in s.splitlines() if not l.lstrip().startswith("#") or l.startswith("#SBATCH"))      # forbidden words are judged on executable lines, not on comments
        for need in ('OUT_BASE="$HOME/ibm-benchson/eval_runs_r1"', 'RUN_ID="eval-r1-${SLURM_JOB_ID}', "r1-25046669-r0", "run_eval_r1.py", "--identity-json", "run directory already exists",
                     "--gpus=rtx_pro_6000:1", "HF_HUB_OFFLINE=1", "EVAL_PREFLIGHT_ONLY", "~/.venvs/benchson-eval".replace("~", "$HOME")):
            self.assertIn(need, s)
        self.assertRegex(s, r"#SBATCH --time=0[23]:00:00")
        for bad in ("EVAL_MODE", "SMOKE_LIMIT", "--limit", "--smoke-limit", "PIN_REVISION", "run_eval_r0.py \"", "r0_runs", "r1_smoke_runs", 'OUT_BASE="$HOME/ibm-benchson/eval_runs"', "rm -", "scancel", "git ",
                    "pip install", "huggingface-cli", "snapshot_download", "--resume", "train_lora"):
            self.assertNotIn(bad, code, bad)

    def test_cpu_prepare_sbatch(self):
        s = read(os.path.join(SLURM, "eval_r1_prepare_cpu.sbatch"))
        for need in ("eval_r1_preflight.py identify", "eval_r0_preflight.py prepare", "--pin-revision", "--load-tasks", "--require-runtime", "--default-snapshot", "reused only if it matches", "prep directory already exists", "eval_runs_r1"):
            self.assertIn(need, s)
        self.assertNotIn('[ ! -e "$IDENTITY_JSON" ]', s)                              # an existing identity record no longer aborts the retry; the Python check decides
        for bad in ("#SBATCH --partition", "--gpus", "--gpu ", "rm -", "scancel", "pip install", "huggingface-cli", "snapshot_download", "lm_eval ", "run_eval_r"):
            self.assertNotIn(bad, s, bad)

    def test_no_training_or_weight_handling_code(self):
        for name in ("eval_r1_plan.py", "eval_r1_preflight.py", "run_eval_r1.py", "compare_r1.py"):
            s = read(os.path.join(SCRIPTS, name))
            for bad in ("Trainer", "get_peft_model", "merge_and_unload", "save_pretrained", "resume_from_checkpoint", "rmtree", "os.remove", "os.unlink", "snapshot_download", "hf_hub_download", "torch", "from_pretrained"):
                self.assertNotIn(bad, s, f"{name}: {bad}")


if __name__ == "__main__":
    unittest.main()
