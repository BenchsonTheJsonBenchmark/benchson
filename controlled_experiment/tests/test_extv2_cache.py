"""Tests of the V2 persistent response cache (extv2_cache.py) and its integration points: identity binding, single-writer lock, database integrity, SIGKILL recovery, interrupted-run resume
with lm-eval's real CachingLM (skipped when lm-eval is not installed; it is on BGU), request-vs-example accounting, R2 exclusion and the requeue/sbatch settings. CPU only; no model, GPU or network."""
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
CE = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(CE, ".."))
sys.path.insert(0, os.path.join(CE, "scripts"))
import extv2_cache as C  # noqa: E402
import run_eval_extv2 as RUN  # noqa: E402
import smoke_plan as P  # noqa: E402

DATASET = os.environ.get("EXTV2_DATASET")
HAVE = bool(DATASET) and os.path.isfile(os.path.join(DATASET or "", "manifest.json"))
VERS = {"lm_eval": "0.4.10", "transformers": "5.9.0", "peft": "0.19.1", "torch": "2.x", "accelerate": "1", "tokenizers": "1", "sqlitedict": "2.1.0"}
MARGS = f"pretrained={P.MODEL},revision={P.REVISION}"


def fake_snapshot(td):
    d = os.path.join(td, "hub", "models--x", "snapshots", P.REVISION)
    os.makedirs(d)
    os.makedirs(os.path.join(td, "hub", "models--x", "refs"))
    open(os.path.join(td, "hub", "models--x", "refs", "main"), "w").write(P.REVISION)
    for n, c in (("config.json", "{}"), ("tokenizer.json", "{\"t\":1}"), ("tokenizer_config.json", "{\"chat_template\":\"A\"}")):
        open(os.path.join(d, n), "w").write(c)
    return d


def fake_adapter(td, tag="a"):
    d = os.path.join(td, "adapter_" + tag)
    os.makedirs(d)
    open(os.path.join(d, "adapter_model.safetensors"), "wb").write(tag.encode() * 100)
    open(os.path.join(d, "adapter_config.json"), "w").write("{\"r\":16}")
    return d


class Identity(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.snap = fake_snapshot(self.td.name)
        patcher = mock.patch.object(C.P, "snapshot_problems", return_value=[])
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.td.cleanup)

    def ident(self, kind="r0", adapter="a", margs=MARGS, versions=VERS):
        return C.identity(kind, fake_adapter(self.td.name, adapter) if adapter and not os.path.isdir(os.path.join(self.td.name, "adapter_" + adapter)) else (os.path.join(self.td.name, "adapter_" + adapter) if adapter else None), self.snap, margs, versions)

    def test_every_component_changes_the_cache_identity(self):
        base = C.identity_sha(self.ident())
        self.assertEqual(base, C.identity_sha(self.ident()))
        self.assertNotEqual(base, C.identity_sha(self.ident(adapter="b")))                       # other adapter
        self.assertNotEqual(base, C.identity_sha(self.ident(kind="r1")))                          # other kind
        self.assertNotEqual(base, C.identity_sha(self.ident(margs=MARGS + ",x=1")))               # other model arguments
        self.assertNotEqual(base, C.identity_sha(self.ident(versions={**VERS, "transformers": "5.9.1"})))   # other runtime
        open(os.path.join(self.snap, "tokenizer_config.json"), "w").write("{\"chat_template\":\"B\"}")
        self.assertNotEqual(base, C.identity_sha(self.ident()))                                   # other chat template / tokenizer file
        i = self.ident()
        for k in ("model_revision", "adapter_sha256", "dataset_revision", "decoding", "runtime", "snapshot"):
            self.assertIn(k, i)
        self.assertEqual(i["decoding"]["generation_kwargs"]["max_gen_toks"], 4096)

    def test_r2_and_inconsistent_adapter_use_are_refused(self):
        with self.assertRaises(C.CacheError):
            self.ident(kind="r2")
        with self.assertRaises(C.CacheError):
            self.ident(kind="base")                                  # base with an adapter
        with self.assertRaises(C.CacheError):
            self.ident(kind="r0", adapter=None)                     # adapter kind without adapter
        self.assertEqual(self.ident(kind="base", adapter=None)["adapter_sha256"], None)

    def test_incomplete_snapshot_is_refused(self):
        with mock.patch.object(C.P, "snapshot_problems", return_value=["missing weight file"]):
            with self.assertRaises(C.CacheError):
                self.ident()

    def test_directories_are_model_specific_and_tamper_is_refused(self):
        base = os.path.join(self.td.name, "response_cache")
        a, b = self.ident(adapter="a"), self.ident(adapter="b")
        da, db = C.open_cache_dir(base, "r0", a), C.open_cache_dir(base, "r0", b)
        self.assertNotEqual(da, db)
        self.assertEqual(C.open_cache_dir(base, "r0", a), da)                                   # re-opening is fine
        open(os.path.join(da, "identity.json"), "w").write("{}")
        with self.assertRaises(C.CacheError):
            C.open_cache_dir(base, "r0", a)


class Lock(unittest.TestCase):
    def test_single_writer(self):
        with tempfile.TemporaryDirectory() as d:
            l1 = C.acquire_lock(d, 100, 0, "run-a", still_running=lambda j: True)
            with self.assertRaises(C.CacheError):                                                 # another job, holder alive
                C.acquire_lock(d, 200, 0, "run-b", still_running=lambda j: True)
            with self.assertRaises(C.CacheError):                                                 # same job, same attempt: not a restart
                C.acquire_lock(d, 100, 0, "run-a2", still_running=lambda j: True)
            l2 = C.acquire_lock(d, 100, 1, "run-a-r1", still_running=lambda j: True)             # requeued attempt of the same job: previous one is dead
            C.release_lock(l1)                                                                    # a stale holder cannot remove the new lock
            self.assertTrue(os.path.exists(os.path.join(d, "LOCK")))
            C.release_lock(l2)
            self.assertFalse(os.path.exists(os.path.join(d, "LOCK")))

    def test_stale_lock_of_a_finished_job_is_taken_over_and_kept_for_audit(self):
        with tempfile.TemporaryDirectory() as d:
            C.acquire_lock(d, 100, 0, "run-a", still_running=lambda j: True)
            l = C.acquire_lock(d, 300, 0, "run-c", still_running=lambda j: False)
            self.assertTrue(any(n.startswith("LOCK.stale.") for n in os.listdir(d)))
            C.release_lock(l)

    def test_unknown_slurm_state_never_breaks_a_lock(self):
        with tempfile.TemporaryDirectory() as d:
            C.acquire_lock(d, 100, 0, "run-a", still_running=lambda j: True)
            with mock.patch.object(C.subprocess, "run", side_effect=OSError("no squeue")):
                with self.assertRaises(C.CacheError):
                    C.acquire_lock(d, 200, 0, "run-b")


class Database(unittest.TestCase):
    def test_integrity_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(C.inspect_db(d)["entries"], 0)
            con = sqlite3.connect(os.path.join(d, C.DB_NAME))
            con.execute("CREATE TABLE unnamed (key TEXT PRIMARY KEY, value BLOB)")
            con.executemany("INSERT INTO unnamed VALUES (?, ?)", [(f"k{i}", b"v" * 5000) for i in range(200)])
            con.commit()
            con.close()
            r = C.inspect_db(d)
            self.assertEqual((r["entries"], r["integrity"]), (200, "ok"))
            with open(os.path.join(d, C.DB_NAME), "r+b") as f:                                    # damage pages in the middle of the file
                f.seek(20000)
                f.write(b"\xff" * 4096)
            r = C.inspect_db(d)
            self.assertTrue(r["integrity"] != "ok" or r["entries"] is None)

    def test_filesystem_check_including_sigkill_recovery(self):
        try:
            import sqlitedict  # noqa: F401
        except ImportError:
            self.skipTest("sqlitedict not installed")
        with tempfile.TemporaryDirectory() as d:
            rep = C.fs_check(os.path.join(d, "response_cache"))
            self.assertTrue(rep["ok"], rep["problems"])
            self.assertEqual(rep["sigkill_integrity"], "ok")
            self.assertGreaterEqual(rep["sigkill_entries_after_recovery"], rep["sigkill_acknowledged_commits"])
            self.assertEqual(sorted(os.listdir(os.path.join(d, "response_cache"))), [])           # its scratch directory is removed


class Accounting(unittest.TestCase):
    def test_counts_are_requests_not_examples(self):
        c = C.parse_counts("noise\nCached requests: 9, Requests remaining: 2091\n")
        acc, probs = C.accounting(c, {"entries": 9}, {"entries": 2100})
        self.assertEqual((acc["requests_total"], acc["requests_from_cache"], acc["requests_generated_now"]), (2100, 9, 2091))
        self.assertEqual(probs, [])
        acc, probs = C.accounting(C.parse_counts("Cached requests: 5, Requests remaining: 5"), {"entries": 5}, {"entries": 10})
        self.assertTrue(probs)                                                                    # not 2,100 requests
        acc, probs = C.accounting([], {"entries": 0}, {"entries": 0})
        self.assertIn("warning", acc)

    def test_close_cache_records_attempt_history_and_releases_the_lock(self):
        with tempfile.TemporaryDirectory() as d:
            lock = C.acquire_lock(d, 100, 1, "extv2-r0-100-r1", still_running=lambda j: True)
            C.append_attempt(d, {"event": "start", "run_id": "extv2-r0-100-r0"})
            log = os.path.join(d, "lm_eval.log")
            open(log, "w").write("Cached requests: 600, Requests remaining: 1500\n")
            cache = {"dir": d, "lock": lock, "identity_sha256": "x" * 64, "db_before": {"entries": 600}, "previous_attempts": 1}
            status = {}
            with mock.patch.object(RUN.C, "inspect_db", return_value={"entries": 2100, "integrity": "ok"}):
                probs = RUN.close_cache(cache, "extv2-r0-100-r1", log, "lm_eval_exit_0", status)
            self.assertEqual(probs, [])
            st = status["cache"]
            self.assertEqual((st["requests_total"], st["requests_from_cache"], st["requests_generated_now"], st["resumed"]), (2100, 600, 1500, True))
            self.assertEqual(len(st["attempt_history"]), 2)
            self.assertIn("batched differently", st["numerical_note"])
            self.assertFalse(os.path.exists(os.path.join(d, "LOCK")))


class InterruptedRunResume(unittest.TestCase):
    """Uses lm-eval's own CachingLM and CacheHook; the stub model only generates text. Mirrors HFLM.generate_until, which stores each response with cache_hook.add_partial right after its batch."""

    @classmethod
    def setUpClass(cls):
        try:
            from lm_eval.api.instance import Instance
            from lm_eval.api.model import LM, CachingLM
        except Exception as e:                                   # noqa: BLE001
            raise unittest.SkipTest(f"lm-eval not importable here: {e!r}")
        cls.Instance, cls.CachingLM = Instance, CachingLM

        class Stub(LM):
            def __init__(self, crash_after_batches=None):
                super().__init__()
                self.generated, self.crash = [], crash_after_batches

            def loglikelihood(self, requests): raise NotImplementedError
            def loglikelihood_rolling(self, requests): raise NotImplementedError

            def generate_until(self, requests):
                out, batches = [], 0
                for i in range(0, len(requests), 4):                 # batches of 4, like the evaluator's batch loop
                    for r in requests[i:i + 4]:
                        s = "resp:" + r.args[0]
                        out.append(s)
                        self.generated.append(r.args[0])
                        self.cache_hook.add_partial("generate_until", r.args, s)
                    batches += 1
                    if self.crash is not None and batches >= self.crash:
                        raise KeyboardInterrupt("preempted")
                return out
        cls.Stub = Stub

    def reqs(self, n=20):
        gk = {"until": ["\n\n\n\n"], "max_gen_toks": 4096, "do_sample": False, "temperature": 0.0}
        return [self.Instance(request_type="generate_until", doc={}, arguments=(f"prompt {i}", dict(gk)), idx=0) for i in range(n)]

    def test_persisted_responses_are_reused_and_missing_ones_generated(self):
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, C.DB_NAME)
            first = self.Stub(crash_after_batches=3)                  # 12 of 20 responses completed, then the job is preempted
            cl = self.CachingLM(first, db)
            with self.assertRaises(KeyboardInterrupt):
                cl.generate_until(self.reqs())
            cl.dbdict.close()
            self.assertEqual(C.inspect_db(d)["entries"], 12)
            second = self.Stub()
            cl2 = self.CachingLM(second, db)
            res = cl2.generate_until(self.reqs())
            cl2.dbdict.close()
            self.assertEqual(sorted(second.generated), sorted(f"prompt {i}" for i in range(12, 20)))   # only the 8 missing ones were generated
            self.assertEqual(res, [f"resp:prompt {i}" for i in range(20)])                           # all 20 answered, in request order
            self.assertEqual(C.inspect_db(d)["entries"], 20)
            third = self.Stub()
            cl3 = self.CachingLM(third, db)
            self.assertEqual(cl3.generate_until(self.reqs()), res)
            cl3.dbdict.close()
            self.assertEqual(third.generated, [])                                                     # a finished cache needs no inference

    def test_key_does_not_contain_the_model_so_directories_must_be_separate(self):
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, C.DB_NAME)
            cl = self.CachingLM(self.Stub(), db)
            cl.generate_until(self.reqs(4))
            cl.dbdict.close()
            other = self.Stub()
            cl2 = self.CachingLM(other, db)
            cl2.generate_until(self.reqs(4))
            cl2.dbdict.close()
            self.assertEqual(other.generated, [])      # a second model on the same file would silently get the first model's answers: hence one identity-bound directory per model


class Integration(unittest.TestCase):
    @unittest.skipUnless(HAVE, "needs EXTV2_DATASET")
    def test_r2_with_response_cache_is_refused_and_dry_run_creates_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            base = os.path.join(td, "eval_runs_extv2")
            os.mkdir(base)
            args = ["--kind", "r2", "--dataset-dir", DATASET, "--adapter-dir", td, "--train-run-dir", td, "--identity-json", os.path.join(td, "x.json"), "--out-base", base,
                    "--run-id", "extv2-r2-1-r0", "--repo", REPO, "--dry-run", "--response-cache-base", os.path.join(base, "response_cache")]
            self.assertEqual(RUN.main(args), 2)
            self.assertEqual(os.listdir(base), [])
            bad = ["--kind", "base", "--dataset-dir", DATASET, "--out-base", base, "--run-id", "extv2-base-1-r0", "--repo", REPO, "--dry-run", "--response-cache-base", os.path.join(td, "elsewhere")]
            self.assertEqual(RUN.main(bad), 2)                       # the cache must live in <out-base>/response_cache

    @unittest.skipUnless(HAVE, "needs EXTV2_DATASET")
    def test_base_dry_run_reports_the_cache_identity_without_creating_anything(self):
        import io
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as td:
            base = os.path.join(td, "eval_runs_extv2")
            os.mkdir(base)
            snap = fake_snapshot(td)
            buf = io.StringIO()
            with mock.patch.object(C.P, "snapshot_problems", return_value=[]), redirect_stdout(buf):
                code = RUN.main(["--kind", "base", "--dataset-dir", DATASET, "--out-base", base, "--run-id", "extv2-base-1-r0", "--repo", REPO, "--dry-run", "--snapshot-dir", snap,
                                 "--response-cache-base", os.path.join(base, "response_cache")])
            rep = json.loads(buf.getvalue())
            self.assertEqual(code, 0)
            self.assertEqual(len(rep["response_cache"]["identity_sha256"]), 64)
            self.assertEqual(os.listdir(base), [])

    def test_sbatch_requeue_settings(self):
        s = open(os.path.join(CE, "slurm", "eval_extv2.sbatch")).read()
        self.assertIn("#SBATCH --requeue\n", s)
        self.assertNotIn("#SBATCH --no-requeue", s)
        self.assertIn("--open-mode=append", s)
        self.assertIn("extv2-eval-${SLURM_JOB_ID}-r${ATTEMPT}.out", s)                         # one log per attempt
        self.assertIn('"$KIND" != r2', s)                                                      # the cache argument is never passed for r2
        self.assertIn("submit it with --no-requeue", s)                                        # r2 refuses to run requeueable
        self.assertIn("--response-cache-base", s)
        self.assertIn("kill -TERM", s)
        prep = open(os.path.join(CE, "slurm", "eval_extv2_prepare_cpu.sbatch")).read()
        self.assertIn("extv2_cache.py", prep)
        self.assertIn("identity_sha256", prep)

    def test_runner_never_adds_the_cache_flag_for_r2_and_historical_argv_is_unchanged(self):
        import eval_r0_plan as E
        self.assertNotIn("--use_cache", E.lm_eval_argv("pretrained=x", "/t", "/o"))
        src = open(os.path.join(CE, "scripts", "run_eval_extv2.py")).read()
        self.assertIn('a.kind == "r2":\n            refuse.append("response caching is disabled for r2', src)


class DeploymentScripts(unittest.TestCase):
    """Guards against the failure of the first probe-fix patch: its sed used "/" as the s/// delimiter on a path, stopped after the file was installed and left the integrity list and the patch log
    unwritten. The scripts and manifests are tracked in controlled_experiment/deploy/extv2/."""
    DIR = os.path.join(CE, "deploy", "extv2")

    def scripts(self):
        out = []
        for root, _d, files in os.walk(self.DIR):
            out += [os.path.join(root, f) for f in files if f.endswith(".sh")]
        if not out:
            self.skipTest("deployment scripts not present")
        return sorted(out)

    def test_syntax_and_no_slash_delimited_sed_on_variables(self):
        import re
        import subprocess
        for sc in self.scripts():
            self.assertEqual(subprocess.run(["bash", "-n", sc]).returncode, 0, sc)
            text = open(sc).read()
            for m in re.finditer(r"sed\s+(?:-i\s+)?(?:-e\s+)?[\"']s/[^\n]*\$", text, re.M):
                self.assertNotIn("$", m.group(0), f"{sc}: sed with '/' delimiter and a variable (paths contain '/'): {m.group(0)[:80]}")

    def test_working_tree_code_equals_the_deployment_manifest(self):
        """The code files of the BGU deployment (everything except the dataset and groups extracted from the frozen archive) must equal the working tree; edit code -> regenerate SHA256SUMS.txt and redeploy."""
        entries = [l.rstrip("\n").split("  ", 1) for l in open(os.path.join(self.DIR, "SHA256SUMS.txt")) if l.strip()]
        files = [l.strip() for l in open(os.path.join(self.DIR, "FILES.txt")) if l.strip()]
        self.assertEqual(sorted(f for _h, f in entries), sorted(files))
        self.assertEqual(len(entries), 72)
        bad = [f for h, f in entries if not f.startswith("extv2/") and P.sha256_file(os.path.join(REPO, f)) != h]
        self.assertEqual(bad, [])

    def test_recovery_does_not_compare_the_moving_working_tree(self):
        path = os.path.join(self.DIR, "patches", "probe_fix", "recover_bookkeeping.sh")
        if not os.path.exists(path):
            self.skipTest("recovery script not present")
        text = open(path).read()
        self.assertNotIn("shasum -a 256 -c", text)                       # the repository file has moved on since the patch; the approved hash lives in the patch's own records
        self.assertIn("sed '177s/probe = json.load", text)               # the BGU runner is re-derived from the kept old file plus the two documented edits

    def test_scripts_that_edit_the_integrity_list_log_intent_and_trap_errors(self):
        for sc in self.scripts():
            text = open(sc).read()
            if "SHA256SUMS.extv2_root" in text and "chmod u+w SHA256SUMS.extv2_root" in text and "recover_bookkeeping" not in sc:
                self.assertIn("trap '", text, sc)
                self.assertIn("BEGIN", text, sc)                                     # a stopped patch leaves a BEGIN without DONE in PATCH_LOG.txt
                self.assertLess(text.index("BEGIN"), text.index("chmod u+w SHA256SUMS.extv2_root"), sc)
                self.assertIn("awk -v old=", text, sc)                               # exact-line replacement, built and checked before the root is changed


if __name__ == "__main__":
    unittest.main()
