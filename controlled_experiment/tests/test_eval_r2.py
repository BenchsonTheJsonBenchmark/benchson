"""Torch-free, network-free, weight-free tests for the R2 evaluation preparation (eval_r2_plan / eval_r2_preflight / run_eval_r2 / r2_lm_eval_entry / compare_r2 / eval_r2*.sbatch).
They run against the real June results and the frozen R0 evaluation record in the repo when present (skipped, and reported as skipped, when absent) and never modify anything.
Not covered here (BGU/GPU only): lm-eval running through the observer, real aLoRA activation, the real adapter of job 25101417, task-hash equality of the real R2 run.
Run (from controlled_experiment/): python3 -m unittest tests.test_eval_r2"""
import ast
import copy
import hashlib
import json
import os
import re
import struct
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
import compare_r1 as C1  # noqa: E402
import compare_r2 as C2  # noqa: E402
import eval_r0_plan as E  # noqa: E402
import eval_r2_plan as Q  # noqa: E402
import eval_r2_preflight as PRE  # noqa: E402
import r2_full as F  # noqa: E402
import r2_smoke as S  # noqa: E402
import run_eval_r2 as RUN  # noqa: E402
import smoke_plan as P  # noqa: E402

JUNE = os.path.join(REPO, "original_training", "reference", "results_v2.json")
R0_EVAL = os.path.join(REPO, "r0_results", "eval-25042347")
INV = list(S.INVOCATION_IDS)
NAME = "r2-25101417-r0"


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def st_bytes():
    hdr = json.dumps({"x.lora_A.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    return struct.pack("<Q", len(hdr)) + hdr + b"\0\0\0\0"


def alora_cfg(**kw):
    c = {"peft_type": "LORA", "r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "bias": "none", "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
         "alora_invocation_tokens": INV, "modules_to_save": None, "use_dora": False, "base_model_name_or_path": f"/cache/snapshots/{P.REVISION}", "task_type": "CAUSAL_LM"}
    c.update(kw)
    return c


def checks_ok():
    return [{"name": f"{c} something", "ok": True, "essential": True, "detail": ""} for c in Q.REQUIRED_TRAIN_CHECKS]


def make_run(base, name=NAME, weights=None, cfg=None):
    run = os.path.join(base, "r2_runs", name)
    out = os.path.join(run, "train_output")
    os.makedirs(out)
    with open(os.path.join(out, "adapter_model.safetensors"), "wb") as f:
        f.write(weights or st_bytes())
    with open(os.path.join(out, "adapter_config.json"), "w") as f:
        json.dump(cfg or alora_cfg(), f)
    files = E.adapter_snapshot(out)
    status = {"purpose": F.PURPOSE, "status": "COMPLETED", "exit_code": 0, "phases": {"preflight": None, "training": None, "verification": None}, "warnings": [], "run_id": name,
              "n_train": 6250, "n_val": 695, "total_steps": 1173, "evaluated": False}
    meta = {"purpose": F.PURPOSE, "run_id": name, "wrapper_argv": F.wrapper_argv("/snap", "/d.jsonl", out, "/r.json"), "manifest_sha256": "a" * 64, "data_sha256": "b" * 64,
            "only_intended_change": {"alora_invocation_tokens": INV}, "smoke_run": "r2smoke-25100700-r0"}
    obs = {"best_model_checkpoint": os.path.join(out, "checkpoint-1000"), "best_metric": 0.1, "global_step": 1173}
    for n, o in (("status.json", status), ("run_metadata.json", meta), ("checks.json", checks_ok()), ("gate.json", {"verdict": "PASS"}), ("observations.json", obs),
                 ("checksums.json", {"sha256": {f"train_output/{k}": v for k, v in files.items()}})):
        with open(os.path.join(run, n), "w") as f:
            json.dump(o, f)
    return run, out


def jload(run, n):
    return json.loads(read(os.path.join(run, n)))


def tp(run, out, **over):
    d = {"status": jload(run, "status.json"), "meta": jload(run, "run_metadata.json"), "checks": jload(run, "checks.json"), "sums": jload(run, "checksums.json")}
    d.update(over)
    return Q.train_run_problems(d["status"], d["meta"], d["checks"], d["sums"], E.adapter_snapshot(out), out, os.path.basename(run), {"verdict": "PASS"})


class TestAdapterGuard(unittest.TestCase):
    def test_alora_accepted_and_r0_guard_still_rejects_it(self):
        with tempfile.TemporaryDirectory() as d:
            run, out = make_run(d)
            self.assertEqual(Q.adapter_problems(out), [])
            self.assertTrue(E.adapter_problems(out))                         # R0's own guard is untouched and still refuses aLoRA by design

    def test_rejections(self):
        for name, cfg in (("no tokens", alora_cfg(alora_invocation_tokens=None)), ("wrong tokens", alora_cfg(alora_invocation_tokens=[1, 2, 3])), ("dora", alora_cfg(use_dora=True)),
                          ("modules_to_save", alora_cfg(modules_to_save=["lm_head"])), ("rank", alora_cfg(r=8)), ("alpha", alora_cfg(lora_alpha=16)), ("dropout", alora_cfg(lora_dropout=0.1)),
                          ("targets", alora_cfg(target_modules=["q_proj"])), ("revision", alora_cfg(base_model_name_or_path="/x/main")), ("type", alora_cfg(peft_type="ADALORA"))):
            with tempfile.TemporaryDirectory() as d:
                _, out = make_run(d, cfg=cfg)
                self.assertTrue(Q.adapter_problems(out), name)

    def test_truncated_weights(self):
        with tempfile.TemporaryDirectory() as d:
            _, out = make_run(d, weights=st_bytes()[:-1])
            self.assertTrue(Q.adapter_problems(out))

    def test_preflight_installs_the_guard_in_memory_only(self):
        orig = E.adapter_problems
        try:
            PRE.install_adapter_guard()
            self.assertIs(E.adapter_problems, Q.adapter_problems)
        finally:
            E.adapter_problems = orig
        self.assertIn("alora_invocation_tokens", read(os.path.join(SCRIPTS, "eval_r0_plan.py")))      # the R0 file itself still contains its original rejection


class TestLocationAndTrainRun(unittest.TestCase):
    def test_location(self):
        with tempfile.TemporaryDirectory() as d:
            run, out = make_run(d)
            self.assertEqual(Q.adapter_location_problems(out, run), [])
            for bad in (os.path.join(out, "checkpoint-1173"), os.path.join(run, "epoch_snapshots", "epoch-3-step-1173"), run):
                self.assertTrue(Q.adapter_location_problems(bad, run))
            r1 = os.path.join(d, "r1_runs", NAME)
            os.makedirs(os.path.join(r1, "train_output"))
            self.assertTrue(Q.adapter_location_problems(os.path.join(r1, "train_output"), r1))
            other = os.path.join(d, "r2_runs", "r2-25100700-r0", "train_output")
            os.makedirs(other)
            self.assertTrue(Q.adapter_location_problems(other, os.path.dirname(other)))
            smoke = os.path.join(d, "r2_smoke_runs", "r2smoke-25101417-r0", "train_output")
            os.makedirs(smoke)
            self.assertTrue(Q.adapter_location_problems(smoke, os.path.dirname(smoke)))

    def test_eval_location(self):
        self.assertEqual(Q.eval_location_problems("/h/ibm-benchson/eval_runs_r2", "eval-r2-9-r0"), [])
        for base, rid in (("/h/eval_runs", "eval-r2-9-r0"), ("/h/eval_runs_r1", "eval-r2-9-r0"), ("/h/eval_runs_r2", "eval-r1-9-r0"), ("/h/eval_runs_r2", "eval-r2-0-r0"), ("/h/r2_runs", "eval-r2-9-r0")):
            self.assertTrue(Q.eval_location_problems(base, rid), (base, rid))

    def test_good_run_passes(self):
        with tempfile.TemporaryDirectory() as d:
            run, out = make_run(d)
            self.assertEqual(tp(run, out), [])

    def test_bad_runs(self):
        with tempfile.TemporaryDirectory() as d:
            run, out = make_run(d)
            s, m, c = jload(run, "status.json"), jload(run, "run_metadata.json"), jload(run, "checks.json")
            cases = {"failed verification": {"status": {**s, "status": "FAILED_VERIFICATION", "exit_code": 4}}, "with warnings": {"status": {**s, "status": "COMPLETED_WITH_WARNINGS"}},
                     "warning list": {"status": {**s, "warnings": ["R2T06"]}}, "phase failed": {"status": {**s, "phases": {"training": "x"}}}, "sizes": {"status": {**s, "total_steps": 27}},
                     "smoke purpose": {"status": {**s, "purpose": "r2_alora_smoke"}}, "evaluated true": {"status": {**s, "evaluated": True}}, "run id": {"status": {**s, "run_id": "r2-1-r0"}},
                     "tokens": {"meta": {**m, "only_intended_change": {"alora_invocation_tokens": [1]}}}, "output dir": {"meta": {**m, "wrapper_argv": ["--protocol", "corrected", "--trainer-class", F.TRAINER_SPEC, "--", "--output_dir", "/x"]}},
                     "trainer": {"meta": {**m, "wrapper_argv": ["--protocol", "corrected", "--trainer-class", "r1_trainer:R1Trainer", "--", "--output_dir", out]}},
                     "failed check": {"checks": [dict(c[0], ok=False)] + c[1:]}, "missing check": {"checks": [x for x in c if not x["name"].startswith("S02h")]}, "no checks": {"checks": []},
                     "checksum drift": {"sums": {"sha256": {"train_output/adapter_model.safetensors": "0" * 64, "train_output/adapter_config.json": "0" * 64}}}}
            for name, over in cases.items():
                self.assertTrue(tp(run, out, **over), name)
            self.assertTrue(Q.train_run_problems(s, m, c, jload(run, "checksums.json"), E.adapter_snapshot(out), out, os.path.basename(run), {"verdict": "REFUSED"}))


class TestIdentity(unittest.TestCase):
    def ident(self, run, out, best=None):
        return Q.build_identity(run, out, E.adapter_snapshot(out), alora_cfg(), jload(run, "status.json"), jload(run, "run_metadata.json"), jload(run, "observations.json"), ["epoch-1-step-391"], best)

    def test_roundtrip_and_drift(self):
        with tempfile.TemporaryDirectory() as d:
            run, out = make_run(d)
            i = self.ident(run, out)
            self.assertEqual(Q.identity_problems(i, E.adapter_snapshot(out), out), [])
            with open(os.path.join(out, "adapter_model.safetensors"), "ab") as f:
                f.write(b"!")
            self.assertTrue(Q.identity_problems(i, E.adapter_snapshot(out), out))

    def test_r0_adapter_wrong_steps_and_tokens(self):
        with tempfile.TemporaryDirectory() as d:
            run, out = make_run(d)
            i = self.ident(run, out)
            self.assertTrue(Q.identity_problems({**i, "global_step": 507}, E.adapter_snapshot(out), out))
            self.assertTrue(Q.identity_problems({**i, "adapter_config": {**i["adapter_config"], "alora_invocation_tokens": None}}, E.adapter_snapshot(out), out))
            self.assertTrue(Q.identity_problems({**i, "train_job": "1"}, E.adapter_snapshot(out), out))
            self.assertTrue(Q.identity_problems({**i, "differs_from_r0_adapter": False}, E.adapter_snapshot(out), out))

    def test_best_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            run, out = make_run(d)
            sha = E.adapter_snapshot(out)["adapter_model.safetensors"]
            self.assertEqual(Q.best_checkpoint_problems(self.ident(run, out, sha)), [])
            self.assertEqual(Q.best_checkpoint_problems(self.ident(run, out, None)), [])        # checkpoint directory absent: recorded, not a failure
            self.assertTrue(Q.best_checkpoint_problems(self.ident(run, out, "0" * 64)))

    def test_retry_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            run, out = make_run(d)
            i = self.ident(run, out)
            self.assertEqual(Q.existing_identity_problems(copy.deepcopy(i), i), [])
            self.assertTrue(Q.existing_identity_problems({**i, "best_metric": 9}, i))
            self.assertTrue(Q.existing_identity_problems("junk", i))
            self.assertTrue(Q.existing_identity_problems({**i, "format": "r1-adapter-identity/1"}, i))

    def test_identify_cli_writes_once_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as d:
            run, out = make_run(d)
            idp = os.path.join(d, "identity.json")
            rep, ident = PRE.identify(run, out, idp)
            self.assertTrue(rep["ok"], rep)
            first = read(idp)
            rep2, _ = PRE.identify(run, out, idp)                           # retry: identical record is reused
            self.assertTrue(rep2["ok"])
            self.assertEqual(read(idp), first)
            with open(os.path.join(out, "adapter_model.safetensors"), "ab") as f:
                f.write(b"!")
            rep3, _ = PRE.identify(run, out, idp)
            self.assertFalse(rep3["ok"])
            self.assertEqual(read(idp), first)

    def test_identify_refuses_incomplete_training(self):
        with tempfile.TemporaryDirectory() as d:
            run, out = make_run(d)
            st = {**jload(run, "status.json"), "status": "FAILED_VERIFICATION", "exit_code": 4}
            with open(os.path.join(run, "status.json"), "w") as f:
                json.dump(st, f)
            rep, ident = PRE.identify(run, out, os.path.join(d, "id.json"))
            self.assertFalse(rep["ok"])
            self.assertFalse(os.path.exists(os.path.join(d, "id.json")))


class TestProtocol(unittest.TestCase):
    def test_argv_equals_r1_builder_and_r0_command(self):
        a = Q.r2_lm_eval_argv("/ad", "/tasks", "/out")
        self.assertEqual(a, Q.Q.r1_lm_eval_argv("/ad", "/tasks", "/out"))
        r0 = ["python", "-m", "lm_eval"] + E.lm_eval_argv(E.model_args("/r0ad", True), "/t0", "/o0", None)
        self.assertEqual(Q.protocol_problems(a, r0), [])
        for flag, val in (("--batch_size", "16"), ("--device", "cpu")):
            bad = list(r0)
            bad[bad.index(flag) + 1] = val
            self.assertTrue(Q.protocol_problems(a, bad), flag)
        self.assertNotIn("--limit", a)
        self.assertIn("--apply_chat_template", a)
        self.assertEqual(a[a.index("--batch_size") + 1], "8")

    def test_executed_cmd(self):
        rec = ["py", "-m", "lm_eval", "--model", "hf"]
        ex = ["py", RUN.ENTRY, "--model", "hf"]
        self.assertEqual(Q.executed_cmd_problems(rec, ex, RUN.ENTRY), [])
        self.assertTrue(Q.executed_cmd_problems(rec, ["py", RUN.ENTRY, "--model", "vllm"], RUN.ENTRY))
        self.assertTrue(Q.executed_cmd_problems(rec, rec, RUN.ENTRY))


def good_obs(rows=450, modules=280):
    pre = [{"phase": "prefill", "offsets": [3] * 8, "B": 8, "T": 700, "n": (rows // 8) * modules}]
    if rows % 8:
        pre.append({"phase": "prefill", "offsets": [3] * (rows % 8), "B": rows % 8, "T": 650, "n": modules})
    return {"installed": True, "calls": pre + [{"phase": "decode", "offsets": [3] * 8, "B": 8, "T": 1, "n": 123456}]}


def good_probe(model_sha="m" * 64, cfg_sha="c" * 64):
    """A synthetic but geometry-faithful batch-8 probe record: 21 tasks x 2 docs, sorted by length into five full batches and one of 2, left padding, decode in the same batch sizes, base control with no calls."""
    tasks = [f"benchson_t{i}" for i in range(21)]
    samples, calls, lens = [], [], []
    docs = [(t, i) for t in tasks for i in range(2)]
    for b, start in enumerate(range(0, 42, 8)):
        part = docs[start:start + 8]
        T = 100 + 50 * b
        calls.append({"phase": "prefill", "offsets": [3] * len(part), "B": len(part), "T": T, "n": 280})
        calls.append({"phase": "decode", "offsets": [3] * len(part), "B": len(part), "T": 1, "n": 280 * 40})
        for j, (t, i) in enumerate(part):
            samples.append({"task": t, "doc_id": i, "prompt_tokens": T - j, "last_ids": list(INV), "ends_with_invocation_text": True})
    obs = {"installed": True, "calls": calls}
    return {"verdict": "PASS", "batch_size": 8, "limit": 2, "adapter_model_sha256": model_sha, "adapter_config_sha256": cfg_sha,
            "script_sha256": {n: P.sha256_file(os.path.join(SCRIPTS, n)) for n in Q.PROBE_SCRIPTS},
            "adapter": {"observer": obs, "samples": samples}, "plain_vs_observed": {"docs_compared": 42, "arguments_equal": True, "responses_equal": True},
            "base_control": {"docs": 8, "variant_calls": 0, "observer": {"installed": True, "calls": []}}, "verifier_selftest": Q.mutation_selftest(obs, n_rows=42)}


class TestObserver(unittest.TestCase):
    def test_good(self):
        self.assertEqual(Q.observer_problems(good_obs()), [])

    def test_failures(self):
        o = good_obs()
        self.assertTrue(Q.observer_problems({"installed": False, "calls": []}))
        self.assertTrue(Q.observer_problems(None))
        none = copy.deepcopy(o)
        none["calls"].append({"phase": "decode", "offsets": None, "B": 8, "T": 1, "n": 1})
        self.assertTrue(any("no offsets" in p for p in Q.observer_problems(none)))
        wrong = copy.deepcopy(o)
        wrong["calls"][0]["offsets"] = [3, 3, 3, 3, 3, 3, 3, 4]
        self.assertTrue(any("other than" in p for p in Q.observer_problems(wrong)))
        short = copy.deepcopy(o)
        short["calls"][0]["n"] -= 280
        self.assertTrue(any("prefill covered" in p for p in Q.observer_problems(short)))
        nodec = {"installed": True, "calls": [c for c in o["calls"] if c["phase"] == "prefill"]}
        self.assertTrue(any("decode" in p for p in Q.observer_problems(nodec)))
        dec_wrong = copy.deepcopy(o)
        dec_wrong["calls"][-1]["offsets"] = [1] * 8
        self.assertTrue(Q.observer_problems(dec_wrong))


class FakeTensor:
    def __init__(self, shape):
        self.shape = shape

    def dim(self):
        return len(self.shape)


class TestEntryPoint(unittest.TestCase):
    def test_wrapper_counts_and_is_pass_through(self):
        import types
        calls = []
        variants = types.ModuleType("peft.tuners.lora.variants")

        class V:
            @staticmethod
            def forward(module, active_adapter, x, result, **kw):
                calls.append((module, active_adapter, x, result, kw))
                return "RESULT"
        variants.ALoraLinearVariant = V
        mods = {"peft": types.ModuleType("peft"), "peft.tuners": types.ModuleType("peft.tuners"), "peft.tuners.lora": types.ModuleType("peft.tuners.lora"), "peft.tuners.lora.variants": variants}
        mods["peft"].__version__ = "0.19.1"
        sys.modules.pop("r2_lm_eval_entry", None)
        with mock.patch.dict(sys.modules, mods):
            import r2_lm_eval_entry as EN
            EN.COUNTS.clear()
            EN.install()
            self.assertEqual(V.forward("m", "default", "x", FakeTensor((8, 700, 4)), alora_offsets=[3] * 8), "RESULT")
            V.forward("m", "default", "x", FakeTensor((8, 1, 4)), alora_offsets=[3] * 8)
            V.forward("m", "default", "x", FakeTensor((8, 1, 4)))
            self.assertEqual(calls[0][4], {"alora_offsets": [3] * 8})           # arguments reach the original unchanged
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "o.json")
                EN.dump(p)
                rec = json.loads(read(p))
                with self.assertRaises(FileExistsError):
                    EN.dump(p)
        got = {(c["phase"], tuple(c["offsets"]) if c["offsets"] else None): c["n"] for c in rec["calls"]}
        self.assertEqual(got, {("prefill", (3,) * 8): 1, ("decode", (3,) * 8): 1, ("decode", None): 1})
        self.assertTrue(rec["installed"])
        sys.modules.pop("r2_lm_eval_entry", None)

    def test_entry_runs_lm_eval_module_and_refuses_existing_output(self):
        src = read(os.path.join(SCRIPTS, "r2_lm_eval_entry.py"))
        self.assertIn('runpy.run_module("lm_eval", run_name="__main__", alter_sys=True)', src)
        self.assertIn("finally:\n        dump(path)", src)
        r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "r2_lm_eval_entry.py")], capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 0)


class TestRunnerGuard(unittest.TestCase):
    def world(self, d):
        run, out = make_run(d)
        ident = Q.build_identity(run, out, E.adapter_snapshot(out), alora_cfg(), jload(run, "status.json"), jload(run, "run_metadata.json"), jload(run, "observations.json"), [], None)
        idp = os.path.join(d, "identity.json")
        with open(idp, "w") as f:
            json.dump(ident, f)
        files = E.adapter_snapshot(out)
        with open(os.path.join(d, "batch_probe.json"), "w") as f:
            json.dump(good_probe(files["adapter_model.safetensors"], files["adapter_config.json"]), f)
        base = os.path.join(d, "eval_runs_r2")
        os.makedirs(base)
        return run, out, idp, base

    def args(self, run, out, idp, base, rid="eval-r2-9-r0"):
        a = ["--train-run-dir", run, "--adapter-dir", out, "--identity-json", idp, "--out-base", base, "--run-id", rid, "--repo", "/nonexistent"]
        pj = os.path.join(os.path.dirname(idp), "batch_probe.json")
        return a + (["--batch-probe-json", pj] if os.path.exists(pj) else [])

    def test_passes_r0_settings_and_audits(self):
        with tempfile.TemporaryDirectory() as d:
            run, out, idp, base = self.world(d)
            seen = {}
            orig_guard, orig_sub = E.adapter_problems, RUN.R.subprocess

            def fake(a):
                seen["a"] = a
                rd = os.path.join(base, "eval-r2-9-r0")
                os.mkdir(rd)
                seen["guard"] = E.adapter_problems is Q.adapter_problems
                r = RUN.R.subprocess
                seen["shim"] = isinstance(r, RUN.SubprocessShim)
                with mock.patch.object(RUN.subprocess, "run") as sp:
                    r.run(["py", "-m", "lm_eval", "--model", "hf"])
                    seen["spawned"] = sp.call_args
                with open(os.path.join(rd, "r2_observer.json"), "w") as f:
                    json.dump(good_obs(), f)
                return 0
            try:
                with mock.patch.object(RUN.R, "main", side_effect=fake):
                    self.assertEqual(RUN.main(self.args(run, out, idp, base)), 0)
            finally:
                E.adapter_problems, RUN.R.subprocess = orig_guard, orig_sub
            a = seen["a"]
            self.assertEqual(a[a.index("--mode") + 1], "r0")
            self.assertIn("--pin-revision", a)
            for forbidden in ("--smoke-limit", "--limit", "--preflight-only"):
                self.assertNotIn(forbidden, a)
            self.assertTrue(seen["guard"] and seen["shim"])
            self.assertEqual(seen["spawned"].args[0][:2], ["py", RUN.ENTRY])
            self.assertTrue(seen["spawned"].kwargs["env"]["R2_EVAL_OBSERVER_JSON"].endswith("r2_observer.json"))
            ctx = json.loads(read(os.path.join(base, "eval-r2-9-r0", "r2_context.json")))
            self.assertTrue(ctx["activation_audit_ok"])
            self.assertEqual(ctx["identity"]["train_job"], "25101417")
            self.assertIs(E.adapter_problems, orig_guard)

    def test_activation_failure_gives_exit_4(self):
        with tempfile.TemporaryDirectory() as d:
            run, out, idp, base = self.world(d)
            orig_guard, orig_sub = E.adapter_problems, RUN.R.subprocess
            bad = good_obs()
            bad["calls"].append({"phase": "decode", "offsets": None, "B": 8, "T": 1, "n": 5})

            def fake(a):
                rd = os.path.join(base, "eval-r2-9-r0")
                os.mkdir(rd)
                with mock.patch.object(RUN.subprocess, "run"):
                    RUN.R.subprocess.run(["py", "-m", "lm_eval"])
                with open(os.path.join(rd, "r2_observer.json"), "w") as f:
                    json.dump(bad, f)
                return 0
            try:
                with mock.patch.object(RUN.R, "main", side_effect=fake):
                    self.assertEqual(RUN.main(self.args(run, out, idp, base)), 4)
            finally:
                E.adapter_problems, RUN.R.subprocess = orig_guard, orig_sub
            ctx = json.loads(read(os.path.join(base, "eval-r2-9-r0", "r2_context.json")))
            self.assertFalse(ctx["activation_audit_ok"])

    def test_refusals_create_nothing_and_never_call_the_r0_runner(self):
        with tempfile.TemporaryDirectory() as d:
            run, out, idp, base = self.world(d)
            other = os.path.join(d, "eval_runs")
            os.makedirs(other)
            cases = {"wrong results dir": self.args(run, out, idp, other), "wrong run id": self.args(run, out, idp, base, "eval-r1-9-r0"),
                     "checkpoint adapter": self.args(run, os.path.join(out, "checkpoint-1173"), idp, base), "missing identity": self.args(run, out, os.path.join(d, "nope.json"), base)}
            s = jload(run, "status.json")
            with open(os.path.join(run, "status.json"), "w") as f:
                json.dump({**s, "status": "FAILED_TRAINING", "exit_code": 3}, f)
            cases["training failed"] = self.args(run, out, idp, base)
            for name, a in cases.items():
                with mock.patch.object(RUN.R, "main") as m:
                    self.assertEqual(RUN.main(a), 2, name)
                    m.assert_not_called()
            with open(os.path.join(run, "status.json"), "w") as f:
                json.dump(s, f)
            with open(os.path.join(out, "adapter_model.safetensors"), "ab") as f:
                f.write(b"!")
            with mock.patch.object(RUN.R, "main") as m:
                self.assertEqual(RUN.main(self.args(run, out, idp, base)), 2)                # adapter changed after freezing (and no longer matches checksums)
                m.assert_not_called()
            self.assertEqual(os.listdir(base), [])
            self.assertEqual(os.listdir(other), [])

    def test_cli_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            run, out, idp, base = self.world(d)
            r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "run_eval_r2.py"), *self.args(run, out, idp, os.path.join(d, "eval_runs"))], capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 2)
            self.assertIn("REFUSED", r.stderr)


def agg_from_r0():
    p = os.path.join(R0_EVAL, "eval_r0_aggregates.json")
    if not (os.path.isfile(p) and os.path.isfile(JUNE)):
        raise unittest.SkipTest("NOT VERIFIED: frozen R0 aggregates / June results not present")
    return json.loads(read(p)), json.loads(read(JUNE))


def shifted(r0, deltas):
    x = copy.deepcopy(r0)
    for t, dk in deltas.items():
        v = x["per_task"][f"benchson_{t}"]
        v["k"] = max(0, min(v["n"], v["k"] + dk))
    return x


def preds(agg, order_seed=0):
    rows = []
    for t, v in agg["per_task"].items():
        for i in range(v["n"]):
            rows.append({"task": t, "doc_id": i, "exact_match": 1.0 if i < v["k"] else 0.0, "doc_hash": f"d{t}{i}", "prompt_hash": f"p{t}{i}", "target_hash": f"t{t}{i}"})
    return rows


class TestRealSubprocessIntegration(unittest.TestCase):
    """Job 25129450: run_eval_r0.main calls subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT); the R2 shim had no STDOUT. The preflight-only path returns before that call and the other tests mocked
    R.main, so nothing executed it. Here the REAL run_eval_r0.main runs through run_eval_r2.main and spawns a REAL child (a tiny stand-in for r2_lm_eval_entry.py); only the heavy preparation is stubbed."""

    FAKE = (
        "import json, os, sys\n"
        "print('CHILD-STDOUT-LINE'); print('CHILD-STDERR-LINE', file=sys.stderr)\n"
        "json.dump({'argv': sys.argv[1:], 'observer': os.environ.get('R2_EVAL_OBSERVER_JSON')}, open(os.environ['FAKE_CHILD_REPORT'], 'w'))\n"
        "sys.exit(int(os.environ['FAKE_CHILD_RC']))\n")

    def run_case(self, rc):
        g = TestRunnerGuard()
        with tempfile.TemporaryDirectory() as d:
            run, out, idp, base = g.world(d)
            fake = os.path.join(d, "fake_entry.py")
            with open(fake, "w") as f:
                f.write(self.FAKE)
            report = os.path.join(d, "child_report.json")
            snap = os.path.join(d, "snap")
            os.mkdir(snap)
            prep = {"ok": True, "checks": [], "tasks_dir": os.path.join(d, "tasks"), "facts": {}}
            orig_guard, orig_sub = E.adapter_problems, RUN.R.subprocess
            try:
                with mock.patch.object(RUN.R.PF, "prepare", return_value=prep), mock.patch.object(RUN.R.PF, "default_snapshot_dir", return_value=snap), \
                        mock.patch.object(RUN.R.E, "model_provenance", return_value={}), mock.patch.object(RUN, "ENTRY", fake), \
                        mock.patch.dict(os.environ, {"FAKE_CHILD_RC": str(rc), "FAKE_CHILD_REPORT": report}):
                    code = RUN.main(g.args(run, out, idp, base))
            finally:
                E.adapter_problems, RUN.R.subprocess = orig_guard, orig_sub
            rd = os.path.join(base, "eval-r2-9-r0")
            log = read(os.path.join(rd, "lm_eval.log"))
            child = json.loads(read(report)) if os.path.exists(report) else None
            status = json.loads(read(os.path.join(rd, "status.json")))
            ctx = json.loads(read(os.path.join(rd, "r2_context.json")))
            return code, log, child, status, ctx, rd

    def test_child_output_streams_are_merged_into_the_log_and_argv_is_passed_through(self):
        code, log, child, status, ctx, rd = self.run_case(0)
        self.assertIn("CHILD-STDOUT-LINE", log)
        self.assertIn("CHILD-STDERR-LINE", log)                     # stderr=subprocess.STDOUT worked: stderr reached the same log file
        self.assertEqual(child["observer"], os.path.join(rd, "r2_observer.json"))
        self.assertTrue(ctx["executed_cmd"][1].endswith("fake_entry.py"))                 # the rewritten command ran the (stand-in) entry point, not -m lm_eval
        self.assertEqual(ctx["recorded_cmd"][1:3], ["-m", "lm_eval"])
        self.assertEqual(ctx["executed_cmd"][2:], ctx["recorded_cmd"][3:])
        self.assertEqual(child["argv"], ctx["recorded_cmd"][3:])
        self.assertNotEqual(status["status"], "FAILED_EVALUATION")     # the child exit code 0 was not treated as an evaluation failure
        self.assertNotIn("evaluation", status["phases"])
        self.assertNotEqual(code, 3)

    def test_nonzero_child_return_code_is_reported_as_failed_evaluation(self):
        code, log, child, status, ctx, rd = self.run_case(7)
        self.assertEqual((code, status["status"]), (3, "FAILED_EVALUATION"))
        self.assertEqual(status["phases"]["evaluation"], "lm_eval exited with 7")
        self.assertIn("CHILD-STDERR-LINE", log)

    def test_shim_delegates_every_other_attribute_to_the_real_subprocess_module(self):
        s = RUN.SubprocessShim("o.json", {})
        for name in ("STDOUT", "PIPE", "DEVNULL", "CalledProcessError", "TimeoutExpired", "Popen", "check_output", "call"):
            self.assertIs(getattr(s, name), getattr(subprocess, name), name)
        self.assertIsNot(s.run, subprocess.run)                          # run() stays the rewriting one

    def test_every_subprocess_attribute_used_by_the_reused_runner_exists_on_the_shim(self):
        import ast
        for fname in ("run_eval_r0.py", "eval_r0_plan.py", "eval_r0_preflight.py"):
            with open(os.path.join(SCRIPTS, fname), encoding="utf-8") as f:
                tree = ast.parse(f.read())
            names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "subprocess"}
            for a in names:
                self.assertTrue(hasattr(RUN.SubprocessShim("o", {}), a), f"{fname}: subprocess.{a}")

    def test_unexpected_commands_are_still_refused(self):
        with self.assertRaises(RuntimeError):
            RUN.SubprocessShim("o.json", {}).run(["py", "-c", "print(1)"])


class TestBatchProbe(unittest.TestCase):
    def test_good_probe_passes_and_all_faults_detected(self):
        p = good_probe()
        self.assertEqual(Q.batch_probe_problems(p), [])
        self.assertEqual(sorted(p["verifier_selftest"]), sorted(Q.SELFTEST_NAMES))
        self.assertTrue(all(p["verifier_selftest"].values()), p["verifier_selftest"])

    def test_accounting_partial_batch_and_padding(self):
        o = good_probe()["adapter"]["observer"]
        g = Q.prefill_geometry(o)
        self.assertEqual((g["passes"], g["rows"], g["B_values"]), (6, 42, [2, 8]))
        self.assertGreater(g["positions"], sum(s["prompt_tokens"] for s in good_probe()["adapter"]["samples"]))
        self.assertEqual(Q.observer_problems(o, n_rows=42), [])
        self.assertTrue(Q.observer_problems(o, n_rows=450))                      # 450 x 280 does not hold for 42 documents

    def test_offset_list_must_match_batch_rows(self):
        o = copy.deepcopy(good_probe()["adapter"]["observer"])
        o["calls"][0]["offsets"] = [3] * 7
        self.assertTrue(any("length differs" in x for x in Q.observer_problems(o, n_rows=42)))
        o = copy.deepcopy(good_probe()["adapter"]["observer"])
        o["calls"][0].update(B=9, offsets=[3] * 9)
        self.assertTrue(any("batch rows outside" in x for x in Q.observer_problems(o, n_rows=42)))

    def test_deduplicated_requests_break_the_invariant(self):
        o = copy.deepcopy(good_probe()["adapter"]["observer"])
        o["calls"][0].update(B=7, offsets=[3] * 7)                              # lm-eval served one request fewer than documents
        self.assertTrue(any("prefill covered" in x for x in Q.observer_problems(o, n_rows=42)))

    def test_probe_fails_on_each_gap(self):
        def broken(f):
            p = good_probe()
            f(p)
            return Q.batch_probe_problems(p)
        self.assertTrue(broken(lambda p: p.update(batch_size=1)))
        self.assertTrue(broken(lambda p: p["adapter"]["samples"].pop()))
        self.assertTrue(any("not end with" in x for x in broken(lambda p: p["adapter"]["samples"][0].update(last_ids=[1, 2, 3]))))
        self.assertTrue(any("not end with" in x for x in broken(lambda p: p["adapter"]["samples"][0].update(ends_with_invocation_text=False))))
        self.assertTrue(any("varying prompt lengths" in x for x in broken(lambda p: [s.update(prompt_tokens=100) for s in p["adapter"]["samples"]])))
        self.assertTrue(any("identical" in x for x in broken(lambda p: p["plain_vs_observed"].update(responses_equal=False))))
        self.assertTrue(any("base-model control" in x for x in broken(lambda p: p["base_control"].update(variant_calls=5))))
        self.assertTrue(any("base-model control" in x for x in broken(lambda p: p["base_control"].update(observer=good_probe()["adapter"]["observer"], docs=42))))
        self.assertTrue(any("failed to detect" in x for x in broken(lambda p: p["verifier_selftest"].update({"decode offsets None": False}))))
        self.assertTrue(broken(lambda p: p["adapter"]["observer"]["calls"][1].update(offsets=None)))

    def test_missing_activation_fails_verification(self):
        p = good_probe()
        for c in p["adapter"]["observer"]["calls"]:
            c["offsets"] = None
        self.assertTrue(Q.batch_probe_problems(p))

    def test_compare_samples_detects_changed_arguments_and_outputs(self):
        a = [{"task": "t", "doc_id": i, "arguments": {"gen": {"until": ["\n\n\n\n"], "max_gen_toks": 2048}}, "resps": [["x"]]} for i in range(3)]
        self.assertEqual(Q.compare_samples(a, copy.deepcopy(a))[0], [])
        b = copy.deepcopy(a)
        b[1]["arguments"]["gen"]["max_gen_toks"] = 1024
        self.assertTrue(any("arguments" in x for x in Q.compare_samples(a, b)[0]))
        c = copy.deepcopy(a)
        c[2]["resps"] = [["y"]]
        self.assertTrue(any("responses" in x for x in Q.compare_samples(a, c)[0]))
        self.assertTrue(any("same documents" in x for x in Q.compare_samples(a, a[:2])[0]))

    def test_binding_to_adapter_and_code(self):
        p = good_probe("m" * 64, "c" * 64)
        now = {n: P.sha256_file(os.path.join(SCRIPTS, n)) for n in Q.PROBE_SCRIPTS}
        self.assertEqual(Q.probe_binding_problems(p, "m" * 64, "c" * 64, now), [])
        self.assertTrue(any("different adapter" in x for x in Q.probe_binding_problems(p, "x" * 64, "c" * 64, now)))
        self.assertTrue(any("changed since" in x for x in Q.probe_binding_problems(p, "m" * 64, "c" * 64, {**now, "r2_lm_eval_entry.py": "0" * 64})))
        self.assertTrue(any("verdict" in x for x in Q.probe_binding_problems({**p, "verdict": "FAIL"}, "m" * 64, "c" * 64, now)))

    def test_full_run_requires_a_bound_probe(self):
        with tempfile.TemporaryDirectory() as d:
            run, out, idp, base = TestRunnerGuard().world(d)
            a = TestRunnerGuard().args(run, out, idp, base)
            self.assertIn("--batch-probe-json", a)
            no = a[:a.index("--batch-probe-json")]
            with mock.patch.object(RUN.R, "main") as m:
                self.assertEqual(RUN.main(no), 2)
                m.assert_not_called()
                pj = a[a.index("--batch-probe-json") + 1]
                rec = json.loads(read(pj))
                rec["adapter_config_sha256"] = "0" * 64
                with open(pj, "w") as f:
                    json.dump(rec, f)
                self.assertEqual(RUN.main(a), 2)
                m.assert_not_called()
            self.assertEqual(os.listdir(base), [])

    def test_preflight_runs_the_probe_and_a_failing_probe_gives_exit_4(self):
        for pcode, want in ((0, 0), (2, 4)):
            with tempfile.TemporaryDirectory() as d:
                run, out, idp, base = TestRunnerGuard().world(d)
                a = [x for x in TestRunnerGuard().args(run, out, idp, base) if x != "--batch-probe-json"]
                a = [x for x in a if not x.endswith("batch_probe.json")] + ["--preflight-only"]
                orig_guard, orig_sub = E.adapter_problems, RUN.R.subprocess

                def fake(args):
                    os.mkdir(os.path.join(base, "eval-r2-9-r0"))
                    self.assertIn("--preflight-only", args)
                    self.assertNotIn("--limit", args)
                    return 0
                try:
                    with mock.patch.object(RUN.R, "main", side_effect=fake), mock.patch.object(RUN.BP, "main", return_value=pcode) as bp:
                        self.assertEqual(RUN.main(a), want)
                finally:
                    E.adapter_problems, RUN.R.subprocess = orig_guard, orig_sub
                self.assertIn(os.path.join(base, "eval-r2-9-r0", "batch_probe"), bp.call_args[0][0])

    def test_probe_uses_production_arguments_only_adding_limit(self):
        src = read(os.path.join(SCRIPTS, "r2_eval_batch_probe.py"))
        self.assertIn("E.lm_eval_argv(margs, tasks_dir, out_dir, limit)", src)
        for forbidden in ("batch_size=", "max_gen_toks", "temperature", "do_sample", "--gen_kwargs"):
            self.assertNotIn(forbidden, src.split('"""', 2)[2])
        self.assertEqual(Q.BATCH_SIZE, 8)


class TestStrictGate(unittest.TestCase):
    def checks(self):
        import r2_gate_strict as G
        names = [f"T{i:02d} something" for i in range(1, 13)]
        names[6] = "T07 every real TRAINING forward pass: adapter active (81 passes)"
        names[7] = "T08 every real EVALUATION forward pass: adapter active (6 passes)"
        return G, [{"name": n, "ok": True, "essential": True, "detail": ""} for n in names]

    def test_good(self):
        G, c = self.checks()
        self.assertEqual(G.t_checks_problems(c), [])

    def test_each_requirement(self):
        G, c = self.checks()
        for mutate, text in ((lambda x: x.pop(6), "T07 appears 0"), (lambda x: x.pop(7), "T08 appears 0"), (lambda x: x.append(copy.deepcopy(x[6])), "T07 appears 2"),
                             (lambda x: x[6].update(ok=False), "T07 did not pass"), (lambda x: x[7].update(ok=False), "T08 did not pass"),
                             (lambda x: x[6].update(essential=False), "T07 is not recorded as essential"), (lambda x: x[7].update(essential=None), "T08 is not recorded as essential"),
                             (lambda x: x[6].update(name="T07 every real TRAINING forward pass: ok"), "T07 does not state"),
                             (lambda x: x[6].update(name="T07 every real TRAINING forward pass: ok (80 passes)"), "T07 does not state"),
                             (lambda x: x[7].update(name="T08 every real EVALUATION forward pass: ok (0 passes)"), "T08 does not state"),
                             (lambda x: x[6].update(name="T07 something else (81 passes)"), "not the TRAINING forward-pass"),
                             (lambda x: x[7].update(name="T08 every real TRAINING forward pass (3 passes)"), "not the EVALUATION forward-pass")):
            y = copy.deepcopy(c)
            mutate(y)
            self.assertTrue(any(text in p for p in G.t_checks_problems(y)), (text, G.t_checks_problems(y)))

    def test_count_alone_is_not_enough(self):
        G, c = self.checks()
        padded = [x for x in c if not x["name"].startswith(("T07", "T08"))] + [{"name": f"X{i}", "ok": True, "essential": True} for i in range(2)]
        self.assertGreaterEqual(len(padded), len(c))
        self.assertTrue(G.t_checks_problems(padded))

    def test_real_smoke_naming_matches(self):
        src = read(os.path.join(SCRIPTS, "run_r2_smoke.py"))
        self.assertIn("T07 every real TRAINING forward pass", src)
        self.assertIn("T08 every real EVALUATION forward pass", src)
        self.assertIn("(%d passes)" if "(%d passes)" in src else "passes)", src)

    def test_gate_is_additive_and_cli_wired(self):
        G, _ = self.checks()
        src = read(os.path.join(SCRIPTS, "r2_gate_strict.py"))
        self.assertIn("F.gate(", src)
        self.assertEqual(G.MIN_T07_PASSES, 3 * S.SMOKE_N_TRAIN // 2)
        sb = read(os.path.join(SLURM, "r2_gate_strict_cpu.sbatch"))
        self.assertIn("r2_gate_strict.py", sb)
        self.assertIn("--no-requeue", sb)


class TestTrainingFilesUntouched(unittest.TestCase):
    def test_new_modules_do_not_alter_training_job_files(self):
        for n in ("r2_gate_strict.py", "r2_eval_batch_probe.py", "eval_r2_plan.py", "r2_lm_eval_entry.py", "run_eval_r2.py"):
            for line in read(os.path.join(SCRIPTS, n)).splitlines():
                if re.search(r"open\(.*(r2_full|r2_trainer|run_r2\.py|r2_train\.sbatch).*[\"']w", line):
                    self.fail(f"{n} writes a training-job file: {line}")
        for n in ("r2_full.py", "r2_trainer.py", "run_r2.py"):
            self.assertNotIn("r2_gate_strict", read(os.path.join(SCRIPTS, n)))


class TestCompare(unittest.TestCase):
    def setUp(self):
        self.r0, self.june = agg_from_r0()
        self.r1 = shifted(self.r0, {"modify_schemas": 2, "fix_Github_hard": -1})
        self.r2 = shifted(self.r0, {"modify_schemas": 3, "fix_Github_hard": 1, "create_Github_hard": 2})

    def test_headlines_reuse_compare_r1_numbers(self):
        rep, _ = C2.build_report(self.june, {"r0": self.r0, "r1": self.r1, "r2": self.r2})
        a = rep["aggregates"]
        base = C1.build_report(self.june, self.r0, self.r1)["aggregates"]
        for r in ("june", "r0", "r1"):
            self.assertEqual(a[r], base[r])                               # identical methodology: the same function, the same numbers
        self.assertAlmostEqual(a["june"]["hard9_unweighted_mean"], 0.6838357067599413, 12)
        self.assertEqual(rep["primary_metric"], "hard9_unweighted_mean")
        self.assertEqual(len(rep["per_task"]), 21)
        self.assertAlmostEqual(rep["differences_pp"]["r2_minus_r1"]["all21_rowweighted"], 100 * (sum(v["k"] for v in self.r2["per_task"].values()) - sum(v["k"] for v in self.r1["per_task"].values())) / 450, 9)
        for k in ("hard9_unweighted_mean", "all21_rowweighted", "all21_unweighted_mean", "hard9_rowweighted_overall"):
            self.assertIn(k, rep["differences_pp"]["r2_minus_june"])
        for f in ("create", "fix", "modify"):
            self.assertIn(f, rep["differences_pp"]["r2_minus_r1"]["hard9_unweighted_family"])

    def test_row_level_and_bootstrap_match_compare_r1(self):
        pr = {"r2": preds(self.r2), "r1": preds(self.r1), "r0": preds(self.r0)}
        rep, disc = C2.build_report(self.june, {"r0": self.r0, "r1": self.r1, "r2": self.r2}, pr)
        rl = rep["row_level"]["r2_vs_r1"]
        f1, _, flags = C1.paired(pr["r2"], pr["r1"])
        self.assertEqual(rl["overall"]["sign_test_p"], f1["overall"]["sign_test_p"])
        self.assertEqual(rl["overall"]["only_a_correct"], f1["overall"]["only_r1_correct"])
        b1 = C1.paired_bootstrap(flags)
        self.assertEqual(rl["paired_bootstrap_hard9_first_minus_second"]["mean"]["median_pp"], b1["mean"]["median_pp"])
        self.assertEqual(rl["paired_bootstrap_hard9_first_minus_second"]["mean"]["lo95_pp"], b1["mean"]["lo95_pp"])
        self.assertEqual(set(rl["per_task"]), set(E.all_tasks()))
        self.assertTrue(rl["identical_documents_prompts_targets"])
        self.assertIn("r2_vs_r0", rep["row_level"])
        self.assertTrue(disc and {"pair", "task", "doc_id", "winner"} <= set(disc[0]))
        bo = rl["paired_bootstrap_all21_rowweighted_first_minus_second"]
        self.assertLess(bo["lo95_pp"], bo["median_pp"] + 1e-9)
        self.assertGreater(bo["hi95_pp"], bo["median_pp"] - 1e-9)

    def test_stops_on_mismatched_rows_or_counts(self):
        pr = {"r2": preds(self.r2), "r1": preds(self.r1), "r0": preds(self.r0)}
        bad = copy.deepcopy(pr)
        bad["r2"][5]["prompt_hash"] = "other"
        with self.assertRaises(SystemExit):
            C2.build_report(self.june, {"r0": self.r0, "r1": self.r1, "r2": self.r2}, bad)
        bad = copy.deepcopy(pr)
        bad["r2"][0]["exact_match"] = 1.0 - bad["r2"][0]["exact_match"]
        with self.assertRaises(SystemExit):
            C2.build_report(self.june, {"r0": self.r0, "r1": self.r1, "r2": self.r2}, bad)
        short = copy.deepcopy(self.r2)
        next(iter(short["per_task"].values()))["n"] -= 1
        with self.assertRaises(SystemExit):
            C2.build_report(self.june, {"r0": self.r0, "r1": self.r1, "r2": short})

    def test_gate_needs_verified_run_and_activation_audit(self):
        ok = {"status": "COMPLETED", "smoke_limit": None, "phases": {}, "checks": [{"name": "task_hashes equal June's (same test docs, rendered prompts and targets)", "ok": True, "essential": False}]}
        good_ctx = {"activation_audit_ok": True, "activation_audit_problems": [], "evaluation_exit_code": 0}
        self.assertEqual(C2.r2_gate(ok, good_ctx), [])
        self.assertTrue(C2.r2_gate(ok, None))
        self.assertTrue(C2.r2_gate(ok, {**good_ctx, "activation_audit_ok": False}))
        self.assertTrue(C2.r2_gate(ok, {**good_ctx, "evaluation_exit_code": 4}))
        self.assertTrue(C2.r2_gate({**ok, "status": "FAILED_VERIFICATION"}, good_ctx))
        self.assertTrue(C2.r2_gate({**ok, "checks": []}, good_ctx))

    def test_markdown_and_cli_write_new_files_only(self):
        pr = {"r2": preds(self.r2), "r1": preds(self.r1), "r0": preds(self.r0)}
        rep, _ = C2.build_report(self.june, {"r0": self.r0, "r1": self.r1, "r2": self.r2}, pr)
        md = C2.markdown(rep)
        for s in ("PRIMARY", "percentage points", "R2-R1 pp", "Row level, R2 vs R1", "Row level, R2 vs R0", "all-21 row-weighted", "Create, hard-9 unweighted"):
            self.assertIn(s, md)
        with tempfile.TemporaryDirectory() as d:
            dirs = {}
            for n, agg in (("r2", self.r2), ("r1", self.r1), ("r0", self.r0)):
                dd = os.path.join(d, n)
                os.makedirs(dd)
                with open(os.path.join(dd, "status.json"), "w") as f:
                    json.dump({"status": "COMPLETED", "smoke_limit": None, "phases": {}, "checks": [{"name": "task_hashes equal June's (same test docs, rendered prompts and targets)", "ok": True, "essential": False}]}, f)
                with open(os.path.join(dd, "r0_aggregates.json"), "w") as f:
                    json.dump(agg, f)
                with open(os.path.join(dd, "predictions.jsonl"), "w") as f:
                    f.write("\n".join(json.dumps(r) for r in preds(agg)) + "\n")
                dirs[n] = dd
            with open(os.path.join(dirs["r2"], "r2_context.json"), "w") as f:
                json.dump({"activation_audit_ok": True, "activation_audit_problems": [], "evaluation_exit_code": 0}, f)
            out = os.path.join(d, "out")
            argv = ["--june-results", JUNE, "--out-dir", out] + sum([[f"--{n}-dir", dirs[n], f"--{n}-predictions", os.path.join(dirs[n], "predictions.jsonl")] for n in dirs], [])
            before = {n: hashlib.sha256(open(os.path.join(dirs[n], "predictions.jsonl"), "rb").read()).hexdigest() for n in dirs}
            with mock.patch("sys.stdout"):
                self.assertEqual(C2.main(argv), 0)
            self.assertEqual(sorted(os.listdir(out)), ["comparison.md", "discordant_rows.csv", "per_task.csv", "r2_vs_r1_vs_r0_vs_june.json"])
            self.assertEqual(before, {n: hashlib.sha256(open(os.path.join(dirs[n], "predictions.jsonl"), "rb").read()).hexdigest() for n in dirs})
            with self.assertRaises(FileExistsError):
                with mock.patch("sys.stdout"):
                    C2.main(argv)


class TestStaticAndSlurm(unittest.TestCase):
    NEW = ("eval_r2_plan.py", "eval_r2_preflight.py", "run_eval_r2.py", "r2_lm_eval_entry.py", "compare_r2.py")

    def test_parse_and_no_destructive_calls(self):
        for n in self.NEW:
            src = read(os.path.join(SCRIPTS, n))
            ast.parse(src)
            self.assertIsNone(re.search(r"shutil\.rmtree|os\.remove|os\.unlink|get_peft_model|merge_and_unload|save_pretrained|\.backward\(|Trainer\(", src), n)

    def test_hashed_smoke_and_training_scripts_untouched_set(self):
        for n in self.NEW:
            self.assertNotIn(n, S.SCRIPTS_HASHED)

    def test_sbatch_files(self):
        for n in ("eval_r2.sbatch", "eval_r2_prepare_cpu.sbatch"):
            t = read(os.path.join(SLURM, n))
            self.assertNotRegex(t, r"\bpip install\b|\bcurl\b|\bwget\b|\bgit (push|commit|pull)\b|\brm -")
            self.assertIn("HF_HUB_OFFLINE=1", t)
            self.assertIn("--no-requeue", t)
            self.assertIn('OUT_BASE="$HOME/ibm-benchson/eval_runs_r2"', t)
            self.assertIn("r2-25101417-r0", t)
            self.assertNotRegex(t, r"--(limit|smoke-limit|batch_size|num_fewshot|gen_kwargs|max_gen_toks)")
        t = read(os.path.join(SLURM, "eval_r2.sbatch"))
        for needle in ("run_eval_r2.py", "--gpus=rtx_pro_6000:1", "EVAL_PREFLIGHT_ONLY", "identity-r2-25101417.json", "benchson-eval"):
            self.assertIn(needle, t)
        self.assertNotIn("benchson-train", t)

    def test_protocol_constants_are_the_original_ones(self):
        self.assertEqual((E.BATCH_SIZE, E.LM_EVAL_VERSION), ("8", "0.4.10"))
        self.assertEqual(E.GEN_KWARGS, {"until": ["\n\n\n\n"], "max_gen_toks": 2048, "do_sample": False, "temperature": 0.0})
        self.assertEqual(Q.EXPECTED_OFFSET, 3)
        self.assertEqual((Q.N_MODULES, E.TEST_ROWS), (280, 450))

    def test_r0_r1_eval_code_untouched_in_behaviour(self):
        self.assertTrue(E.adapter_problems.__module__ == "eval_r0_plan")
        self.assertIn("alora_invocation_tokens", read(os.path.join(SCRIPTS, "eval_r0_plan.py")))


if __name__ == "__main__":
    unittest.main()
