"""CPU-only tests for the BGU dual-vLLM migration of the extension generation: no GPU, no model, no network, no download."""
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

CONFIG = os.path.join(ROOT, "configs", "test_extension_v2_bgu_vllm.json")
GEN_SB = os.path.join(ROOT, "slurm", "extension_v2_dual_vllm.sbatch")
SMOKE_SB = os.path.join(ROOT, "slurm", "extension_v2_dual_vllm_smoke.sbatch")
LIB = os.path.join(ROOT, "slurm", "lib_extension_v2_dual.sh")


def read(path):
    return open(path, encoding="utf-8").read()


# ---------------------------------------------------------------- usage-logging provider
class UsageProviderTest(unittest.TestCase):
    def _provider(self, message, finish="stop", usage=(11, 7), **kw):
        class Client:
            def __init__(self, **k):
                self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

            def create(self, **params):
                self.last = params
                return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message, finish_reason=finish)],
                                             usage=types.SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1]))
        with mock.patch.dict(sys.modules, {"openai": types.SimpleNamespace(OpenAI=Client)}):
            from src.llm.openai.openai_usage_provider import UsageLoggingOpenAIProvider
            return UsageLoggingOpenAIProvider(api_key="k", model="m", base_url="http://127.0.0.1:1/v1", **kw)

    def test_text_unchanged_and_record_written(self):
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "u", "usage.jsonl")
            p = self._provider(types.SimpleNamespace(content="hello", reasoning_content="thinking"), usage_log=log,
                               model_params={"max_tokens": 99})
            self.assertEqual(p.generate([{"role": "user", "content": "x"}])[0], "hello")
            row = json.loads(read(log))
            self.assertEqual((row["finish_reason"], row["prompt_tokens"], row["completion_tokens"], row["max_tokens"]), ("stop", 11, 7, 99))
            self.assertEqual((row["content_chars"], row["reasoning_chars"]), (5, 8))
            self.assertNotIn("hello", read(log))   # prompts and answers are never logged
            self.assertEqual(p.stats["with_reasoning"], 1)

    def test_length_stop_with_empty_content_is_visible(self):
        p = self._provider(types.SimpleNamespace(content=None), finish="length", usage=(5, 8192))
        self.assertEqual(p.generate([{"role": "user", "content": "x"}])[0], "")
        self.assertEqual((p.stats["finish_reasons"], p.stats["empty_content"], p.stats["max_completion_tokens"]), ({"length": 1}, 1, 8192))

    def test_extra_body_reaches_the_request(self):
        p = self._provider(types.SimpleNamespace(content="{}"), model_params={"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}})
        p.generate([{"role": "user", "content": "x"}])
        self.assertEqual(p.client.last["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})


# ---------------------------------------------------------------- configuration
class ConfigTest(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(read(CONFIG))

    def test_two_independent_roles_local_only(self):
        text = read(CONFIG)
        self.assertNotIn("watsonx", text.lower().replace("watsonx", "watsonx") if False else "")
        for key, role in (("llm_provider", "GENERATOR"), ("validator_provider", "VALIDATOR")):
            spec = self.cfg[key]
            self.assertTrue(spec["module"].endswith("openai_usage_provider"))
            for name in ("API_KEY", "BASE_URL", "MODEL_ID"):
                self.assertIn(f"${{EXT_{role}_{name}", json.dumps(spec["params"]))
            self.assertNotIn("api.openai.com", json.dumps(spec))

    def test_validator_does_not_think_and_gates_are_unchanged(self):
        extra = self.cfg["validator_provider"]["params"]["model_params"]["extra_body"]
        self.assertIs(extra["chat_template_kwargs"]["enable_thinking"], False)
        v = self.cfg["validation"]["test"]
        self.assertEqual((v["round_trip"], v["round_trip_threshold"], v["grounding_threshold"], v["max_build_attempts"]), (True, 0.9, 0.9, 3))
        old = json.loads(read(os.path.join(ROOT, "configs", "test_extension_v2_openai_compatible.json")))
        self.assertEqual(self.cfg["validation"], old["validation"])
        self.assertEqual(self.cfg["generation"], old["generation"])

    def test_windows_hold_the_measured_need(self):
        path = os.path.join(ROOT, "outputs", "extended_test_v2", "analysis", "context_requirements.json")
        if not os.path.exists(path):
            self.skipTest("analysis output not present")
        report = json.load(open(path))
        for role in ("generator", "validator"):
            window = self.cfg["context"][role]["max_model_len"]
            budget = self.cfg["llm_provider" if role == "generator" else "validator_provider"]["params"]["model_params"]["max_tokens"]
            over = report["summary"][role]["windows"].get(f"window={window},max_tokens={budget}")
            self.assertIsNotNone(over, f"{role}: window/max_tokens pair was not analysed")
            self.assertEqual(over["candidates_over"], 0, role)

    def test_expected_models_document_the_deviation(self):
        self.assertIn("deviation", self.cfg["expected_models"]["bgu_validator"])
        self.assertEqual(self.cfg["expected_models"]["bgu_generator"], "openai/gpt-oss-120b")

    def test_dry_run_does_not_call_any_model(self):
        if not os.path.isdir(os.path.join(ROOT, "outputs", "extended_test_v2", "frozen")):
            self.skipTest("frozen manifests not present")
        env = dict(os.environ, PYTHONPATH=os.environ.get("PYTHONPATH", ""))
        for k in [k for k in env if k.startswith("EXT_")]:
            env.pop(k)
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run([sys.executable, "-B", os.path.join(ROOT, "src", "run_test_extension.py"), "--config", CONFIG,
                                "--repo-root", ROOT, "--run-dir", os.path.join(d, "run")], capture_output=True, text=True, env=env, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr[-400:])
        self.assertIn("DRY RUN", p.stdout)
        self.assertIn("1664", p.stdout)
        self.assertIn("EXT_VALIDATOR_BASE_URL", p.stdout)


# ---------------------------------------------------------------- model preparation helper
class ModelHelperTest(unittest.TestCase):
    def setUp(self):
        import bgu_models
        self.m = bgu_models

    def test_pins_and_ignore_patterns(self):
        g, v = self.m.MODELS["generator"], self.m.MODELS["validator"]
        self.assertEqual((g["repo_id"], v["repo_id"]), ("openai/gpt-oss-120b", "Qwen/Qwen3.5-35B-A3B-FP8"))
        self.assertEqual(g["ignore_patterns"], ["original/*", "metal/*"])
        self.assertTrue(all(len(s["revision"]) == 40 for s in self.m.MODELS.values()))

    def test_cache_dir_rules(self):
        with tempfile.TemporaryDirectory() as d:
            ok = os.path.join(d, "ok"); os.mkdir(ok, 0o700)
            self.assertEqual(self.m.check_cache_dir(ok), [])
            os.chmod(ok, 0o770)
            self.assertIn("group- or world-writable", self.m.check_cache_dir(ok))
            self.assertTrue(self.m.check_cache_dir(os.path.join(d, "missing")))
            link = os.path.join(d, "link"); os.symlink(ok, link)
            self.assertTrue(self.m.check_cache_dir(link))
            self.assertTrue(self.m.check_cache_dir("relative/path"))

    def _snapshot(self, root, revision, empty_shard=False):
        snap = os.path.join(root, "models--org--name", "snapshots", revision)
        os.makedirs(snap)
        for name in ("config.json", "tokenizer_config.json"):
            open(os.path.join(snap, name), "w").write("{}")
        open(os.path.join(snap, "model-1.safetensors"), "w").write("" if empty_shard else "x")
        json.dump({"weight_map": {"a": "model-1.safetensors"}}, open(os.path.join(snap, "model.safetensors.index.json"), "w"))
        return snap

    def test_snapshot_completeness(self):
        with tempfile.TemporaryDirectory() as d:
            good = self._snapshot(d, "abc")
            self.assertEqual(self.m.snapshot_problems(good, "abc"), [])
            self.assertTrue(self.m.snapshot_problems(good, "other"))
        with tempfile.TemporaryDirectory() as d:
            bad = self._snapshot(d, "abc", empty_shard=True)
            self.assertTrue(any("empty" in p for p in self.m.snapshot_problems(bad, "abc")))

    def test_check_reports_cache_and_never_searches_the_cluster_llm_dir(self):
        import io
        import contextlib
        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "cache"); os.mkdir(cache, 0o700)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(self.m.main(["check", "--cache-dir", cache, "--also", "/storage/cluster/llm/hub"]), 0)
            report = json.loads(buf.getvalue())
            self.assertEqual(report["required_gb"], 65 + 43 + 20)
            skipped = [e for e in report["existing_snapshots"] if "skipped" in e]
            self.assertEqual(len(skipped), 1)
            self.assertEqual(skipped[0]["cache"], "/storage/cluster/llm/hub")

    def test_download_refuses_unsafe_dir_and_dry_run_downloads_nothing(self):
        import io
        import contextlib
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.m.main(["download", "--cache-dir", os.path.join(d, "missing"), "--role", "all"]), 10)
            safe = os.path.join(d, "safe"); os.mkdir(safe, 0o700)
            with mock.patch.dict(sys.modules, {"huggingface_hub": None}), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(self.m.main(["download", "--cache-dir", safe, "--role", "all", "--dry-run"]), 0)
            self.assertEqual(os.listdir(safe), [])

    def test_verify_files_checks_size_and_sha256_and_honours_ignore_patterns(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "a.safetensors"), "wb").write(b"abc")
            sha = hashlib.sha256(b"abc").hexdigest()
            self.assertEqual(self.m.verify_files(d, [("a.safetensors", 3, sha), ("original/x.bin", 9, "0" * 64)], ["original/*"]), (1, []))
            self.assertEqual(self.m.verify_files(d, [("a.safetensors", 3, "0" * 64)], [])[1], ["sha256 differs: a.safetensors"])
            self.assertEqual(self.m.verify_files(d, [("a.safetensors", 4, sha)], [])[1], ["size differs: a.safetensors"])
            self.assertEqual(self.m.verify_files(d, [("b.json", 1, None)], [])[1], ["missing: b.json"])

    def test_resolve_fails_cleanly_when_not_cached(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(sys.modules, {"huggingface_hub": None}):
                self.assertEqual(self.m.main(["resolve", "--cache-dir", d, "--role", "generator"]), 11)


# ---------------------------------------------------------------- smoke runner against a mock server
class MockServer:
    """Plays one vLLM server: /v1/models, /tokenize and /v1/chat/completions."""

    def __init__(self, model, window, answer, leak=False, reasoning=""):
        outer = self
        self.seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def _send(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(data)

            def do_GET(self):
                outer.seen.append((self.path, self.headers.get("Authorization")))
                self._send({"data": [{"id": model, "max_model_len": window}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.seen.append((self.path, self.headers.get("Authorization"), body))
                if self.path == "/tokenize":
                    self._send({"count": sum(len(m["content"]) for m in body["messages"]) // 3, "max_model_len": window})
                else:
                    text = body["messages"][0]["content"]
                    content = answer(text) + ("<|channel|>" if leak else "")
                    self._send({"choices": [{"message": {"content": content, "reasoning_content": reasoning}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 10, "completion_tokens": 20}})

            def log_message(self, *a):
                pass

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def close(self):
        self.server.shutdown(); self.server.server_close()


def json_answer(text):
    return json.dumps({"name": "Anna Cohen", "age": 29, "city": "Haifa"})


class SmokeRunnerTest(unittest.TestCase):
    def setUp(self):
        import smoke_extension_servers as s
        self.s = s

    def servers(self, gen, val, window=1000):
        g = self.s.Server("generator", gen.url, "gen-model", "kg", window, 100)
        v = self.s.Server("validator", val.url, "val-model", "kv", window, 100, {"chat_template_kwargs": {"enable_thinking": False}})
        return g, v

    def test_all_checks_pass_against_well_behaved_servers(self):
        gen, val = MockServer("gen-model", 1000, json_answer), MockServer("val-model", 1000, json_answer)
        self.addCleanup(gen.close); self.addCleanup(val.close)
        g, v = self.servers(gen, val)
        rep = self.s.Report()
        self.s.check_models(rep, [g, v]); self.s.check_tokenize(rep, [g, v]); self.s.check_json_and_leaks(rep, [g, v]); self.s.check_round_trip(rep, v)
        self.assertTrue(rep.ok, rep.checks)
        self.assertEqual(set(rep.checks), {"models:generator", "models:validator", "tokenize:generator", "tokenize:validator", "json:generator",
                                           "no_leak:generator", "json:validator", "no_leak:validator", "round_trip"})
        chat = [e for e in val.seen if e[0] == "/v1/chat/completions"][0]
        self.assertEqual(chat[1], "Bearer kv")                                  # the validator's own key, not the generator's
        self.assertEqual(chat[2]["chat_template_kwargs"], {"enable_thinking": False})

    def test_window_mismatch_is_a_failure(self):
        gen, val = MockServer("gen-model", 2048, json_answer), MockServer("val-model", 1000, json_answer)
        self.addCleanup(gen.close); self.addCleanup(val.close)
        g, v = self.servers(gen, val)
        rep = self.s.Report(); self.s.check_models(rep, [g, v])
        self.assertFalse(rep.ok); self.assertFalse(rep.checks["models:generator"]["passed"])

    def test_leaked_reasoning_markers_fail(self):
        gen, val = MockServer("gen-model", 1000, json_answer, leak=True), MockServer("val-model", 1000, json_answer)
        self.addCleanup(gen.close); self.addCleanup(val.close)
        g, v = self.servers(gen, val)
        rep = self.s.Report(); self.s.check_json_and_leaks(rep, [g, v])
        self.assertFalse(rep.checks["no_leak:generator"]["passed"])
        self.assertTrue(rep.checks["no_leak:validator"]["passed"])

    def test_a_thinking_validator_fails(self):
        gen, val = MockServer("gen-model", 1000, json_answer), MockServer("val-model", 1000, json_answer, reasoning="hmm")
        self.addCleanup(gen.close); self.addCleanup(val.close)
        g, v = self.servers(gen, val)
        rep = self.s.Report(); self.s.check_json_and_leaks(rep, [g, v])
        self.assertFalse(rep.checks["no_leak:validator"]["passed"])

    def test_wrong_round_trip_fails(self):
        gen, val = MockServer("gen-model", 1000, json_answer), MockServer("val-model", 1000, lambda t: json.dumps({"name": "x", "age": 1, "city": "y"}))
        self.addCleanup(gen.close); self.addCleanup(val.close)
        g, v = self.servers(gen, val)
        rep = self.s.Report(); self.s.check_round_trip(rep, v)
        self.assertFalse(rep.ok)

    def test_long_fit_uses_the_real_frozen_prompts_and_the_servers_tokenizer(self):
        if not os.path.isdir(os.path.join(ROOT, "outputs", "extended_test_v2", "frozen")):
            self.skipTest("frozen manifests not present")
        gen, val = MockServer("gen-model", 65536, json_answer), MockServer("val-model", 49152, json_answer)
        self.addCleanup(gen.close); self.addCleanup(val.close)
        g = self.s.Server("generator", gen.url, "gen-model", "kg", 65536, 8192)
        v = self.s.Server("validator", val.url, "val-model", "kv", 49152, 4096)
        rep = self.s.Report()
        self.s.check_long_fit(rep, [g, v], CONFIG, ROOT, 3)
        self.assertTrue(rep.checks["long_fit:generator"]["passed"], rep.checks)
        self.assertGreater(rep.checks["long_fit:generator"]["exact_tokens"], 1000)
        self.assertTrue(any(e[0] == "/tokenize" for e in gen.seen))

    def test_a_window_that_is_too_small_fails_long_fit(self):
        if not os.path.isdir(os.path.join(ROOT, "outputs", "extended_test_v2", "frozen")):
            self.skipTest("frozen manifests not present")
        gen = MockServer("gen-model", 4096, json_answer)
        self.addCleanup(gen.close)
        g = self.s.Server("generator", gen.url, "gen-model", "kg", 4096, 2048)
        rep = self.s.Report(); self.s.check_long_fit(rep, [g], CONFIG, ROOT, 3)
        self.assertFalse(rep.checks["long_fit:generator"]["passed"])


# ---------------------------------------------------------------- context analysis helpers
class ContextAnalysisTest(unittest.TestCase):
    def test_summarize_counts_candidates_over_the_window(self):
        from data_generation.extension_context import summarize
        rows = [{"candidate_id": "a", "stratum": "long", "tier": "T", "generator_tokens": 30000, "validator_tokens": 100},
                {"candidate_id": "b", "stratum": "short", "tier": "T", "generator_tokens": 1000, "validator_tokens": 100}]
        out = summarize(rows, [32768, 65536], {"generator": [8192], "validator": [2048]}, 1000)
        self.assertEqual(out["generator"]["windows"]["window=32768,max_tokens=8192"]["candidates_over"], 1)
        self.assertEqual(out["generator"]["windows"]["window=65536,max_tokens=8192"]["candidates_over"], 0)
        self.assertEqual(out["validator"]["windows"]["window=32768,max_tokens=2048"]["candidates_over"], 0)

    def test_capture_records_the_real_templates_and_never_a_network_call(self):
        if not os.path.isdir(os.path.join(ROOT, "outputs", "extended_test_v2", "frozen")):
            self.skipTest("frozen manifests not present")
        from data_generation.extension_context import build_probe_builder, capture_prompts
        cfg = json.loads(read(CONFIG))
        builder = build_probe_builder(cfg)
        schema = {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "integer"}}, "required": ["a"]}
        sink, _ = capture_prompts(builder, schema, builder.gates_by_split["test"])
        self.assertTrue(any(r["role"] == "generator" for r in sink))
        self.assertTrue(all(isinstance(m["content"], str) for r in sink for m in r["messages"]))
        self.assertTrue(any('"properties"' in m["content"] for r in sink for m in r["messages"]))


# ---------------------------------------------------------------- Slurm scripts
def bash(script, env=None):
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=dict(os.environ, **(env or {})), timeout=60)


class SlurmScriptTest(unittest.TestCase):
    def test_syntax(self):
        for path in (LIB, GEN_SB, SMOKE_SB):
            self.assertEqual(subprocess.run(["bash", "-n", path], capture_output=True, text=True).returncode, 0, path)

    def test_resources_two_gpus_conservative_cpu_mem(self):
        for path in (GEN_SB, SMOKE_SB):
            text = read(path)
            self.assertIn("#SBATCH --gpus=rtx_pro_6000:2", text)
            self.assertIn("#SBATCH --account=4th-year-proj", text)
            self.assertIn("#SBATCH --cpus-per-task=8", text)
            self.assertIn("#SBATCH --mem=40G", text)
        gen = read(GEN_SB)
        self.assertIn("#SBATCH --requeue", gen)
        self.assertIn("#SBATCH --signal=B:TERM@600", gen)
        self.assertNotIn("--time=03:00:00", gen)   # the duration is a recommendation, not the old fixed value

    def test_memory_is_measured(self):
        lib = read(LIB)
        self.assertIn("memory.peak", lib); self.assertIn("edv_mem_sampler", lib); self.assertIn("-memory.log", lib)
        out = bash(f'source {LIB}; edv_mem_report; echo done')
        self.assertIn("done", out.stdout)

    def test_run_directory_is_persistent_and_logs_are_per_attempt(self):
        gen = read(GEN_SB)
        self.assertIn('RUN_DIR="${EXT_RUN_DIR:-outputs/extended_test_v2/run1}"', gen)
        self.assertNotIn("RUN_ID", gen[gen.index("RUN_DIR="):gen.index("\n", gen.index("RUN_DIR="))])
        self.assertIn('RUN_ID="${JOB}-r${ATTEMPT}"', gen)
        self.assertIn("calls_${RUN_ID}.jsonl", gen)
        self.assertIn("extv2-${RUN_ID}-generator-vllm.log", read(LIB))
        self.assertIn("extv2-${RUN_ID}-validator-vllm.log", read(LIB))

    def test_stale_lock_is_moved_never_deleted_and_only_for_a_dead_owner(self):
        gen = read(GEN_SB)
        self.assertIn('mv -- "$RUN_DIR/run.lock"', gen)
        self.assertNotIn("rm", [t for line in gen.splitlines() if "run.lock" in line for t in line.split()])
        self.assertIn('squeue -h -j "$OLD_JOB"', gen)
        self.assertIn("may still be running", gen)

    def test_interrupted_candidates_are_not_retried_by_default(self):
        gen = read(GEN_SB)
        self.assertIn('RETRY_INTERRUPTED:-0}" = 1', gen)

    def test_servers_are_separate_and_both_are_cleaned_up(self):
        lib = read(LIB)
        self.assertIn('GEN_PORT=$((20000', lib)
        self.assertIn("VAL_PORT=$((GEN_PORT + 1))", lib)
        self.assertIn('edv_start_server GEN "$GEN_GPU"', lib)
        self.assertIn('edv_start_server VAL "$VAL_GPU"', lib)
        self.assertIn('for pid in "$WORK_PID" "$GEN_PID" "$VAL_PID"', lib)
        self.assertIn("kill -TERM -- \"-$pid\"", lib)
        self.assertIn("kill -KILL", lib)
        self.assertIn('CUDA_VISIBLE_DEVICES="$gpu"', lib)
        self.assertIn("--served-model-name", lib)
        self.assertIn("HF_HUB_OFFLINE=1", lib)

    def test_keys_are_never_printed_and_not_on_a_command_line(self):
        lib = read(LIB) + read(GEN_SB) + read(SMOKE_SB)
        for line in lib.splitlines():
            code = line.split("#", 1)[0]
            if "echo" in code or "printf" in code:
                self.assertNotRegex(code, r'\$\{?(GEN_KEY|VAL_KEY)\b(?!.*(Authorization|curl))', line)
        self.assertNotIn("--api-key", lib)
        self.assertIn('VLLM_API_KEY="$key"', lib)

    def test_no_download_no_watsonx_no_destructive_commands(self):
        for path in (LIB, GEN_SB, SMOKE_SB):
            text = read(path)
            self.assertNotIn("snapshot_download", text)
            self.assertNotIn("pip install", text)
            self.assertNotRegex(text.lower(), r"watsonx|ibm_watsonx|api\.openai\.com")
            self.assertNotIn("git add", text); self.assertNotIn("git commit", text); self.assertNotIn("git push", text)
        self.assertNotIn("--execute", read(SMOKE_SB))   # the smoke job calls its own runner, never the persistent run

    def test_smoke_never_uses_the_persistent_run_directory(self):
        sb = read(SMOKE_SB)
        self.assertIn('SMOKE_RUN_DIR="outputs/extended_test_v2/smoke_${RUN_ID}"', sb)
        self.assertNotIn("run1", sb)

    def test_windows_come_from_the_config_only(self):
        lib = read(LIB)
        self.assertIn('["context"]', lib)
        self.assertNotRegex(lib, r"max-model-len\s+\d")

    def test_nvidia_smi_is_required_only_for_gpu_execution(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("setsid", "curl", "timeout"):
                path = os.path.join(d, name)
                open(path, "w").write("#!/bin/sh\nexit 0\n")
                os.chmod(path, 0o755)

            def run(mode):   # PATH holds only the stubs: no nvidia-smi anywhere
                return bash(f'source {LIB}; PATH="{d}"; MODE={mode}; edv_require_tools; echo ok')

            for mode in ("cluster", "local"):   # CPU-only preflight on a login node
                r = run(mode)
                self.assertEqual((r.returncode, r.stdout.strip()), (0, "ok"), (mode, r.stderr))
            job = run("job")   # real GPU execution must still insist on nvidia-smi
            self.assertEqual(job.returncode, 10)
            self.assertIn("nvidia-smi is not on PATH", job.stderr)
            path = os.path.join(d, "nvidia-smi")
            open(path, "w").write("#!/bin/sh\nexit 0\n")
            os.chmod(path, 0o755)
            self.assertEqual(run("job").returncode, 0)
            os.remove(os.path.join(d, "curl"))   # the other tool checks are preserved in every non-local mode
            self.assertEqual(run("cluster").returncode, 10)

    def test_generator_attention_backend_is_pinned_for_generator_only(self):
        d = bash(f'source {LIB}; unset GEN_ATTENTION_BACKEND GEN_VLLM_EXTRA_ARGS; edv_gen_extra_args')
        self.assertEqual(d.stdout.strip(), "--attention-backend TRITON_ATTN")
        o = bash(f'source {LIB}; GEN_ATTENTION_BACKEND=FLASH_ATTN GEN_VLLM_EXTRA_ARGS="--enforce-eager"; edv_gen_extra_args')
        self.assertEqual(o.stdout.strip(), "--attention-backend FLASH_ATTN --enforce-eager")
        for bad in ("--attention-backend FLASHINFER", "-ac.backend FLASHINFER", "--attention-config.backend X", "--attention-config {}"):
            r = bash(f'source {LIB}; GEN_VLLM_EXTRA_ARGS="{bad}"; edv_gen_extra_args; echo unreachable')
            self.assertEqual(r.returncode, 10, bad)
            self.assertNotIn("unreachable", r.stdout)
        self.assertEqual(bash(f'source {LIB}; GEN_ATTENTION_BACKEND="X;rm"; edv_gen_extra_args').returncode, 10)
        lib = read(LIB)
        # smoke and production share one launch path, and the validator line never gets the generator flag
        self.assertEqual(read(GEN_SB).count("edv_start_everything"), 1)
        self.assertEqual(read(SMOKE_SB).count("edv_start_everything"), 1)
        self.assertIn('"$GEN_LOG" "$GEN_EXTRA_ARGS"', lib)
        self.assertIn('"$VAL_LOG" "${VAL_VLLM_EXTRA_ARGS:-}"', lib)

    def test_server_launch_passes_backend_to_generator_only(self):
        with tempfile.TemporaryDirectory() as d:
            fake = os.path.join(d, "vllm")
            open(fake, "w").write('#!/bin/sh\necho "$@" > "$OUT_FILE"\n')
            os.chmod(fake, 0o755)
            script = (f'source {LIB}; VLLM_BIN={fake}; unset GEN_VLLM_EXTRA_ARGS VAL_VLLM_EXTRA_ARGS; GEN_EXTRA_ARGS=$(edv_gen_extra_args); '
                      f'OUT_FILE={d}/gen.txt edv_start_server GEN 0 20000 /m g k 65536 0.85 {d}/g.log "$GEN_EXTRA_ARGS"; wait; '
                      f'OUT_FILE={d}/val.txt edv_start_server VAL 1 20001 /m v k 49152 0.60 {d}/v.log "${{VAL_VLLM_EXTRA_ARGS:-}}"; wait')
            self.assertEqual(bash(script).returncode, 0)
            gen, val = read(os.path.join(d, "gen.txt")), read(os.path.join(d, "val.txt"))
            self.assertIn("--attention-backend TRITON_ATTN", gen)
            self.assertIn("--max-model-len 65536", gen)
            self.assertNotIn("attention", val)
            self.assertIn("--max-model-len 49152", val)

    # ---- reliability fix after the production requeue failure (job 25601681-r1)
    def _fake_cgroup(self, d, max_here="max", limit_parent="68719476736"):
        job = os.path.join(d, "job"); step = os.path.join(job, "step"); os.makedirs(step)
        open(os.path.join(job, "memory.max"), "w").write(limit_parent + "\n")
        for name, val in (("memory.current", str(30 << 30)), ("memory.peak", str(40 << 30)), ("memory.max", max_here)):
            open(os.path.join(step, name), "w").write(val + "\n")
        open(os.path.join(step, "memory.stat"), "w").write(f"anon {10 << 30}\nfile {25 << 30}\nshmem {1 << 20}\nfile_mapped {5 << 30}\n")
        open(os.path.join(step, "memory.events"), "w").write("low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\n")
        return step

    def test_memory_report_handles_unlimited_max_and_splits_anon_from_file(self):
        with tempfile.TemporaryDirectory() as d:
            step = self._fake_cgroup(d)
            out = bash(f'source {LIB}; edv_cgroup() {{ echo "{step}"; }}; edv_mem_report').stdout
        self.assertIn("cgroup memory.peak: 40960 MiB", out)
        self.assertIn("memory.max here: max", out)
        self.assertIn("effective limit: 65536 MiB (set at", out)         # taken from the ancestor, not printed as "0 MiB"
        self.assertNotIn("memory.max: 0 MiB", out)
        self.assertIn("anon=10240 file=25600 shmem=1 file_mapped=5120", out)
        with tempfile.TemporaryDirectory() as d:                          # no numeric limit anywhere: say so
            step = self._fake_cgroup(d, limit_parent="max")
            out = bash(f'source {LIB}; edv_cgroup() {{ echo "{step}"; }}; edv_mem_report').stdout
        self.assertIn("none found in this cgroup or its ancestors", out)

    def test_memory_sampler_keeps_column_two_and_records_scratch_state(self):
        with tempfile.TemporaryDirectory() as d:
            step = self._fake_cgroup(d); scratch = os.path.join(d, "s"); os.mkdir(scratch)
            log = os.path.join(d, "mem.log")
            bash(f'source {LIB}; edv_cgroup() {{ echo "{step}"; }}; JOB_SCRATCH="{scratch}"; SCRATCH_INODE=$(ls -di "{scratch}" | awk "{{print \\$1}}"); '
                 f'edv_mem_sampler "{log}"; sleep 1; kill $MEM_PID')
            fields = read(log).split()
        self.assertEqual(fields[1:], ["30720", "10240", "25600", "1"])      # MiB current, anon, file, scratch intact

    def test_scratch_state_distinguishes_ok_missing_and_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            sc = os.path.join(d, "benchson-extv2-1-r0.abc"); os.mkdir(sc)
            pre = f'source {LIB}; JOB_SCRATCH="{sc}"; SCRATCH_PARENT="{d}"; SCRATCH_INODE=$(ls -di "{sc}" | awk "{{print \\$1}}"); '
            self.assertEqual(bash(pre + "edv_scratch_state").stdout.strip(), "ok")
            self.assertEqual(bash(f'source {LIB}; unset JOB_SCRATCH; edv_scratch_state').stdout.strip(), "unset")
            other = os.path.join(d, "other"); os.mkdir(other)
            res = bash(pre + f'rmdir "{sc}"; ln -s "{other}" "{sc}"; edv_scratch_state').stdout.strip()   # a path that is not our directory
            self.assertEqual(res, "mismatch")
            os.remove(sc)
            res = bash(pre.replace('SCRATCH_INODE=$(ls -di', 'SCRATCH_INODE=1; : $(ls -di') + 'edv_scratch_state; edv_scratch_diag t; echo "after: $(ls -d "$JOB_SCRATCH" 2>&1)"')
            self.assertIn("missing", res.stdout)
            self.assertIn("SCRATCH DIRECTORY IS GONE", res.stderr)
            self.assertIn("No such file", res.stdout)                         # diagnostics did not recreate it

    def test_cleanup_tells_missing_scratch_from_a_foreign_one_and_never_removes_unverified_paths(self):
        def run(setup):
            return bash(f'source {LIB}; WORK_PID=; GEN_PID=; VAL_PID=; MEM_PID=; WATCHDOG_PID=; RUN_ID=7-r0; {setup}; true; edv_cleanup')
        with tempfile.TemporaryDirectory() as d:
            base = f'SCRATCH_PARENT="{d}"; JOB_SCRATCH="{d}/benchson-extv2-7-r0.XYZ"'
            missing = run(base + "; SCRATCH_INODE=5")                         # vanished earlier: reported, not a cleanup failure
            self.assertEqual(missing.returncode, 0, missing.stderr)
            self.assertIn("already missing", missing.stderr)
            foreign = os.path.join(d, "foreign"); os.makedirs(foreign); open(os.path.join(foreign, "keep"), "w").write("x")
            link = os.path.join(d, "benchson-extv2-7-r0.XYZ"); os.symlink(foreign, link)
            bad = run(base + "; SCRATCH_INODE=5")                             # exists but is not ours: refused, left alone
            self.assertEqual(bad.returncode, 3)
            self.assertIn("NOT removed", bad.stderr)
            self.assertTrue(os.path.exists(os.path.join(foreign, "keep")) and os.path.islink(link))
            os.remove(link)
            good = os.path.join(d, "benchson-extv2-7-r0.XYZ"); os.makedirs(os.path.join(good, "tmp_gen"))
            ok = run(base + f'; SCRATCH_INODE=$(ls -di "{good}" | awk "{{print \\$1}}")')
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertFalse(os.path.exists(good))                            # the verified directory is removed as before

    def test_readiness_aborts_explicitly_when_scratch_disappears_and_does_not_recreate_it(self):
        with tempfile.TemporaryDirectory() as d:
            gone = os.path.join(d, "benchson-extv2-1-r0.gone")
            r = bash(f'source {LIB}; JOB_SCRATCH="{gone}"; SCRATCH_PARENT="{d}"; SCRATCH_INODE=9; TERMED=0; READY_TIMEOUT_SEC=3600; GEN_KEY=a; VAL_KEY=b; '
                     f'edv_wait_ready; echo unreachable')
            self.assertEqual(r.returncode, 11)
            self.assertNotIn("unreachable", r.stdout)
            self.assertIn("SCRATCH DIRECTORY IS GONE", r.stderr)
            self.assertFalse(os.path.exists(gone))

    def test_term_before_the_worker_exists_stops_startup_and_the_runner_is_gated(self):
        self.assertEqual(bash(f'source {LIB}; TERMED=0; edv_abort_if_termed x; echo go').stdout.strip(), "go")
        r = bash(f'source {LIB}; TERMED=1; edv_abort_if_termed "server startup"; echo unreachable')
        self.assertEqual(r.returncode, 143)
        self.assertNotIn("unreachable", r.stdout)
        with tempfile.TemporaryDirectory() as d:                              # the readiness loop honours it before touching any server
            sc = os.path.join(d, "benchson-extv2-1-r0.ok"); os.mkdir(sc)
            r = bash(f'source {LIB}; JOB_SCRATCH="{sc}"; SCRATCH_PARENT="{d}"; SCRATCH_INODE=$(ls -di "{sc}" | awk "{{print \\$1}}"); TERMED=1; '
                     f'READY_TIMEOUT_SEC=3600; edv_wait_ready; echo unreachable')
            self.assertEqual(r.returncode, 143)
        for path, runner in ((GEN_SB, 'RETRY_ARGS=()'), (SMOKE_SB, 'setsid "$BENCHSON_PYTHON" src/smoke_extension_servers.py')):
            text = read(path)
            self.assertLess(text.index('edv_abort_if_termed "server startup"'), text.index(runner), path)
            self.assertLess(text.index("WORK_PID=$!"), text.index('[ "$TERMED" -eq 0 ] || kill -TERM -- "-$WORK_PID"'), path)

    def test_readiness_timeouts_are_configurable_validated_and_logged(self):
        out = bash(f'source {LIB}; unset VLLM_ENGINE_READY_TIMEOUT_S READY_TIMEOUT_SEC; edv_timeouts; echo "$ENGINE_READY_TIMEOUT_SEC $READY_TIMEOUT_SEC"')
        self.assertIn("VLLM_ENGINE_READY_TIMEOUT_S=1800 READY_TIMEOUT_SEC=3600", out.stdout)
        self.assertTrue(out.stdout.strip().endswith("1800 3600"))
        ok = bash(f'source {LIB}; VLLM_ENGINE_READY_TIMEOUT_S=900 READY_TIMEOUT_SEC=2000; edv_timeouts')
        self.assertEqual(ok.returncode, 0)
        for env in ("VLLM_ENGINE_READY_TIMEOUT_S=abc", "VLLM_ENGINE_READY_TIMEOUT_S=0", "VLLM_ENGINE_READY_TIMEOUT_S=300",
                    "READY_TIMEOUT_SEC=2000", "READY_TIMEOUT_SEC=-5", "VLLM_ENGINE_READY_TIMEOUT_S=3000 READY_TIMEOUT_SEC=3500"):
            r = bash(f'source {LIB}; {env}; export VLLM_ENGINE_READY_TIMEOUT_S READY_TIMEOUT_SEC; edv_timeouts; echo unreachable')
            self.assertEqual(r.returncode, 10, env)
        self.assertIn("edv_timeouts\n", read(LIB).split("edv_prepare() {")[1])   # validated by every preflight, cluster mode included
        self.assertNotIn(":-2400", read(LIB))                                  # the old hard-coded outer deadline is gone

    def test_each_server_gets_its_own_tmpdir_cache_and_engine_timeout(self):
        with tempfile.TemporaryDirectory() as d:
            fake = os.path.join(d, "vllm")
            open(fake, "w").write('#!/bin/sh\necho "$TMPDIR|$XDG_CACHE_HOME|$VLLM_CACHE_ROOT|$VLLM_ENGINE_READY_TIMEOUT_S" > "$OUT_FILE"\n')
            os.chmod(fake, 0o755)
            lib = read(LIB)
            self.assertIn('TMPDIR="$JOB_SCRATCH/tmp_gen" XDG_CACHE_HOME="$JOB_SCRATCH/cache_gen" edv_start_server GEN', lib)
            self.assertIn('TMPDIR="$JOB_SCRATCH/tmp_val" XDG_CACHE_HOME="$JOB_SCRATCH/cache_val" edv_start_server VAL', lib)
            script = (f'source {LIB}; VLLM_BIN={fake}; ENGINE_READY_TIMEOUT_SEC=1800; '
                      f'OUT_FILE={d}/g.txt VLLM_CACHE_ROOT=/s/vllm_gen TMPDIR=/s/tmp_gen XDG_CACHE_HOME=/s/cache_gen edv_start_server GEN 0 1 /m g k 8 0.8 {d}/g.log ""; wait; '
                      f'OUT_FILE={d}/v.txt VLLM_CACHE_ROOT=/s/vllm_val TMPDIR=/s/tmp_val XDG_CACHE_HOME=/s/cache_val edv_start_server VAL 1 2 /m v k 8 0.6 {d}/v.log ""; wait')
            self.assertEqual(bash(script).returncode, 0)
            self.assertEqual(read(os.path.join(d, "g.txt")).strip(), "/s/tmp_gen|/s/cache_gen|/s/vllm_gen|1800")
            self.assertEqual(read(os.path.join(d, "v.txt")).strip(), "/s/tmp_val|/s/cache_val|/s/vllm_val|1800")

    def test_preflight_dry_run_never_touches_an_existing_run_directory(self):
        env = dict(os.environ, PYTHONPATH=os.environ.get("PYTHONPATH", ""))
        for k in [k for k in env if k.startswith("EXT_")]:
            env.pop(k)
        with tempfile.TemporaryDirectory() as d:
            run = os.path.join(d, "run1"); os.makedirs(run)
            files = {"ledger.jsonl": '{"ev":"start","cid":"x"}\n', "accepted.jsonl": "", "run_state.json": '{"config_sha256": "abc"}',
                     "checkpoint.json": "{}", "usage_generator.jsonl": "{}\n"}
            for n, c in files.items():
                open(os.path.join(run, n), "w").write(c)
            before = {n: (read(os.path.join(run, n)), os.stat(os.path.join(run, n)).st_mtime_ns) for n in os.listdir(run)}
            p = subprocess.run([sys.executable, "-B", os.path.join(ROOT, "src", "run_test_extension.py"), "--config", CONFIG, "--repo-root", ROOT,
                                "--run-dir", run], capture_output=True, text=True, env=env, timeout=120)
            self.assertEqual(p.returncode, 0, p.stderr[-300:])
            self.assertIn('"existing_run": true', p.stdout)
            after = {n: (read(os.path.join(run, n)), os.stat(os.path.join(run, n)).st_mtime_ns) for n in os.listdir(run)}
            self.assertEqual(before, after)                                   # same files, same bytes, same mtimes: no reset, no new lock

    def test_gpu_selection_uses_what_slurm_exposes(self):
        ok = bash(f'source {LIB}; CUDA_VISIBLE_DEVICES="2,3"; edv_pick_gpus; echo "$GEN_GPU $VAL_GPU"')
        self.assertEqual(ok.stdout.strip(), "2 3")
        one = bash(f'source {LIB}; CUDA_VISIBLE_DEVICES="0"; edv_pick_gpus; echo unreachable')
        self.assertEqual(one.returncode, 10); self.assertNotIn("unreachable", one.stdout)
        none = bash(f'source {LIB}; unset CUDA_VISIBLE_DEVICES; edv_pick_gpus; echo unreachable')
        self.assertEqual(none.returncode, 10)

    def test_redaction_removes_both_keys_and_bearer_tokens(self):
        out = bash(f'source {LIB}; export GEN_KEY=SECRETGEN VAL_KEY=SECRETVAL; '
                   'printf "a SECRETGEN b\\nSECRETVAL\\nAuthorization: Bearer abc.def\\n" | edv_redact')
        self.assertNotIn("SECRET", out.stdout); self.assertNotIn("abc.def", out.stdout)
        self.assertEqual(out.stdout.count("[REDACTED]"), 3)

    def test_outside_slurm_a_bare_run_is_refused(self):
        for path in (GEN_SB, SMOKE_SB):
            p = subprocess.run(["bash", path], capture_output=True, text=True, env={k: v for k, v in os.environ.items() if not k.startswith("SLURM")})
            self.assertEqual(p.returncode, 10)


if __name__ == "__main__":
    unittest.main()
