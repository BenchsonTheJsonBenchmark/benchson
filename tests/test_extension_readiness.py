"""Readiness tests for the Benchson V2 extended test set: length strata, context guards, provider safety, failure handling
and the end-to-end CLI workflow. Offline only: synthetic schemas, mocked providers, no network, no paid call.

    python3 -m unittest tests.test_extension_readiness -v     (from the repo root; the e2e test needs pyarrow)
"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:                                           # the e2e test needs it, the rest does not
    pa = pq = None

import build_extension_manifests as bem
import freeze_test_extension as freeze
import run_test_extension as runner
from data_generation import extension_check as chk
from data_generation import extension_plan as plan
from data_generation import extension_pool as pool
from data_generation import extension_run as ext_run
from data_generation.anchor import schema_size_bytes, structure_hash
from data_generation.extension_run import ExtensionRun
from data_generation.published import encode_record, schema_hash
from llm.context_guard import ContextGuardProvider, is_context_overflow
from llm.mock.mock_provider import MockProvider, make_instance
from llm.recording_provider import CallBudget, CallBudgetExceeded, ProviderFailing, RecordingProvider
from llm.token_estimate import ConservativeTokenCounter
from llm.watsonx.watsonx_chat_provider import WatsonxChatProvider, classify_error

try:
    from tests.test_test_extension import Base, CountingMock, MINI, MINI_TOTAL, make_builder, mk_schema
except ImportError:
    from test_test_extension import Base, CountingMock, MINI, MINI_TOTAL, make_builder, mk_schema

LONG_FILL = "x" * 11000                                       # pushes a schema above the 10,240-byte long threshold


def mk_long(tag):
    return {**mk_schema(tag), "description": LONG_FILL}


def strata_manifest(short, long, flaky=()):
    """Candidates per tier: `short` / `long` = {tier: count}. Long ones are marked stratum=long with a long size."""
    cands, schemas = [], {}
    for tier in plan.TIER_ORDER:
        for stratum, counts, maker in (("short", short, mk_schema), ("long", long, mk_long)):
            for rank in range(counts.get(tier, 0)):
                tag = f"{tier}-{stratum[0]}{rank}"
                s = maker(tag)
                if tag in flaky:
                    s = {**s, "title": "FLAKY " + tag}
                cid = f"{tier}-{structure_hash(s)[:16]}"
                cands.append({"candidate_id": cid, "tier": tier, "stratum": stratum, "rank": rank, "role": "primary",
                              "source_kind": "jsb", "jsb_subset": tier if tier != "schemas" else "JsonSchemaStore",
                              "jsb_split": "train", "origin_id": f"o-{tag}", "file_sha256": None, "schema_hash": schema_hash(s),
                              "structure_hash": structure_hash(s), "member_hashes": [schema_hash(s)],
                              "size_bytes": schema_size_bytes(s), "also_in_tiers": [], "member_origins": []})
                schemas[cid] = s
    return {"candidates": cands, "jsb_dataset": "test/jsb", "jsb_revision": "0" * 40}, schemas


LONG_TARGET = {"Github_hard": 1, "Kubernetes": 1}


class StrataPlanTests(unittest.TestCase):
    def test_long_targets_scale_historical_rates_to_the_goal_share(self):
        total = {"Github_easy": 42, "Github_medium": 76, "Github_hard": 128, "Glaiveai2K": 43, "Kubernetes": 113, "Snowplow": 21, "schemas": 56}
        long_ = {"Github_hard": 9, "Kubernetes": 39, "schemas": 7}
        target, details = plan.long_targets(total, long_)
        self.assertEqual(sum(target.values()), 70)                       # 10% of 700
        self.assertEqual({t: n for t, n in target.items() if n}, {t: target[t] for t in ("Github_hard", "Kubernetes", "schemas")})
        self.assertTrue(all(target[t] <= plan.TARGET_PER_FAMILY[t] for t in plan.TIER_ORDER))
        again, _ = plan.long_targets(total, long_)
        self.assertEqual(target, again)                                  # deterministic

    def test_quota_table_splits_new_rows_into_strata_and_rejects_impossible_targets(self):
        rows = {f: [{"name": "a", "source": "jsonschemabench", "subset": "Github_hard", "schema": mk_long("a")}] for f in plan.FAMILIES}
        retained = {f: [(0, rows[f][0], None)] for f in plan.FAMILIES}
        size = lambda r: schema_size_bytes(r["schema"])
        table = plan.quota_table(retained, MINI, MINI_TOTAL, size_fn=size, long_target={**{t: 0 for t in plan.TIER_ORDER}, "Github_hard": 2})
        e = table["create"]["Github_hard"]
        self.assertEqual((e["retained_long"], e["new_long_needed"], e["new_short_needed"]), (1, 1, 0))
        with self.assertRaises(ValueError):
            plan.quota_table(retained, MINI, MINI_TOTAL, size_fn=size, long_target={t: 0 for t in plan.TIER_ORDER})

    def test_budget_has_separate_strata(self):
        table = {f: {t: {"new_needed": 10, "new_long_needed": 4, "new_short_needed": 6} for t in plan.TIER_ORDER} for f in plan.FAMILIES}
        b = plan.candidate_budget(table, 0.6, 0.4, 1.1, 5, 0.5, 0.3)
        self.assertEqual(b["Github_hard"]["strata"]["long"]["primary"], 8)
        self.assertEqual(b["Github_hard"]["strata"]["short"]["fallback_reserve"], 5)
        self.assertEqual(b["Github_hard"]["strata"]["long"]["fallback_reserve"], 0)

    def test_oversize_schemas_leave_the_generation_pool_but_stay_external(self):
        big = {**mk_schema("big"), "description": "y" * 30000}
        rows = [{"kind": "jsb", "subset": "Github_easy", "split": "train", "unique_id": "big", "schema": big},
                {"kind": "jsb", "subset": "Github_easy", "split": "train", "unique_id": "ok", "schema": mk_schema("ok")}]
        budget = {t: {"primary": 1, "reserve": 0, "fallback_reserve": 0, "total": 1, "max_family_need": 1} for t in plan.TIER_ORDER}
        gen, _, ext, report = pool.build_manifests(rows, set(), set(), budget, seed=1, max_bytes=25600)
        self.assertEqual([c["origin_id"] for c in gen["candidates"]], ["ok"])
        self.assertIn("big", {e["origin_id"] for e in ext["entries"]})
        self.assertEqual(report["over_generation_cap_classes_by_tier"]["Github_easy"], 1)


class StrataRunTests(Base):
    def run_strata(self, short, long, name="run", flaky=(), long_target=LONG_TARGET, **kw):
        manifest, schemas = strata_manifest(short, long, flaky)
        run, llm = self.make_run(manifest, schemas, name=name, long_target=long_target, **kw)
        return run, llm, manifest, schemas

    def accepted_strata(self, run_name, manifest):
        stratum = {c["candidate_id"]: c["stratum"] for c in manifest["candidates"]}
        with open(os.path.join(self.run_dir(run_name), "accepted.jsonl")) as fh:
            rows = [json.loads(l) for l in fh]
        out = {}
        for r in rows:
            out.setdefault((r["family"], r["tier"], stratum[r["candidate_id"]]), 0)
            out[(r["family"], r["tier"], stratum[r["candidate_id"]])] += 1
        return out

    def test_long_slots_are_filled_by_long_candidates_only(self):
        short = {t: MINI[t] + 3 for t in plan.TIER_ORDER}
        run, _, manifest, _ = self.run_strata(short, {"Github_hard": 3, "Kubernetes": 3})
        s = self.execute(run)
        self.assertEqual(s["status"], "complete")
        self.assertEqual(s["per_family_total"], {f: MINI_TOTAL for f in plan.FAMILIES})
        acc = self.accepted_strata("run", manifest)
        for f in plan.FAMILIES:
            self.assertEqual(acc[(f, "Github_hard", "long")], 1)
            self.assertEqual(acc[(f, "Github_hard", "short")], MINI["Github_hard"] - 1)
            self.assertEqual(acc[(f, "Kubernetes", "long")], 1)
            self.assertNotIn((f, "Kubernetes", "short"), acc)
            self.assertEqual(s["long_coverage"][f]["long_rows_by_tier"]["Github_hard"], 1)

    def test_long_shortfall_is_released_to_short_slots_and_the_total_stays_exact(self):
        short = {t: MINI[t] + 3 for t in plan.TIER_ORDER}
        run, _, manifest, _ = self.run_strata(short, {"Github_hard": 1}, long_target={"Github_hard": 2})
        s = self.execute(run)
        self.assertEqual(s["status"], "complete")
        self.assertEqual(s["per_family_total"], {f: MINI_TOTAL for f in plan.FAMILIES})
        self.assertEqual({(e["family"], e["tier"], e["from"], e["to"]) for e in s["long_releases"]},
                         {(f, "Github_hard", 2, 1) for f in plan.FAMILIES})
        run2, llm2 = self.make_run(manifest, run.schemas, name="run", long_target={"Github_hard": 2})      # resume: release is replayed
        self.assertEqual(run2.long_target["create"]["Github_hard"], 1)
        self.execute(run2)
        self.assertEqual(llm2.calls, [])

    def test_asymmetric_acceptance_still_fills_every_family_exactly(self):
        flaky = {f"{t}-s{i}" for t in plan.TIER_ORDER for i in (0, 1)}      # Create fails on the first two short candidates of every tier
        short = {t: MINI[t] + 5 for t in plan.TIER_ORDER}
        run, _, _, _ = self.run_strata(short, {"Github_hard": 3, "Kubernetes": 3}, flaky=flaky)
        s = self.execute(run)
        self.assertEqual(s["status"], "complete")
        self.assertEqual(s["per_family_total"], {f: MINI_TOTAL for f in plan.FAMILIES})
        create_rejected = sum(n for tier in s["rejection_stats"].values() for n in tier.get("create", {}).values())
        fix_rejected = sum(n for tier in s["rejection_stats"].values() for n in tier.get("fix", {}).values())
        self.assertGreater(create_rejected, fix_rejected)

    def test_reserve_exhaustion_is_incomplete_and_cannot_be_assembled(self):
        flaky = {f"{t}-s{i}" for t in plan.TIER_ORDER for i in range(6)}
        short = {t: MINI[t] + 1 for t in plan.TIER_ORDER}                   # too few spare candidates for a failing Create family
        run, _, _, _ = self.run_strata(short, {}, flaky=flaky, long_target=None, max_fallback_per_family_tier=0)
        s = self.execute(run)
        self.assertEqual(s["status"], "incomplete")
        self.assertLess(s["per_family_total"]["create"], MINI_TOTAL)
        with self.assertRaises(ValueError):
            chk.assemble(self.run_dir("run"), {"rule": "r", "excluded": [], "retained": {f: [] for f in plan.FAMILIES}},
                         self.tmp.name, os.path.join(self.tmp.name, "out"))

    def test_provider_failure_stops_cleanly_and_resume_never_resends_finished_work(self):
        short = {t: MINI[t] + 4 for t in plan.TIER_ORDER}

        class Failing(CountingMock):
            def _generate(self, messages, parameters=None):
                if len(self.calls) >= 25:
                    raise ProviderFailing("simulated: 3 calls in a row failed")
                return super()._generate(messages, parameters)

        manifest, schemas = strata_manifest(short, {})
        bad = Failing()
        run, _ = self.make_run(manifest, schemas, llm=bad)
        with self.assertRaises(ProviderFailing), contextlib.redirect_stdout(io.StringIO()):
            run.run()
        self.assertFalse(os.path.exists(os.path.join(self.run_dir(), "run.lock")))      # lock released
        with open(os.path.join(self.run_dir(), "checkpoint.json")) as fh:
            self.assertEqual(json.load(fh)["status"], "stopped_by_provider_or_budget")
        run2, good = self.make_run(manifest, schemas)
        s = self.execute(run2)
        self.assertEqual(s["status"], "complete")
        with open(os.path.join(self.run_dir(), "ledger.jsonl")) as fh:
            starts = [json.loads(l)["cid"] for l in fh if '"ev": "start"' in l]
        self.assertEqual(len(starts), len(set(starts)))                                  # no candidate started twice

    def test_call_budget_stops_the_run_and_resume_continues(self):
        short = {t: MINI[t] + 3 for t in plan.TIER_ORDER}
        manifest, schemas = strata_manifest(short, {})
        budget = CallBudget(7)
        llm = RecordingProvider(CountingMock(), os.devnull, "builder", budget)
        run, _ = self.make_run(manifest, schemas, llm=llm)
        with self.assertRaises(CallBudgetExceeded), contextlib.redirect_stdout(io.StringIO()):
            run.run()
        self.assertEqual(budget.used, 7)
        run2, _ = self.make_run(manifest, schemas)
        self.assertEqual(self.execute(run2)["status"], "complete")

    def test_first_interrupt_finishes_work_in_flight_and_starts_nothing_new(self):
        short = {t: MINI[t] + 3 for t in plan.TIER_ORDER}
        manifest, schemas = strata_manifest(short, {})
        run, _ = self.make_run(manifest, schemas, concurrency=2)
        real_wait, state = ext_run.concurrent.futures.wait, {"n": 0}

        def fake_wait(*a, **k):
            state["n"] += 1
            if state["n"] == 2:
                raise KeyboardInterrupt()
            return real_wait(*a, **k)

        with mock.patch.object(ext_run.concurrent.futures, "wait", fake_wait):
            s = self.execute(run)
        self.assertEqual(s["status"], "incomplete")
        with open(os.path.join(self.run_dir(), "ledger.jsonl")) as fh:
            events = [json.loads(l) for l in fh]
        self.assertTrue(any(e["ev"] == "stop_requested" for e in events))
        self.assertEqual(sum(e["ev"] == "start" for e in events), sum(e["ev"] == "finish" for e in events))   # nothing half-done
        self.assertEqual(s["interrupted_candidates_not_retried"], [])


class FakeChat:
    """A stand-in for ChatWatsonx: scripted answers or errors, no network."""

    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def invoke(self, messages, **params):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class Reply:
    def __init__(self, content="ok", finish="stop", prompt=11, completion=7):
        self.content = content
        self.response_metadata = {"finish_reason": finish, "token_usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                                                                            "total_tokens": prompt + completion}}


class HttpError(Exception):
    def __init__(self, status, text="boom"):
        super().__init__(f"HTTP {status}: {text}")
        self.status_code = status


SECRET = "SENTINEL-SECRET-API-KEY-0123"


class ProviderSafetyTests(unittest.TestCase):
    def make(self, script, tmp=None, **kw):
        chat = FakeChat(script)
        usage = os.path.join(tmp, "usage.jsonl") if tmp else None
        p = WatsonxChatProvider(SECRET, "project-id", "openai/gpt-oss-120b", {"max_tokens": 100}, usage_log=usage,
                                client_factory=lambda: chat, sleep=lambda s: None, **kw)
        return p, chat

    def test_unsupported_parameter_names_are_rejected_instead_of_ignored(self):
        with self.assertRaises(ValueError):
            WatsonxChatProvider(SECRET, "p", "m", {"max_new_tokens": 10})

    def test_rate_limit_is_retried_a_bounded_number_of_times(self):
        p, chat = self.make([HttpError(429), HttpError(429), Reply("fine")])
        self.assertEqual(p.generate([{"role": "user", "content": "hi"}])[0], "fine")
        self.assertEqual((chat.calls, p.stats["retries"], p.stats["rate_limited"]), (3, 2, 2))
        p, chat = self.make([HttpError(429)] * 10, max_attempts=3)
        with self.assertRaises(HttpError):
            p.generate([{"role": "user", "content": "hi"}])
        self.assertEqual(chat.calls, 3)                                   # bounded

    def test_authentication_error_stops_at_once_without_retry_and_without_leaking_the_key(self):
        p, chat = self.make([HttpError(401, f"bad key {SECRET}"), Reply()])
        with self.assertRaises(ProviderFailing) as ctx:
            p.generate([{"role": "user", "content": "hi"}])
        self.assertEqual(chat.calls, 1)
        self.assertNotIn(SECRET, str(ctx.exception))
        self.assertNotIn(SECRET, repr(p))
        self.assertEqual(classify_error(HttpError(403)), "auth")
        self.assertEqual(classify_error(HttpError(500)), "retry")
        self.assertEqual(classify_error(ValueError("x")), "fail")

    def test_usage_log_has_tokens_and_finish_reason_but_no_prompts_or_credentials(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, _ = self.make([Reply("a", "stop", 100, 20), Reply("b", "length", 120, 400)], tmp)
            for _ in range(2):
                p.generate([{"role": "user", "content": "PRIVATE PROMPT TEXT"}])
            text = open(os.path.join(tmp, "usage.jsonl")).read()
            rows = [json.loads(l) for l in text.splitlines()]
        self.assertEqual([r["finish_reason"] for r in rows], ["stop", "length"])
        self.assertEqual((p.stats["prompt_tokens"], p.stats["completion_tokens"], p.stats["truncated_answers"]), (220, 420, 1))
        self.assertNotIn(SECRET, text)
        self.assertNotIn("PRIVATE PROMPT TEXT", text)

    def test_conservative_counter_is_an_upper_bound(self):
        counter = ConservativeTokenCounter()
        text = json.dumps(mk_schema("x"), indent=2)
        n, _ = counter.count_prompt_tokens([{"role": "user", "content": text}])
        self.assertGreaterEqual(n, len(text) / 4)                       # real JSON text needs about 1 token per 3-4 bytes
        n_uni, _ = counter.count_prompt_tokens([{"role": "user", "content": "é" * 100}])
        self.assertGreaterEqual(n_uni, 200)                              # a non-ASCII character is at least its UTF-8 bytes

    def test_guard_refuses_an_oversized_request_without_calling_the_model_and_windows_are_per_role(self):
        mock_llm = CountingMock()
        guard = ContextGuardProvider(mock_llm, ConservativeTokenCounter(), 2500, 500)
        with self.assertRaises(Exception) as ctx:
            guard.generate([{"role": "user", "content": "x" * 12000}])
        self.assertTrue(is_context_overflow(ctx.exception))
        self.assertEqual(mock_llm.calls, [])
        guard.generate([{"role": "user", "content": "short"}])
        self.assertEqual(len(mock_llm.calls), 1)
        config = {"llm_provider": {"module": __name__, "class": "E2EMock", "params": {"model_params": {"max_tokens": 1000}}},
                  "validator_provider": {"module": __name__, "class": "E2EMock", "params": {"model_params": {"max_tokens": 500}}},
                  "context": {"generator": {"max_model_len": 131072, "counter": "estimate"},
                              "validator": {"max_model_len": 4096, "counter": "estimate"}}}
        args = type("A", (), {"max_llm_calls": 5, "record_calls": None})()
        with tempfile.TemporaryDirectory() as tmp:
            llm, validator, bare = runner.build_providers(config, tmp, args)
        self.assertEqual((llm.max_model_len, validator.max_model_len), (131072, 4096))
        self.assertEqual((llm.max_tokens, validator.max_tokens), (1000, 500))
        del config["context"]["validator"]
        with self.assertRaises(SystemExit), tempfile.TemporaryDirectory() as tmp:
            runner.build_providers(config, tmp, args)

    def test_oversized_long_schema_is_recorded_as_context_overflow_and_never_sent(self):
        manifest, schemas = strata_manifest({t: MINI[t] + 2 for t in plan.TIER_ORDER}, {"Github_hard": 3, "Kubernetes": 3})
        llm = CountingMock()
        guarded = ContextGuardProvider(llm, ConservativeTokenCounter(), 6000, 500)       # a long schema's prompt cannot fit
        with tempfile.TemporaryDirectory() as tmp:
            builder = make_builder()
            run = ExtensionRun(os.path.join(tmp, "run"), manifest, schemas, {f: [] for f in plan.FAMILIES}, builder, guarded,
                               builder.gates_by_split["test"], target=MINI, total_per_family=MINI_TOTAL, long_target=LONG_TARGET,
                               provenance={})
            with contextlib.redirect_stdout(io.StringIO()):
                s = run.run()
        stages = {st for tier in s["rejection_stats"].values() for fam in tier.values() for st in fam}
        self.assertIn("context_overflow", stages)
        self.assertFalse(any(LONG_FILL in c for c in llm.calls))


class E2EMock(MockProvider):
    """Config-built mock for the CLI test: accepts the model_params key that real providers take."""

    def __init__(self, model_params=None, **kw):
        super().__init__(**kw)
        self.model_params = model_params


E2E_TARGET = {"Github_easy": 1, "Github_medium": 2, "Github_hard": 2, "Glaiveai2K": 1, "Kubernetes": 2, "Snowplow": 1, "schemas": 2}
SUBSET_OF = {"Github_easy": "Github_easy", "Github_medium": "Github_medium", "Github_hard": "Github_hard", "Glaiveai2K": "Glaiveai2K",
             "Kubernetes": "Kubernetes", "Snowplow": "Snowplow", "schemas": "JsonSchemaStore"}


def original_record(family, schema, tier, name):
    ref = make_instance(schema)
    bad = {k: v for k, v in ref.items() if k != "id"}
    mod = {**ref, "count": 7}
    base = {"name": name, "source": "schemas" if tier == "schemas" else "jsonschemabench", "subset": None if tier == "schemas" else tier}
    return {"create": {**base, "schema": schema, "description": json.dumps(ref), "reference_json": ref},
            "fix": {**base, "schema": schema, "erroneous_json": bad, "valid_json": ref, "description": "d"},
            "modify": {**base, "schema": schema, "data": ref, "instructions": "set count to 7", "ground_truth": mod,
                       "modification": {"operations": [{"op": "set", "path": ["count"]}]}}}[family]


@unittest.skipUnless(pq is not None, "pyarrow is required to write the synthetic JSONSchemaBench files")
class EndToEndCliTests(unittest.TestCase):
    """Manifests -> generation -> interrupt/resume -> assemble -> validate -> checksums, all through the real CLIs."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = cls.tmp.name
        cls.build_fixture()
        cls.run_cli(bem.main, cls.build_args())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def run_cli(cls, fn, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = fn(argv)
        return code, out.getvalue()

    @classmethod
    def build_fixture(cls):
        root = cls.root
        release = os.path.join(root, "release", "scale-only-7k")
        originals = {"Github_easy": mk_schema("orig-easy"), "Github_hard": mk_long("orig-hard"), "Kubernetes": mk_long("orig-k8s"),
                     "schemas": mk_schema("orig-schemas"), "Github_medium": mk_schema("orig-overlap")}
        overlap = originals["Github_medium"]
        for f in plan.FAMILIES:
            os.makedirs(os.path.join(release, f))
            with open(os.path.join(release, f, "test.jsonl"), "w") as fh:
                for tier, s in originals.items():
                    fh.write(json.dumps(encode_record(original_record(f, s, tier, f"orig-{tier}"))) + "\n")
            with open(os.path.join(release, f, "train.jsonl"), "w") as fh:          # the overlap original is also a training schema
                fh.write(json.dumps({"schema": json.dumps(overlap)}) + "\n")
        jsb = os.path.join(root, "jsb")
        sums = []
        for tier, subset in SUBSET_OF.items():
            os.makedirs(os.path.join(jsb, subset), exist_ok=True)
            for split, n_short, n_long in (("train", 14, 8 if tier in ("Github_hard", "Kubernetes", "schemas") else 0),
                                           ("val", 2, 0), ("test", 2, 0)):
                schemas = [mk_schema(f"{subset}-{split}-s{i}") for i in range(n_short)] + [mk_long(f"{subset}-{split}-l{i}") for i in range(n_long)]
                path = os.path.join(jsb, subset, f"{split}-00000-of-00001.parquet")
                pq.write_table(pa.table({"unique_id": [f"{subset}-{split}-{i}" for i in range(len(schemas))],
                                         "json_schema": [json.dumps(s) for s in schemas]}), path)
                sums.append((hashlib.sha256(open(path, "rb").read()).hexdigest(), f"{subset}/{split}-00000-of-00001.parquet"))
        with open(os.path.join(jsb, f"SHA256SUMS_jsb_{bem.JSB_REVISION[:7]}.txt"), "w") as fh:
            fh.writelines(f"{d}  {rel}\n" for d, rel in sums)
        cls.config_path = os.path.join(root, "config.json")
        provider = {"module": __name__, "class": "E2EMock", "params": {"model_params": {"max_tokens": 1000}}}
        cfg = {"llm_provider": provider, "validator_provider": provider,
               "context": {"generator": {"max_model_len": 131072, "counter": "estimate"},
                           "validator": {"max_model_len": 131072, "counter": "estimate"}},
               "generation": {"standard_ratio": 1.0, "complex_ratio": 0.0, "standard_modify_strategy": "original"},
               "validation": {"test": {"round_trip": False}},          # the offline mock cannot play the Qwen round-trip validator
               "release_dir": "release/scale-only-7k", "frozen_dir": "frozen", "run_dir": "run_main", "concurrency": 1, "seed": 0}
        with open(cls.config_path, "w") as fh:
            json.dump(cfg, fh)

    @classmethod
    def build_args(cls):
        return ["--repo-root", cls.root, "--jsb-dir", "jsb", "--release-dir", "release/scale-only-7k", "--out-dir", "frozen",
                "--target-json", json.dumps(E2E_TARGET), "--long-share", "0.3"]

    def run_args(self, run_dir, *extra, config=None):
        return ["--config", config or self.config_path, "--repo-root", self.root, "--run-dir", os.path.join(self.root, run_dir), *extra]

    def calls_in(self, path):
        return sum(1 for _ in open(path)) if os.path.exists(path) else 0

    def accepted_ids(self, run_dir):
        with open(os.path.join(self.root, run_dir, "accepted.jsonl")) as fh:
            return sorted(json.loads(l)["example_id"] for l in fh)

    def test_workflow_from_manifests_to_a_validated_frozen_dataset(self):
        root = self.root
        # 1. manifests: deterministic (a rerun is byte-identical), frozen design recorded, strata present
        code, _ = self.run_cli(bem.main, self.build_args())
        self.assertEqual(code if code is not None else 0, 0)
        retained_doc = json.load(open(os.path.join(root, "frozen", "retained_originals.json")))
        self.assertEqual(retained_doc["target_per_family"], E2E_TARGET)
        self.assertEqual(len(retained_doc["excluded"]), 3)                  # the overlap original, once per family
        gen = json.load(open(os.path.join(root, "frozen", "generation_candidates.json")))
        self.assertTrue(any(c["stratum"] == "long" for c in gen["candidates"]))
        # 2. dry run sends nothing; a paid run needs a hard call cap
        log0 = os.path.join(root, "calls_dry.jsonl")
        code, out = self.run_cli(runner.main, self.run_args("run_dry", "--record-calls", log0))
        self.assertEqual(code, 0)
        self.assertEqual(self.calls_in(log0), 0)
        with self.assertRaises(SystemExit):
            self.run_cli(runner.main, self.run_args("run_nocap", "--execute"))
        # 3. uninterrupted baseline
        full_log = os.path.join(root, "calls_full.jsonl")
        code, _ = self.run_cli(runner.main, self.run_args("run_full", "--execute", "--max-llm-calls", "100000", "--record-calls", full_log))
        self.assertEqual(code, 0)
        # 4. a clean stop part-way, then resume: same rows, same total calls, no candidate sent twice
        log1, log2 = os.path.join(root, "calls_1.jsonl"), os.path.join(root, "calls_2.jsonl")
        code, _ = self.run_cli(runner.main, self.run_args("run_split", "--execute", "--max-llm-calls", "100000", "--record-calls", log1,
                                                          "--stop-after-candidates", "3"))
        self.assertEqual(code, 2)                                           # incomplete is not success
        with self.assertRaises(ValueError):                                  # an incomplete run cannot be assembled
            chk.assemble(os.path.join(root, "run_split"), retained_doc, os.path.join(root, "release", "scale-only-7k"),
                         os.path.join(root, "never_built"))
        code, _ = self.run_cli(runner.main, self.run_args("run_split", "--execute", "--max-llm-calls", "100000", "--record-calls", log2))
        self.assertEqual(code, 0)
        self.assertEqual(self.calls_in(log1) + self.calls_in(log2), self.calls_in(full_log))
        self.assertEqual(self.accepted_ids("run_split"), self.accepted_ids("run_full"))
        self.assertEqual(len(self.accepted_ids("run_split")), len(set(self.accepted_ids("run_split"))))
        # 5. a changed config or manifest is refused on resume
        changed = os.path.join(root, "config_changed.json")
        with open(self.config_path) as src, open(changed, "w") as dst:
            dst.write(src.read() + "\n")
        with self.assertRaises(SystemExit):
            self.run_cli(runner.main, self.run_args("run_split", "--execute", "--max-llm-calls", "10", config=changed))
        # 6. assemble + validate through the CLIs, then the final checksums
        out_dir = os.path.join(root, "dataset")
        code, _ = self.run_cli(freeze.main, ["assemble", "--repo-root", root, "--frozen-dir", "frozen", "--run-dir", os.path.join(root, "run_full"), "--out-dir", out_dir])
        self.assertEqual(code, 0)
        code, text = self.run_cli(freeze.main, ["validate", "--repo-root", root, "--frozen-dir", "frozen", "--dataset-dir", out_dir])
        self.assertEqual(code, 0, text)
        manifest = json.load(open(os.path.join(out_dir, "manifest.json")))
        self.assertEqual(manifest["per_family"], {f: sum(E2E_TARGET.values()) for f in plan.FAMILIES})
        self.assertEqual(manifest["n_original"], 12)                        # 4 retained originals in each family
        with open(os.path.join(out_dir, "SHA256SUMS.txt")) as fh:
            for line in fh:
                digest, name = line.rstrip("\n").split("  ", 1)
                self.assertEqual(hashlib.sha256(open(os.path.join(out_dir, name), "rb").read()).hexdigest(), digest)
        # historical rows are byte-identical to the release lines
        release_lines = open(os.path.join(root, "release", "scale-only-7k", "fix", "test.jsonl"), "rb").read().split(b"\n")
        new_lines = open(os.path.join(out_dir, "fix", "test.jsonl"), "rb").read().split(b"\n")
        self.assertEqual(new_lines[:4], [release_lines[i] for i in (0, 1, 2, 3)])
        # 7. tampering with a historical row is detected
        shutil.copytree(out_dir, os.path.join(root, "dataset_tampered"))
        path = os.path.join(root, "dataset_tampered", "fix", "test.jsonl")
        data = open(path, "rb").read().replace(b"orig-Github_easy", b"orig-Github_EASY", 1)
        open(path, "wb").write(data)
        code, _ = self.run_cli(freeze.main, ["validate", "--repo-root", root, "--frozen-dir", "frozen", "--dataset-dir", os.path.join(root, "dataset_tampered")])
        self.assertEqual(code, 1)

    def test_a_crash_between_the_provider_answer_and_the_ledger_is_never_retried_blindly(self):
        """The limit of 'no repeated paid call': a candidate whose result was lost in a crash is NOT re-sent by default
        (its answer, paid for, is gone); `--retry-interrupted` re-sends it and may therefore pay twice."""
        root, log = self.root, os.path.join(self.root, "calls_crash.jsonl")
        original = ExtensionRun._complete
        state = {"n": 0}

        def crashing(self_, *a, **k):
            state["n"] += 1
            if state["n"] == 2:
                raise SystemExit("simulated crash")
            return original(self_, *a, **k)

        with mock.patch.object(ExtensionRun, "_complete", crashing):
            with self.assertRaises(SystemExit):
                self.run_cli(runner.main, self.run_args("run_crash", "--execute", "--max-llm-calls", "100000", "--record-calls", log))
        with open(os.path.join(root, "run_crash", "ledger.jsonl")) as fh:
            events = [json.loads(l) for l in fh]
        starts = [e["cid"] for e in events if e["ev"] == "start"]
        finishes = {e["cid"] for e in events if e["ev"] == "finish"}
        lost = [c for c in starts if c not in finishes]
        self.assertEqual(len(lost), 1)
        code, _ = self.run_cli(runner.main, self.run_args("run_crash", "--execute", "--max-llm-calls", "100000",
                                                          "--record-calls", os.path.join(root, "calls_crash2.jsonl")))
        with open(os.path.join(root, "run_crash", "ledger.jsonl")) as fh:
            starts2 = [json.loads(l)["cid"] for l in fh if '"ev": "start"' in l]
        self.assertEqual(starts2.count(lost[0]), 1)                          # the lost candidate was not sent again
        ids = self.accepted_ids("run_crash")
        self.assertEqual(len(ids), len(set(ids)))                            # and no duplicate row exists

    def test_dry_run_prints_names_only_and_never_a_secret(self):
        with mock.patch.dict(os.environ, {"WATSONX_API_KEY": SECRET}):
            cfg = json.load(open(self.config_path))
            cfg["llm_provider"]["params"]["api_key"] = "${WATSONX_API_KEY}"
            path = os.path.join(self.root, "config_env.json")
            json.dump(cfg, open(path, "w"))
            code, out = self.run_cli(runner.main, self.run_args("run_env", config=path))
        self.assertEqual(code, 0)
        self.assertIn("WATSONX_API_KEY", out)
        self.assertNotIn(SECRET, out)


if __name__ == "__main__":
    unittest.main()
