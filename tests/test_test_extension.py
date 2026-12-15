"""Tests for the Benchson V2 extended-test-set machinery (offline: synthetic schemas, mock model, no network).

    python3 -m unittest tests.test_test_extension -v     (from the repo root)

Covers: approved targets, retained-original rule, contamination detection, frozen-pool separation and determinism,
quota completion, partial acceptance, resume without repeated calls, interrupted candidates, fallback policy,
historical-example preservation and the integrity validator.
"""
import contextlib
import copy
import io
import json
import os
import random
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

from data_generation import extension_check as chk
from data_generation import extension_plan as plan
from data_generation import extension_pool as pool
from data_generation.anchor import structure_hash
from data_generation.benchmark_builder import BenchmarkBuilder
from data_generation.extension_run import ExtensionRun, RunError, example_id
from data_generation.published import encode_record, schema_hash
from llm.mock.mock_provider import MockProvider, make_instance

MINI = {"Github_easy": 1, "Github_medium": 3, "Github_hard": 2, "Glaiveai2K": 1, "Kubernetes": 1, "Snowplow": 1, "schemas": 2}
MINI_TOTAL = sum(MINI.values())


def mk_schema(tag, flaky=False):
    return {"title": ("FLAKY " if flaky else "") + f"s-{tag}", "type": "object", "required": ["id", "count"],
            "properties": {"id": {"type": "string"}, "count": {"type": "integer", "minimum": 0, "maximum": 100},
                           f"field_{tag}": {"type": "string"}, "mode": {"enum": ["fast", "slow"]},
                           "tags": {"type": "array", "items": {"type": "string"}},
                           "owner": {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}}}}}


class CountingMock(MockProvider):
    """The offline mock + a call log. A schema titled FLAKY gets an empty description (Create fails, Fix/Modify do not)."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def _generate(self, messages, parameters=None):
        text = "\n".join(m["content"] for m in messages)
        self.calls.append(text)
        if "FLAKY" in text and "containing the actual values" in messages[-1]["content"]:
            return ""
        return super()._generate(messages, parameters)


def make_manifest(per_tier, flaky=()):
    cands, schemas, k = [], {}, 0
    for tier in plan.TIER_ORDER:
        for rank in range(per_tier.get(tier, 0)):
            tag = f"{tier}-{rank}"
            s = mk_schema(tag, flaky=tag in flaky)
            cid = f"{tier}-{structure_hash(s)[:16]}"
            cands.append({"candidate_id": cid, "tier": tier, "rank": rank, "role": "primary",
                          "source_kind": "jsb", "jsb_subset": tier if tier != "schemas" else "JsonSchemaStore",
                          "jsb_split": "train", "origin_id": f"o{k}", "file_sha256": None, "schema_hash": schema_hash(s),
                          "structure_hash": structure_hash(s), "member_hashes": [schema_hash(s)], "size_bytes": 300,
                          "also_in_tiers": [], "member_origins": []})
            schemas[cid] = s
            k += 1
    return {"candidates": cands, "jsb_dataset": "test/jsb", "jsb_revision": "0" * 40}, schemas


def make_builder():
    return BenchmarkBuilder({"sources": [], "seed": 0, "max_retries": 2, "counts": {"test": {"create": 0, "fix": 0, "modify": 0}},
                             "validation": {"test": {"round_trip": False}}, "output_root": tempfile.gettempdir() + "/_unused",
                             "generation": {"standard_ratio": 1.0, "complex_ratio": 0.0, "standard_modify_strategy": "original"}})


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def run_dir(self, name="run"):
        return os.path.join(self.tmp.name, name)

    def make_run(self, manifest, schemas, name="run", retained=None, llm=None, **kw):
        builder = make_builder()
        llm = llm or CountingMock()
        retained = retained if retained is not None else {f: [] for f in plan.FAMILIES}
        run = ExtensionRun(self.run_dir(name), manifest, schemas, retained, builder, llm, builder.gates_by_split["test"],
                           target=MINI, total_per_family=MINI_TOTAL, provenance={"config_sha256": "c", "manifest_sha256": "m", "jsb_dataset": "test/jsb",
                                                              "jsb_revision": "0" * 40}, **kw)
        return run, llm

    def execute(self, run):
        with contextlib.redirect_stdout(io.StringIO()):
            return run.run()


class PlanTests(unittest.TestCase):
    def test_approved_targets(self):
        self.assertEqual(sum(plan.TARGET_PER_FAMILY.values()), 700)
        self.assertEqual(700 * 3, plan.TOTAL_ROWS)
        self.assertEqual(sum(plan.TARGET_PER_FAMILY[t] for t in plan.HARD9_TIERS), 490)
        with self.assertRaises(ValueError):
            plan.check_targets({**plan.TARGET_PER_FAMILY, "schemas": 81})

    def test_retained_rule_excludes_canonical_overlap_and_flags_structure_only(self):
        a, b, c = mk_schema("a"), mk_schema("b"), mk_schema("c")
        b_annot = {**b, "title": "different title"}            # same structure, different canonical hash
        train = {schema_hash(a)}
        train_struct = {structure_hash(b)}
        rows = {f: [{"name": "a", "source": "jsonschemabench", "subset": "Github_easy", "schema": a},
                    {"name": "b", "source": "jsonschemabench", "subset": "Github_easy", "schema": json.dumps(b_annot)},
                    {"name": "c", "source": "schemas", "subset": None, "schema": c}] for f in plan.FAMILIES}
        res = plan.retained_split(rows, train, train_struct, schema_hash, structure_hash)
        self.assertEqual(len(res["excluded"]), 3)                        # one per family
        self.assertTrue(all(e["name"] == "a" for e in res["excluded"]))
        flags = [fl for _, _, fl in res["retained"]["create"]]
        self.assertEqual(flags, ["structure_only_match", None])

    def test_fallback_is_same_family_ordered_capped_and_capacity_checked(self):
        r = plan.plan_fallback({"create": 5, "fix": 0, "modify": 3}, {"Github_hard": 4, "Github_medium": 100}, max_per_family_tier=4)
        self.assertEqual(r["moves"], [("create", "Github_hard", 4), ("create", "Github_medium", 1), ("modify", "Github_hard", 3)])   # one schema serves every family
        self.assertEqual(r["unplaced"], {})
        r = plan.plan_fallback({"create": 10}, {"Github_hard": 2, "Github_medium": 3}, max_per_family_tier=40)
        self.assertEqual(r["unplaced"], {"create": 5})
        self.assertTrue(all(t in plan.FALLBACK_DESTINATIONS for _, t, _ in r["moves"]))
        self.assertTrue(all(t in plan.HARD9_TIERS for t in plan.FALLBACK_DESTINATIONS))

    def test_candidate_budget_formula(self):
        table = {f: {t: {"new_needed": 0} for t in plan.TIER_ORDER} for f in plan.FAMILIES}
        table["fix"]["Github_hard"]["new_needed"] = 60
        b = plan.candidate_budget(table, 0.6, 0.4, 1.1, 10)
        self.assertEqual(b["Github_hard"]["primary"], 100)
        self.assertEqual(b["Github_hard"]["total"], 165 + 10)
        self.assertEqual(b["Github_easy"]["total"], 0)


class PoolTests(unittest.TestCase):
    def rows(self):
        def jsb(sub, split, uid, s):
            return {"kind": "jsb", "subset": sub, "split": split, "unique_id": uid, "schema": s}
        out = [jsb("Github_easy", "train", "e1", mk_schema("e1")), jsb("Github_easy", "val", "e2", mk_schema("e2")),
               jsb("Github_easy", "test", "e3", mk_schema("e3")),                       # official test: external only
               jsb("Github_easy", "train", "ex", mk_schema("used")),                    # exact overlap with a known schema
               jsb("Github_easy", "train", "es", {**mk_schema("struct"), "title": "other"}),  # structure-only overlap
               jsb("Github_easy", "train", "big", {**mk_schema("big"), "description": "x" * 20000}),   # oversize
               jsb("JsonSchemaStore", "train", "j1", mk_schema("j1")), jsb("JsonSchemaStore", "test", "j2", mk_schema("j2")),
               jsb("Kubernetes", "train", "k1", mk_schema("k1")), jsb("Kubernetes", "train", "k1-dup", {**mk_schema("k1"), "title": "t"}),
               {"kind": "local", "subset": None, "split": "local", "path": "data/schemas/test/a.json", "unique_id": "schemas__a",
                "file_sha256": "f1", "schema": mk_schema("j1")},                         # same class as the JSS train schema
               {"kind": "local", "subset": None, "split": "local", "path": "data/schemas/test/b.json", "unique_id": "schemas__b",
                "file_sha256": "f2", "schema": mk_schema("local-b")},
               {"kind": "local", "subset": None, "split": "local", "path": "data/schemas/test/b2.json", "unique_id": "schemas__b2",
                "file_sha256": "f3", "schema": {**mk_schema("local-b"), "title": "dup of b"}}]
        return out

    def build(self, rows=None, **kw):
        excl_h = {schema_hash(mk_schema("used"))}
        excl_s = {structure_hash(mk_schema("struct"))}
        budget = {t: {"primary": 2, "reserve": 3, "fallback_reserve": 0, "total": 5} for t in plan.TIER_ORDER}
        return pool.build_manifests(rows or self.rows(), excl_h, excl_s, budget, seed=7, max_bytes=10240, **kw)

    def test_exclusions_and_reasons(self):
        gen, _, ext, report = self.build()
        gen_ids = {c["origin_id"] for c in gen["candidates"]}
        self.assertFalse({"ex", "es", "big"} & gen_ids)
        ex = report["classification"]["excluded"]
        self.assertEqual(ex["exact_hash_overlap|jsb|Github_easy"], 1)
        self.assertEqual(ex["structure_only_overlap|jsb|Github_easy"], 1)
        # over-size schemas are no longer dropped: they stay out of generation but remain in the external pool
        self.assertIn("big", {e["origin_id"] for e in ext["entries"]})
        self.assertEqual(report["over_generation_cap_classes_by_tier"]["Github_easy"], 1)

    def test_official_test_schemas_stay_in_the_external_pool_and_pools_are_disjoint(self):
        gen, _, ext, _ = self.build()
        self.assertNotIn("e3", {c["origin_id"] for c in gen["candidates"]})
        self.assertIn("e3", {e["origin_id"] for e in ext["entries"] if e["official_jsb_test"]})
        self.assertEqual(ext["disjointness"]["shared_structures"], 0)
        forged = copy.deepcopy(gen["candidates"][0])
        with self.assertRaises(ValueError):
            pool.assert_disjoint(gen["candidates"], [forged])

    def test_structural_duplicates_collapse_and_reconciliation_explains_the_union(self):
        gen, _, ext, report = self.build()
        rec = report["reconciliation_schemas_tier"]
        self.assertEqual((rec["jss_clean_classes"], rec["local_clean_files"], rec["local_clean_classes"]), (2, 3, 2))
        self.assertEqual(rec["local_files_collapsed_by_structure"], 1)
        self.assertEqual(rec["shared_classes"], 1)
        self.assertEqual(rec["union_classes"], 3)
        k = [c for c in gen["candidates"] if c["tier"] == "Kubernetes"]
        self.assertEqual(len(k), 1)                                  # k1 and k1-dup share a structural class

    def test_jss_test_class_is_only_a_candidate_when_explicitly_allowed(self):
        gen, _, _, _ = self.build()
        self.assertNotIn("j2", {c["origin_id"] for c in gen["candidates"]})
        gen2, _, ext2, _ = self.build(allow_jss_test_for_schemas=True)
        self.assertIn("j2", {c["origin_id"] for c in gen2["candidates"]})
        self.assertNotIn("j2", {e["origin_id"] for e in ext2["entries"]})

    def test_selection_is_deterministic_and_independent_of_input_order(self):
        a = self.build()
        shuffled = self.rows()
        random.Random(1).shuffle(shuffled)
        b = self.build(shuffled)
        self.assertEqual(json.dumps(a[0], sort_keys=True), json.dumps(b[0], sort_keys=True))
        self.assertEqual(json.dumps(a[2], sort_keys=True), json.dumps(b[2], sort_keys=True))


class RunTests(Base):
    def test_quota_is_filled_with_accepted_rows(self):
        manifest, schemas = make_manifest({t: MINI[t] + 3 for t in plan.TIER_ORDER})
        run, llm = self.make_run(manifest, schemas)
        s = self.execute(run)
        self.assertEqual(s["status"], "complete")
        self.assertEqual(s["per_family_total"], {f: MINI_TOTAL for f in plan.FAMILIES})
        self.assertEqual(s["deviations_from_approved_target"], [])
        for f in plan.FAMILIES:
            for t in plan.TIER_ORDER:
                self.assertEqual(s["counts_by_family_tier"][f][t], MINI[t])
        # fewer candidates than the reserve were needed: reserves stay untouched
        self.assertLess(s["candidates_consumed"], len(manifest["candidates"]))

    def test_partial_acceptance_is_refilled_from_reserves(self):
        flaky = {f"{t}-0" for t in plan.TIER_ORDER}                   # the first candidate of every tier cannot make Create
        manifest, schemas = make_manifest({t: MINI[t] + 3 for t in plan.TIER_ORDER}, flaky=flaky)
        run, _ = self.make_run(manifest, schemas)
        s = self.execute(run)
        self.assertEqual(s["status"], "complete")
        self.assertEqual(s["per_family_total"], {f: MINI_TOTAL for f in plan.FAMILIES})
        stages = {st for tier in s["rejection_stats"].values() for st in tier.get("create", {})}
        self.assertTrue(stages & {"description_failed"}, stages)
        with open(os.path.join(self.run_dir(), "ledger.jsonl")) as fh:
            ledger = [json.loads(l) for l in fh]
        partial = [e for e in ledger if e["ev"] == "finish" and e["cid"].split("-")[0] == "Github_easy" and "fix" in e["accepted"]
                   and "create" not in e["accepted"]]
        self.assertTrue(partial)                                      # Fix/Modify accepted although Create was not

    def test_resume_never_repeats_a_candidate_or_a_call(self):
        manifest, schemas = make_manifest({t: MINI[t] + 3 for t in plan.TIER_ORDER})
        full, llm_full = self.make_run(manifest, schemas, name="full")
        s_full = self.execute(full)
        run1, llm1 = self.make_run(manifest, schemas, name="split", stop_after_candidates=4)
        self.execute(run1)
        self.assertFalse(run1.complete())
        run2, llm2 = self.make_run(manifest, schemas, name="split")
        s2 = self.execute(run2)
        self.assertEqual(s2["status"], "complete")
        self.assertEqual(len(llm1.calls) + len(llm2.calls), len(llm_full.calls))
        with open(os.path.join(self.run_dir("split"), "ledger.jsonl")) as fh:
            starts = [json.loads(l)["cid"] for l in fh if '"ev": "start"' in l]
        self.assertEqual(len(starts), len(set(starts)))
        def ids(d):
            with open(os.path.join(self.run_dir(d), "accepted.jsonl")) as fh:
                return sorted(json.loads(l)["example_id"] for l in fh)
        self.assertEqual(ids("full"), ids("split"))
        run3, llm3 = self.make_run(manifest, schemas, name="split")   # a finished run sends nothing
        self.execute(run3)
        self.assertEqual(llm3.calls, [])

    def test_interrupted_candidate_is_not_retried_unless_asked(self):
        manifest, schemas = make_manifest({t: MINI[t] + 3 for t in plan.TIER_ORDER})
        first = manifest["candidates"][0]
        os.makedirs(self.run_dir(), exist_ok=True)
        with open(os.path.join(self.run_dir(), "ledger.jsonl"), "w") as f:
            f.write(json.dumps({"ev": "start", "cid": first["candidate_id"], "tier": first["tier"], "rank": 0, "role": "primary",
                                "families": ["create"], "attempt_no": 1}) + "\n")
        title = schemas[first["candidate_id"]]["title"]
        run, llm = self.make_run(manifest, schemas)
        s = self.execute(run)
        self.assertEqual(s["interrupted_candidates_not_retried"], [first["candidate_id"]])
        self.assertFalse(any(title in c for c in llm.calls))
        os.makedirs(self.run_dir("retry"), exist_ok=True)
        with open(os.path.join(self.run_dir("retry"), "ledger.jsonl"), "w") as f:
            f.write(json.dumps({"ev": "start", "cid": first["candidate_id"], "tier": first["tier"], "rank": 0, "role": "primary",
                                "families": ["create"], "attempt_no": 1}) + "\n")
        run2, llm2 = self.make_run(manifest, schemas, name="retry", retry_interrupted=True)
        self.execute(run2)
        self.assertTrue(any(title in c for c in llm2.calls))

    def test_schemas_shortfall_falls_back_within_family_to_hard9_and_keeps_totals(self):
        per_tier = {t: MINI[t] + 3 for t in plan.TIER_ORDER}
        per_tier["schemas"] = 1                                       # only one candidate for a quota of 2
        manifest, schemas = make_manifest(per_tier)
        run, _ = self.make_run(manifest, schemas)
        s = self.execute(run)
        self.assertEqual(s["status"], "complete")
        self.assertEqual(s["per_family_total"], {f: MINI_TOTAL for f in plan.FAMILIES})
        self.assertEqual(len(s["fallback_events"]), 1)
        dev = {(d["family"], d["tier"]): d["delta"] for d in s["deviations_from_approved_target"]}
        for f in plan.FAMILIES:
            self.assertEqual(dev[(f, "schemas")], -1)
            self.assertEqual(dev[(f, "Github_hard")], 1)             # first destination in the fixed priority order
        self.assertTrue(all(t in plan.HARD9_TIERS for (_, t) in dev))

    def test_unplaceable_shortfall_is_reported_as_incomplete_never_silently_moved(self):
        per_tier = {t: MINI[t] for t in plan.TIER_ORDER}               # no spare candidates anywhere
        per_tier["schemas"] = 1
        manifest, schemas = make_manifest(per_tier)
        run, _ = self.make_run(manifest, schemas, max_fallback_per_family_tier=0)
        s = self.execute(run)
        self.assertEqual(s["status"], "incomplete")
        self.assertTrue(all(v == MINI_TOTAL - 1 for v in s["per_family_total"].values()))

    def test_frozen_schema_content_must_match_its_hash(self):
        manifest, schemas = make_manifest({t: MINI[t] for t in plan.TIER_ORDER})
        cid = manifest["candidates"][0]["candidate_id"]
        schemas[cid] = {**schemas[cid], "title": "tampered"}
        with self.assertRaises(RunError):
            self.make_run(manifest, schemas)

    def test_second_process_cannot_use_a_locked_run_directory(self):
        manifest, schemas = make_manifest({t: MINI[t] + 1 for t in plan.TIER_ORDER})
        run, _ = self.make_run(manifest, schemas)
        os.makedirs(self.run_dir(), exist_ok=True)
        with open(os.path.join(self.run_dir(), "run.lock"), "w") as fh:
            fh.write("12345\n")
        with self.assertRaises(RunError):
            run.run()


class AssembleValidateTests(Base):
    def original_rows(self):
        s = mk_schema("orig")
        ref = make_instance(s)
        bad = {k: v for k, v in ref.items() if k != "id"}
        mod = {**ref, "count": 7}
        base = {"name": "orig", "source": "jsonschemabench", "subset": "Github_easy"}
        return {"create": {**base, "schema": s, "description": json.dumps(ref), "reference_json": ref},
                "fix": {**base, "schema": s, "erroneous_json": bad, "valid_json": ref, "description": "d"},
                "modify": {**base, "schema": s, "data": ref, "instructions": "set count to 7", "ground_truth": mod,
                           "modification": {"operations": [{"op": "set", "path": ["count"]}]}}}

    def setup_dataset(self):
        release = os.path.join(self.tmp.name, "release")
        originals = self.original_rows()
        for f in plan.FAMILIES:
            os.makedirs(os.path.join(release, f))
            with open(os.path.join(release, f, "test.jsonl"), "w") as fh:
                fh.write(json.dumps(encode_record(originals[f])) + "\n")
        retained_doc = {"rule": "r", "excluded": [], "retained": {f: [{"line": 0, "tier": "Github_easy", "name": "orig", "flag": None}]
                                                                   for f in plan.FAMILIES}}
        per_tier = {t: MINI[t] + 2 for t in plan.TIER_ORDER}
        manifest, schemas = make_manifest(per_tier)
        retained = {f: [originals[f]] for f in plan.FAMILIES}
        run, _ = self.make_run(manifest, schemas, retained=retained, name="asm")
        s = self.execute(run)
        self.assertEqual(s["status"], "complete")
        out = os.path.join(self.tmp.name, "dataset")
        chk.assemble(self.run_dir("asm"), retained_doc, release, out, {"x": 1})
        ext = {"entries": [{"structure_hash": "e" * 64, "member_hashes": ["f" * 64]}]}
        return out, release, retained_doc, manifest, ext

    def validate(self, out, release, retained_doc, manifest, ext, **kw):
        tv, external = kw.pop("tv", set()), kw.pop("external", ext)
        return chk.validate(out, release, retained_doc, tv, external, manifest, target=MINI, total_per_family=MINI_TOTAL, **kw)

    def test_clean_dataset_passes_every_check(self):
        out, release, rd, manifest, ext = self.setup_dataset()
        report = self.validate(out, release, rd, manifest, ext)
        failed = {k: v["detail"] for k, v in report["checks"].items() if not v["ok"]}
        self.assertTrue(report["ok"], failed)
        m = json.load(open(os.path.join(out, "manifest.json")))
        self.assertEqual((m["n_examples"], m["n_original"], m["n_new"]), (MINI_TOTAL * 3, 3, MINI_TOTAL * 3 - 3))
        self.assertTrue(os.path.isfile(os.path.join(out, "features_raw.jsonl")))

    def test_assemble_refuses_incomplete_run_and_existing_output(self):
        out, release, rd, manifest, ext = self.setup_dataset()
        with self.assertRaises(ValueError):
            chk.assemble(self.run_dir("asm"), rd, release, out)
        summary_path = os.path.join(self.run_dir("asm"), "run_summary.json")
        s = json.load(open(summary_path))
        s["status"] = "incomplete"
        json.dump(s, open(summary_path, "w"))
        with self.assertRaises(ValueError):
            chk.assemble(self.run_dir("asm"), rd, release, os.path.join(self.tmp.name, "other"))

    def test_changed_original_line_is_detected(self):
        out, release, rd, manifest, ext = self.setup_dataset()
        path = os.path.join(out, "create", "test.jsonl")
        data = open(path, "rb").read().replace(b"orig", b"ORIG", 1)
        open(path, "wb").write(data)
        report = self.validate(out, release, rd, manifest, ext)
        self.assertFalse(report["checks"]["originals_preserved_byte_identical"]["ok"])
        self.assertFalse(report["checks"]["checksums_match"]["ok"])

    def test_overlap_with_train_val_or_external_pool_is_detected(self):
        out, release, rd, manifest, ext = self.setup_dataset()
        orig_hash = schema_hash(mk_schema("orig"))
        report = self.validate(out, release, rd, manifest, ext, tv={orig_hash})
        self.assertFalse(report["checks"]["no_canonical_overlap_with_r0_r1_train_val"]["ok"])
        one_new = next(json.loads(l) for l in open(os.path.join(out, "example_index.jsonl")) if '"origin": "new"' in l)
        bad_ext = {"entries": [{"structure_hash": one_new["structure_hash"], "member_hashes": [one_new["schema_hash"]]}]}
        report = self.validate(out, release, rd, manifest, ext, external=bad_ext)
        self.assertFalse(report["checks"]["no_overlap_with_external_pool"]["ok"])

    def test_missing_provenance_field_is_detected(self):
        out, release, rd, manifest, ext = self.setup_dataset()
        path = os.path.join(out, "provenance.jsonl")
        rows = [json.loads(l) for l in open(path)]
        rows[0]["generator_model"] = None
        open(path, "w").write("\n".join(json.dumps(r) for r in rows) + "\n")
        report = self.validate(out, release, rd, manifest, ext)
        self.assertFalse(report["checks"]["provenance_complete"]["ok"])

    def test_wrong_family_count_is_detected(self):
        out, release, rd, manifest, ext = self.setup_dataset()
        path = os.path.join(out, "fix", "test.jsonl")
        lines = open(path, "rb").read().split(b"\n")
        open(path, "wb").write(b"\n".join(lines[:-2]) + b"\n")
        report = self.validate(out, release, rd, manifest, ext)
        self.assertFalse(report["checks"]["family_counts"]["ok"])


if __name__ == "__main__":
    unittest.main()
