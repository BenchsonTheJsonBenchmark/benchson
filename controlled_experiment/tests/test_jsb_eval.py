"""Focused regression tests of the JSONSchemaBench external evaluation: frozen manifests and counts, derived lm-eval tasks, run configuration, per-example
predictions, the cluster bootstrap and the pre-specified multiplicity families. CPU only; tests needing lm-eval or the local JSB files skip when they are absent."""
import hashlib
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CE = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(CE, ".."))
sys.path.insert(0, os.path.join(CE, "scripts"))
import analyze_jsb as A  # noqa: E402
import jsb_eval as J  # noqa: E402
import jsb_manifests as M  # noqa: E402
import run_eval_jsb as R  # noqa: E402

FROZEN = os.path.join(CE, "jsb_eval", "frozen")
JSB_DIR = os.path.join(REPO, "outputs", "jsb_full_5bd0f46")
HAVE_JSB = os.path.isfile(os.path.join(JSB_DIR, "Github_easy", "test-00000-of-00001.parquet"))
HAVE_FROZEN = os.path.isfile(os.path.join(FROZEN, "manifest.jsonl"))
try:
    import lm_eval  # noqa: F401
    HAVE_LMEVAL = True
except ImportError:
    HAVE_LMEVAL = False


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@unittest.skipUnless(HAVE_FROZEN, "frozen manifest not present")
class FrozenManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = J.read_manifest(FROZEN)
        with open(os.path.join(FROZEN, "populations.json")) as f:
            cls.pop = json.load(f)

    def test_counts(self):
        self.assertEqual(self.pop["counts"], {"official": 1531, "training_clean": 1000, "strict_unseen": 907})
        self.assertEqual(self.pop["by_subset"]["official"], {"Github_easy": 577, "Github_medium": 586, "Github_hard": 368})
        self.assertEqual(self.pop["by_subset"]["training_clean"], {"Github_easy": 495, "Github_medium": 418, "Github_hard": 87})
        self.assertEqual(self.pop["by_subset"]["strict_unseen"], {"Github_easy": 480, "Github_medium": 389, "Github_hard": 38})
        for p, n in self.pop["counts"].items():
            self.assertEqual(sum(r["populations"][p] for r in self.rows), n)

    def test_nested_and_unique(self):
        self.assertEqual(len({r["example_key"] for r in self.rows}), 1531)
        for r in self.rows:
            p = r["populations"]
            self.assertTrue(p["official"])
            if p["strict_unseen"]:
                self.assertTrue(p["training_clean"])
        for pop in ("training_clean", "strict_unseen"):
            hs = [r["content_hash"] for r in self.rows if r["populations"][pop]]
            self.assertEqual(len(hs), len(set(hs)), "clean populations hold each canonical schema once")

    def test_no_training_or_demo_leak_in_clean(self):
        for r in self.rows:
            f = r["flags"]
            if r["populations"]["training_clean"]:
                self.assertFalse(any(f[k] for k in ("train_r1_id", "train_r1_content", "train_r1_structure", "demonstration_content")))
            if r["populations"]["strict_unseen"]:
                self.assertFalse(any(f[k] for k in ("prior_eval_id", "prior_eval_content", "prior_eval_structure")))
            if not r["populations"]["training_clean"]:
                self.assertTrue(r["exclusion_reasons"]["training_clean"], "no silent exclusion")
            if not r["populations"]["strict_unseen"]:
                self.assertTrue(r["exclusion_reasons"]["strict_unseen"], "no silent exclusion")

    def test_demonstration_example_kept_in_official_only(self):
        demo = [r for r in self.rows if r["example_key"] == "jsb::Github_easy::o27037"]
        self.assertEqual(len(demo), 1)
        d = demo[0]
        self.assertTrue(d["populations"]["official"] and d["demonstration_leak_in_prompt"])
        self.assertFalse(d["populations"]["training_clean"] or d["populations"]["strict_unseen"])
        self.assertEqual(self.pop["demonstration_test_examples"], ["jsb::Github_easy::o27037"])

    def test_reconciliation_explains_907_vs_908(self):
        rec = self.pop["reconciliation"]
        self.assertEqual(rec["frozen: demo excluded, group-level, global dedup"]["strict_unseen"], 907)
        self.assertEqual(rec["no demonstration exclusion"]["strict_unseen"], 908)

    def test_doc_ids_follow_lm_eval_order(self):
        for s in M.SUBSETS:
            ids = [r["doc_id"] for r in self.rows if r["subset"] == s]
            self.assertEqual(ids, list(range(len(ids))))

    def test_manifest_checksums(self):
        sums = J._sums(os.path.join(FROZEN, "SHA256SUMS.txt"))
        for n, h in sums.items():
            self.assertEqual(sha(os.path.join(FROZEN, n)), h)
        self.assertEqual(self.pop["manifest_sha256"], sums["manifest.jsonl"])

    @unittest.skipUnless(HAVE_JSB, "JSB parquet files not present")
    def test_dataset_problems_clean_and_detects_change(self):
        self.assertEqual(J.dataset_problems(JSB_DIR, FROZEN), [])
        with tempfile.TemporaryDirectory() as td:
            import shutil
            shutil.copytree(FROZEN, os.path.join(td, "f"))
            with open(os.path.join(td, "f", "manifest.jsonl"), "a") as f:
                f.write("\n")
            self.assertTrue(J.dataset_problems(JSB_DIR, os.path.join(td, "f")))


class ClassifyToy(unittest.TestCase):
    def corp(self, **kw):
        e = {"rows": 0, "ids": set(), "contents": set(), "structures": set()}
        return {**e, **kw}

    def examples(self):
        return [{"subset": "Github_easy", "unique_id": "a", "doc_id": 0, "content_hash": "C1", "structure_hash": "S1"},
                {"subset": "Github_easy", "unique_id": "b", "doc_id": 1, "content_hash": "C1", "structure_hash": "S1"},     # duplicate of a
                {"subset": "Github_medium", "unique_id": "c", "doc_id": 0, "content_hash": "C1", "structure_hash": "S1"},   # cross-subset duplicate
                {"subset": "Github_easy", "unique_id": "d", "doc_id": 2, "content_hash": "C2", "structure_hash": "S2"},
                {"subset": "Github_easy", "unique_id": "e", "doc_id": 3, "content_hash": "C3", "structure_hash": "S3"},
                {"subset": "Github_hard", "unique_id": "f", "doc_id": 0, "content_hash": "C4", "structure_hash": "S2"}]   # shares only a structure with d

    def run_classify(self, **corp):
        c = {k: self.corp() for k in ("train_r0", "train_r1", "benchson_test", "extended_test_v2")}
        c.update(corp)
        return {r["unique_id"]: r for r in M.classify(self.examples(), c, {"C3"})}

    def test_dedup_keeps_first_and_demo_removed(self):
        r = self.run_classify()
        self.assertTrue(r["a"]["populations"]["training_clean"])
        self.assertFalse(r["b"]["populations"]["training_clean"] or r["c"]["populations"]["training_clean"])
        self.assertTrue(any(x.startswith("duplicate_content_of:") for x in r["c"]["exclusion_reasons"]["training_clean"]))
        self.assertFalse(r["e"]["populations"]["training_clean"])
        self.assertTrue(r["e"]["populations"]["official"])

    def test_canonical_duplicate_of_a_trained_schema_is_excluded_even_by_id_of_another_member(self):
        r = self.run_classify(train_r1=self.corp(ids={("Github_easy", "b")}))
        self.assertFalse(r["a"]["populations"]["training_clean"], "a is a canonical duplicate of trained b")
        self.assertIn("train_exposure_of_canonical_duplicate", r["a"]["exclusion_reasons"]["training_clean"])

    def test_structure_overlap_excludes_and_prior_eval_only_affects_strict(self):
        r = self.run_classify(train_r1=self.corp(structures={"S2"}))
        self.assertFalse(r["d"]["populations"]["training_clean"] or r["f"]["populations"]["training_clean"])
        r = self.run_classify(benchson_test=self.corp(contents={"C2"}))
        self.assertTrue(r["d"]["populations"]["training_clean"])
        self.assertFalse(r["d"]["populations"]["strict_unseen"])
        self.assertTrue(r["d"]["exclusion_reasons"]["strict_unseen"])


class DerivedTasks(unittest.TestCase):
    def test_budgets_differ_only_in_max_gen_toks(self):
        with tempfile.TemporaryDirectory() as td:
            a = J.derive_task_dir(os.path.join(td, "a"), "/jsb", 256)
            b = J.derive_task_dir(os.path.join(td, "b"), "/jsb", 4096)
            ta, tb = (_read(os.path.join(td, x, "jsb_eval_easy.yaml")) for x in "ab")
            self.assertEqual(ta.replace("max_gen_toks: 256", "max_gen_toks: 4096"), tb)
            self.assertEqual(a["jsb_eval_hard.yaml"], b["jsb_eval_hard.yaml"])
            self.assertEqual(a["metrics.py"], M.UPSTREAM_SHA256["metrics.py"])
            self.assertEqual(sha(os.path.join(td, "a", "metrics.py")), M.UPSTREAM_SHA256["metrics.py"])
            self.assertIn("until:\n    - \"\\n\\n\"", ta)
            self.assertIn("num_fewshot: 2", ta)
            self.assertIn("doc_to_text: 'JSON schema: {{json_schema}}\\n\\nJSON object: '", ta)         # official prompt text kept byte for byte (literal backslashes)
            with self.assertRaises(J.JsbError):
                J.derive_task_dir(os.path.join(td, "a"), "/jsb", 256)

    def test_task_table_is_location_independent(self):
        with tempfile.TemporaryDirectory() as td:
            a = J.derive_task_dir(os.path.join(td, "a"), "/one/jsb", 256)
            b = J.derive_task_dir(os.path.join(td, "b"), "/another/place/jsb", 256)
            self.assertEqual(a, b)

    def test_only_two_budgets(self):
        with self.assertRaises(J.JsbError):
            J.generation_kwargs(2048)
        self.assertEqual(J.BUDGETS, (256, 4096))

    def test_upstream_pin_detects_edit(self):
        with tempfile.TemporaryDirectory() as td:
            import shutil
            d = os.path.join(td, "u")
            shutil.copytree(M.UPSTREAM_DIR, d)
            with open(os.path.join(d, "metrics.py"), "a") as f:
                f.write("#")
            with self.assertRaises(SystemExit):
                M.check_upstream(d)

    @unittest.skipUnless(HAVE_LMEVAL, "lm-eval not installed")
    def test_explicit_256_equals_official_implicit_defaults_and_everything_else_is_unchanged(self):
        import yaml
        from lm_eval.api.task import TaskConfig

        class L(yaml.SafeLoader):
            pass
        L.add_constructor("!function", lambda loader, node: "f")
        up = yaml.load(_read(os.path.join(M.UPSTREAM_DIR, "jsonschema_bench_easy.yaml")), Loader=L)
        self.assertNotIn("generation_kwargs", up)
        off = TaskConfig(**{k: v for k, v in up.items() if k not in ("tag", "metadata")}).generation_kwargs
        self.assertEqual(off, J.generation_kwargs(256))
        with tempfile.TemporaryDirectory() as td:
            J.derive_task_dir(os.path.join(td, "t"), "/jsb", 256)
            der = yaml.load(_read(os.path.join(td, "t", "jsb_eval_easy.yaml")), Loader=L)
        for k in ("doc_to_text", "doc_to_target", "description", "num_fewshot", "fewshot_config", "fewshot_split", "output_type", "metric_list", "test_split", "training_split"):
            self.assertEqual(der[k], up[k], k)
        self.assertEqual(der["generation_kwargs"], J.generation_kwargs(256))


class Command(unittest.TestCase):
    def test_argv(self):
        a = J.lm_eval_argv("pretrained=x", "/t", "/o", True, {"jsb_eval_easy": [3, 1]}, "/c/responses")
        self.assertIn("--fewshot_as_multiturn", a)
        self.assertIn("--apply_chat_template", a)
        self.assertEqual(a[a.index("--tasks") + 1], "jsb_eval_easy,jsb_eval_medium,jsb_eval_hard")
        self.assertEqual(a[a.index("--use_cache") + 1], "/c/responses")
        self.assertEqual(json.loads(a[a.index("--samples") + 1]), {"jsb_eval_easy": [3, 1]})
        self.assertNotIn("--limit", a)
        self.assertNotIn("--fewshot_as_multiturn", J.lm_eval_argv("p", "/t", "/o", False))

    def test_run_id_and_location(self):
        ok = R.location_problems("/x/eval_runs_jsb", "jsb-r1-b4096-123-r0", "r1", 4096, False)
        self.assertEqual(ok, [])
        self.assertTrue(R.location_problems("/x/eval_runs_extv2", "jsb-r1-b4096-123-r0", "r1", 4096, False))
        self.assertTrue(R.location_problems("/x/eval_runs_jsb", "jsb-r1-b256-123-r0", "r1", 4096, False), "budget in the id must match")
        self.assertTrue(R.location_problems("/x/eval_runs_jsb", "jsb-r1-b4096-123-r0", "r1", 4096, True), "smoke ids are distinct")
        self.assertEqual(R.location_problems("/x/eval_runs_jsb", "jsbsmoke-base-b256-9-r2", "base", 256, True), [])

    def test_smoke_selection(self):
        rows = [{"subset": s, "doc_id": i, "populations": {"strict_unseen": i % 2 == 0}} for s in M.SUBSETS for i in range(40)]
        longest = {s: [39, 1] for s in M.SUBSETS}
        sel = J.smoke_doc_ids(rows, longest)
        self.assertEqual(sum(len(v) for v in sel.values()), 24)
        self.assertEqual(sel["jsb_eval_easy"], [0, 1, 2, 4, 6, 8, 10, 39])


SCHEMA = '{"type": "object"}'


class Predictions(unittest.TestCase):
    def test_validation_and_inference(self):
        man = [{"subset": "Github_easy", "doc_id": 0, "example_key": "jsb::Github_easy::x", "unique_id": "x", "schema_text_sha256": hashlib.sha256(SCHEMA.encode()).hexdigest(), "content_hash": "c",
                "populations": {"official": True, "training_clean": True, "strict_unseen": True}}]
        s = {"doc_id": 0, "doc": {"json_schema": SCHEMA, "unique_id": "x"}, "arguments": {"gen_args_0": {"arg_0": "p p p", "arg_1": {"max_gen_toks": 256, "until": ["\n\n"]}}},
             "filtered_resps": ["{}"], "json_validity": 1, "schema_compliance": 1, "doc_hash": "d", "prompt_hash": "p", "target_hash": "t"}
        tok = lambda t: t.split()                    # noqa: E731
        rows, probs = J.predictions_from_samples({"jsb_eval_easy": [s], "jsb_eval_medium": [], "jsb_eval_hard": []}, man, 256, {"kind": "r0"}, tok, expected_docs={"jsb_eval_easy": [0], "jsb_eval_medium": [], "jsb_eval_hard": []})
        self.assertEqual(probs, [])
        self.assertEqual((rows[0]["prompt_tokens"], rows[0]["generated_tokens"], rows[0]["finish_reason_inferred"]), (3, 1, "stop_or_eos"))
        s2 = dict(s, filtered_resps=[" ".join(["a"] * 256)])
        rows, _ = J.predictions_from_samples({"jsb_eval_easy": [s2], "jsb_eval_medium": [], "jsb_eval_hard": []}, man, 256, {}, tok, expected_docs={"jsb_eval_easy": [0], "jsb_eval_medium": [], "jsb_eval_hard": []})
        self.assertEqual(rows[0]["finish_reason_inferred"], "length")
        _, probs = J.predictions_from_samples({"jsb_eval_easy": [s], "jsb_eval_medium": [], "jsb_eval_hard": []}, man, 4096, {}, tok, expected_docs={"jsb_eval_easy": [0], "jsb_eval_medium": [], "jsb_eval_hard": []})
        self.assertTrue(any("max_gen_toks" in p for p in probs), "a logged budget that differs from the run's budget is a problem")
        bad = dict(s, doc={"json_schema": SCHEMA + " ", "unique_id": "x"})
        _, probs = J.predictions_from_samples({"jsb_eval_easy": [bad], "jsb_eval_medium": [], "jsb_eval_hard": []}, man, 256, {}, tok, expected_docs={"jsb_eval_easy": [0], "jsb_eval_medium": [], "jsb_eval_hard": []})
        self.assertTrue(any("differs from the frozen manifest" in p for p in probs))


def synth(n_clusters=60, seed=3, shift=0.0):
    import random
    rnd = random.Random(seed)
    base = {}
    for i in range(n_clusters):
        base[f"jsb::Github_easy::{i}"] = {"content_hash": f"h{i // 2}", "subset": ["Github_easy", "Github_medium", "Github_hard"][i % 3]}
    table = {}
    for kind, p in (("base", 0.5), ("r0", 0.5), ("r1", 0.5 + shift)):
        for budget in (256, 4096):
            d = {}
            for k, v in base.items():
                sc = 1.0 if rnd.random() < p else 0.0
                d[k] = {"example_key": k, "content_hash": v["content_hash"], "subset": v["subset"], "schema_compliance": sc, "json_validity": 1.0, "manifest_sha256": "m",
                        "populations": {"official": True, "training_clean": True, "strict_unseen": True}, "generated_tokens": 10, "finish_reason_inferred": "stop_or_eos"}
            table[(kind, budget)] = d
    return table


class Analysis(unittest.TestCase):
    def test_bootstrap_is_deterministic_and_covers_zero_for_null(self):
        import numpy as np
        d = np.array([1, -1, 0, 0, 1, -1, 0, 1, -1, 0.0])
        cl = list("aabbccddee")
        r1, r2 = A.cluster_bootstrap(d, cl, 2000), A.cluster_bootstrap(d, cl, 2000)
        self.assertEqual(r1[:3], r2[:3])
        self.assertLessEqual(r1[1], 0.0 + 1e-12)
        self.assertGreaterEqual(r1[2], 0.0 - 1e-12)
        self.assertEqual(r1[0], 0.0)

    def test_clusters_widen_the_interval(self):
        import numpy as np
        d = np.array([1.0] * 20 + [0.0] * 20)
        _, lo1, hi1, _ = A.cluster_bootstrap(d, [str(i) for i in range(40)], 3000)
        _, lo2, hi2, _ = A.cluster_bootstrap(d, [str(i // 20) for i in range(40)], 3000)
        self.assertGreater(hi2 - lo2, hi1 - lo1)

    def test_holm(self):
        self.assertEqual(A.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertEqual(A.holm([0.5]), [0.5])

    def test_detects_a_real_effect_and_is_paired(self):
        table = synth(200, shift=0.0)
        for i, (k, r) in enumerate(sorted(table[("r1", 4096)].items())):          # force a +0.25 effect on the primary comparison
            r["schema_compliance"] = 1.0 if (r["schema_compliance"] == 1.0 or i % 2 == 0) else 0.0
        for k, r in table[("r0", 4096)].items():
            r["schema_compliance"] = 0.0 if int(k.rsplit("::", 1)[1]) % 2 else r["schema_compliance"]
        out = A.analyze(table, b=1000)
        p = out["primary"]
        self.assertGreater(p["difference"], 0.1)
        self.assertGreater(p["ci95"][0], 0.0)
        self.assertLess(p["p_bootstrap"], 0.05)
        self.assertEqual(p["first_only"] + p["second_only"] + p["both"] + p["neither"], p["n_examples"])
        self.assertEqual(set(out["families"]), {"S1", "S2", "S3", "S4", "S5"})
        self.assertTrue(all("p_holm" in r for rs in out["families"].values() for r in rs))
        self.assertTrue(all("p_bootstrap" not in r for r in out["descriptive"]), "descriptive results carry no p-values")

    def test_families_are_fixed_before_results(self):
        self.assertEqual(A.B, 10000)
        self.assertEqual(A.SEED, 20261220)
        self.assertEqual(A.PRIMARY, {"id": "P", "contrast": "R1-R0", "metric": "schema_compliance", "population": "strict_unseen", "budget": 4096, "subset": "all"})
        self.assertEqual([len(v) for v in A.FAMILIES.values()], [2, 2, 3, 3, 3])

    def test_unpaired_or_mixed_manifest_refused(self):
        table = synth(20)
        rows = {kb: list(v.values()) for kb, v in table.items()}
        rows[("r1", 4096)] = rows[("r1", 4096)][:-1]
        _, probs = A.assemble(rows)
        self.assertTrue(any("identical coverage" in p for p in probs))
        rows = {kb: [dict(r) for r in v.values()] for kb, v in table.items()}
        for r in rows[("r0", 256)]:
            r["manifest_sha256"] = "other"
        _, probs = A.assemble(rows)
        self.assertTrue(any("manifest sha256" in p for p in probs))


class Deployment(unittest.TestCase):
    def test_working_tree_equals_the_jsb_deployment_manifest(self):
        d = os.path.join(CE, "deploy", "jsb")
        if not os.path.isfile(os.path.join(d, "SHA256SUMS.txt")) or not HAVE_JSB:
            self.skipTest("deployment manifest or JSB data not present")
        listed = [l.strip() for l in _read(os.path.join(d, "FILES.txt")).splitlines() if l.strip()]
        sums = J._sums(os.path.join(d, "SHA256SUMS.txt"))
        self.assertEqual(sorted(listed), sorted(sums))
        for n in listed:
            src = os.path.join(REPO, "outputs", n[len("jsb/"):]) if n.startswith("jsb/") else os.path.join(REPO, n)
            self.assertEqual(sha(src), sums[n], n)
        self.assertFalse([n for n in listed if any(x in n for x in ("safetensors", "predictions", "r1_results", "r2_results", ".idea", "claude/", "release/"))])
        self.assertTrue(all(n.startswith(("controlled_experiment/", "lm_eval_tasks/", "jsb/")) for n in listed))


class ExtV2Untouched(unittest.TestCase):
    def test_deployed_extv2_code_still_matches_its_manifest(self):
        path = os.path.join(CE, "deploy", "extv2", "SHA256SUMS.txt")
        if not os.path.isfile(path):
            self.skipTest("no ExtV2 deployment manifest")
        checked = 0
        for line in _read(path).splitlines():
            h, n = line.split(None, 1)
            n = n.strip()
            if n.startswith("controlled_experiment/scripts/") and os.path.isfile(os.path.join(REPO, n)):
                self.assertEqual(sha(os.path.join(REPO, n)), h, n)
                checked += 1
        self.assertGreater(checked, 20)


if __name__ == "__main__":
    unittest.main()
