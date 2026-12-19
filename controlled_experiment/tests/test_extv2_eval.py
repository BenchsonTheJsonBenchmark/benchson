"""CPU-only tests for the Extended Test Set V2 evaluation preparation (extv2_eval.py, run_eval_extv2.py).
Dataset-dependent tests need the extracted frozen dataset: set EXTV2_DATASET=<dir with manifest.json> (otherwise they are skipped and reported as skipped).
No model, GPU, network or lm-eval is used; the lm-eval samples are simulated from the gold references with the repository's own scorer (lm_eval_tasks/utils.py)."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CE = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(CE, ".."))
SCRIPTS = os.path.join(CE, "scripts")
sys.path.insert(0, SCRIPTS)
import eval_r0_plan as E  # noqa: E402
import extv2_eval as X  # noqa: E402
import run_eval_extv2 as RUN  # noqa: E402

DATASET = os.environ.get("EXTV2_DATASET")
HAVE = bool(DATASET) and os.path.isfile(os.path.join(DATASET or "", "manifest.json"))
GOLD = {"create": "reference_json", "fix": "valid_json", "modify": "ground_truth"}


def load_utils():
    spec = importlib.util.spec_from_file_location("bu", os.path.join(REPO, "lm_eval_tasks", "utils.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def simulated_samples(U, responses=None, gen_toks=4096):
    """lm-eval-like samples for all 21 tasks from the frozen files. responses(fam, doc) -> text; default = the gold answer."""
    out = {}
    for fam in X.FAMILIES:
        pos = {}
        with open(os.path.join(DATASET, fam, "test.jsonl"), encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                t = X.task_name(fam, U.doc_tier(d))
                resp = responses(fam, d) if responses else json.dumps(json.loads(d[GOLD[fam]]) if isinstance(d[GOLD[fam]], str) else d[GOLD[fam]])
                s = {"doc_id": pos.get(t, 0), "doc": d, "target": getattr(U, f"doc_to_target_{fam}")(d), "resps": [[resp]], "filtered_resps": [resp],
                     "arguments": {"gen_args_0": {"arg_0": "x", "arg_1": {"until": ["\n\n\n\n"], "max_gen_toks": gen_toks, "do_sample": False, "temperature": 0.0}}},
                     "doc_hash": "d", "prompt_hash": "p", "target_hash": "t", **getattr(U, f"process_results_{fam}")(d, [resp])}
                pos[t] = pos.get(t, 0) + 1
                out.setdefault(t, []).append(s)
    return out


class PureFunctions(unittest.TestCase):
    def rows(self, p, seed=0):
        import random
        rng = random.Random(seed)
        rows = []
        for f in X.FAMILIES:
            for t, n in X.TIER_COUNTS.items():
                for i in range(n):
                    rows.append({"example_id": f"{f}|{t}|{i}", "task": X.task_name(f, t), "family": f, "tier": t, "origin": "new", "exact_match": int(rng.random() < p)})
        return rows

    def test_counts(self):
        self.assertEqual((X.ROWS_PER_FAMILY, X.TOTAL_ROWS, len(X.expected_task_counts())), (700, 2100, 21))

    def test_aggregates_unweighted_vs_rowweighted_differ(self):
        rows = self.rows(0.0)
        for r in rows:                                          # only the small easy tiers correct: row-weighted != unweighted all-21 mean
            r["exact_match"] = int(r["tier"] == "Github_easy")
        a = X.aggregates(rows)
        self.assertAlmostEqual(a["all21_unweighted_mean"], 1 / 7)
        self.assertAlmostEqual(a["rowweighted_overall"], 120 / 2100)
        self.assertEqual(a["hard9_unweighted_mean"], 0.0)

    def test_hard9_is_mean_of_nine_task_means(self):
        rows = self.rows(0.0)
        for r in rows:
            r["exact_match"] = int(r["task"] == "benchson_create_Github_medium")
        self.assertAlmostEqual(X.aggregates(rows)["hard9_unweighted_mean"], 1 / 9)

    def test_paired_bootstrap_is_deterministic_and_zero_for_identical(self):
        a = self.rows(0.5)
        schema = {r["example_id"]: f"s{hash(r['example_id']) % 97}" for r in a}
        schema = {r["example_id"]: "s" + str(i % 97) for i, r in enumerate(a)}
        r1 = X.paired_cluster_bootstrap(a, a, schema, b=50, seed=1)
        self.assertEqual(r1["difference"], 0.0)
        b = [dict(r, exact_match=0) for r in a]
        r2 = X.paired_cluster_bootstrap(a, b, schema, b=50, seed=1)
        r3 = X.paired_cluster_bootstrap(a, b, schema, b=50, seed=1)
        self.assertEqual(r2, r3)
        self.assertGreater(r2["difference"], 0.3)
        with self.assertRaises(Exception):
            X.paired_cluster_bootstrap(a, a[:-1], schema, b=5)

    def test_mcnemar(self):
        a = [{"example_id": str(i), "exact_match": 1} for i in range(10)]
        b = [{"example_id": str(i), "exact_match": 0 if i < 8 else 1} for i in range(10)]
        m = X.mcnemar_exact(a, b)
        self.assertEqual((m["a_only"], m["b_only"]), (8, 0))
        self.assertAlmostEqual(m["p"], 2 / 256 * 1.0)

    def test_identical_inputs_detects_prompt_change(self):
        a = [{"example_id": "x", "prompt_hash": "1", "target_hash": "2", "doc_hash": "3", "dataset_revision": X.DATASET_REVISION}]
        self.assertEqual(X.identical_inputs_problems(a, [dict(a[0])]), [])
        self.assertTrue(X.identical_inputs_problems(a, [dict(a[0], prompt_hash="9")]))

    def test_output_location_guard(self):
        self.assertEqual(RUN.location_problems("/x/eval_runs_extv2", "extv2-r1-123-r0", "r1"), [])
        for base, rid in (("/x/eval_runs", "extv2-r1-123-r0"), ("/x/eval_runs_r1", "extv2-r1-123-r0"), ("/x/eval_runs_extv2", "eval-r1-123-r0"), ("/x/eval_runs_extv2", "extv2-r0-123-r0")):
            self.assertTrue(RUN.location_problems(base, rid, "r1"), (base, rid))

    def test_adapter_required_only_for_adapters(self):
        self.assertTrue(RUN.adapter_problems("r0", None, None, None))
        self.assertTrue(RUN.adapter_problems("base", "/some/adapter", None, None))
        self.assertEqual(RUN.adapter_problems("base", None, None, None), [])

    def test_historical_constants_unchanged(self):
        self.assertEqual((E.ROWS_PER_FAMILY, E.TEST_ROWS), (150, 450))
        self.assertEqual(E.GEN_KWARGS["max_gen_toks"], 2048)


@unittest.skipUnless(HAVE, "EXTV2_DATASET not set: frozen dataset tests skipped")
class FrozenDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.U = load_utils()
        cls.emap = X.example_map(DATASET)

    def test_dataset_verified_against_manifest(self):
        self.assertEqual(X.dataset_problems(DATASET), [])

    def test_tampered_file_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            import shutil
            d = os.path.join(td, "ds")
            shutil.copytree(DATASET, d)
            with open(os.path.join(d, "fix", "test.jsonl"), "a") as f:
                f.write("\n")
            self.assertTrue(any("sha256 mismatch" in p for p in X.dataset_problems(d)))

    def test_example_map_complete_and_unique(self):
        self.assertEqual(len(self.emap), 2100)
        self.assertEqual(len({m["example_id"] for m in self.emap}), 2100)
        for t, n in X.expected_task_counts().items():
            self.assertEqual(sorted(m["doc_id"] for m in self.emap if m["task"] == t), list(range(n)))

    def test_tier_filter_order_equals_doc_id(self):
        # doc_id must be the position within the tier-filtered family file (what lm-eval's process_docs filter produces)
        for fam in X.FAMILIES:
            rows = [json.loads(l) for l in open(os.path.join(DATASET, fam, "test.jsonl"), encoding="utf-8")]
            for tier in X.TIER_COUNTS:
                names = [d["name"] for d in rows if self.U.doc_tier(d) == tier]
                mapped = [m["name"] for m in sorted((m for m in self.emap if m["task"] == X.task_name(fam, tier)), key=lambda m: m["doc_id"])]
                self.assertEqual(names, mapped)

    def test_task_dir_derivation_and_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            dst = os.path.join(td, "tasks")
            table = X.derive_task_dir(os.path.join(REPO, "lm_eval_tasks"), dst, DATASET)
            saved = dict(E.TEST_FILE_SHA256)
            saved = dict(E.TEST_FILE_SHA256)
            self.assertEqual(X.task_dir_problems(os.path.join(REPO, "lm_eval_tasks"), dst, DATASET, table), [])
            for fam in X.FAMILIES:
                y = open(os.path.join(dst, f"benchson_{fam}.yaml")).read()
                self.assertIn("max_gen_toks: 4096", y)
                self.assertNotIn("max_gen_toks: 2048", y)
            with open(os.path.join(dst, "benchson_fix.yaml"), "a") as f:                  # any further change is detected
                f.write("# x\n")
            self.assertTrue(X.task_dir_problems(os.path.join(REPO, "lm_eval_tasks"), dst, DATASET, table))
            self.assertEqual(E.TEST_FILE_SHA256, saved)          # the historical pinned table is restored
            self.assertEqual(E.TEST_FILE_SHA256, saved)          # the historical pinned table is restored
            self.assertEqual(E.function_reference_problems(dst), [])
            for fam in X.FAMILIES:
                self.assertIn(os.path.join(DATASET, fam, "test.jsonl"), open(os.path.join(dst, f"benchson_{fam}.yaml")).read())

    def test_gold_predictions_score_one_and_join_by_example_id(self):
        samples = simulated_samples(self.U)
        rows, probs = X.predictions_from_samples(samples, self.emap, DATASET, {"kind": "test"})
        self.assertEqual(probs, [])
        self.assertEqual(len(rows), 2100)
        a = X.aggregates(rows)
        # the 8 rows whose reference exceeds 2048 tokens cannot be produced in a 2048-token generation, but the gold text here is not length-limited: everything scores 1 except
        # rows the scorer cannot validate offline (remote $ref); the test only requires the structure and that nearly everything is correct
        self.assertGreater(a["rowweighted_overall"], 0.98)
        self.assertEqual(set(a["per_task"]), set(X.expected_task_counts()))
        for r in rows[:5]:
            self.assertEqual(r["dataset_revision"], X.DATASET_REVISION)
            self.assertTrue(r["example_id"].startswith("bx2__"))

    def test_wrong_document_or_missing_rows_are_detected(self):
        samples = simulated_samples(self.U)
        t = "benchson_create_Github_easy"
        bad = {k: list(v) for k, v in samples.items()}
        bad[t] = [dict(bad[t][0], doc=dict(bad[t][1]["doc"]))] + bad[t][1:]
        _rows, probs = X.predictions_from_samples(bad, self.emap, DATASET, {})
        self.assertTrue(any("differs from the frozen row" in p for p in probs))
        short = dict(samples)
        short[t] = samples[t][:-1]
        _rows, probs = X.predictions_from_samples(short, self.emap, DATASET, {})
        self.assertTrue(probs)

    def test_r2_full_run_is_refused_without_batch_probe(self):
        with tempfile.TemporaryDirectory() as td:
            base = os.path.join(td, "eval_runs_extv2")
            os.mkdir(base)
            code = RUN.main(["--kind", "r2", "--dataset-dir", DATASET, "--adapter-dir", td, "--train-run-dir", td, "--identity-json", os.path.join(td, "x.json"), "--out-base", base,
                             "--run-id", "extv2-r2-1-r0", "--repo", REPO])
            self.assertEqual(code, 2)
            self.assertEqual(os.listdir(base), [])

    def test_sbatch_syntax_and_output_guard(self):
        txt = open(os.path.join(CE, "slurm", "eval_extv2.sbatch"), encoding="utf-8").read()
        self.assertIn("eval_runs_extv2", txt)
        self.assertNotIn("sbatch controlled_experiment/slurm/eval_r", txt)
        self.assertEqual(subprocess.run(["bash", "-n", os.path.join(CE, "slurm", "eval_extv2.sbatch")]).returncode, 0)

    def test_sha_table_restored_after_exception_and_historical_call_unaffected(self):
        import shutil
        saved = dict(E.TEST_FILE_SHA256)
        with tempfile.TemporaryDirectory() as td:
            bad = os.path.join(td, "ds")
            shutil.copytree(DATASET, bad)
            with open(os.path.join(bad, "create", "test.jsonl"), "a") as f:
                f.write("\n")
            with self.assertRaises(Exception):
                X.derive_task_dir(os.path.join(REPO, "lm_eval_tasks"), os.path.join(td, "t1"), bad)          # tampered file: refused by the pinned hash
            self.assertEqual(E.TEST_FILE_SHA256, saved)
            # a historical call right after a V2 call must still reject the V2 files (historical table intact)
            with self.assertRaises(Exception):
                E.derive_task_dir(os.path.join(REPO, "lm_eval_tasks"), os.path.join(td, "t2"), X.test_files(DATASET))
            self.assertEqual(E.TEST_FILE_SHA256, saved)
            self.assertFalse(os.path.exists(os.path.join(td, "t2")))

    def test_pinned_hashes_detect_modified_manifest(self):
        import shutil
        with tempfile.TemporaryDirectory() as td:
            d = os.path.join(td, "ds")
            shutil.copytree(DATASET, d)
            m = json.load(open(os.path.join(d, "manifest.json")))
            m["note"] = "edited"
            json.dump(m, open(os.path.join(d, "manifest.json"), "w"))
            self.assertTrue(any("manifest.json" in p for p in X.dataset_problems(d)))

    def test_decoding_arguments_of_samples_are_checked(self):
        bad = simulated_samples(self.U, gen_toks=2048)
        _rows, probs = X.predictions_from_samples(bad, self.emap, DATASET, {})
        self.assertTrue(any("generation arguments" in p for p in probs))

    def test_full_run_needs_token_verification(self):
        with tempfile.TemporaryDirectory() as td:
            base = os.path.join(td, "eval_runs_extv2")
            os.mkdir(base)
            self.assertEqual(RUN.main(["--kind", "base", "--dataset-dir", DATASET, "--out-base", base, "--run-id", "extv2-base-1-r0", "--repo", REPO]), 2)
            self.assertEqual(os.listdir(base), [])

    def test_frozen_group_manifest_if_present(self):
        g = os.environ.get("EXTV2_GROUPS_DIR")
        if not g or not os.path.isdir(g):
            self.skipTest("EXTV2_GROUPS_DIR not set")
        import hashlib
        for line in open(os.path.join(g, "SHA256SUMS.txt")):
            sha, fn = line.split()
            self.assertEqual(hashlib.sha256(open(os.path.join(g, fn), "rb").read()).hexdigest(), sha, fn)
        man = json.load(open(os.path.join(g, "groups_manifest.json")))
        self.assertEqual(man["dataset_revision"], X.DATASET_REVISION)
        self.assertEqual(man["ties"]["schemas_split_across_struct_groups"], 0)
        self.assertEqual(man["ties"]["equal_scores_split_across_groups"], 0)
        groups = [json.loads(l) for l in open(os.path.join(g, "groups.jsonl"))]
        self.assertEqual({r["example_id"] for r in groups}, {m["example_id"] for m in self.emap})
        self.assertEqual(sum(r["len_abs3"] == "long" for r in groups), man["counts"]["len_abs3"]["long"])

    def test_prepare_job_covers_all_four_variants_and_historical_inputs(self):
        t = open(os.path.join(REPO, "controlled_experiment", "slurm", "eval_extv2_prepare_cpu.sbatch"), encoding="utf-8").read()
        for needle in ("for K in base r0 r1 r2", "--retro-record", "--batch-probe-json", "--identity-json", "extv2_verify_tokens.py", "MISSING=1", "EXTV2 PREP PASSED",
                       "r2_retro_verification.json", "batch_probe.json", "gate.json", "r0-24563938-r0", "r1-25046669-r0", "r2-25101417-r0"):
            self.assertIn(needle, t)
        self.assertNotIn("<", t.split("set -uo pipefail")[1].replace("<<'PYEOF'", ""))      # no placeholder paths

    def test_r2_gate_reads_training_run_and_retro_record(self):
        with tempfile.TemporaryDirectory() as td:
            base = os.path.join(td, "eval_runs_extv2")
            os.mkdir(base)
            adapter = os.path.join(td, "r2_runs", "r2-25101417-r0", "train_output")
            os.makedirs(adapter)
            rc = RUN.main(["--kind", "r2", "--dataset-dir", DATASET, "--out-base", base, "--run-id", "extv2-r2-1-r0", "--repo", REPO, "--adapter-dir", adapter,
                           "--train-run-dir", os.path.dirname(adapter), "--identity-json", os.path.join(td, "none.json"), "--retro-record", os.path.join(td, "none2.json"), "--dry-run"])
            self.assertEqual(rc, 2)                       # unreadable training-run records are a refusal, never a pass
            self.assertEqual(os.listdir(base), [])

    def test_runner_dry_run_creates_nothing_and_refuses_bad_args(self):
        with tempfile.TemporaryDirectory() as td:
            base = os.path.join(td, "eval_runs_extv2")
            os.mkdir(base)
            code = RUN.main(["--kind", "base", "--dataset-dir", DATASET, "--out-base", base, "--run-id", "extv2-base-1-r0", "--repo", REPO, "--dry-run"])
            self.assertEqual(code, 0)
            self.assertEqual(os.listdir(base), [])
            self.assertEqual(RUN.main(["--kind", "base", "--dataset-dir", DATASET, "--out-base", td, "--run-id", "extv2-base-1-r0", "--repo", REPO, "--dry-run"]), 2)

    def test_main_binds_no_local_name_that_shadows_a_module_function(self):
        """Regression: a local `probe` in main() made `return probe(...)` an UnboundLocalError (R0 probe job 25672742)."""
        import ast
        tree = ast.parse(open(RUN.__file__, encoding="utf-8").read())
        funcs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        bound = {t.id for n in ast.walk(main_fn) for t in ([n] if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) else [])}
        self.assertEqual(sorted(bound & funcs), [])

    @unittest.skipUnless(HAVE and os.path.isfile(os.environ.get("EXTV2_FEATURES", "")), "needs EXTV2_DATASET and EXTV2_FEATURES (frozen features.jsonl)")
    def test_main_r0_probe_dispatch_runs_probe_with_mocked_inference(self):
        """main() -> probe() for kind r0 with lm-eval, nvidia-smi and the sample files mocked: the real dispatch, dataset guard, probe dataset and task-dir derivation run."""
        from unittest import mock
        calls = []

        class Proc:
            returncode = 0
            def terminate(self): pass

        class FakeSubprocess:
            Popen = staticmethod(lambda cmd, **kw: Proc())
            STDOUT = subprocess.STDOUT
            DEVNULL = subprocess.DEVNULL
            @staticmethod
            def run(cmd, **kw):
                calls.append(cmd)
                return Proc()

        with tempfile.TemporaryDirectory() as td:
            base = os.path.join(td, "eval_runs_extv2")
            snap = os.path.join(td, "snap")
            os.mkdir(base)
            os.mkdir(snap)
            json.dump({"max_position_embeddings": 131072}, open(os.path.join(snap, "config.json"), "w"))
            with mock.patch.object(RUN, "adapter_problems", return_value=[]), mock.patch.object(RUN, "subprocess", FakeSubprocess), \
                    mock.patch.object(E, "find_outputs", return_value=(None, ["samples"])), mock.patch.object(E, "read_samples", side_effect=lambda f: [0] * 24):
                code = RUN.main(["--kind", "r0", "--dataset-dir", DATASET, "--adapter-dir", td, "--train-run-dir", td, "--identity-json", os.path.join(td, "x.json"), "--out-base", base,
                                 "--run-id", "extv2-r0-1-r0", "--repo", REPO, "--snapshot-dir", snap, "--features-jsonl", os.environ["EXTV2_FEATURES"], "--probe-longest", "8"])
            self.assertEqual(code, 0)
            rep = json.load(open(os.path.join(base, "extv2-r0-1-r0", "probe_report.json")))
            self.assertTrue(rep["ok"])
            self.assertEqual((rep["rows_requested"], rep["max_gen_toks"], rep["max_position_embeddings"]), (24, 4096, 131072))
            self.assertEqual(len(calls), 1)
            self.assertIn("--apply_chat_template", calls[0])


if __name__ == "__main__":
    unittest.main()
