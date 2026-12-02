"""Torch-free, network-free, weight-free tests for the R0 benchmark-evaluation preparation (eval_r0_plan / eval_r0_preflight / run_eval_r0 / eval_r0.sbatch).
They run against the real original artifacts in the repo (June results, published manifest, test split, lm_eval_tasks) but never modify them.
Not covered here (BGU/GPU only): lm-eval actually loading the derived tasks (--load-tasks), tokenization lengths, the model run itself, GPU memory and runtime."""
import ast
import copy
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CE = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(CE, ".."))
sys.path.insert(0, os.path.join(CE, "scripts"))
import smoke_plan as P  # noqa: E402
import eval_r0_plan as E  # noqa: E402
import eval_r0_preflight as PF  # noqa: E402

PATHS = PF.paths(REPO)
SCRIPTS = os.path.join(CE, "scripts")


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def copy_tree_writable(src, dst, ignore=None):
    """Copies content only. shutil.copytree would also copy permission bits, so a read-only source (files 0400 / directories 0555 after a tar transfer, as on BGU)
    would give an unwritable and even undeletable copy. The copy is made owner-writable so the fixture can corrupt it and the temp dir can be removed."""
    shutil.copytree(src, dst, ignore=ignore, copy_function=shutil.copyfile)
    for d, _, files in os.walk(dst):
        os.chmod(d, 0o700)
        for f in files:
            os.chmod(os.path.join(d, f), 0o600)


def tree_hashes(root):
    out = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            with open(p, "rb") as fh:
                out[p] = hashlib.sha256(fh.read()).hexdigest()
    return out


class TestBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v2, cls.base, cls.alora = (load(PATHS["ref"][k]) for k in ("v2", "base", "alora"))

    def test_readme_headline_is_unweighted_mean_of_nine_tier_values(self):
        self.assertEqual(E.baseline_problems(self.v2), [])
        b = E.june_baseline(self.v2)
        self.assertEqual([round(b["hard_unweighted_family"][f], 3) for f in E.FAMILIES], [0.474, 0.772, 0.806])
        self.assertEqual(round(b["hard_unweighted_mean"], 3), 0.684)

    def test_row_weighted_numbers_differ_and_are_reported_separately(self):
        b = E.june_baseline(self.v2)
        self.assertEqual(b["hard_rows"], 260)
        self.assertEqual(b["all_rows"], 450)
        self.assertEqual([round(b["hard_rowweighted_family"][f], 4) for f in E.FAMILIES], [0.4362, 0.7614, 0.8718])
        self.assertEqual(round(b["hard_rowweighted_overall"], 4), 0.6769)

    def test_counts_are_integers_and_k_matches(self):
        b = E.june_baseline(self.v2)
        self.assertEqual([b["per_task"][E.task_name("create", t)]["k"] for t in E.HARD_TIERS], [13, 15, 13])
        self.assertEqual([b["per_task"][E.task_name("modify", t)]["n"] for t in E.HARD_TIERS], [28, 47, 3])

    def test_base_and_alora_reference_scores(self):
        self.assertAlmostEqual(E.june_baseline(self.base)["hard_unweighted_mean"], 0.545, places=3)
        self.assertAlmostEqual(E.june_baseline(self.alora)["hard_unweighted_mean"], 0.6386, places=3)

    def test_tampered_baseline_is_detected(self):
        r = copy.deepcopy(self.v2)
        r["results"]["benchson_create_Github_hard"]["exact_match,none"] = 0.5
        self.assertTrue(E.baseline_problems(r))

    def test_non_integer_count_is_rejected(self):
        r = copy.deepcopy(self.v2)
        r["results"]["benchson_create_Github_hard"]["exact_match,none"] = 0.4
        self.assertTrue(E.baseline_problems(r))

    def test_nine_configurations_are_benchson_task_x_tier_not_jsonschemabench(self):
        self.assertEqual(len(E.hard_tasks()), 9)
        self.assertTrue(all(t.startswith("benchson_") for t in E.hard_tasks()))
        self.assertEqual(sorted(E.HARD_TIERS), sorted(["Github_medium", "Github_hard", "schemas"]))
        rows = {f: [json.loads(l) for l in E.sha_lines(PATHS["test"][f])] for f in E.FAMILIES}
        src = E.source_of_tiers(rows)
        self.assertEqual(src["schemas"], ["schemas"])
        self.assertEqual(src["Github_hard"], ["jsonschemabench"])


class TestProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v2 = load(PATHS["ref"]["v2"])
        cls.utils = read(PATHS["utils"])

    def test_june_protocol_matches_repo_settings(self):
        f = E.june_protocol(self.v2)
        self.assertEqual(E.protocol_problems(f), [])
        self.assertEqual(f["lm_eval_version"], "0.4.10")
        self.assertEqual(f["batch_size"], "8")
        self.assertIsNone(f["limit"])

    def test_protocol_deviation_detected(self):
        r = copy.deepcopy(self.v2)
        r["configs"]["benchson_fix_schemas"]["generation_kwargs"]["max_gen_toks"] = 1024
        self.assertTrue(E.protocol_problems(E.june_protocol(r)))
        r = copy.deepcopy(self.v2)
        r["config"]["limit"] = 5
        self.assertTrue(E.protocol_problems(E.june_protocol(r)))

    def test_embedded_code_equals_repo_utils(self):
        self.assertEqual(E.embedded_code_problems(self.v2, self.utils), [])

    def test_changed_utils_is_detected(self):
        bad = self.utils.replace("def process_results_fix", "def process_results_fix_old", 1)
        self.assertTrue(E.embedded_code_problems(self.v2, bad))

    def test_task_hashes_identical_across_june_runs(self):
        h = [load(PATHS["ref"][k])["task_hashes"] for k in ("base", "v2", "alora")]
        self.assertEqual(h[0], h[1])
        self.assertEqual(h[1], h[2])
        self.assertEqual(len(h[0]), 21)

    def test_chat_template_hash_recorded(self):
        self.assertEqual(self.v2["chat_template_sha"], P.CHAT_TEMPLATE_SHA256)
        self.assertEqual(E.template_problems("anything else"), ["tokenizer chat template sha256 differs from the one June used"])

    def test_repo_yamls_have_original_generation_settings(self):
        for fam in E.FAMILIES:
            self.assertEqual(E.yaml_generation_problems(read(os.path.join(PATHS["tasks_src"], f"benchson_{fam}.yaml"))), [], fam)

    def test_yaml_with_limit_or_train_split_is_rejected(self):
        t = read(os.path.join(PATHS["tasks_src"], "benchson_fix.yaml"))
        self.assertTrue(E.yaml_generation_problems(t + "\ntrain_split: train\n"))
        self.assertTrue(E.yaml_generation_problems(t.replace("max_gen_toks: 2048", "max_gen_toks: 512")))


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jn = {t: v["effective"] for t, v in load(PATHS["ref"]["v2"])["n-samples"].items()}
        cls.manifest = load(PATHS["manifest"])

    def test_real_test_split_passes(self):
        self.assertEqual(E.data_problems(PATHS["test"], self.jn, self.manifest), [])

    def test_hash_constants_equal_published_manifest(self):
        for f in E.FAMILIES:
            self.assertEqual(E.TEST_FILE_SHA256[f], self.manifest["source_file_sha256"][f"{f}/test.jsonl"])
        self.assertEqual(self.manifest["revision"], E.PUBLISHED_REVISION)

    def test_train_and_validation_paths_are_named_and_rejected_even_when_absent(self):
        d = os.path.dirname(PATHS["test"]["create"])
        for name in ("train.jsonl", "validation.jsonl"):
            probs = E.data_problems(dict(PATHS["test"], create=os.path.join(d, name)), self.jn, self.manifest)
            self.assertTrue(any("not a test.jsonl" in x for x in probs), (name, probs))
            self.assertTrue(any("missing" in x or "sha256" in x for x in probs), (name, probs))

    def test_byte_identical_copy_named_train_or_validation_is_rejected_by_name(self):
        with tempfile.TemporaryDirectory() as t:
            for name in ("train.jsonl", "validation.jsonl", "train_3000.jsonl"):
                p = os.path.join(t, name)
                with open(PATHS["test"]["create"], "rb") as src, open(p, "wb") as dst:
                    dst.write(src.read())
                self.assertEqual(P.sha256_file(p), E.TEST_FILE_SHA256["create"])        # the hash alone would pass: the name is a separate gate
                probs = E.data_problems(dict(PATHS["test"], create=p), self.jn, self.manifest)
                self.assertTrue(any("not a test.jsonl" in x for x in probs), (name, probs))

    def test_valid_json_same_structure_but_different_content_named_test_is_rejected_by_hash(self):
        with tempfile.TemporaryDirectory() as t:
            os.makedirs(os.path.join(t, "create"))
            p = os.path.join(t, "create", "test.jsonl")
            lines = E.sha_lines(PATHS["test"]["create"])
            row = json.loads(lines[0])
            row["name"] = str(row.get("name")) + "-changed"
            lines[0] = json.dumps(row, ensure_ascii=False).encode()
            with open(p, "wb") as f:
                f.write(b"\n".join(lines) + b"\n")
            probs = E.data_problems(dict(PATHS["test"], create=p), self.jn, self.manifest)
            self.assertEqual(len(E.sha_lines(p)), 150)                                   # right row count, right keys, right tiers: only the hash can catch it
            self.assertTrue(any("is not the published test split" in x for x in probs), probs)
            self.assertTrue(any("differs from published_manifest.json" in x for x in probs), probs)

    def test_another_familys_test_file_is_rejected_for_the_wrong_family(self):
        probs = E.data_problems(dict(PATHS["test"], create=PATHS["test"]["fix"]), self.jn, self.manifest)
        self.assertTrue(any(x.startswith("create:") and "is not the published test split" in x for x in probs), probs)

    def test_real_train_and_validation_files_are_rejected_when_present(self):
        d = os.path.dirname(PATHS["test"]["create"])
        found = [n for n in ("train.jsonl", "validation.jsonl") if os.path.isfile(os.path.join(d, n))]
        if not found:
            self.skipTest("no train/validation files in this tree (expected on BGU)")
        for n in found:
            probs = E.data_problems(dict(PATHS["test"], create=os.path.join(d, n)), self.jn, self.manifest)
            self.assertTrue(any("not a test.jsonl" in x for x in probs) and any("sha256" in x for x in probs), probs)

    def test_task_derivation_refuses_a_non_test_file_and_creates_nothing(self):
        with tempfile.TemporaryDirectory() as t:
            os.makedirs(os.path.join(t, "create"))
            bad = os.path.join(t, "create", "test.jsonl")
            lines = E.sha_lines(PATHS["test"]["create"])
            with open(bad, "wb") as f:
                f.write(b"\n".join(lines[:-1]) + b"\n")
            dst = os.path.join(t, "tasks")
            with self.assertRaises(P.SmokeError):
                E.derive_task_dir(PATHS["tasks_src"], dst, dict(PATHS["test"], create=bad))
            self.assertFalse(os.path.exists(dst))
            with self.assertRaises(P.SmokeError):
                E.derive_task_dir(PATHS["tasks_src"], dst, dict(PATHS["test"], create=os.path.join(os.path.dirname(PATHS["test"]["create"]), "train.jsonl")))
            self.assertFalse(os.path.exists(dst))

    def test_prepare_fails_and_derives_nothing_when_a_test_file_is_wrong(self):
        original = P.sha256_file(PATHS["test"]["fix"])
        with tempfile.TemporaryDirectory() as t:
            repo = os.path.join(t, "repo")
            for rel in ("lm_eval_tasks", "original_training/reference", "data_published"):
                copy_tree_writable(os.path.join(REPO, rel), os.path.join(repo, rel), ignore=shutil.ignore_patterns("__pycache__", "train.jsonl", "validation.jsonl", "benchmark_*"))
            target = os.path.join(repo, "data_published", E.PUBLISHED_REVISION[:12], "original_files", "fix", "test.jsonl")
            real = os.path.realpath(target)
            self.assertTrue(real.startswith(os.path.realpath(t) + os.sep))                           # isolated: the copy lives under the temp dir, not in the repo
            self.assertFalse(os.path.samefile(target, PATHS["test"]["fix"]))                         # a real copy, not a link to the published file
            self.assertTrue(os.stat(target).st_mode & stat.S_IWUSR, "copied test file must be owner-writable (source permission bits are not inherited)")
            self.assertTrue(os.access(target, os.W_OK))
            self.assertEqual(P.sha256_file(target), E.TEST_FILE_SHA256["fix"])                       # starts as the exact published bytes
            with open(target, "ab") as f:
                f.write(b'{"extra": 1}\n')
            self.assertNotEqual(P.sha256_file(target), E.TEST_FILE_SHA256["fix"])                    # now corrupted: the negative case is real
            rep = PF.prepare(os.path.join(t, "prep"), repo)
            self.assertFalse(rep["ok"])
            self.assertIsNone(rep["tasks_dir"])
            self.assertFalse(os.path.exists(os.path.join(t, "prep", "tasks")))
            self.assertTrue(any("sha256" in c["detail"] or "rows" in c["detail"] for c in rep["checks"] if not c["ok"]))
        self.assertEqual(P.sha256_file(PATHS["test"]["fix"]), original)                              # the published file was never touched

    def test_modified_test_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            sub = os.path.join(t, "create")
            os.makedirs(sub)
            p = os.path.join(sub, "test.jsonl")
            lines = E.sha_lines(PATHS["test"]["create"])
            with open(p, "wb") as f:
                f.write(b"\n".join(lines[:-1]) + b"\n")
            probs = E.data_problems(dict(PATHS["test"], create=p), self.jn, self.manifest)
            self.assertTrue(any("sha256" in x for x in probs) and any("149 rows" in x for x in probs))

    def test_missing_file_reported(self):
        self.assertTrue(E.data_problems(dict(PATHS["test"], fix="/nonexistent/test.jsonl"), self.jn, self.manifest))

    def test_tier_counts_equal_june_n_samples(self):
        for fam in E.FAMILIES:
            rows = [json.loads(l) for l in E.sha_lines(PATHS["test"][fam])]
            counts = {}
            for r in rows:
                counts[E.tier_of(r)] = counts.get(E.tier_of(r), 0) + 1
            self.assertEqual(counts, {t: self.jn[E.task_name(fam, t)] for t in E.ALL_TIERS})


class TestDerivedTasks(unittest.TestCase):
    def test_derive_changes_only_dataset_blocks_and_leaves_originals_alone(self):
        before = tree_hashes(PATHS["tasks_src"])
        with tempfile.TemporaryDirectory() as t:
            dst = os.path.join(t, "tasks")
            table = E.derive_task_dir(PATHS["tasks_src"], dst, PATHS["test"])
            self.assertEqual(E.derived_problems(PATHS["tasks_src"], dst, table), [])
            patched = [k for k, v in table.items() if v["patched"]]
            self.assertEqual(sorted(patched), ["benchson_create.yaml", "benchson_fix.yaml", "benchson_modify.yaml"])
            for k, v in table.items():
                if not v["patched"]:
                    self.assertEqual(v["source_sha256"], v["derived_sha256"], k)
            for fam in E.FAMILIES:
                txt = read(os.path.join(dst, f"benchson_{fam}.yaml"))
                self.assertIn("dataset_path: json", txt)
                self.assertIn(PATHS["test"][fam], txt)
                self.assertNotIn("aviv1ron1", "\n".join(l for l in txt.splitlines() if not l.lstrip().startswith("#")))
                self.assertIn("max_gen_toks: 2048", txt)
                self.assertNotIn("train.jsonl", txt)
            self.assertEqual(len([k for k in table if k.startswith("tiers")]), 22)                 # 21 tier YAMLs + the added utils.py
            self.assertEqual([k for k, v in table.items() if v.get("added_from")], ["tiers/utils.py"])
            with open(os.path.join(dst, "utils.py"), "a") as f:
                f.write("# tamper\n")
            self.assertTrue(E.derived_problems(PATHS["tasks_src"], dst, table))
        self.assertEqual(tree_hashes(PATHS["tasks_src"]), before)

    def test_derive_refuses_existing_directory(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(OSError):
                E.derive_task_dir(PATHS["tasks_src"], t, PATHS["test"])

    def test_patch_rejects_non_test_path(self):
        txt = read(os.path.join(PATHS["tasks_src"], "benchson_create.yaml"))
        with self.assertRaises(P.SmokeError):
            E.patch_base_yaml(txt, "create", "/data/train.jsonl")
        with self.assertRaises(P.SmokeError):
            E.patch_base_yaml(txt, "create", "relative/test.jsonl")
        with self.assertRaises(P.SmokeError):
            E.patch_base_yaml(txt, "fix", "/data/test.jsonl")


class TestCommand(unittest.TestCase):
    def test_argv_equals_original_command(self):
        a = E.lm_eval_argv("pretrained=ibm-granite/granite-4.1-3b,peft=/x", "/t", "/o")
        self.assertEqual(a, ["--model", "hf", "--model_args", "pretrained=ibm-granite/granite-4.1-3b,peft=/x", "--tasks", "benchson_tiers", "--include_path", "/t",
                             "--apply_chat_template", "--log_samples", "--output_path", "/o", "--batch_size", "8", "--device", "cuda:0"])
        for forbidden in ("--limit", "--gen_kwargs", "--num_fewshot", "--fewshot_as_multiturn", "--system_instruction", "--seed"):
            self.assertNotIn(forbidden, a)

    def test_smoke_limit_is_the_only_addition(self):
        self.assertEqual(E.lm_eval_argv("m", "/t", "/o", 3)[-2:], ["--limit", "3"])
        for bad in (0, -1, "3", 2.5):
            with self.assertRaises(P.SmokeError):
                E.lm_eval_argv("m", "/t", "/o", bad)

    def test_model_args(self):
        self.assertEqual(E.model_args("/a"), "pretrained=ibm-granite/granite-4.1-3b,peft=/a")
        self.assertEqual(E.model_args(None), "pretrained=ibm-granite/granite-4.1-3b")
        self.assertIn(f"revision={P.REVISION}", E.model_args("/a", pin_revision=True))
        self.assertEqual(E.margs_problems(E.model_args("/a"), "/a"), [])
        self.assertTrue(E.margs_problems("pretrained=other,peft=/a", "/a"))
        self.assertTrue(E.margs_problems("pretrained=ibm-granite/granite-4.1-3b,peft=/b", "/a"))
        self.assertTrue(E.margs_problems("pretrained=ibm-granite/granite-4.1-3b,peft=/a,load_in_4bit=True", "/a"))


def make_adapter(d, cfg_overrides=None):
    cfg = {"peft_type": "LORA", "r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "bias": "none", "alora_invocation_tokens": None, "modules_to_save": None, "use_dora": False,
           "target_modules": ["v_proj", "k_proj", "down_proj", "q_proj", "up_proj", "o_proj", "gate_proj"],
           "base_model_name_or_path": f"/cache/models--ibm-granite--granite-4.1-3b/snapshots/{P.REVISION}"}
    cfg.update(cfg_overrides or {})
    os.makedirs(d)
    with open(os.path.join(d, "adapter_config.json"), "w") as fh:
        json.dump(cfg, fh)
    with open(os.path.join(d, "adapter_model.safetensors"), "wb") as f:
        f.write((2).to_bytes(8, "little") + b"{}")


class TestAdapter(unittest.TestCase):
    def test_good_adapter(self):
        with tempfile.TemporaryDirectory() as t:
            a = os.path.join(t, "ad")
            make_adapter(a)
            self.assertEqual(E.adapter_problems(a, [os.path.join(t, "out")]), [])
            self.assertEqual(sorted(E.adapter_snapshot(a)), ["adapter_config.json", "adapter_model.safetensors"])

    def test_wrong_rank_alora_or_base_revision_rejected(self):
        for ov in ({"r": 8}, {"alora_invocation_tokens": [1]}, {"base_model_name_or_path": "/x/other"}, {"use_dora": True}, {"peft_type": "ALORA"}):
            with tempfile.TemporaryDirectory() as t:
                a = os.path.join(t, "ad")
                make_adapter(a, ov)
                self.assertTrue(E.adapter_problems(a), ov)

    def test_output_directory_inside_adapter_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            a = os.path.join(t, "ad")
            make_adapter(a)
            self.assertTrue(E.adapter_problems(a, [os.path.join(a, "eval")]))
            self.assertTrue(E.adapter_problems(a, [t]))

    def test_truncated_weights_and_missing_dir(self):
        with tempfile.TemporaryDirectory() as t:
            a = os.path.join(t, "ad")
            make_adapter(a)
            with open(os.path.join(a, "adapter_model.safetensors"), "ab") as f:
                f.write(b"x")
            self.assertTrue(E.adapter_problems(a))
            self.assertTrue(E.adapter_problems(os.path.join(t, "nope")))

    def test_snapshot_detects_modification(self):
        with tempfile.TemporaryDirectory() as t:
            a = os.path.join(t, "ad")
            make_adapter(a)
            s1 = E.adapter_snapshot(a)
            with open(os.path.join(a, "extra.bin"), "w") as fh:
                fh.write("x")
            self.assertNotEqual(s1, E.adapter_snapshot(a))

    def test_real_r0_adapter_config_accepted_when_present(self):
        cfg = os.path.join(REPO, "r0_results")
        found = [os.path.join(d, f) for d, _, fs in os.walk(cfg) for f in fs if f == "adapter_config.json"] if os.path.isdir(cfg) else []
        if not found:
            self.skipTest("no local copy of the R0 adapter_config.json")
        c = load(found[0])
        self.assertEqual(P.lora_problems(c), [])
        self.assertEqual(os.path.basename(c["base_model_name_or_path"]), P.REVISION)
        self.assertIsNone(c["alora_invocation_tokens"])
        self.assertFalse(c["use_dora"])


LORA_NUMEL = E.ADAPTER_PARAMS - E.BASE_PARAMS          # 31129600: the difference June recorded between its adapter and base runs


def synthetic_run(june, mode="r0", adapter="/ad", smoke_limit=None, model_sha=None):
    """A run that is identical to June's, as lm-eval would report it for `mode`; `smoke_limit` truncates samples and n-samples like --limit."""
    res = copy.deepcopy(june)
    res["config"]["model_args"] = {"pretrained": P.MODEL, "peft": adapter} if mode == "r0" else {"pretrained": P.MODEL}
    res["config"]["model_num_parameters"] = E.ADAPTER_PARAMS if mode == "r0" else E.BASE_PARAMS
    res["config"]["model_sha"] = P.REVISION if model_sha is None else model_sha
    res["config"]["limit"] = smoke_limit
    samples = {}
    for t in E.all_tasks():
        n = june["n-samples"][t]["effective"]
        k = round(june["results"][t]["exact_match,none"] * n)
        m = n if smoke_limit is None else min(smoke_limit, n)
        samples[t] = [{"doc_id": i, "exact_match": 1.0 if i < k else 0.0} for i in range(m)]
        res["n-samples"][t] = {"original": june["n-samples"][t]["original"], "effective": m}
        if smoke_limit is not None:
            res["results"][t]["exact_match,none"] = sum(x["exact_match"] for x in samples[t]) / m
    return res, samples


def provenance(snapshot_name=None, refs="main_ok", problems=()):
    return {"snapshot_dir": f"/c/models--m/snapshots/{snapshot_name or P.REVISION}", "refs_main": P.REVISION if refs == "main_ok" else refs, "problems": list(problems), "files": {}}


class TestVerifyEval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.june = load(PATHS["ref"]["v2"])
        cls.utils = read(PATHS["utils"])

    def run_verify(self, res, samples, before=None, after=None, mode="r0", **kw):
        if mode == "r0":
            kw.setdefault("adapter_numel_value", LORA_NUMEL)
            kw.setdefault("adapter_config_numel", LORA_NUMEL)
            before = {"a": "1"} if before is None else before
            after = {"a": "1"} if after is None else after
        return E.verify_eval(self.june, res, samples, before, after, "/ad", self.utils, mode=mode, **kw)

    def bad(self, checks):
        return [c["name"] for c in checks if not c["ok"] and c["essential"]]

    def test_identical_run_passes_everything(self):
        res, s = synthetic_run(self.june)
        c = self.run_verify(res, s)
        self.assertEqual(self.bad(c), [])
        self.assertTrue(all(x["ok"] for x in c))
        self.assertEqual(E.eval_final_status({}, c), ("COMPLETED", 0))

    def test_adapter_modified_during_eval_fails(self):
        res, s = synthetic_run(self.june)
        self.assertTrue(self.bad(self.run_verify(res, s, after={"a": "2"})))

    def test_limit_or_missing_rows_fail_for_full_run_but_not_smoke(self):
        res, s = synthetic_run(self.june)
        res["config"]["limit"] = 5
        self.assertTrue(self.bad(self.run_verify(res, s)))
        res2, s2 = synthetic_run(self.june)
        s2["benchson_fix_schemas"] = s2["benchson_fix_schemas"][:-1]
        self.assertTrue(self.bad(self.run_verify(res2, s2)))

    def test_smoke_run_is_flagged_and_never_completed(self):
        res, s = synthetic_run(self.june, smoke_limit=5)
        c = self.run_verify(res, s, smoke_limit=5)
        self.assertEqual(E.eval_final_status({}, c, smoke=True), ("SMOKE_ONLY_COMPLETED", 0))

    def test_wrong_decoding_template_or_model_fail(self):
        for mut in (lambda r: r["configs"]["benchson_create_Github_hard"]["generation_kwargs"].update(max_gen_toks=512),
                    lambda r: r["configs"]["benchson_create_Github_hard"]["generation_kwargs"].update(do_sample=True),
                    lambda r: r.update(chat_template_sha="0" * 64),
                    lambda r: r["config"].update(batch_size="16"),
                    lambda r: r["config"].update(model_sha="deadbeef"),
                    lambda r: r["config"].update(gen_kwargs={"temperature": 0.7}),
                    lambda r: r["config"].update(model_dtype="torch.float16"),
                    lambda r: r["config"]["model_args"].update(peft="/other"),
                    lambda r: r["config"].update(model_num_parameters=E.BASE_PARAMS)):
            res, s = synthetic_run(self.june)
            mut(res)
            self.assertTrue(self.bad(self.run_verify(res, s)))

    def test_changed_scoring_code_fails(self):
        res, s = synthetic_run(self.june)
        res["configs"]["benchson_modify_schemas"]["process_results"] = "def process_results_modify(doc, results):\n    return {}"
        self.assertTrue(self.bad(self.run_verify(res, s)))

    def test_nonfinite_or_out_of_range_metric_fails(self):
        for v in (float("nan"), 1.5, -0.1):
            res, s = synthetic_run(self.june)
            res["results"]["benchson_fix_schemas"]["exact_match,none"] = v
            self.assertTrue(self.bad(self.run_verify(res, s)))

    def test_per_example_scores_must_average_to_reported_value(self):
        res, s = synthetic_run(self.june)
        s["benchson_create_Github_hard"][0]["exact_match"] = 1.0 - s["benchson_create_Github_hard"][0]["exact_match"]
        self.assertTrue(self.bad(self.run_verify(res, s)))

    def test_task_hash_difference_is_warning_not_failure(self):
        res, s = synthetic_run(self.june)
        res["task_hashes"] = dict(res["task_hashes"], benchson_create_schemas="x")
        c = self.run_verify(res, s)
        self.assertEqual(self.bad(c), [])
        self.assertEqual(E.eval_final_status({}, c)[0], "COMPLETED_WITH_WARNINGS")

    def test_version_differences_are_warnings(self):
        res, s = synthetic_run(self.june)
        res["lm_eval_version"] = "0.4.13"
        res["transformers_version"] = "5.9.1"
        c = self.run_verify(res, s)
        self.assertEqual(self.bad(c), [])
        self.assertEqual(E.eval_final_status({}, c)[0], "COMPLETED_WITH_WARNINGS")

    def test_base_mode_has_no_adapter(self):
        res, s = synthetic_run(self.june, mode="base")
        self.assertEqual(self.bad(self.run_verify(res, s, mode="base")), [])
        self.assertEqual(self.bad(self.run_verify(res, s, mode="base", before=None, after=None)), [])
        res["config"]["model_args"]["peft"] = "/ad"
        self.assertTrue(self.bad(self.run_verify(res, s, mode="base")))

    def test_phase_errors_map_to_exit_codes(self):
        self.assertEqual(E.eval_final_status({"preflight": "x"}, []), ("FAILED_PREFLIGHT", 2))
        self.assertEqual(E.eval_final_status({"evaluation": "x"}, []), ("FAILED_EVALUATION", 3))
        self.assertEqual(E.eval_final_status({"verification": "x"}, []), ("FAILED_VERIFICATION", 4))


class TestCompareAndBootstrap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.june = load(PATHS["ref"]["v2"])

    def test_identical_results_have_zero_difference(self):
        c = E.compare(self.june, self.june)
        self.assertTrue(all(r["diff"] == 0 for r in c["rows"]))
        self.assertEqual(len(c["rows"]), 21)
        self.assertEqual(sum(1 for r in c["rows"] if r["hard"]), 9)
        self.assertAlmostEqual(c["hard_unweighted_mean"]["r0"], c["hard_unweighted_mean"]["june"])

    def test_bootstrap_is_deterministic_and_contains_zero_for_identical_rates(self):
        res, s = synthetic_run(self.june)
        flags = {t: [int(x["exact_match"]) for x in s[t]] for t in E.hard_tasks()}
        b = E.june_baseline(self.june)
        kn = {t: (b["per_task"][t]["k"], b["per_task"][t]["n"]) for t in E.hard_tasks()}
        o1 = E.bootstrap_difference(flags, kn, b=400, seed=1)
        o2 = E.bootstrap_difference(flags, kn, b=400, seed=1)
        self.assertEqual(o1, o2)
        self.assertLess(o1["mean"]["lo95"], 0.0)
        self.assertGreater(o1["mean"]["hi95"], 0.0)
        self.assertGreater(o1["mean"]["hi95"] - o1["mean"]["lo95"], 0.05)

    def test_bootstrap_detects_large_shift(self):
        flags = {t: [1] * 20 for t in E.hard_tasks()}
        kn = {t: (0, 20) for t in E.hard_tasks()}
        o = E.bootstrap_difference(flags, kn, b=200, seed=2)
        self.assertGreater(o["mean"]["lo95"], 0.9)


class TestMemoryEstimate(unittest.TestCase):
    def test_kv_cache_formula(self):
        cfg = {"num_hidden_layers": 40, "num_key_value_heads": 8, "hidden_size": 2560, "num_attention_heads": 32}
        self.assertEqual(E.kv_cache_bytes(cfg, 1000, 1), 2 * 40 * 8 * 80 * 2 * 1000)
        self.assertEqual(E.kv_cache_bytes(cfg, 1000, 8), 8 * E.kv_cache_bytes(cfg, 1000, 1))


class TestPreflight(unittest.TestCase):
    def test_static_checks_pass_on_the_real_repo(self):
        checks, facts = PF.static_checks(REPO)
        failed = [c["name"] + ": " + c["detail"] for c in checks if not c["ok"]]
        self.assertEqual(failed, [])
        self.assertEqual(round(facts["baseline_v2"]["hard_unweighted_mean"], 3), 0.684)
        self.assertEqual(len(facts["hard_tasks"]), 9)

    def test_missing_artifact_is_reported_not_guessed(self):
        with tempfile.TemporaryDirectory() as t:
            checks, facts = PF.static_checks(t)
            self.assertFalse(checks[0]["ok"])
            self.assertIn("missing", checks[0]["detail"])
            self.assertEqual(facts, {})

    def test_prepare_writes_only_inside_out_dir_and_is_not_repeatable(self):
        before = {**tree_hashes(PATHS["tasks_src"]), **{p: P.sha256_file(p) for p in PATHS["test"].values()}}
        with tempfile.TemporaryDirectory() as t:
            out = os.path.join(t, "prep")
            rep = PF.prepare(out, REPO)
            self.assertTrue(os.path.isfile(os.path.join(out, "prepare.json")))
            self.assertEqual([c["name"] for c in rep["checks"] if not c["ok"] and c.get("essential", True)], [])
            self.assertTrue(rep["ok"])
            with self.assertRaises(OSError):
                PF.prepare(out, REPO)
            self.assertEqual(PF.main(["check", "--out-dir", out]), 0)
        after = {**tree_hashes(PATHS["tasks_src"]), **{p: P.sha256_file(p) for p in PATHS["test"].values()}}
        self.assertEqual(before, after)

    def test_prepare_with_bad_adapter_fails(self):
        with tempfile.TemporaryDirectory() as t:
            a = os.path.join(t, "ad")
            make_adapter(a, {"r": 8})
            rep = PF.prepare(os.path.join(t, "prep"), REPO, adapter_dir=a)
            self.assertFalse(rep["ok"])

    def test_runtime_checks_are_warnings_unless_required(self):
        soft = PF.runtime_checks(require_runtime=False)
        hard = PF.runtime_checks(require_runtime=True)
        self.assertTrue(all(not c["essential"] for c in soft))
        self.assertTrue(all(c["essential"] for c in hard))


class TestSnapshotResolution(unittest.TestCase):
    def setUp(self):
        self.saved = {k: os.environ.get(k) for k in ("HF_HUB_CACHE", "HF_HOME")}

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_default_snapshot_resolution_order(self):
        os.environ.pop("HF_HUB_CACHE", None)
        os.environ.pop("HF_HOME", None)
        tail = os.path.join("models--ibm-granite--granite-4.1-3b", "snapshots", P.REVISION)
        self.assertEqual(PF.default_snapshot_dir(), os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub", tail))
        os.environ["HF_HOME"] = "/h"
        self.assertEqual(PF.default_snapshot_dir(), os.path.join("/h", "hub", tail))
        os.environ["HF_HUB_CACHE"] = "/c"
        self.assertEqual(PF.default_snapshot_dir(), os.path.join("/c", tail))

    def test_refs_main_must_point_to_pinned_revision(self):
        with tempfile.TemporaryDirectory() as t:
            model = os.path.join(t, "models--ibm-granite--granite-4.1-3b")
            snap = os.path.join(model, "snapshots", P.REVISION)
            os.makedirs(snap)
            self.assertTrue(PF.refs_problems(snap))
            self.assertEqual(PF.refs_problems(snap, pin_revision=True), [])
            os.makedirs(os.path.join(model, "refs"))
            with open(os.path.join(model, "refs", "main"), "w") as f:
                f.write("0" * 40)
            self.assertTrue(PF.refs_problems(snap))
            with open(os.path.join(model, "refs", "main"), "w") as f:
                f.write(P.REVISION + "\n")
            self.assertEqual(PF.refs_problems(snap), [])

    def test_runner_always_checks_the_cache_and_gpu(self):
        src = read(os.path.join(SCRIPTS, "run_eval_r0.py"))
        self.assertIn("PF.default_snapshot_dir()", src)
        self.assertIn("gpu=True", src)
        self.assertIn("args.pin_revision", src)

    def test_incomplete_snapshot_fails_prepare(self):
        with tempfile.TemporaryDirectory() as t:
            snap = os.path.join(t, "models--ibm-granite--granite-4.1-3b", "snapshots", P.REVISION)
            os.makedirs(snap)
            rep = PF.prepare(os.path.join(t, "prep"), REPO, snapshot_dir=snap)
            self.assertFalse(rep["ok"])


class TestFunctionReferences(unittest.TestCase):
    """Regression for the BGU smoke failure (job 24658811): FileNotFoundError .../prep/tasks/tiers/utils.py. lm-eval 0.4.x imports `!function utils.<name>` from <directory of the YAML that
    contains the tag>/utils.py. The 21 tier YAMLs sit in tiers/, and the original tiers/ has no utils.py, so a derived directory that merely mirrors the original cannot be loaded."""

    def derive(self, t):
        dst = os.path.join(t, "tasks")
        return dst, E.derive_task_dir(PATHS["tasks_src"], dst, PATHS["test"])

    def test_original_layout_has_21_unresolvable_tier_references(self):
        probs = E.function_reference_problems(PATHS["tasks_src"])
        self.assertEqual(len(probs), 21, probs[:3])
        self.assertTrue(all(os.path.join("tiers", "utils.py") in p and "does not exist" in p for p in probs))
        self.assertFalse(os.path.exists(os.path.join(PATHS["tasks_src"], "tiers", "utils.py")))

    def test_mirror_without_the_module_reproduces_the_exact_failure(self):
        with tempfile.TemporaryDirectory() as t:
            dst, _ = self.derive(t)
            os.remove(os.path.join(dst, "tiers", "utils.py"))                      # what the previous derive_task_dir produced
            probs = E.function_reference_problems(dst)
            self.assertEqual(len(probs), 21)
            self.assertTrue(all(p.startswith("tiers" + os.sep) and "!function utils." in p and os.path.join("tiers", "utils.py") in p for p in probs), probs[:2])
            refs = [r for r in E.function_references(dst) if r["expected_file"] == os.path.join(dst, "tiers", "utils.py")]
            self.assertEqual(len(refs), 21)                                        # the path in the traceback: <derived>/tiers/utils.py

    def test_derived_directory_resolves_every_reference_with_a_byte_identical_copy(self):
        with tempfile.TemporaryDirectory() as t:
            dst, table = self.derive(t)
            self.assertEqual(E.function_reference_problems(dst), [])
            self.assertEqual(len(E.function_references(dst)), 30)                  # 21 tier process_docs + 9 base prompt/scoring functions
            with open(os.path.join(dst, "tiers", "utils.py"), "rb") as a, open(PATHS["utils"], "rb") as b:
                self.assertEqual(a.read(), b.read())
            self.assertEqual(table["tiers/utils.py"]["added_from"], "utils.py")
            self.assertEqual(E.derived_problems(PATHS["tasks_src"], dst, table), [])

    def test_only_three_dataset_blocks_differ_and_only_tier_utils_is_added(self):
        with tempfile.TemporaryDirectory() as t:
            dst, _ = self.derive(t)
            rel = lambda root: {os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs if "__pycache__" not in d}     # noqa: E731
            orig, new = rel(PATHS["tasks_src"]), rel(dst)
            self.assertEqual(new - orig, {os.path.join("tiers", "utils.py")})
            self.assertEqual({f for f in orig - new}, {"README.md", "generate_tier_tasks.py"})      # documentation/generator are not needed by lm-eval
            def raw(p):
                with open(p, "rb") as fh:
                    return fh.read()
            changed = sorted(f for f in orig & new if raw(os.path.join(PATHS["tasks_src"], f)) != raw(os.path.join(dst, f)))
            self.assertEqual(changed, ["benchson_create.yaml", "benchson_fix.yaml", "benchson_modify.yaml"])
            for f in changed:
                a, b = read(os.path.join(PATHS["tasks_src"], f)).splitlines(), read(os.path.join(dst, f)).splitlines()
                self.assertEqual(len([l for l in a if l not in b]), 2)                              # dataset_path + dataset_name
                self.assertEqual(len([l for l in b if l not in a]), 4)                              # json + dataset_kwargs/data_files/test

    def test_reference_problems_are_detected(self):
        with tempfile.TemporaryDirectory() as t:
            dst, _ = self.derive(t)
            u = os.path.join(dst, "tiers", "utils.py")
            original = read(u)
            self.assertIn("globals()[tier_fn_name(_t)]", original)                  # keep_<tier> exist only because utils.py registers them at import time
            with open(u, "w") as f:
                f.write(original.replace("globals()[tier_fn_name(_t)] = _make_keep(_t)", "pass"))
            self.assertTrue(any("does not define keep_schemas" in p for p in E.function_reference_problems(dst)))
            with open(u, "w") as f:
                f.write("import a_module_that_does_not_exist_xyz\n" + original)
            self.assertTrue(any("cannot be imported" in p and "ModuleNotFoundError" in p for p in E.function_reference_problems(dst)))
            with open(u, "w") as f:
                f.write("def broken(:\n")
            self.assertTrue(any("not valid Python" in p for p in E.function_reference_problems(dst)))
            with open(u, "w") as f:
                f.write(original)
            os.remove(os.path.join(dst, "benchson_fix.yaml"))
            self.assertTrue(any("include ../benchson_fix.yaml does not exist" in p for p in E.function_reference_problems(dst)))

    def test_derive_refuses_a_reference_it_cannot_supply(self):
        with tempfile.TemporaryDirectory() as t:
            src = os.path.join(t, "src")
            copy_tree_writable(PATHS["tasks_src"], src, ignore=shutil.ignore_patterns("__pycache__"))
            y = os.path.join(src, "tiers", "benchson_fix_schemas.yaml")
            with open(y, "a") as f:
                f.write("doc_to_target: !function helpers.other\n")
            with self.assertRaises(P.SmokeError):
                E.derive_task_dir(src, os.path.join(t, "tasks"), PATHS["test"])

    def test_prepare_reports_the_reference_check_and_survives_a_derive_failure(self):
        with tempfile.TemporaryDirectory() as t:
            rep = PF.prepare(os.path.join(t, "prep"), REPO)
            names = [c["name"] for c in rep["checks"]]
            self.assertTrue(any(n.startswith("every !function / include") for n in names))
            self.assertTrue(all(c["ok"] for c in rep["checks"] if c["name"].startswith("every !function")))
            self.assertEqual(rep["facts"]["function_references"], 30)
        with tempfile.TemporaryDirectory() as t:
            repo = os.path.join(t, "repo")
            for rel in ("lm_eval_tasks", "original_training/reference", "data_published"):
                copy_tree_writable(os.path.join(REPO, rel), os.path.join(repo, rel), ignore=shutil.ignore_patterns("__pycache__", "train.jsonl", "validation.jsonl", "benchmark_*"))
            with open(os.path.join(repo, "lm_eval_tasks", "tiers", "benchson_fix_schemas.yaml"), "a") as f:
                f.write("doc_to_target: !function helpers.other\n")
            rep = PF.prepare(os.path.join(t, "prep"), repo)                       # must report, not raise
            self.assertFalse(rep["ok"])
            self.assertIsNone(rep["tasks_dir"])
            self.assertTrue(any(c["name"] == "derived task directory could be created" and not c["ok"] for c in rep["checks"]))


class TestResolveTasksCheck(unittest.TestCase):
    """The dynamic check (BGU only: needs lm-eval) is exercised here with a stand-in for lm_eval.tasks."""

    def run_check(self, get_task_dict):
        import types
        from unittest import mock
        fake_tasks = types.ModuleType("lm_eval.tasks")
        fake_tasks.get_task_dict = get_task_dict
        fake = types.ModuleType("lm_eval")
        fake.tasks = fake_tasks
        with mock.patch.dict(sys.modules, {"lm_eval": fake, "lm_eval.tasks": fake_tasks}):
            june = load(PATHS["ref"]["v2"])
            expected = {t: v["effective"] for t, v in june["n-samples"].items()}
            return PF.resolve_tasks_check(object(), "/x", expected), expected

    def test_passes_when_21_tasks_have_junes_counts(self):
        import types
        def good(names, tm):
            exp = {t: v["effective"] for t, v in load(PATHS["ref"]["v2"])["n-samples"].items()}
            return {"group-object": {t: types.SimpleNamespace(eval_docs=[0] * n) for t, n in exp.items()}}
        c, _ = self.run_check(good)
        self.assertTrue(c["ok"], c["detail"])

    def test_fails_on_wrong_counts_missing_tasks_and_loader_errors(self):
        import types
        def wrong(names, tm):
            exp = {t: v["effective"] for t, v in load(PATHS["ref"]["v2"])["n-samples"].items()}
            exp["benchson_fix_schemas"] += 1
            return {"g": {t: types.SimpleNamespace(eval_docs=[0] * n) for t, n in exp.items()}}
        c, _ = self.run_check(wrong)
        self.assertFalse(c["ok"])
        self.assertIn("benchson_fix_schemas", c["detail"])
        c, _ = self.run_check(lambda names, tm: {"g": {"benchson_fix_schemas": types.SimpleNamespace(eval_docs=[0] * 12)}})
        self.assertFalse(c["ok"])
        def boom(names, tm):
            raise FileNotFoundError("/x/tiers/utils.py")
        c, _ = self.run_check(boom)
        self.assertFalse(c["ok"])
        self.assertIn("FileNotFoundError", c["detail"])


class TestSafetyGuards(unittest.TestCase):
    def test_runner_and_preflight_contain_no_training_or_destructive_code(self):
        for name in ("run_eval_r0.py", "eval_r0_preflight.py"):
            src = read(os.path.join(SCRIPTS, name))
            tree = ast.parse(src)
            for node in ast.walk(tree):                                   # strip string constants: the docstring may say what the file does not do
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    node.value = ""
            code = ast.unparse(tree)
            for token in E.FORBIDDEN_IN_RUNNER:
                self.assertNotIn(token, code, f"{name} contains {token}")
            top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]          # module level: torch may only be imported lazily inside the GPU check
            imports = {n.names[0].name.split(".")[0] for n in top if isinstance(n, ast.Import)} | {n.module.split(".")[0] for n in top if isinstance(n, ast.ImportFrom)}
            self.assertFalse(imports & {"torch", "transformers", "peft", "accelerate", "trl", "datasets"}, f"{name} imports {imports}")

    def test_runner_never_opens_adapter_dir_for_writing(self):
        src = read(os.path.join(SCRIPTS, "run_eval_r0.py"))
        for m in re.finditer(r"open\(([^)]*)\)", src):
            if "adapter" in m.group(1):
                self.assertNotIn('"w"', m.group(1))
                self.assertNotIn('"x"', m.group(1))
        self.assertNotIn("os.rename", src)

    def test_preflight_module_imports_only_after_checks(self):
        src = read(os.path.join(SCRIPTS, "eval_r0_preflight.py"))
        self.assertNotIn("import lm_eval", src.split("def runtime_checks")[0])

    def test_sbatch(self):
        s = read(os.path.join(CE, "slurm", "eval_r0.sbatch"))
        for need in ("#SBATCH --no-requeue", "#SBATCH --gpus=rtx_pro_6000:1", "#SBATCH --time=03:00:00", "#SBATCH --account=4th-year-proj", "HF_HUB_OFFLINE=1", "HF_DATASETS_OFFLINE=1",
                     "run_eval_r0.py", 'run directory already exists', "EVAL_PREFLIGHT_ONLY"):
            self.assertIn(need, s)
        for bad in ("train_lora", "run_r0.py", "run_train_lora", "rm -", "scancel", "git push", "git commit", "pip install", "huggingface-cli", "snapshot_download", "--resume"):
            self.assertNotIn(bad, s)
        self.assertNotIn("sbatch controlled_experiment/slurm/eval_r0.sbatch\n#SBATCH", s)

    def test_originals_not_modified_by_these_files(self):
        for name in ("eval_r0_plan.py", "eval_r0_preflight.py", "run_eval_r0.py"):
            src = read(os.path.join(SCRIPTS, name))
            for tgt in ("original_training", "data_published", "lm_eval_tasks"):
                for m in re.finditer(r"open\([^)]*%s[^)]*,\s*[\"'][wax]" % tgt, src):
                    self.fail(f"{name} writes under {tgt}")

    def test_n_samples_reference_total_is_the_test_set(self):
        self.assertEqual(sum(v["effective"] for v in load(PATHS["ref"]["v2"])["n-samples"].values()), E.TEST_ROWS)


class TestVerifierRegressionJob25041722(unittest.TestCase):
    """Job 25041722 (R0 smoke, --limit 5, offline) ended FAILED_VERIFICATION on: model_sha empty; model_num_parameters 3433966080 != 3402836480 (the base count); model_args judged
    'base model only'. Cause: the runner passed mode 'r0' while the verifier only knew 'adapter' (so every R0 run was verified as the unadapted base model), and lm-eval reports no
    model_sha offline. These tests pin the corrected behaviour, including the negative cases that must stay rejected."""

    @classmethod
    def setUpClass(cls):
        cls.june = load(PATHS["ref"]["v2"])
        cls.june_base = load(PATHS["ref"]["base"])
        cls.utils = read(PATHS["utils"])
        cls.cfg_numel = E.lora_numel_from_config({"hidden_size": 2560, "num_hidden_layers": 40, "num_attention_heads": 40, "num_key_value_heads": 8, "head_dim": 64, "intermediate_size": 8192}, 16,
                                                 ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

    def job_run(self, smoke_limit=5, pin=True, **kw):
        """What job 25041722 recorded: R0 adapter, pinned revision in model_args, empty model_sha, smoke limit 5."""
        res, s = synthetic_run(self.june, smoke_limit=smoke_limit, model_sha="")
        if pin:
            res["config"]["model_args"]["revision"] = P.REVISION
        return res, s

    def verify(self, res, s, mode="r0", smoke_limit=5, pin=True, prov="ok", before="dflt", after="dflt", numel=LORA_NUMEL, cfg_numel="same", predictions="auto", **kw):
        preds = [{"task": t, "doc_id": x["doc_id"]} for t, ss in s.items() for x in ss] if predictions == "auto" else predictions
        extra = dict(june_base=self.june_base, provenance=provenance() if prov == "ok" else prov, pin_revision=pin, adapter_numel_value=numel,
                     adapter_config_numel=(numel if cfg_numel == "same" else cfg_numel), predictions=preds)
        extra.update(kw)
        return E.verify_eval(self.june, res, s, {"a": "1"} if before == "dflt" else before, {"a": "1"} if after == "dflt" else after, "/ad", self.utils, mode=mode, smoke_limit=smoke_limit, **extra)

    def bad(self, checks):
        return [c["name"] for c in checks if not c["ok"] and c["essential"]]

    # -- the three reported failures, now accepted for a genuine R0 run
    def test_job_run_passes_all_essential_checks(self):
        res, s = self.job_run()
        c = self.verify(res, s)
        self.assertEqual(self.bad(c), [])
        self.assertEqual(E.eval_final_status({}, c, smoke=True), ("SMOKE_ONLY_COMPLETED", 0))

    def test_reported_values_are_the_expected_ones_for_the_adapter_run(self):
        res, s = self.job_run()
        self.assertEqual(res["config"]["model_num_parameters"], 3433966080)
        self.assertEqual(self.june_base["config"]["model_num_parameters"] + LORA_NUMEL, 3433966080)
        self.assertEqual(self.cfg_numel, LORA_NUMEL)       # the LoRA shape (r=16, all 7 projections, 40 layers) reproduces the difference from the config alone

    def test_the_old_behaviour_is_gone_an_r0_run_is_not_verified_as_base(self):
        res, s = self.job_run()
        self.assertTrue(self.bad(self.verify(res, s, mode="base")))          # an adapter run claimed as base must fail
        res_b, s_b = synthetic_run(self.june, mode="base", smoke_limit=5, model_sha="")
        self.assertTrue(self.bad(self.verify(res_b, s_b, mode="r0")))        # a base run claimed as R0 must fail

    def test_unknown_mode_raises_instead_of_falling_through(self):
        res, s = self.job_run()
        for m in ("adapter", "R0", "", None, "lora"):
            with self.assertRaises(P.SmokeError):
                self.verify(res, s, mode=m)

    # -- model identity
    def test_empty_model_sha_needs_provenance(self):
        res, s = self.job_run()
        self.assertTrue(self.bad(self.verify(res, s, prov=None)))
        self.assertTrue(self.bad(self.verify(res, s, prov={})))

    def test_wrong_or_incomplete_snapshot_rejected(self):
        res, s = self.job_run()
        self.assertTrue(self.bad(self.verify(res, s, prov=provenance(snapshot_name="0" * 40))))
        self.assertTrue(self.bad(self.verify(res, s, prov=provenance(problems=["missing model-00002.safetensors"]))))

    def test_wrong_base_revision_in_model_args_rejected(self):
        for rev in ("0" * 40, "main", P.REVISION[:12]):
            res, s = self.job_run()
            res["config"]["model_args"]["revision"] = rev
            self.assertTrue(self.bad(self.verify(res, s)), rev)

    def test_pinned_run_without_revision_in_args_rejected_and_vice_versa(self):
        res, s = self.job_run(pin=False)
        self.assertTrue(self.bad(self.verify(res, s, pin=True)))
        res2, s2 = self.job_run(pin=True)
        self.assertTrue(self.bad(self.verify(res2, s2, pin=False)))

    def test_unpinned_run_needs_refs_main_to_be_the_pinned_revision(self):
        res, s = self.job_run(pin=False)
        self.assertEqual(self.bad(self.verify(res, s, pin=False)), [])
        self.assertTrue(self.bad(self.verify(res, s, pin=False, prov=provenance(refs="1" * 40))))

    def test_reported_model_sha_must_be_the_pinned_one(self):
        res, s = synthetic_run(self.june, smoke_limit=5, model_sha=P.REVISION)
        self.assertEqual(self.bad(self.verify(res, s, pin=False, prov=None)), [])
        res["config"]["model_sha"] = "deadbeef"
        self.assertTrue(self.bad(self.verify(res, s, pin=False, prov=None)))

    # -- model_args
    def test_model_args_wrong_adapter_or_extra_keys_rejected(self):
        for mut in (lambda a: a.update(peft="/other/adapter"), lambda a: a.pop("peft"), lambda a: a.update(pretrained="ibm-granite/other"), lambda a: a.update(dtype="float16"),
                    lambda a: a.update(trust_remote_code=True)):
            res, s = self.job_run()
            mut(res["config"]["model_args"])
            self.assertTrue(self.bad(self.verify(res, s)))

    def test_base_control_must_not_carry_an_adapter(self):
        res, s = synthetic_run(self.june, mode="base", smoke_limit=5, model_sha="")
        self.assertEqual(self.bad(self.verify(res, s, mode="base", pin=False, numel=None, cfg_numel=None, before=None, after=None)), [])
        res["config"]["model_args"]["peft"] = "/ad"
        self.assertTrue(self.bad(self.verify(res, s, mode="base", pin=False, numel=None, cfg_numel=None, before=None, after=None)))

    # -- parameter count
    def test_parameter_count_is_derived_not_hardcoded(self):
        res, s = self.job_run()
        res["config"]["model_num_parameters"] = E.BASE_PARAMS                      # the unadapted count on an adapter run
        self.assertTrue(self.bad(self.verify(res, s)))
        res["config"]["model_num_parameters"] = E.ADAPTER_PARAMS + 1
        self.assertTrue(self.bad(self.verify(res, s)))
        res["config"]["model_num_parameters"] = E.ADAPTER_PARAMS
        self.assertEqual(self.bad(self.verify(res, s)), [])
        self.assertTrue(self.bad(self.verify(res, s, numel=LORA_NUMEL // 2)))      # a different adapter size gives a different expectation
        self.assertTrue(self.bad(self.verify(res, s, numel=None)))                 # no derivation, no assumed value

    def test_adapter_size_must_agree_with_the_model_config(self):
        res, s = self.job_run()
        self.assertTrue(self.bad(self.verify(res, s, cfg_numel=LORA_NUMEL + 1)))
        self.assertTrue(self.bad(self.verify(res, s, cfg_numel=None)))

    def test_adapter_numel_from_safetensors_header_and_config_formula(self):
        with tempfile.TemporaryDirectory() as t:
            h = {"__metadata__": {"format": "pt"}, "base_model.model.layers.0.q_proj.lora_A.weight": {"dtype": "F32", "shape": [16, 2560], "data_offsets": [0, 1]},
                 "base_model.model.layers.0.q_proj.lora_B.weight": {"dtype": "F32", "shape": [2560, 16], "data_offsets": [1, 2]}}
            b = json.dumps(h).encode()
            os.makedirs(os.path.join(t, "ad"))
            with open(os.path.join(t, "ad", "adapter_model.safetensors"), "wb") as f:
                f.write(len(b).to_bytes(8, "little") + b)
            n, probs = E.adapter_numel(os.path.join(t, "ad"))
            self.assertEqual((n, probs), (2 * 16 * 2560, []))
            h["base_model.model.embed_tokens.weight"] = {"dtype": "F32", "shape": [10, 10], "data_offsets": [2, 3]}
            b = json.dumps(h).encode()
            with open(os.path.join(t, "ad", "adapter_model.safetensors"), "wb") as f:
                f.write(len(b).to_bytes(8, "little") + b)
            self.assertTrue(E.adapter_numel(os.path.join(t, "ad"))[1])             # a non-LoRA tensor in the adapter is reported
        with self.assertRaises(P.SmokeError):
            E.lora_numel_from_config({"hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 8}, 1, ["lm_head"])

    # -- row counts
    def test_smoke_expects_103_rows_over_all_21_tasks(self):
        exp = E.expected_row_counts(self.june, 5)
        self.assertEqual((len(exp), sum(exp.values())), (21, 103))
        self.assertEqual(sum(E.expected_row_counts(self.june, None).values()), E.TEST_ROWS)

    def test_missing_task_or_missing_rows_rejected(self):
        res, s = self.job_run()
        del s["benchson_fix_schemas"]
        self.assertTrue(self.bad(self.verify(res, s)))
        res2, s2 = self.job_run()
        s2["benchson_create_Github_hard"] = s2["benchson_create_Github_hard"][:-1]
        self.assertTrue(self.bad(self.verify(res2, s2)))
        res3, s3 = self.job_run()
        res3["results"].pop("benchson_modify_schemas")
        self.assertTrue(self.bad(self.verify(res3, s3)))

    def test_smoke_limit_must_match_what_lm_eval_recorded(self):
        res, s = self.job_run()
        res["config"]["limit"] = 10
        self.assertTrue(self.bad(self.verify(res, s)))
        res2, s2 = self.job_run()
        self.assertTrue(self.bad(self.verify(res2, s2, smoke_limit=None)))        # a limited run cannot pass as a full run

    def test_predictions_file_checked(self):
        res, s = self.job_run()
        rows = [{"task": t, "doc_id": x["doc_id"]} for t, ss in s.items() for x in ss]
        self.assertEqual(self.bad(self.verify(res, s, predictions=rows)), [])
        self.assertTrue(self.bad(self.verify(res, s, predictions=rows[:-1])))
        self.assertTrue(self.bad(self.verify(res, s, predictions=rows + [rows[0]])))
        self.assertTrue(self.bad(self.verify(res, s, predictions=[r for r in rows if r["task"] != "benchson_fix_schemas"])))

    # -- adapter integrity
    def test_adapter_integrity_is_required_for_r0(self):
        res, s = self.job_run()
        self.assertTrue(self.bad(self.verify(res, s, after={"a": "2"})))
        self.assertTrue(self.bad(self.verify(res, s, before={}, after={})))       # no record before the run is not integrity
        self.assertTrue(self.bad(self.verify(res, s, before=None, after=None)))

    # -- task hashes
    def test_task_hashes_are_not_declared_equal_under_limit(self):
        res, s = self.job_run()
        res["task_hashes"] = {t: "x" for t in res["task_hashes"]}
        c = self.verify(res, s)
        self.assertEqual(self.bad(c), [])
        h = [x for x in c if x["name"].startswith("task_hashes equal June's")]
        self.assertEqual(len(h), 1)
        self.assertTrue(h[0].get("skipped"))
        self.assertIn("not evidence", h[0]["detail"])

    def test_task_hash_difference_in_a_full_run_stays_a_warning(self):
        res, s = synthetic_run(self.june, model_sha=P.REVISION)
        res["task_hashes"] = dict(res["task_hashes"], benchson_create_schemas="x")
        c = self.verify(res, s, smoke_limit=None, pin=False, prov=None)
        self.assertEqual(self.bad(c), [])
        self.assertTrue([x for x in c if not x["ok"] and not x["essential"] and x["name"].startswith("task_hashes equal June's")])

    def test_task_hash_selfcheck_follows_the_assumed_algorithm(self):
        ss = [{"doc_hash": "a", "prompt_hash": "b", "target_hash": "c"}, {"doc_hash": "d", "prompt_hash": "e", "target_hash": "f"}]
        good = hashlib.sha256("abcdef".encode()).hexdigest()
        self.assertEqual(E.task_hash_selfcheck({"t": ss}, {"task_hashes": {"t": good}}), {"t": True})
        self.assertEqual(E.task_hash_selfcheck({"t": ss}, {"task_hashes": {"t": "0"}}), {"t": False})
        self.assertEqual(E.task_hash_selfcheck({"t": [{}]}, {"task_hashes": {}}), {"t": None})

    # -- essential checks were not downgraded
    def test_failures_remain_essential_not_warnings(self):
        res, s = self.job_run()
        res["config"]["model_num_parameters"] = E.BASE_PARAMS
        c = self.verify(res, s)
        self.assertEqual(E.eval_final_status({}, c, smoke=True), ("FAILED_VERIFICATION", 4))
        for c_ in c:
            if c_["name"].startswith(("base model revision", "model_args", "model_num_parameters ==")):
                self.assertTrue(c_["essential"])

    def test_post_hoc_verifier_script_exists_and_is_read_only(self):
        src = read(os.path.join(SCRIPTS, "verify_eval_run.py"))
        for bad in ("import lm_eval", "subprocess", "rmtree", "os.remove", "os.rename", "torch", "transformers", "snapshot_download"):
            self.assertNotIn(bad, src)
        self.assertIn('open(out_path, "x")', src)
        self.assertIn("outside the run directory", src)


if __name__ == "__main__":
    unittest.main()
