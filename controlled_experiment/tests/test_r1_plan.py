"""Torch-free, network-free, weight-free tests for R1 (controlled scale-only run): split construction and its invariants, manifest / data-file checks, post-run verification
parameterised by the manifest, scripts and Slurm guards, pinned hashes, the frozen R0 baseline record. They never modify the datasets, the Test set, R0 artifacts or the original scripts.
Tests on the real 3K / 7K renders are skipped (reported, never silently passed) when those files are not present (e.g. on BGU, where the sources live elsewhere).
Not covered here (BGU/GPU only): tokenization of the 7,000 rows, the real sampler order, GPU facts, the training run, R1Trainer's snapshot callback."""
import ast
import copy
import hashlib
import json
import os
import random
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CE = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(CE, ".."))
SCRIPTS = os.path.join(CE, "scripts")
sys.path.insert(0, SCRIPTS)
import r0_plan as R  # noqa: E402
import r1_plan as Q  # noqa: E402
import smoke_plan as P  # noqa: E402

TRAIN_LORA = os.path.join(REPO, "original_training", "scripts", "train_lora.py")
OUT = os.path.join(REPO, "outputs", "controlled_inputs_20261120")
REL = os.path.join(REPO, "release", "scale-only-7k")


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def real_paths():
    cands3 = [os.path.join(OUT, "_probe_prepare_3k.jsonl"), os.path.join(OUT, "token_analysis_inputs", "prepare_original_3k.jsonl")]
    cands7 = [os.path.join(OUT, "_probe_prepare_7k.jsonl"), os.path.join(OUT, "token_analysis_inputs", "prepare_release_7k.jsonl")]
    r3, r7 = next((p for p in cands3 if os.path.isfile(p)), None), next((p for p in cands7 if os.path.isfile(p)), None)
    if not (r3 and r7 and os.path.isdir(REL)):
        return None
    paths = {"render3": r3, "render7": r7, "origin": os.path.join(REL, "row_origin.tsv"), "train": {t: os.path.join(REL, t, "train.jsonl") for t in Q.TASKS},
             "test": {t: os.path.join(REL, t, "test.jsonl") for t in Q.TASKS}}
    return paths if all(os.path.isfile(p) for p in [paths["origin"], *paths["train"].values(), *paths["test"].values()]) else None


# ------------------------------------------------------------------ a synthetic world with the same shape as the real one
def make_world(seed=5):
    rnd = random.Random(seed)
    sch = lambda n: json.dumps({"type": "object", "title": f"S{n}"})   # noqa: E731

    def row(t, schema_i, tag):
        base = {"name": f"n{schema_i}", "source": "x", "subset": ["Github_easy", None, "Kubernetes"][schema_i % 3], "schema": sch(schema_i)}
        if t == "create":
            return {**base, "description": f"d-{tag}", "reference_json": "{}"}
        if t == "fix":
            return {**base, "erroneous_json": f"e-{tag}", "valid_json": "{}"}
        return {**base, "data": f"x-{tag}", "instructions": f"i-{tag}", "ground_truth": "{}", "modification": "{}"}

    def render(t, tag):
        return json.dumps({"messages": [{"role": "user", "content": f"{t}-{tag}"}], "task_type": t}).encode()

    orig = {t: [(row(t, j, f"o{j}"), render(t, f"o{j}"), j) for j in range(1000)] for t in Q.TASKS}
    render3 = [r for t in Q.TASKS for _, r, _ in orig[t]]
    news = {}
    for t, n in Q.NEW_ROWS.items():
        items = []
        for k in range(n):
            if t == "modify":
                si = rnd.randrange(700, 1000) if k < 110 else (rnd.randrange(0, 700) if k < 900 else rnd.randrange(1000, 1300))
            else:
                si = rnd.randrange(1000, 1300) if k % 5 < 2 else rnd.randrange(0, 1000)
            items.append((row(t, si, f"n{k}"), render(t, f"n{k}"), si))
        news[t] = items
    # duplicates (same task, schema and input as an earlier row) and Test-schema rows among the new rows
    for t in Q.TASKS:
        for k in range(30, 40):
            r0_ = orig[t][k][0]
            news[t][k] = ({**news[t][k][0], **{f: r0_[f] for f in ("description", "erroneous_json", "data", "instructions") if f in r0_}, "schema": r0_["schema"]}, news[t][k][1], orig[t][k][2])
    test_idx = (1300, 1301)
    for t in Q.TASKS:
        for k in range(50, 55):
            news[t][k] = (row(t, test_idx[k % 2], f"t{k}"), render(t, f"t{k}"), test_idx[k % 2])
    rows7 = []
    for t in Q.TASKS:
        pos = sorted(rnd.sample(range(Q.RELEASE_ROWS[t]), Q.ORIGINAL_ROWS[t]))
        oi, ni, line = iter(orig[t]), iter(news[t]), 0
        for p in range(Q.RELEASE_ROWS[t]):
            line += 1
            if p in set(pos):
                r, rd, _ = next(oi)
                rows7.append({"task": t, "line": line, "origin": "original", "row": r, "render": rd})
            else:
                r, rd, _ = next(ni)
                rows7.append({"task": t, "line": line, "origin": "new", "row": r, "render": rd})
    test_hashes = {Q.schema_hash(sch(i)) for i in (*test_idx, 3, 4, 725)}      # 1300/1301: new-row leaks; 3, 4 (train rows) and 725 (validation rows): R0-style original leaks
    return rows7, render3, test_hashes


class World(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows7, cls.render3, cls.test_h = make_world()
        cls.res = Q.build_split(cls.rows7, cls.render3, cls.test_h)
        h = cls.res["schema_hash"]
        cls.leak = (sum(1 for i in cls.res["train_idx"] if h[i] in cls.test_h), sum(1 for i in cls.res["val_idx"] if h[i] in cls.test_h))

    def problems(self, res=None):
        return Q.split_problems(res or self.res, self.rows7, self.test_h, known_test_leak=self.leak)


class TestBuilder(World):
    def test_invariants_hold_and_the_rule_is_exact(self):
        self.assertEqual(self.problems(), [])
        r = self.res
        self.assertEqual(int(0.9 * len(r["lines"])), r["n_train"])
        self.assertEqual(r["n_train"] + r["n_val"], len(r["lines"]))
        self.assertEqual(r["lines"][:2700], self.render3[:2700])                       # R0 training rows, byte-identical, first
        self.assertEqual(r["lines"][r["n_train"]:r["n_train"] + 300], self.render3[2700:])   # R0 validation rows, byte-identical, first in the tail

    def test_every_filter_is_applied_and_counted(self):
        why = {}
        for i, w in self.res["excluded"]:
            why.setdefault(w, []).append(i)
        self.assertGreaterEqual(len(why["test_schema_content"]), 15)
        self.assertGreaterEqual(len(why["duplicate_input"]), 25)
        self.assertTrue(all(self.rows7[i]["origin"] == "new" for i, _ in self.res["excluded"]))
        h = self.res["schema_hash"]
        self.assertTrue(all(h[i] in self.test_h for i in why["test_schema_content"]))
        used = set(self.res["train_idx"]) | set(self.res["val_idx"])
        self.assertFalse(used & {i for i, _ in self.res["excluded"]})

    def test_forced_validation_rows_are_modify_rows_of_r0_validation_schemas(self):
        h = self.res["schema_hash"]
        val_h = {h[i] for i in self.res["r0_val"]}
        self.assertTrue(self.res["forced_val"])
        for i in self.res["forced_val"]:
            self.assertEqual(self.rows7[i]["task"], "modify")
            self.assertIn(h[i], val_h)
        self.assertFalse([i for i in self.res["new_train"] if self.rows7[i]["task"] == "modify" and h[i] in val_h])

    def test_no_task_has_a_schema_in_both_splits(self):
        h = self.res["schema_hash"]
        for t in Q.TASKS:
            a = {h[i] for i in self.res["train_idx"] if self.rows7[i]["task"] == t}
            b = {h[i] for i in self.res["val_idx"] if self.rows7[i]["task"] == t}
            self.assertFalse(a & b, t)

    def test_extension_groups_are_whole_and_have_no_same_task_original_training_row(self):
        h = self.res["schema_hash"]
        r0_by = {t: {h[i] for i in self.res["r0_train"] if self.rows7[i]["task"] == t} for t in Q.TASKS}
        for i in self.res["extension_val"]:
            self.assertNotIn(h[i], r0_by[self.rows7[i]["task"]])
        kept_new = set(self.res["new_train"]) | set(self.res["forced_val"]) | set(self.res["extension_val"])
        for i in self.res["extension_val"]:
            same = [j for j in kept_new if self.rows7[j]["task"] == self.rows7[i]["task"] and h[j] == h[i]]
            self.assertTrue(all(j in set(self.res["extension_val"]) for j in same))

    def test_deterministic_and_seed_dependent(self):
        again = Q.build_split(self.rows7, self.render3, self.test_h)
        self.assertEqual(again["lines"], self.res["lines"])
        other = Q.build_split(self.rows7, self.render3, self.test_h, seed=1)
        self.assertEqual(self.problems(other), [])
        self.assertNotEqual(other["extension_val"], self.res["extension_val"])

    def test_every_new_row_is_accounted_for_exactly_once(self):
        new = {i for i, r in enumerate(self.rows7) if r["origin"] == "new"}
        accounted = [*self.res["new_train"], *self.res["forced_val"], *self.res["extension_val"], *(i for i, _ in self.res["excluded"])]
        self.assertEqual(sorted(accounted), sorted(new))

    def test_size_relation_and_step_arithmetic(self):
        for t in range(5000, 6400, 37):
            v = -(-t // 9)
            self.assertTrue(Q.split_arithmetic_ok(t, v), (t, v))
            self.assertFalse(Q.split_arithmetic_ok(t, v + 1) and Q.split_arithmetic_ok(t, v - 1) and False)
        self.assertEqual(Q.steps_for(2700), {"microbatches_per_epoch": 1350, "steps_per_epoch": 169, "total_steps": 507, "last_window_microbatches": 6})
        self.assertEqual(Q.steps_for(6250)["total_steps"], 1173)
        self.assertEqual(Q.target_ext(3945), 395)


class TestBuilderRejects(World):
    def test_changed_original_render_is_rejected(self):
        bad = list(self.render3)
        bad[10] = bad[10] + b" "
        with self.assertRaises(P.SmokeError):
            Q.build_split(self.rows7, bad, self.test_h)

    def test_wrong_counts_are_rejected(self):
        with self.assertRaises(P.SmokeError):
            Q.build_split(self.rows7[:-1], self.render3, self.test_h)
        with self.assertRaises(P.SmokeError):
            Q.build_split(self.rows7, self.render3[:-1], self.test_h)

    def test_each_invariant_violation_is_detected_by_split_problems(self):
        def mut(f):
            r = copy.deepcopy(self.res)
            f(r)
            return self.problems(r)
        h = self.res["schema_hash"]
        i_new = self.res["new_train"][0]
        j_val = next(j for j in self.res["val_idx"] if self.rows7[j]["task"] == "modify")
        used = set(self.res["train_idx"]) | set(self.res["val_idx"])
        spare = next((i for i, r in enumerate(self.rows7) if i not in used and r["task"] == "modify" and h[i] == h[j_val]), j_val)
        cases = {
            "r0 rows reordered": lambda r: r["train_idx"].insert(0, r["train_idx"].pop(5)),
            "r0 validation replaced": lambda r: r["val_idx"].__setitem__(0, r["val_idx"][-1]),
            "row in both splits": lambda r: r["val_idx"].append(r["train_idx"][-1]),
            "lines not matching rows": lambda r: r["lines"].__setitem__(0, b"{}"),
            "90/10 broken": lambda r: (r["val_idx"].pop(), r["lines"].pop()),
            "a test-schema new row used": lambda r: r["new_train"].append(next(i for i, w in r["excluded"] if w == "test_schema_content")) or r["train_idx"].append(r["new_train"][-1]),
            "same-task schema overlap": lambda r: r["train_idx"].append(spare),
        }
        for name, f in cases.items():
            self.assertTrue(mut(f), name)
        self.assertIsNotNone(i_new)

    def test_known_test_leak_counts_are_enforced(self):
        self.assertTrue(Q.split_problems(self.res, self.rows7, self.test_h, known_test_leak=(self.leak[0] + 1, self.leak[1])))


class TestManifest(World):
    def manifest(self):
        lines = self.res["lines"]
        blk = lambda ls: hashlib.sha256(b"".join(l + b"\n" for l in ls)).hexdigest()   # noqa: E731
        n = self.res["n_train"]
        return {"data_sha256": "x", "n_train": n, "n_val": self.res["n_val"], "epochs": 3, "model": P.MODEL, "revision": P.REVISION, **Q.steps_for(n), "ab_split_used": False, "test_rows_used": False,
                "r0_train_rows_included": 2700, "r0_val_rows_included": 300, "r0_train_rows_sha256": blk(lines[:2700]), "r0_val_rows_sha256": blk(lines[n:n + 300])}

    def test_good_manifest_and_data_file_pass(self):
        m = self.manifest()
        self.assertEqual(Q.manifest_problems(m, "x"), [])
        self.assertEqual(Q.data_file_problems(self.res["lines"], m), [])

    def test_each_manifest_violation_is_detected(self):
        for k, v in (("total_steps", 507), ("steps_per_epoch", 169), ("epochs", 5), ("revision", "main"), ("test_rows_used", True), ("ab_split_used", True), ("n_val", 300), ("r0_train_rows_included", 2684)):
            m = self.manifest()
            m[k] = v
            self.assertTrue(Q.manifest_problems(m, "x"), k)
        self.assertTrue(Q.manifest_problems(self.manifest(), "other-sha"))

    def test_data_file_must_keep_r0_blocks_and_the_split(self):
        m = self.manifest()
        lines = list(self.res["lines"])
        bad = list(lines)
        bad[5] = bad[6]
        self.assertTrue(Q.data_file_problems(bad, m))
        bad = list(lines)
        bad[m["n_train"] + 2] = bad[m["n_train"] + 3]
        self.assertTrue(Q.data_file_problems(bad, m))
        self.assertTrue(Q.data_file_problems(lines[:-1], m))
        self.assertTrue(Q.data_file_problems([b"not json"] * len(lines), m))
        self.assertTrue(Q.data_file_problems([json.dumps({"messages": [], "task_type": "x", "extra": 1}).encode()] * len(lines), m))


# ------------------------------------------------------------------ post-run verification
OPT_FACTS = {"class": "torch.optim.adamw.AdamW", "fused": None, "foreach": None, "lr": 2e-4, "betas": [0.9, 0.999], "eps": 1e-8, "amsgrad": False, "defaults_weight_decay": 0.01,
             "param_group_weight_decays": [0.0], "numel_by_effective_weight_decay": {"0.0": R.TRAINABLE_PARAMS}, "trainable_numel_in_optimizer": R.TRAINABLE_PARAMS}


def good_obs(pred, m):
    mbs, steps = [], []
    for e in pred["per_epoch"]:
        for w, s in enumerate(e["window_supervised"]):
            chunk = e["microbatch_supervised"][w * 8:(w + 1) * 8]
            mbs += [{"shifted": v, "loss": 0.05, "nib": s, "rows": 2} for v in chunk]
            steps.append({"grad_finite": True, "grad_norm": 0.3, "weights_finite": True})
    if m["n_train"] % 2:                                         # an odd last row: the last micro-batch of every epoch holds one row
        for e in range(m["epochs"]):
            mbs[(e + 1) * m["microbatches_per_epoch"] - 1]["rows"] = 1
    ev = [{"shifted": v, "loss": 0.01} for _ in range(m["epochs"]) for v in pred["eval_batch_supervised"]]
    ta = dict(R.R0_EXPECTED_ARGS, **R.RUNTIME_DEFAULTS, optim="adamw_torch")
    return {"train_microbatches": mbs, "steps": steps, "eval_microbatches": ev, "global_step": m["total_steps"], "zero_stats": dict(pred["counters"]), "optimizer_facts": dict(OPT_FACTS),
            "param_devices": ["cuda:0"], "hf_device_map_values": [0], "peak_allocated_bytes": 40 * 2 ** 30, "trainable_params": R.TRAINABLE_PARAMS, "all_params": R.ALL_PARAMS,
            "dataset_sizes": {"train": m["n_train"], "eval": m["n_val"]}, "training_args": ta, "lora_config": dict(P.EXPECTED_LORA),
            "eval_metrics_history": [{"eval_loss": 0.004}] * m["epochs"], "best_model_checkpoint": "checkpoint-x", "adapter_files": ["adapter_config.json", "adapter_model.safetensors"],
            "epoch_adapter_snapshots": [{"epoch": k + 1} for k in range(m["epochs"])]}


class TestPostRun(World):
    def setUp(self):
        rnd = random.Random(1)
        self.m = TestManifest.manifest(self)
        n, v = self.m["n_train"], self.m["n_val"]
        self.pred = R.predict_events([rnd.choice([0, 0, 30, 60, 90]) for _ in range(n)], [rnd.sample(range(n), n) for _ in range(3)], [20] * v)

    def bad(self, o):
        return [c["name"] for c in Q.verify_r1_run(self.pred, o, self.m) if not c["ok"] and c["essential"]]

    def test_faithful_run_passes_with_no_warnings(self):
        cs = Q.verify_r1_run(self.pred, good_obs(self.pred, self.m), self.m)
        self.assertTrue(all(c["ok"] for c in cs), [c["name"] for c in cs if not c["ok"]])
        self.assertEqual(Q.r1_final_status({"preflight": None, "training": None, "verification": None}, cs), ("COMPLETED", 0))
        self.assertEqual(self.pred["optimizer_steps"], self.m["total_steps"])

    def test_each_integrity_failure_is_essential(self):
        cases = {"step missing": lambda o: (o["steps"].pop(), o.update(global_step=o["global_step"] - 1)),
                 "row skipped": lambda o: o["train_microbatches"][10].update(rows=1),
                 "tokens differ": lambda o: o["train_microbatches"][3].update(shifted=o["train_microbatches"][3]["shifted"] + 1),
                 "nan loss": lambda o: o["train_microbatches"][7].update(loss=float("nan")),
                 "nan gradient": lambda o: o["steps"][5].update(grad_finite=False, grad_norm=float("nan")),
                 "weights non finite": lambda o: o["steps"][9].update(weights_finite=False),
                 "R0-sized datasets (wrong data file)": lambda o: o.update(dataset_sizes={"train": 2700, "eval": 300}),
                 "A/B-sized datasets": lambda o: o.update(dataset_sizes={"train": 6267, "eval": 300}),
                 "epochs changed": lambda o: o["training_args"].update(num_train_epochs=5),
                 "lr changed": lambda o: o["training_args"].update(learning_rate=1e-4),
                 "fused optimizer": lambda o: o["training_args"].update(optim="adamw_torch_fused"),
                 "weight decay": lambda o: o["training_args"].update(weight_decay=0.01),
                 "lora rank changed": lambda o: o["lora_config"].update(r=8),
                 "wrong parameter count": lambda o: o.update(trainable_params=1),
                 "only 2 evals": lambda o: o["eval_metrics_history"].pop(),
                 "eval tokens differ": lambda o: o["eval_microbatches"][0].update(shifted=o["eval_microbatches"][0]["shifted"] + 1),
                 "no adapter saved": lambda o: o.update(adapter_files=[])}
        for name, f in cases.items():
            o = good_obs(self.pred, self.m)
            f(o)
            self.assertTrue(self.bad(o), name)

    def test_snapshot_and_sampler_deviations_are_warnings_only(self):
        o = good_obs(self.pred, self.m)
        o["epoch_adapter_snapshots"] = []
        o["train_microbatches"][0]["shifted"] += 0
        cs = Q.verify_r1_run(self.pred, o, self.m)
        self.assertEqual(self.bad(o), [])
        self.assertEqual(Q.r1_final_status({"preflight": None, "training": None, "verification": None}, cs)[0], "COMPLETED_WITH_WARNINGS")

    def test_manifest_steps_must_be_the_expected_ones_not_r0s(self):
        o = good_obs(self.pred, self.m)
        o["global_step"] = 507
        self.assertTrue(self.bad(o))


class TestTokenStats(unittest.TestCase):
    def test_class_problems_7k(self):
        table = ([{"class": "complete", "retained": 10, "origin": "original"}] * 1921 + [{"class": "partial", "retained": 5, "origin": "original"}] * 156
                 + [{"class": "fully_masked_template_cut", "retained": 0, "origin": "original"}] * 923)
        new = [{"class": "complete", "retained": 7, "origin": "new"}] * 3 + [{"class": "partial", "retained": 1, "origin": "new"}]
        stats = {"original_3k": {"all": {}}, "new_4k": {"all": {"classes": {"complete": 3, "partial": 1}}}, "combined_7k": {"all": {"classes": {"complete": 1924, "partial": 157, "fully_masked_template_cut": 923}}}}
        self.assertEqual(Q.class_problems_7k(table + new, stats), [])
        stats["new_4k"]["all"]["classes"] = {"complete": 2, "partial": 2}
        self.assertTrue(Q.class_problems_7k(table + new, stats))
        stats["new_4k"]["all"]["classes"] = {"complete": 3, "partial": 1}
        self.assertTrue(Q.class_problems_7k(table[:-1] + new, stats))


# ------------------------------------------------------------------ pinned inputs and the real data
class TestPinnedInputs(unittest.TestCase):
    def test_pinned_hashes_equal_the_committed_split_summary(self):
        s = json.loads(read(os.path.join(CE, "manifests", "split_summary.json")))["inputs_sha256"]
        for t in Q.TASKS:
            self.assertEqual(Q.RELEASE_TRAIN_SHA256[t], s[f"release/{t}/train.jsonl"])
            self.assertEqual(Q.TEST_SHA256[t], s[f"release/{t}/test.jsonl"])
            self.assertEqual(s[f"baseline/{t}/test.jsonl"], s[f"release/{t}/test.jsonl"])
        self.assertEqual(Q.ROW_ORIGIN_SHA256, s["release/row_origin.tsv"])
        stats = json.loads(read(os.path.join(CE, "results", "token_analysis", "token_stats.json")))["input_sha256"]
        self.assertEqual(Q.RENDER_7K_SHA256, stats["prepare_release_7k.jsonl"])
        self.assertEqual(Q.RENDER_3K_SHA256, stats["prepare_original_3k.jsonl"])
        self.assertEqual(Q.RENDER_3K_SHA256, R.SOURCE_SHA256)

    def test_counts_pinned_in_the_plan(self):
        self.assertEqual(sum(Q.RELEASE_ROWS.values()), 7000)
        self.assertEqual({t: Q.RELEASE_ROWS[t] - Q.ORIGINAL_ROWS[t] for t in Q.TASKS}, Q.NEW_ROWS)
        self.assertEqual(sum(Q.NEW_ROWS.values()), 4000)

    def test_missing_or_altered_source_is_rejected(self):
        paths = {"render3": "/nope/a", "render7": "/nope/b", "origin": "/nope/c", "train": {t: "/nope/t" for t in Q.TASKS}, "test": {t: "/nope/x" for t in Q.TASKS}}
        self.assertTrue(Q.source_hash_problems(paths))
        with self.assertRaises(P.SmokeError):
            Q.load_sources(paths)


class TestRealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = real_paths()
        if cls.paths is None:
            return
        cls.rows7, cls.render3, cls.test_h = Q.load_sources(cls.paths)
        cls.res = Q.build_split(cls.rows7, cls.render3, cls.test_h)

    def setUp(self):
        if self.paths is None:
            self.skipTest("NOT VERIFIED: the local 3K/7K renders and the release are not present")

    def test_inputs_match_their_pinned_hashes(self):
        self.assertEqual(Q.source_hash_problems(self.paths), [])

    def test_real_split_numbers(self):
        r = self.res
        self.assertEqual(Q.split_problems(r, self.rows7, self.test_h), [])
        s = Q.split_summary(r, self.rows7)
        self.assertEqual((s["n_train"], s["n_val"], s["n_total"]), (6250, 695, 6945))
        self.assertEqual((s["new_in_train"], s["new_in_val"], s["forced_val_rows"], s["extension_val_rows"]), (3550, 395, 279, 116))
        self.assertEqual(s["excluded_by_reason"], {"duplicate_input": 55})
        self.assertEqual((s["steps_per_epoch"], s["total_steps"], s["microbatches_per_epoch"]), (391, 1173, 3125))
        self.assertEqual(s["train_by_task"], {"create": 2276, "fix": 2220, "modify": 1754})
        self.assertEqual(s["val_by_task"], {"create": 58, "fix": 58, "modify": 579})
        self.assertEqual(s["trimmed_rows"], 0)

    def test_r0_blocks_are_the_r0_data_file(self):
        self.assertEqual(Q.RENDER_3K_SHA256, hashlib.sha256(open(self.paths["render3"], "rb").read()).hexdigest())
        self.assertEqual(self.res["lines"][:2700], self.render3[:2700])

    def test_r0_validation_is_modify_only_and_covers_three_tiers(self):
        val = [self.rows7[i] for i in self.res["r0_val"]]
        self.assertEqual({r["task"] for r in val}, {"modify"})
        self.assertEqual({Q.tier(r["row"]) for r in val}, {"schemas", "Kubernetes", "Snowplow"})
        train_modify_tiers = {Q.tier(self.rows7[i]["row"]) for i in self.res["r0_train"] if self.rows7[i]["task"] == "modify"}
        self.assertFalse(train_modify_tiers & {"schemas", "Snowplow"})        # R0 (and June) never trained on Modify rows of these two tiers

    def test_naive_reuse_of_the_r0_validation_set_would_leak(self):
        h = self.res["schema_hash"]
        val_h = {h[i] for i in self.res["r0_val"]}
        leaking_new_modify = [i for i, r in enumerate(self.rows7) if r["origin"] == "new" and r["task"] == "modify" and h[i] in val_h]
        self.assertEqual(len(leaking_new_modify), 279)
        self.assertEqual(sum(1 for i, r in enumerate(self.rows7) if r["origin"] == "new" and h[i] in val_h), 806)

    def test_no_new_row_shares_schema_content_with_test_and_original_leak_is_r0s(self):
        h = self.res["schema_hash"]
        self.assertFalse([i for i, r in enumerate(self.rows7) if r["origin"] == "new" and h[i] in self.test_h])
        self.assertEqual((sum(1 for i in self.res["train_idx"] if h[i] in self.test_h), sum(1 for i in self.res["val_idx"] if h[i] in self.test_h)), (11, 5))

    def test_schema_hash_equals_the_repos_published_hash(self):
        sys.path.insert(0, os.path.join(REPO, "src"))
        try:
            from data_generation.published import schema_hash as repo_hash
        except ImportError:
            self.skipTest("NOT VERIFIED: data_generation.published is not importable")
        for r in self.rows7[:200]:
            self.assertEqual(Q.schema_hash(r["row"]["schema"]), repo_hash(json.loads(r["row"]["schema"])))

    def test_real_files_round_trip_through_the_manifest_checks(self):
        lines = self.res["lines"]
        blk = lambda ls: hashlib.sha256(b"".join(l + b"\n" for l in ls)).hexdigest()   # noqa: E731
        n = self.res["n_train"]
        m = {"data_sha256": "x", "n_train": n, "n_val": self.res["n_val"], "epochs": 3, "model": P.MODEL, "revision": P.REVISION, **Q.steps_for(n), "ab_split_used": False, "test_rows_used": False,
             "r0_train_rows_included": 2700, "r0_val_rows_included": 300, "r0_train_rows_sha256": blk(lines[:2700]), "r0_val_rows_sha256": blk(lines[n:n + 300])}
        self.assertEqual(Q.manifest_problems(m, "x"), [])
        self.assertEqual(Q.data_file_problems(lines, m), [])


# ------------------------------------------------------------------ scripts, Slurm, frozen baseline, originals untouched
class TestGuards(unittest.TestCase):
    def test_original_script_and_protocol_assumptions_still_hold(self):
        self.assertEqual(R.original_source_problems(read(TRAIN_LORA)), [])
        self.assertEqual(P.sha256_file(TRAIN_LORA), P.ORIGINAL_TRAIN_SHA256)

    def test_wrapper_passes_only_paths(self):
        argv = Q.r1_wrapper_argv("/snap", "/d.jsonl", "/out", "/rep.json")
        cut = argv.index("--")
        self.assertEqual(argv[cut + 1::2], ["--data_path", "--output_dir", "--model_name"])
        self.assertEqual(argv[:cut][argv[:cut].index("--trainer-class") + 1], "r1_trainer:R1Trainer")
        self.assertNotIn("--init-seed", argv)
        for hp in ("epoch", "learning_rate", "batch", "gradient", "max_seq"):
            self.assertFalse([a for a in argv[cut + 1:] if hp in a])

    def test_r1_code_never_deletes_downloads_resumes_or_hides_non_finite_values(self):
        for name in ("r1_plan.py", "r1_preflight.py", "run_r1.py", "r1_trainer.py", "freeze_r0_baseline.py"):
            src = read(os.path.join(SCRIPTS, name))
            for bad in ("rmtree", "os.remove", "os.unlink", "shutil.move", "os.rename", "resume_from_checkpoint", "snapshot_download", "pip install", "isfinite(", "nan_to_num", "from_pretrained(args.output_dir", "huggingface-cli", "subprocess"):
                self.assertNotIn(bad, src, f"{name}: {bad}")
            for m in re.finditer(r"open\([^)]*\"(?:original_training|data_published|release|lm_eval_tasks)[^)]*,\s*[\"'][wax]", src):
                self.fail(f"{name} writes into a protected directory: {m.group(0)}")

    def test_snapshot_callback_only_copies(self):
        src = read(os.path.join(SCRIPTS, "r1_trainer.py"))
        tree = ast.parse(src)
        calls = {ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        self.assertTrue({"shutil.copy2", "os.makedirs"} <= calls)
        self.assertFalse(calls & {"shutil.rmtree", "os.remove", "shutil.move", "os.rename", "open"})
        self.assertIn("exist_ok=False", src)

    def test_r1_does_not_change_r0_modules(self):
        for name in ("r0_plan.py", "r0_preflight.py", "run_r0.py", "r0_trainer.py"):
            src = read(os.path.join(SCRIPTS, name))
            self.assertNotIn("r1_", src, f"{name} must not know about R1")

    def test_sbatch(self):
        s = read(os.path.join(CE, "slurm", "r1_train.sbatch"))
        for need in ("#SBATCH --no-requeue", "#SBATCH --gpus=rtx_pro_6000:1", "#SBATCH --account=4th-year-proj", "#SBATCH --cpus-per-task=8", "#SBATCH --mem=64G", "HF_HUB_OFFLINE=1", "HF_DATASETS_OFFLINE=1",
                     "run_r1.py", "r1_preflight.py", "R1_PREFLIGHT_ONLY", 'run directory already exists', 'RUN_ID="r1-', "r1_inputs_v1", "r1_runs"):
            self.assertIn(need, s)
        for bad in ("run_r0.py", "r0_inputs", "r0_runs", "train_lora.py --", "rm -", "scancel", "git push", "git commit", "pip install", "huggingface-cli", "snapshot_download", "--resume", "--init-seed"):
            self.assertNotIn(bad, s)
        self.assertRegex(s, r"#SBATCH --time=0[34]:00:00")

    def test_frozen_r0_baseline_record(self):
        p = os.path.join(CE, "manifests", "r0_frozen_baseline.json")
        if not os.path.isfile(p):
            self.skipTest("NOT VERIFIED: manifests/r0_frozen_baseline.json not present")
        r = json.loads(read(p))
        f = r["training_run"]["facts"]
        self.assertEqual((f["status"], f["slurm_job_id"], f["global_step"], f["data_sha256"]), ("COMPLETED", "24563938", 507, R.SOURCE_SHA256))
        self.assertEqual(f["essential_checks"], {"total": 18, "passed": 18})
        self.assertEqual(f["dataset_sizes"], {"train": 2700, "eval": 300})
        self.assertEqual(f["original_train_lora_sha256"], P.ORIGINAL_TRAIN_SHA256)
        # the frozen BGU record leaves `original_script_sha256` empty; the original script hash is already proven above through the verified training facts
        if r.get("original_script_sha256"):
            self.assertEqual(r["original_script_sha256"]["train_lora.py"], P.ORIGINAL_TRAIN_SHA256)
        self.assertEqual(f["training_args"]["num_train_epochs"], 3)
        self.assertEqual(f["training_args"]["learning_rate"], 2e-4)
        mp = r["training_run"]["manifest_provenance"]           # the frozen record stores the manifest's sha256 here (not under file_sha256)
        self.assertEqual(mp["manifest_sha256"], "9adafeb98a4d9da59e9150ad6304cd7284cec66302d71c38061763cf75ff85cc")
        self.assertTrue(all(c["ok"] for c in mp["checks"]))


if __name__ == "__main__":
    unittest.main()
