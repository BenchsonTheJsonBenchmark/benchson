"""Torch-free tests for the R0 GPU smoke test: input reproducibility, wrapper integration, configuration validation,
checkpoint/reload verification logic, failure handling and safe cleanup. Run: python3 -W error -I -m unittest discover controlled_experiment/tests
Things that need the GPU or the model weights are NOT tested here; see SMOKE_TEST_R0.md for the BGU-only checks."""
import ast
import copy
import json
import os
import random
import re
import struct
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CE = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(CE, ".."))
sys.path.insert(0, os.path.join(CE, "scripts"))
import smoke_plan as P  # noqa: E402


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def synthetic_table():
    """3000 rows shaped like the original render: ~60% complete, ~10% partial, ~30% fully masked; tasks in blocks, last 300 'modify'."""
    t = []
    for i in range(P.SOURCE_ROWS):
        task = "modify" if i >= 2700 else ("create", "fix", "modify")[i * 3 // 2700]
        k = i % 10
        if k < 6:
            cls, seq, ret = "complete", 700 + i % 90, 40 + i % 50
        elif k == 6:
            cls, seq, ret = "partial", 2048, 5 + i % 9
        else:
            cls, seq, ret = "fully_masked_template_cut", 2048, 0
        t.append({"index": i, "task": task, "class": cls, "seq_len": seq, "retained": ret})
    return t


def synthetic_lines():
    return [f"row-{i}".encode() for i in range(P.SOURCE_ROWS)]


def perm(seed=0):
    return random.Random(seed).sample(range(P.N_TRAIN), P.N_TRAIN)


def make_plan(table=None, p=None):
    lines = synthetic_lines()
    return P.plan_smoke(table or synthetic_table(), p or perm(), {i: P.sha256_bytes(l) for i, l in enumerate(lines)}), lines


def make_manifest():
    plan, lines = make_plan()
    smoke_lines = [lines[r["source_index"]] for r in plan["rows"]]
    src = {"file": "prepare_original_3k.jsonl", "sha256": P.SOURCE_SHA256, "rows": P.SOURCE_ROWS}
    return P.build_manifest(plan, src, "0" * 64, {"chat_template_sha256": P.CHAT_TEMPLATE_SHA256}), smoke_lines


class SmokeInputs(unittest.TestCase):
    def test_original_split_gives_the_planned_sizes(self):
        self.assertEqual(int(P.N_TOTAL * 0.9), P.N_TRAIN)
        self.assertEqual(P.N_TRAIN // P.WINDOW, P.N_WINDOWS)
        self.assertEqual(P.N_TOTAL - int(P.N_TOTAL * 0.9), P.N_EVAL)

    def test_plan_is_reproducible(self):
        a, _ = make_plan()
        b, _ = make_plan()
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_layout_follows_the_sampler_order_and_covers_all_cases(self):
        m, _ = make_manifest()
        rows, pm = m["rows"], m["permutation"]
        for p, j in enumerate(pm):                         # file row j is what the sampler reads at position p
            self.assertEqual((rows[j]["sampler_position"], rows[j]["window"]), (p, p // P.WINDOW))
        ex = m["expected"]
        self.assertEqual(ex["zero_windows"], [P.ZERO_WINDOW])
        self.assertEqual(ex["window_supervised"][P.ZERO_WINDOW], 0)
        self.assertTrue(all(v > 0 for w, v in enumerate(ex["window_supervised"]) if w != P.ZERO_WINDOW))
        self.assertEqual(ex["eval_batch_supervised"][1], 0)
        self.assertGreater(ex["eval_batch_supervised"][0], 0)
        self.assertEqual({P.bucket(r["class"]) for r in rows[:P.N_TRAIN]}, {"complete", "partial", "masked"})
        self.assertEqual(ex["counters"], {"train_zero_count_substitutions": 8, "train_microbatches_without_targets": 12,
                                          "eval_batches_total": 2, "eval_batches_without_targets": 1})
        self.assertTrue(any(r["seq_len"] == P.MAX_LEN for r in rows[:P.N_TRAIN]))   # exercises the 2 x 2048 peak-memory case
        self.assertEqual(len({r["source_index"] for r in rows}), P.N_TOTAL)           # no row repeated

    def test_train_rows_come_from_the_original_train_part_and_eval_rows_from_the_original_eval_part(self):
        m, _ = make_manifest()
        self.assertTrue(all(r["source_index"] < 2700 for r in m["rows"][:P.N_TRAIN]))
        self.assertTrue(all(r["source_index"] >= 2700 for r in m["rows"][P.N_TRAIN:]))

    def test_rows_are_copied_unmodified_and_validated(self):
        m, smoke_lines = make_manifest()
        self.assertTrue(P.validate_manifest(m, smoke_lines))
        bad = list(smoke_lines)
        bad[5] = bad[5] + b" "
        with self.assertRaises(P.SmokeError):
            P.validate_manifest(m, bad)

    def test_validation_rejects_a_wrong_order_plan_or_source(self):
        m, smoke_lines = make_manifest()
        for mutate in (lambda x: x["permutation"].reverse(), lambda x: x["source"].update(sha256="0" * 64),
                       lambda x: x.update(revision="main"), lambda x: x["expected"].update(zero_windows=[])):
            bad = copy.deepcopy(m)
            mutate(bad)
            with self.assertRaises(P.SmokeError):
                P.validate_manifest(bad, smoke_lines)

    def test_missing_categories_are_a_hard_error_not_a_silent_filter(self):
        t = synthetic_table()
        for r in t[2700:]:
            if P.bucket(r["class"]) == "masked":
                r["class"] = "anomaly_untruncated"        # no fully masked row in the original eval part
        with self.assertRaises(P.SmokeError):
            make_plan(table=t)
        t = synthetic_table()
        for r in t:
            if r["class"] == "partial":
                r["class"] = "anomaly_truncated_but_complete"
        with self.assertRaises(P.SmokeError):
            make_plan(table=t)

    def test_anomaly_rows_are_never_selected(self):
        t = synthetic_table()
        for r in t[:200]:
            r["class"] = "anomaly_untruncated"
        plan, _ = make_plan(table=t)
        self.assertTrue(all(r["source_index"] >= 200 for r in plan["rows"][:P.N_TRAIN]))

    def test_non_permutation_is_rejected(self):
        with self.assertRaises(P.SmokeError):
            make_plan(p=[0] * P.N_TRAIN)


class ConfigurationAndWrapper(unittest.TestCase):
    def setUp(self):
        self.src = read(os.path.join(REPO, "original_training", "scripts", "train_lora.py"))
        self.tree = ast.parse(self.src)

    def kw(self, call_name):
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) == call_name:
                return {k.arg: ast.literal_eval(k.value) for k in n.keywords if isinstance(k.value, (ast.Constant, ast.List, ast.UnaryOp))}
        self.fail(f"{call_name} not found")

    def test_expected_training_args_match_the_original_script(self):
        orig = self.kw("TrainingArguments")
        for k, v in P.EXPECTED_ARGS.items():
            if k in orig:
                self.assertEqual(orig[k], v, k)
        self.assertEqual(set(P.EXPECTED_ARGS) - set(orig), {"per_device_train_batch_size", "gradient_accumulation_steps", "learning_rate",
                                                             "num_train_epochs", "seed", "gradient_checkpointing"})   # come from argparse / Trainer defaults

    def test_expected_lora_config_matches_the_original_script(self):
        orig = self.kw("LoraConfig")
        self.assertEqual({k: (sorted(v) if k == "target_modules" else v) for k, v in orig.items() if k in P.EXPECTED_LORA}, P.EXPECTED_LORA)

    def test_argparse_defaults_of_the_original_equal_the_smoke_values(self):
        d = {}
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument":
                name = ast.literal_eval(n.args[0])
                for k in n.keywords:
                    if k.arg == "default":
                        d[name] = ast.literal_eval(k.value)
        self.assertEqual((d["--model_name"], d["--per_device_train_batch_size"], d["--gradient_accumulation_steps"], d["--learning_rate"], d["--max_seq_length"]),
                         (P.MODEL, P.PER_DEVICE_BS, P.GRAD_ACC, 2e-4, P.MAX_LEN))
        self.assertEqual(d["--num_train_epochs"], 3)       # the smoke bounds it to 1; every other value stays original
        self.assertIn("bfloat16", self.src)
        self.assertIn('device_map="auto"', self.src)
        self.assertNotIn("gradient_checkpointing", self.src)
        self.assertNotIn("quantiz", self.src.lower())

    def test_original_train_script_is_unmodified(self):
        self.assertEqual(P.sha256_file(os.path.join(REPO, "original_training", "scripts", "train_lora.py")), P.ORIGINAL_TRAIN_SHA256)

    def test_wrapper_argv_uses_the_corrected_protocol_and_original_flag_values(self):
        argv = P.wrapper_argv("/snap/" + P.REVISION, "/d/smoke.jsonl", "/o/out", "/o/report.json")
        cut = argv.index("--")
        self.assertEqual(argv[:cut][:2], ["--protocol", "corrected"])
        self.assertEqual(argv[cut + 1:], ["--data_path", "/d/smoke.jsonl", "--output_dir", "/o/out", "--model_name", "/snap/" + P.REVISION,
                                          "--num_train_epochs", "1", "--per_device_train_batch_size", "2", "--gradient_accumulation_steps", "8",
                                          "--learning_rate", "0.0002", "--max_seq_length", "2048"])
        self.assertEqual(float("0.0002"), 2e-4)
        self.assertEqual(os.path.basename("/snap/" + P.REVISION), P.REVISION)          # a snapshot path pins the revision for AutoTokenizer/AutoModel

    def test_run_train_lora_has_the_trainer_class_hook_and_still_defaults_to_zero_safe(self):
        import run_train_lora as R
        self.assertEqual(R.parse_trainer_spec("smoke_trainer:SmokeTrainer"), ("smoke_trainer", "SmokeTrainer"))
        self.assertEqual(R.parse_trainer_spec(None), ("zero_safe_trainer", "ZeroSafeTrainer"))
        for bad in ("nocolon", ":x", "x:", "a b:C", "../x:C"):
            with self.assertRaises(SystemExit):
                R.parse_trainer_spec(bad)

    def test_args_and_lora_validation(self):
        good = dict(P.EXPECTED_ARGS)
        self.assertEqual(P.args_problems(good), [])
        for k, v in (("learning_rate", 1e-4), ("bf16", False), ("per_device_train_batch_size", 4), ("gradient_checkpointing", True), ("lr_scheduler_type", "linear")):
            self.assertTrue(P.args_problems(dict(good, **{k: v})), k)
        lora = dict(P.EXPECTED_LORA)
        self.assertEqual(P.lora_problems(lora), [])
        self.assertTrue(P.lora_problems(dict(lora, r=8)))
        self.assertTrue(P.lora_problems(dict(lora, target_modules=["q_proj"])))

    def test_gpu_and_version_checks(self):
        ok = {"device_count": 1, "name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "capability": [12, 0], "arch_list": ["sm_90", "sm_120"],
              "cuda_available": True, "bf16_supported": True}
        self.assertTrue(all(c["ok"] for c in P.gpu_checks(ok)))
        for k, v in (("device_count", 2), ("name", "NVIDIA A100"), ("capability", [8, 0]), ("arch_list", ["sm_90"]), ("cuda_available", False), ("bf16_supported", False)):
            self.assertFalse(all(c["ok"] for c in P.gpu_checks(dict(ok, **{k: v}))), k)
        v = dict(P.EXPECTED_VERSIONS, python="3.13.18")
        self.assertTrue(all(c["ok"] for c in P.version_checks(v)))
        self.assertFalse(all(c["ok"] for c in P.version_checks(dict(v, torch="2.7.1+cu126"))))

    def test_slurm_script_is_bounded_single_gpu_offline_and_never_deletes(self):
        s = read(os.path.join(CE, "slurm", "smoke_r0_gpu.sbatch"))
        for want in ("#SBATCH --account=4th-year-proj", "#SBATCH --partition=gpu", "#SBATCH --qos=normal", "#SBATCH --gpus=rtx_pro_6000:1",
                     "#SBATCH --time=", "HF_HUB_DISABLE_PROGRESS_BARS=1", "TQDM_DISABLE=1", "HF_HUB_OFFLINE=1", ".venvs/benchson-train"):
            self.assertIn(want, s)
        self.assertEqual(len(re.findall(r"^#SBATCH --gpus", s, re.M)), 1)
        self.assertNotRegex(s, r"(^|[\s;&|])(rm|rmdir|unlink|mv)\s")
        self.assertNotIn("srun", s)
        self.assertNotRegex(re.sub(r"^#.*$", "", s, flags=re.M), r"(^|[;&|]\s*)sbatch\s")   # the script never submits jobs itself
        self.assertNotIn("--gpus=2", s)
        h, m, sec = re.search(r"--time=(\d+):(\d+):(\d+)", s).groups()
        self.assertLessEqual(int(h) * 60 + int(m), 120)

    def test_smoke_code_never_deletes_downloads_or_hides_non_finite_values(self):
        for name in ("smoke_plan.py", "smoke_preflight.py", "run_smoke.py", "smoke_trainer.py", "build_smoke_inputs.py", "reload_check.py", "verify_reload_only.py"):
            tree = ast.parse(read(os.path.join(CE, "scripts", name)))
            for d in ast.walk(tree):                                  # drop docstrings, then scan the code itself
                if isinstance(d, (ast.Module, ast.FunctionDef, ast.ClassDef)) and d.body and isinstance(d.body[0], ast.Expr) and isinstance(getattr(d.body[0], "value", None), ast.Constant):
                    d.body = d.body[1:] or [ast.Pass()]
            code = ast.unparse(tree)
            for forbidden in ("rmtree", "os.remove", "os.unlink", "os.rmdir", "nan_to_num", "snapshot_download", "hf_hub_download", "urlretrieve", "requests."):
                self.assertNotIn(forbidden, code, f"{name}: {forbidden}")
        trainer_tree = ast.parse(read(os.path.join(CE, "scripts", "smoke_trainer.py")))
        methods = {f.name for c in ast.walk(trainer_tree) if isinstance(c, ast.ClassDef) and c.name == "SmokeTrainer" for f in c.body if isinstance(f, ast.FunctionDef)}
        self.assertEqual(methods, {"__init__", "compute_loss"})     # observer only: no training_step / loss override
        self.assertIn("super().compute_loss(", read(os.path.join(CE, "scripts", "smoke_trainer.py")))
        self.assertIn("local_files_only=True", read(os.path.join(CE, "scripts", "reload_check.py")))


def write_safetensors(path, tensors=((b"\x00" * 16),), truncate=0):
    header, off = {}, 0
    for i, t in enumerate(tensors):
        header[f"t{i}"] = {"dtype": "U8", "shape": [len(t)], "data_offsets": [off, off + len(t)]}
        off += len(t)
    h = json.dumps(header).encode()
    blob = struct.pack("<Q", len(h)) + h + b"".join(tensors)
    with open(path, "wb") as f:
        f.write(blob[:len(blob) - truncate])


class SnapshotAndSafeDirs(unittest.TestCase):
    def make_snapshot(self, tmp, shards=("a.safetensors", "b.safetensors"), truncate_second=0, drop=()):
        snap = os.path.join(tmp, P.REVISION)
        os.mkdir(snap)
        for n in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            with open(os.path.join(snap, n), "w") as f:
                f.write("{}")
        sizes = 0
        for i, s in enumerate(shards):
            if s in drop:
                continue
            write_safetensors(os.path.join(snap, s), (b"x" * 64,), truncate=truncate_second if i == 1 else 0)
            sizes += 64
        with open(os.path.join(snap, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": 64 * len(shards)}, "weight_map": {f"w{i}": s for i, s in enumerate(shards)}}, f)
        return snap

    def test_complete_snapshot_has_no_problems(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(P.snapshot_problems(self.make_snapshot(tmp)), [])

    def test_missing_and_truncated_weights_are_reported_not_assumed_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = P.snapshot_problems(self.make_snapshot(tmp, drop=("b.safetensors",)))
            self.assertTrue(any("missing weight file: b.safetensors" in x for x in p))
        with tempfile.TemporaryDirectory() as tmp:
            p = P.snapshot_problems(self.make_snapshot(tmp, truncate_second=10))
            self.assertTrue(any("incomplete weight file b.safetensors" in x for x in p))

    def test_wrong_revision_directory_and_missing_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(any("pinned revision" in x for x in P.snapshot_problems(os.path.join(tmp, "main"))))
            self.assertTrue(any("does not exist" in x for x in P.snapshot_problems(os.path.join(tmp, P.REVISION))))

    def test_run_dir_is_new_validated_and_nothing_is_overwritten_or_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = P.create_run_dir(tmp, "smoke-1-r0")
            keep = os.path.join(run, "keep.txt")
            with open(keep, "w") as f:
                f.write("x")
            with self.assertRaises(FileExistsError):
                P.create_run_dir(tmp, "smoke-1-r0")
            self.assertTrue(os.path.exists(keep))
            for bad in ("", "../x", "a/b", "-x", "a b", "x" * 81):
                with self.assertRaises(P.SmokeError):
                    P.create_run_dir(tmp, bad)
            with self.assertRaises(P.SmokeError):
                P.create_run_dir("relative/base", "ok")
            P.write_json_exclusive(os.path.join(run, "s.json"), {"a": 1})
            with self.assertRaises(FileExistsError):
                P.write_json_exclusive(os.path.join(run, "s.json"), {"a": 2})
            with open(os.path.join(run, "s.json")) as f:
                self.assertEqual(json.load(f), {"a": 1})


FACTS = {"training": False, "param_dtypes": {"lora": ["torch.float32"], "base": ["torch.bfloat16"]}, "devices": ["cuda:0"], "attn_implementation": "sdpa",
         "use_cache_config": False, "use_cache_before_normalization": False, "active_adapters": ["default"], "lora_dropout": 0.05, "dropout_modules": 1, "dropout_modules_training": 0,
         "forward_patched_by_accelerate": True, "peft_inference_mode": False}


def good_observations(m):
    ex = m["expected"]
    mbs = []
    for w in range(P.N_WINDOWS):
        for k in range(P.GRAD_ACC):
            sh = ex["microbatch_supervised"][w * P.GRAD_ACC + k]
            mbs.append({"shifted": sh, "loss": 0.0 if ex["window_supervised"][w] == 0 else 0.1 + 0.01 * k, "nib": ex["window_supervised"][w]})
    steps = [{"grad_finite": True, "grad_norm": 0.0 if w in ex["zero_windows"] else 0.7, "weights_finite": True} for w in range(P.N_WINDOWS)]
    evs = [{"shifted": v, "loss": 0.4 if v else 0.0} for v in ex["eval_batch_supervised"]]
    digests = {"base_model.model.q.lora_A.weight": "a" * 64, "base_model.model.q.lora_B.weight": "b" * 64}
    return {"train_microbatches": mbs, "steps": steps, "global_step": P.N_WINDOWS, "zero_stats": dict(ex["counters"]),
            "eval_microbatches": evs, "eval_metrics": {"eval_loss": 0.4, "eval_batches_without_targets": 1}, "param_devices": ["cuda:0"],
            "hf_device_map_values": [0], "peak_allocated_bytes": 30 * 2 ** 30, "training_args": dict(P.EXPECTED_ARGS), "lora_config": dict(P.EXPECTED_LORA),
            "checkpoint_files": ["checkpoint-5/adapter_model.safetensors"], "adapter_files": ["adapter_config.json", "adapter_model.safetensors"],
            "adapter_digests_before": dict(digests), "adapter_digests_after": dict(digests), "logit_max_abs_diff_plain": 0.0, "logit_max_abs_diff_autocast": 0.0,
            "model_facts_in_memory": dict(FACTS), "model_facts_reloaded": dict(FACTS, forward_patched_by_accelerate=False, peft_inference_mode=True),
            "adapter_effect_max_abs_diff": 0.5, "lora_b_abs_sum": 3.0}


class RunVerification(unittest.TestCase):
    def setUp(self):
        self.m, _ = make_manifest()

    def failing(self, o):
        return [c["name"] for c in P.verify_run(self.m, o) if not c["ok"]]

    def test_a_faithful_run_passes_every_check(self):
        self.assertEqual(self.failing(good_observations(self.m)), [])

    def test_each_failure_mode_is_detected(self):
        cases = {
            "nan loss": lambda o: o["train_microbatches"][3].update(loss=float("nan")),
            "inf loss": lambda o: o["train_microbatches"][3].update(loss=float("inf")),
            "zero window loss not 0": lambda o: o["train_microbatches"][P.ZERO_WINDOW * 8].update(loss=0.2),
            "nan gradient": lambda o: o["steps"][0].update(grad_finite=False, grad_norm=float("nan")),
            "gradient nonzero in zero window": lambda o: o["steps"][P.ZERO_WINDOW].update(grad_norm=0.1),
            "missing optimizer step": lambda o: (o["steps"].pop(), o.update(global_step=4)),
            "wrong sampler order": lambda o: o["train_microbatches"].reverse(),
            "wrong item count": lambda o: o["train_microbatches"][0].update(nib=999),
            "counters differ": lambda o: o["zero_stats"].update(train_zero_count_substitutions=0),
            "eval nan": lambda o: o["eval_metrics"].update(eval_loss=float("nan")),
            "eval metric missing": lambda o: o["eval_metrics"].pop("eval_batches_without_targets"),
            "two devices": lambda o: o.update(param_devices=["cuda:0", "cuda:1"]),
            "cpu offload": lambda o: o.update(param_devices=["cpu", "cuda:0"]),
            "device map offload": lambda o: o.update(hf_device_map_values=[0, "cpu"]),
            "no checkpoint": lambda o: o.update(checkpoint_files=[]),
            "no adapter file": lambda o: o.update(adapter_files=["adapter_config.json"]),
            "adapter changed on reload": lambda o: o["adapter_digests_after"].update({"base_model.model.q.lora_B.weight": "c" * 64}),
            "adapter tensors missing on reload": lambda o: o["adapter_digests_after"].pop("base_model.model.q.lora_A.weight"),
            "logit drift plain": lambda o: o.update(logit_max_abs_diff_plain=0.5),
            "logit drift autocast": lambda o: o.update(logit_max_abs_diff_autocast=4.875),
            "logit nan": lambda o: o.update(logit_max_abs_diff_plain=float("nan")),
            "logit check missing": lambda o: o.pop("logit_max_abs_diff_autocast"),
            "model left in train mode": lambda o: o["model_facts_reloaded"].update(training=True),
            "dropout active": lambda o: o["model_facts_in_memory"].update(dropout_modules_training=2),
            "different dtype": lambda o: o["model_facts_reloaded"].update(param_dtypes={"lora": ["torch.bfloat16"], "base": ["torch.bfloat16"]}),
            "different attention implementation": lambda o: o["model_facts_reloaded"].update(attn_implementation="eager"),
            "facts missing": lambda o: o.pop("model_facts_reloaded"),
            "adapter has no effect": lambda o: o.update(adapter_effect_max_abs_diff=0.0),
            "weights never updated": lambda o: o.update(lora_b_abs_sum=0.0),
            "wrong learning rate": lambda o: o["training_args"].update(learning_rate=1e-4),
            "wrong lora rank": lambda o: o["lora_config"].update(r=8),
            "non finite weights": lambda o: o["steps"][1].update(weights_finite=False),
        }
        for name, mutate in cases.items():
            o = good_observations(self.m)
            mutate(o)
            self.assertTrue(self.failing(o), f"not detected: {name}")

    def test_accelerate_wrapper_and_autocast_difference_alone_is_not_an_accepted_explanation(self):
        o = good_observations(self.m)
        o["path_sensitivity_max_abs_diff"] = {"in_memory": 4.875, "reloaded": 4.875}     # information only: it can never rescue a failing comparison
        o["logit_max_abs_diff_plain"] = 4.875
        self.assertTrue(self.failing(o))
        o = good_observations(self.m)
        o["model_facts_reloaded"]["forward_patched_by_accelerate"] = False              # expected to differ and is informational
        self.assertEqual(self.failing(o), [])

    def test_reload_check_uses_identical_explicit_modes_and_the_unwrapped_forward(self):
        src = read(os.path.join(CE, "scripts", "reload_check.py"))
        self.assertIn('model.__dict__.get("_original_forward", model.forward)', src)
        self.assertIn("torch.inference_mode()", src)
        self.assertIn("use_cache=False", src)
        self.assertIn("model.eval()", src)
        self.assertEqual(src.count("def forward_logits"), 1)
        run = read(os.path.join(CE, "scripts", "run_smoke.py"))
        self.assertNotIn("def last_logits", run)                                         # the old, inconsistent comparison is gone
        self.assertIn("for m in RC.MODES", run)
        self.assertIn("RC.forward_logits(trainer.model", run)
        self.assertIn("RC.forward_logits(reloaded", run)

    def test_verification_only_script_is_strict_and_never_trains_or_changes_inputs(self):
        src = read(os.path.join(CE, "scripts", "verify_reload_only.py"))
        for need in ("--logit-atol", "default=1e-3", "write_json_exclusive", "RC.load_base", "digest_problems(prev.get(\"adapter_digests_before\")"):
            self.assertIn(need, src)
        for never in ("Trainer(", ".train(", "run_train_lora", "optimizer", "rmtree", "os.remove", "download"):
            self.assertNotIn(never, src.split('"""', 2)[2])

    def test_use_cache_mismatch_in_memory_false_vs_reloaded_true_is_caught_and_fixed_by_explicit_normalization(self):
        o = good_observations(self.m)
        o["model_facts_in_memory"].update(use_cache_config=False)       # exactly job 24563079: Trainer.__init__ set False on the trained model
        o["model_facts_reloaded"].update(use_cache_config=True)         # fresh load: Granite default
        self.assertEqual(self.failing(o), ["in-memory and reloaded models are in the same inference state (eval, no active dropout, same dtypes/device/attention/adapters)"])
        self.assertTrue(any("use_cache_config" in x for x in P.facts_problems(o["model_facts_in_memory"], o["model_facts_reloaded"])))
        import reload_check as RC

        class Cfg:
            use_cache = True

        class FakeModel:
            config = Cfg()

        reloaded = FakeModel()
        self.assertIs(RC.normalize_inference_config(reloaded), True)    # returns what it found, then both are explicit False
        self.assertIs(reloaded.config.use_cache, False)
        o["model_facts_reloaded"].update(use_cache_config=False, use_cache_before_normalization=True)
        o["model_facts_in_memory"].update(use_cache_before_normalization=False)
        self.assertEqual(self.failing(o), [])                            # the before-values differ and are informational only

    def test_the_check_is_not_weakened_use_cache_must_be_explicit_false_on_both_models(self):
        o = good_observations(self.m)
        for k in ("model_facts_in_memory", "model_facts_reloaded"):
            o[k]["use_cache_config"] = True                              # both True (never normalized) must still fail
        self.assertTrue(self.failing(o))
        o = good_observations(self.m)
        o["model_facts_reloaded"]["use_cache_config"] = None
        self.assertTrue(self.failing(o))
        self.assertIn("use_cache_config", P.FACTS_MUST_MATCH)

    def test_normalization_precedes_every_forward_and_forward_keeps_use_cache_false(self):
        src = {n: read(os.path.join(CE, "scripts", n)) for n in ("run_smoke.py", "verify_reload_only.py", "reload_check.py")}
        for n in ("run_smoke.py", "verify_reload_only.py"):
            self.assertLess(src[n].index("normalize_inference_config"), src[n].index("RC.forward_logits"), n)
        self.assertIn("use_cache=False", src["reload_check.py"])
        self.assertIn("use_cache_before_normalization", src["run_smoke.py"] + src["verify_reload_only.py"] + src["reload_check.py"])

    def test_digest_comparison(self):
        self.assertEqual(P.digest_problems({"a": "1"}, {"a": "1"}), [])
        self.assertTrue(P.digest_problems({}, {}))
        self.assertTrue(P.digest_problems({"a": "1"}, {"a": "2"}))
        self.assertTrue(P.digest_problems({"a": "1"}, {"b": "1"}))

    def test_final_status_first_failing_phase_decides_and_exit_codes_differ(self):
        ok = {"preflight": None, "training": None, "reload": None, "verification": None}
        self.assertEqual(P.final_status(ok), ("PASSED", 0))
        seen = {P.final_status(dict(ok, **{k: "boom"})) for k in ok}
        self.assertEqual(len(seen), 4)
        self.assertNotIn(0, {c for _, c in seen})
        self.assertEqual(P.final_status(dict(ok, preflight="x", verification="y")), ("FAILED_PREFLIGHT", 2))


if __name__ == "__main__":
    unittest.main()
