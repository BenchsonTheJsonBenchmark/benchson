"""Torch-free tests for the R0 readiness work: original-code verification, dataset integrity, zero-target event prediction, wrapper integration,
post-run verification, Slurm script and experiment-integrity guards. Needs no GPU, no weights, no network.
Not covered here (BGU/GPU only): tokenization of the 3000 rows, the real sampler order, GPU facts, the run itself. See R0_READINESS.md."""
import ast
import copy
import json
import os
import random
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CE = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(CE, ".."))
sys.path.insert(0, os.path.join(CE, "scripts"))
import r0_plan as R  # noqa: E402
import smoke_plan as P  # noqa: E402

TRAIN_LORA = os.path.join(REPO, "original_training", "scripts", "train_lora.py")
LOCAL_3K = os.path.join(REPO, "outputs", "controlled_inputs_20261120", "token_analysis_inputs", "prepare_original_3k.jsonl")


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def synthetic_lines():
    out = []
    for t, n in R.TASK_BLOCKS:
        out += [json.dumps({"messages": [{"role": "user", "content": f"{t}{i}"}], "task_type": t}).encode() for i in range(n)]
    return out


class OriginalCode(unittest.TestCase):
    def setUp(self):
        self.src = read(TRAIN_LORA)

    def test_actual_original_script_satisfies_every_r0_assumption(self):
        self.assertEqual(R.original_source_problems(self.src), [])
        self.assertEqual(P.sha256_file(TRAIN_LORA), P.ORIGINAL_TRAIN_SHA256)

    def test_each_assumption_is_really_checked(self):
        for old, new in (("default=3)", "default=5)"), ("default=2e-4", "default=1e-4"), ('"cosine"', '"linear"'), ("warmup_steps=0.05", "warmup_steps=0.1"),
                         ("lora_dropout=0.05", "lora_dropout=0.1"), ("r=16,", "r=8,"), ("save_total_limit=2", "save_total_limit=3"), ("bf16=True", "bf16=False"),
                         ("int(len(records) * 0.9)", "int(len(records) * 0.8)"), ('"gate_proj", "up_proj", "down_proj"', '"gate_proj"'),
                         ("per_device_train_batch_size\", type=int, default=2", "per_device_train_batch_size\", type=int, default=4"),
                         ("report_to=\"none\",", "report_to=\"none\", seed=7,"), ("report_to=\"none\",", "report_to=\"none\", optim=\"sgd\","),
                         ("trainer.train()", "trainer.train(resume_from_checkpoint=True)"), ("records[:n_train]", "random.sample(records, n_train)")):
            self.assertIn(old, self.src, old)
            self.assertTrue(R.original_source_problems(self.src.replace(old, new, 1)), f"not detected: {old} -> {new}")

    def test_no_shuffle_no_seed_no_adapter_loading_in_the_original(self):
        for word in ("shuffle", "manual_seed", "set_seed", "PeftModel", "resume_from_checkpoint"):
            self.assertNotIn(word, self.src)

    def test_expected_counts_agree_with_the_june_reference_log(self):
        log = read(os.path.join(REPO, "original_training", "reference", "train_log_v2.txt"))
        self.assertIn("Training on 2700 samples, eval on 300", log)
        self.assertIn("Effective batch size: 16", log)
        self.assertIn(f"trainable params: {R.TRAINABLE_PARAMS:,} || all params: {R.ALL_PARAMS:,}", log)
        self.assertEqual((R.MICROBATCHES_PER_EPOCH, R.STEPS_PER_EPOCH, R.TOTAL_STEPS), (1350, 169, 507))
        for ev in ("0.006195", "0.002148", "0.00208"):
            self.assertIn(ev, log)


class Dataset(unittest.TestCase):
    def test_synthetic_rows_pass_and_each_violation_is_caught(self):
        lines = synthetic_lines()
        self.assertEqual(R.row_problems(lines), [])
        self.assertTrue(R.row_problems(lines[:-1]))
        shuffled = list(lines)
        random.Random(0).shuffle(shuffled)
        self.assertTrue(R.row_problems(shuffled))
        swapped = lines[:2690] + lines[2990:] + lines[2700:2990]   # keeps counts, moves non-modify rows into the last 300? (order changes)
        self.assertTrue(R.row_problems(swapped) or swapped == lines)
        bad = list(lines)
        bad[5] = json.dumps({"messages": [], "task_type": "create", "extra": 1}).encode()
        self.assertTrue(R.row_problems(bad))

    @unittest.skipUnless(os.path.exists(LOCAL_3K), "NOT VERIFIED: local copy of prepare_original_3k.jsonl is git-ignored and absent in this checkout")
    def test_local_original_3k_render_is_the_expected_file(self):
        self.assertEqual(P.sha256_file(LOCAL_3K), R.SOURCE_SHA256)
        lines = P._lines(LOCAL_3K)
        self.assertEqual(R.row_problems(lines), [])
        rows = [json.loads(l) for l in lines]
        self.assertEqual({r["task_type"] for r in rows[R.N_TRAIN:]}, {"modify"})
        self.assertEqual([r["task_type"] for r in rows[:R.N_TRAIN]].count("modify"), 700)

    def test_input_problems_requires_hash_counts_and_unused_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "d.jsonl")
            with open(path, "wb") as f:
                f.write(b"\n".join(synthetic_lines()) + b"\n")
            man = {"data_sha256": R.SOURCE_SHA256, "n_train": 2700, "n_eval": 300, "epochs": 3, "total_steps": 507,
                   "ab_split_used": False, "new_4k_rows_used": False, "test_rows_used": False}
            self.assertTrue(any("sha256" in x for x in R.input_problems(path, man)))   # synthetic file is not the real render
            for k, v in (("n_train", 2600), ("epochs", 5), ("ab_split_used", True), ("new_4k_rows_used", None), ("test_rows_used", True)):
                self.assertTrue(R.input_problems(path, dict(man, **{k: v})), k)
            self.assertEqual(R.input_problems(os.path.join(tmp, "missing"), man)[0][:7], "missing")

    def test_r0_code_cannot_reach_the_ab_split_the_new_4k_or_test_data(self):
        for name in ("r0_plan.py", "r0_preflight.py", "run_r0.py"):
            tree = ast.parse(read(os.path.join(CE, "scripts", name)))
            strings = " ".join(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and not (len(n.value) > 200))
            for forbidden in ("train_A_3k", "train_B_7k", "validation.jsonl", "scale-only-7k", "prepare_release_7k", "row_origin", "test.jsonl", "split_v1"):
                self.assertNotIn(forbidden, strings, f"{name}: {forbidden}")
        sb = re.sub(r"^#.*$", "", read(os.path.join(CE, "slurm", "r0_train.sbatch")), flags=re.M)
        for forbidden in ("train_A_3k", "train_B_7k", "validation", "scale-only", "release", "smoke_inputs", "test.jsonl"):
            self.assertNotIn(forbidden, sb)


class Prediction(unittest.TestCase):
    def orders(self, n, epochs, seed=0):
        r = random.Random(seed)
        return [r.sample(range(n), n) for _ in range(epochs)]

    def test_full_size_run_has_507_steps_with_short_last_windows(self):
        ret = [10] * R.N_TRAIN
        p = R.predict_events(ret, self.orders(R.N_TRAIN, 3), [5] * R.N_EVAL)
        self.assertEqual(p["optimizer_steps"], 507)
        self.assertTrue(all(len(e["microbatch_supervised"]) == 1350 and len(e["window_supervised"]) == 169 for e in p["per_epoch"]))
        self.assertEqual(p["rows_per_epoch"], 2700)
        self.assertEqual(p["train_supervised_per_epoch"], 27000)
        self.assertEqual(len(p["eval_batch_supervised"]), 38)           # 37 x 8 + 4
        self.assertFalse(p["corrected_protocol_can_trigger"])
        self.assertEqual(p["counters"]["train_zero_count_substitutions"], 0)

    def test_zero_window_zero_microbatches_and_empty_eval_batches_are_counted_exactly(self):
        ret = [0] * 16 + [7] * (R.N_TRAIN - 16)
        p = R.predict_events(ret, [list(range(R.N_TRAIN))] * 3, [3] * 8 + [0] * 8 + [3] * (R.N_EVAL - 16))
        self.assertEqual(p["zero_windows"], [[0, 0], [1, 0], [2, 0]])
        self.assertEqual(p["counters"]["train_zero_count_substitutions"], 3 * 8)
        self.assertEqual(p["counters"]["train_microbatches_without_targets"], 3 * 8)
        self.assertEqual(p["counters"]["eval_batches_without_targets"], 3 * 1)
        self.assertEqual(p["counters"]["eval_batches_total"], 3 * 38)
        self.assertTrue(p["corrected_protocol_can_trigger"])

    def test_masked_microbatch_inside_a_valid_window_is_not_a_correction_event(self):
        ret = [0, 0] + [5] * (R.N_TRAIN - 2)
        p = R.predict_events(ret, [list(range(R.N_TRAIN))] * 3, [1] * R.N_EVAL)
        self.assertEqual(p["zero_windows"], [])
        self.assertEqual(p["counters"]["train_microbatches_without_targets"], 3)
        self.assertEqual(p["counters"]["train_zero_count_substitutions"], 0)

    def test_non_permutation_order_is_rejected(self):
        with self.assertRaises(P.SmokeError):
            R.predict_events([1] * 10, [[0] * 10], [1])

    def test_class_counts_and_supervised_tokens_must_match_the_committed_analysis(self):
        with open(os.path.join(CE, "results", "token_analysis", "token_stats.json")) as f:
            stats = json.load(f)["results"]["original_3k"]["all"]
        self.assertEqual({k: stats["classes"][k] for k in R.TOKEN_STATS_ORIGINAL_3K}, R.TOKEN_STATS_ORIGINAL_3K)
        table = [{"class": "complete", "retained": 1}] * 1921 + [{"class": "partial", "retained": 1}] * 156 + [{"class": "fully_masked_template_cut", "retained": 0}] * 923
        self.assertEqual(R.class_problems(table, {}), [])
        self.assertTrue(R.class_problems(table[:-1], {}))
        self.assertTrue(R.class_problems(table, {"supervised_tokens_retained": 1}))


class WrapperAndScripts(unittest.TestCase):
    def test_wrapper_passes_only_paths_and_never_a_hyperparameter_or_seed(self):
        argv = R.r0_wrapper_argv("/s/" + P.REVISION, "/d/r0.jsonl", "/o/out", "/o/rep.json")
        cut = argv.index("--")
        self.assertEqual(argv[:cut], ["--protocol", "corrected", "--trainer-class", "r0_trainer:R0Trainer", "--report-json", "/o/rep.json"])
        self.assertEqual(argv[cut + 1:], ["--data_path", "/d/r0.jsonl", "--output_dir", "/o/out", "--model_name", "/s/" + P.REVISION])
        self.assertNotIn("--init-seed", argv)
        self.assertEqual(os.path.basename("/s/" + P.REVISION), P.REVISION)

    def test_scripts_never_delete_download_or_hide_non_finite_values(self):
        for name in ("r0_plan.py", "r0_preflight.py", "run_r0.py"):
            tree = ast.parse(read(os.path.join(CE, "scripts", name)))
            for d in ast.walk(tree):
                if isinstance(d, (ast.Module, ast.FunctionDef, ast.ClassDef)) and d.body and isinstance(d.body[0], ast.Expr) and isinstance(getattr(d.body[0], "value", None), ast.Constant):
                    d.body = d.body[1:] or [ast.Pass()]
            for n in ast.walk(tree):
                if isinstance(n, ast.Constant) and isinstance(n.value, str):
                    n.value = ""          # detector strings in r0_plan are data, not behaviour; names and calls remain checked
            code = ast.unparse(tree)
            for forbidden in ("rmtree", "os.remove", "os.unlink", "os.rmdir", "nan_to_num", "snapshot_download", "hf_hub_download", "requests.", "resume_from_checkpoint", "PeftModel"):
                self.assertNotIn(forbidden, code, f"{name}: {forbidden}")
        run = read(os.path.join(CE, "scripts", "run_r0.py"))
        self.assertIn("create_run_dir", run)
        self.assertIn("ZeroSafeTrainer.instances", run)

    def test_r0_forces_the_original_optimizer_only_for_r0(self):
        src = read(os.path.join(CE, "scripts", "r0_trainer.py"))
        self.assertIn("targs.optim = R0_OPTIM", src)
        self.assertIn("R0_OPTIM = OptimizerNames.ADAMW_TORCH", src)
        self.assertNotIn("FUSED", src.split('"""', 2)[2])                     # the code (not the docstring) never selects the fused kernel
        self.assertEqual(R.R0_EXPECTED_ARGS["optim"], "adamw_torch")
        self.assertEqual(R.OPTIM_ACCEPTED, ("adamw_torch",))
        for other in ("smoke_plan.py", "smoke_trainer.py", "run_smoke.py", "run_train_lora.py", "zero_safe_trainer.py", "zero_safe_core.py", "build_split.py"):
            self.assertNotIn("r0_trainer", read(os.path.join(CE, "scripts", other)), other)     # smoke / A-B paths cannot reach it
        self.assertNotIn("optim", P.EXPECTED_ARGS)                                            # smoke expectations unchanged
        self.assertIn("r0_trainer:R0Trainer", " ".join(R.r0_wrapper_argv("/s", "/d", "/o", "/r")))
        self.assertIn("smoke_trainer:SmokeTrainer", P.wrapper_argv("/s", "/d", "/o", "/r", 1))   # smoke protocol keeps its trainer (and the library default optimizer)

    def test_torch_optimizer_test_uses_the_production_model_interface_and_must_reach_the_optimizer(self):
        src = read(os.path.join(CE, "tests", "test_r0_trainer_torch.py"))
        for need in ("GraniteForCausalLM", "get_peft_model", "model_accepts_loss_kwargs", "assertIsNotNone(r0.optimizer", "assertIsNotNone(r0.optimizer_facts",
                     "ZeroSafeMixin requires model_accepts_loss_kwargs=True", "torch.optim.AdamW", "is_torch_greater_or_equal_than_2_8"):
            self.assertIn(need, src)
        self.assertNotIn("nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm", src)    # the fixture that violated the loss-kwargs contract
        self.assertNotIn("optim=", src.split("def train_args", 1)[1].split("@unittest", 1)[0].replace("optim` is deliberately", ""))   # optim never set in the fixture
        mix = read(os.path.join(CE, "scripts", "zero_safe_core.py"))
        self.assertIn("ZeroSafeMixin requires model_accepts_loss_kwargs=True", mix)             # production safety check still present

    def test_optimizer_facts_separate_constructor_default_from_effective_weight_decay(self):
        o = good_obs(R.predict_events([5] * R.N_TRAIN, [list(range(R.N_TRAIN))] * 3, [5] * R.N_EVAL))
        self.assertEqual(o["optimizer_facts"]["defaults_weight_decay"], 0.01)       # torch.optim.AdamW constructor default: informational only
        pred = R.predict_events([5] * R.N_TRAIN, [list(range(R.N_TRAIN))] * 3, [5] * R.N_EVAL)
        self.assertTrue(all(c["ok"] for c in R.verify_r0_run(pred, o)))               # ... and must not fail a run whose groups are all 0.0
        src = read(os.path.join(CE, "scripts", "r0_trainer.py"))
        self.assertIn('"defaults_weight_decay"', src)
        self.assertNotIn('"weight_decay": d.get("weight_decay")', src)

    def test_slurm_script(self):
        s = read(os.path.join(CE, "slurm", "r0_train.sbatch"))
        for want in ("#SBATCH --account=4th-year-proj", "#SBATCH --partition=gpu", "#SBATCH --qos=normal", "#SBATCH --gpus=rtx_pro_6000:1", "#SBATCH --no-requeue",
                     "HF_HUB_DISABLE_PROGRESS_BARS=1", "TQDM_DISABLE=1", "HF_HUB_OFFLINE=1", ".venvs/benchson-train", "run_r0.py", "r0_inputs_v2", "r0_runs"):
            self.assertIn(want, s)
        self.assertEqual(len(re.findall(r"^#SBATCH --gpus", s, re.M)), 1)
        self.assertNotRegex(s, r"(^|[\s;&|])(rm|rmdir|unlink|mv)\s")
        code = re.sub(r"^#.*$", "", s, flags=re.M)
        self.assertNotIn("srun", code)
        self.assertNotRegex(code, r"(^|[;&|]\s*)sbatch\s")
        for flag in ("--num_train_epochs", "--learning_rate", "--per_device", "--gradient_accumulation", "--max_seq_length", "--init-seed", "--data_path"):
            self.assertNotIn(flag, code)                     # hyperparameters cannot be changed from the job script
        self.assertIn('[ ! -e "$OUT_BASE/$RUN_ID" ]', s)       # never reuse a run directory
        h, m, _ = re.search(r"--time=(\d+):(\d+):(\d+)", s).groups()
        self.assertLessEqual(int(h) * 60 + int(m), 240)


OPT_FACTS = {"class": "torch.optim.adamw.AdamW", "fused": None, "foreach": None, "lr": 2e-4, "betas": [0.9, 0.999], "eps": 1e-8,
             "amsgrad": False, "defaults_weight_decay": 0.01, "param_group_weight_decays": [0.0],
             "numel_by_effective_weight_decay": {"0.0": R.TRAINABLE_PARAMS}, "trainable_numel_in_optimizer": R.TRAINABLE_PARAMS}


def good_obs(pred):
    mbs, steps = [], []
    for e in pred["per_epoch"]:
        for w, s in enumerate(e["window_supervised"]):
            chunk = e["microbatch_supervised"][w * 8:(w + 1) * 8]
            mbs += [{"shifted": v, "loss": 0.05, "nib": s, "rows": 2} for v in chunk]
            steps.append({"grad_finite": True, "grad_norm": 0.3, "weights_finite": True})
    ev = [{"shifted": v, "loss": 0.01} for _ in range(3) for v in pred["eval_batch_supervised"]]
    ta = dict(R.R0_EXPECTED_ARGS, **R.RUNTIME_DEFAULTS, optim="adamw_torch")
    return {"train_microbatches": mbs, "steps": steps, "eval_microbatches": ev, "global_step": 507, "zero_stats": dict(pred["counters"]),
            "optimizer_facts": dict(OPT_FACTS),
            "param_devices": ["cuda:0"], "hf_device_map_values": [0], "peak_allocated_bytes": 40 * 2 ** 30, "trainable_params": R.TRAINABLE_PARAMS,
            "all_params": R.ALL_PARAMS, "dataset_sizes": {"train": 2700, "eval": 300}, "training_args": ta, "lora_config": dict(P.EXPECTED_LORA),
            "eval_metrics_history": [{"eval_loss": 0.004, "eval_batches_without_targets": 0}] * 3, "best_model_checkpoint": "checkpoint-507",
            "adapter_files": ["adapter_config.json", "adapter_model.safetensors"]}


class PostRun(unittest.TestCase):
    def setUp(self):
        r = random.Random(1)
        self.retained = [r.choice([0, 0, 30, 60, 90]) for _ in range(R.N_TRAIN)]
        self.pred = R.predict_events(self.retained, [r.sample(range(R.N_TRAIN), R.N_TRAIN) for _ in range(3)], [20] * R.N_EVAL)

    def bad(self, o):
        return [c["name"] for c in R.verify_r0_run(self.pred, o) if not c["ok"] and c["essential"]]

    def test_faithful_run_passes_with_no_warnings(self):
        cs = R.verify_r0_run(self.pred, good_obs(self.pred))
        self.assertTrue(all(c["ok"] for c in cs), [c["name"] for c in cs if not c["ok"]])
        self.assertEqual(R.r0_final_status({"preflight": None, "training": None, "verification": None}, cs), ("COMPLETED", 0))

    def test_each_integrity_failure_is_an_essential_failure(self):
        cases = {
            "step missing": lambda o: (o["steps"].pop(), o.update(global_step=506)),
            "row skipped": lambda o: o["train_microbatches"][10].update(rows=1),
            "tokens differ (data or masking changed)": lambda o: o["train_microbatches"][3].update(shifted=o["train_microbatches"][3]["shifted"] + 1),
            "nan loss": lambda o: o["train_microbatches"][7].update(loss=float("nan")),
            "inf loss": lambda o: o["train_microbatches"][7].update(loss=float("inf")),
            "nan gradient": lambda o: o["steps"][5].update(grad_finite=False, grad_norm=float("nan")),
            "weights non finite": lambda o: o["steps"][9].update(weights_finite=False),
            "wrong dataset sizes (A/B split?)": lambda o: o.update(dataset_sizes={"train": 2684, "eval": 300}),
            "wrong trainable params": lambda o: o.update(trainable_params=1),
            "learning rate changed": lambda o: o["training_args"].update(learning_rate=1e-4),
            "epochs changed": lambda o: o["training_args"].update(num_train_epochs=2),
            "weight decay changed": lambda o: o["training_args"].update(weight_decay=0.01),
            "optimizer changed": lambda o: o["training_args"].update(optim="sgd"),
            "library-default fused optimizer name (the pre-fix behaviour on torch>=2.8)": lambda o: o["training_args"].update(optim="adamw_torch_fused"),
            "fused kernel actually instantiated": lambda o: o["optimizer_facts"].update(fused=True),
            "non-AdamW optimizer instantiated": lambda o: o["optimizer_facts"].update({"class": "torch.optim.sgd.SGD"}),
            "weight decay in the optimizer": lambda o: o["optimizer_facts"].update(param_group_weight_decays=[0.0, 0.01], numel_by_effective_weight_decay={"0.01": R.TRAINABLE_PARAMS}),
            "weight decay on only part of the parameters": lambda o: o["optimizer_facts"].update(numel_by_effective_weight_decay={"0.0": 1, "0.01": R.TRAINABLE_PARAMS - 1}, param_group_weight_decays=[0.0, 0.01]),
            "optimizer holds no parameters": lambda o: o["optimizer_facts"].update(trainable_numel_in_optimizer=0, numel_by_effective_weight_decay={"0.0": 0}),
            "optimizer facts missing": lambda o: o.pop("optimizer_facts"),
            "lora rank changed": lambda o: o["lora_config"].update(r=8),
            "two gpus": lambda o: o.update(param_devices=["cuda:0", "cuda:1"]),
            "eval nan": lambda o: o["eval_metrics_history"].__setitem__(1, {"eval_loss": float("nan")}),
            "eval missing": lambda o: o["eval_metrics_history"].pop(),
            "eval tokens differ": lambda o: o["eval_microbatches"][0].update(shifted=o["eval_microbatches"][0]["shifted"] + 1),
            "no adapter saved": lambda o: o.update(adapter_files=[]),
            "no best checkpoint": lambda o: o.update(best_model_checkpoint=None),
        }
        for name, mutate in cases.items():
            o = good_obs(self.pred)
            mutate(o)
            self.assertTrue(self.bad(o), f"not detected: {name}")

    def test_prediction_mismatch_is_a_warning_not_a_failure_and_never_hides_a_real_failure(self):
        o = good_obs(self.pred)
        o["zero_stats"] = dict(o["zero_stats"], train_zero_count_substitutions=99)
        cs = R.verify_r0_run(self.pred, o)
        self.assertEqual(R.r0_final_status({"preflight": None, "training": None, "verification": None}, cs), ("COMPLETED_WITH_WARNINGS", 0))
        o["train_microbatches"][0].update(loss=float("nan"))
        cs = R.verify_r0_run(self.pred, o)
        self.assertEqual(R.r0_final_status({"preflight": None, "training": None, "verification": None}, cs), ("FAILED_VERIFICATION", 4))

    def test_phase_failures_map_to_distinct_nonzero_exit_codes(self):
        ok = {"preflight": None, "training": None, "verification": None}
        codes = {R.r0_final_status(dict(ok, **{k: "x"}), [])[1] for k in ok}
        self.assertEqual(len(codes), 3)
        self.assertNotIn(0, codes)

    def test_the_deviations_are_documented_explicitly(self):
        text = " ".join(R.DEVIATIONS)
        for need in ("ZERO-TARGET", "Not a byte-for-byte", "adamw_torch_fused", "unseeded", "snapshot path", "16 rows share schema"):
            self.assertIn(need, text)


if __name__ == "__main__":
    unittest.main()
