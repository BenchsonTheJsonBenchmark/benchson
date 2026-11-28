"""Pure-stdlib logic for the R0 run (reproduction baseline: the ORIGINAL 3,000 Benchson training rows, original train_lora.py, corrected zero-target loss).

R0 is NOT the controlled 3K-vs-7K comparison. It uses the original split of the original script (first 2,700 rows train, last 300 rows eval, no shuffle),
never the shared A/B validation split, never the new 4K rows, and never the Test set. Everything that decides readiness or pass/fail lives here so it can be
tested without GPU, weights or torch; the BGU-only scripts (r0_preflight.py, run_r0.py) collect facts and call these functions.
"""
import ast
import json
import math
import os
import re

import smoke_plan as P

SOURCE_FILE = "prepare_original_3k.jsonl"
SOURCE_SHA256 = P.SOURCE_SHA256                       # output of the ORIGINAL prepare_benchson_data.py on the original 3K (verified byte-identical on 2026-11-28)
SOURCE_ROWS, N_TRAIN, N_EVAL = 3000, 2700, 300
TASK_BLOCKS = (("create", 1000), ("fix", 1000), ("modify", 1000))   # file order; hence the last 300 rows are all `modify`
EPOCHS = 3
MICROBATCHES_PER_EPOCH = N_TRAIN // P.PER_DEVICE_BS                   # 1350
STEPS_PER_EPOCH = math.ceil(MICROBATCHES_PER_EPOCH / P.GRAD_ACC)      # 169 (the last window of each epoch holds 6 micro-batches)
TOTAL_STEPS = EPOCHS * STEPS_PER_EPOCH                                # 507, equals the June log
TRAINABLE_PARAMS, ALL_PARAMS = 31_129_600, 3_433_966_080              # June log: "trainable params: 31,129,600 || all params: 3,433,966,080"
TOKEN_STATS_ORIGINAL_3K = {"complete": 1921, "partial": 156, "fully_masked_template_cut": 923}   # results/token_analysis/token_stats.json
R0_EXPECTED_ARGS = dict(P.EXPECTED_ARGS, num_train_epochs=EPOCHS, optim="adamw_torch")
RUNTIME_DEFAULTS = {"weight_decay": 0.0, "max_grad_norm": 1.0, "adam_beta1": 0.9, "adam_beta2": 0.999, "adam_epsilon": 1e-8}
OPTIM_ACCEPTED = ("adamw_torch",)                                      # R0 forces the original kernel (r0_trainer.R0Trainer); the library default on torch>=2.8 would be adamw_torch_fused
OPTIMIZER_CLASS = "torch.optim.adamw.AdamW"
LEAK_ROWS_IN_TRAIN, LEAK_ROWS_IN_EVAL = 11, 5                         # original rows whose schema content also occurs in the Test set (16 in all); kept, as in the original
DEVIATIONS = (
    "ZERO-TARGET LOSS CORRECTION (the only numerical change to the Trainer): a window / eval batch with no supervised target gives 0/0 = NaN in transformers 5.9.0; "
    "the corrected Trainer uses count 1 there (loss exactly 0) and excludes target-less eval batches from the eval mean. Identical to the plain Trainer whenever targets exist. "
    "The preflight predicts how often it can trigger in R0; with 0 predicted events R0 is numerically identical to the plain Trainer.",
    "SOFTWARE STACK differs from June: torch 2.9.1+cu128 / transformers 5.9.0 / peft 0.19.1 / accelerate 1.16.0 on an RTX PRO 6000 (June: A100 80GB, torch 2.6.0; the training-time "
    "transformers version is not recorded, only the evaluation stack). Not a byte-for-byte reproduction of the software execution.",
    "OPTIMIZER KERNEL: the library default is adamw_torch_fused on torch>=2.8 (BGU) and adamw_torch on torch 2.6 (June; the June log does not print the optimizer, this is inferred from the library default of that torch). R0 sets adamw_torch explicitly through r0_trainer.R0Trainer (original script untouched); the instantiated torch optimizer is read back and verified (non-fused AdamW).",
    "LoRA INITIALISATION is unseeded in the original and is left unseeded; the shuffling seed is the Trainer default 42 (as in the original). Runs are therefore not bit-reproducible.",
    "MODEL LOADING by local snapshot path (whose directory name is the pinned revision c0650403...) instead of the hub id; weights and tokenizer are the same revision.",
    "ORIGINAL SCRIPT EDITS already present in the repo copy (documented in original_training/README.md): dataset id argument in the prepare script, warmup_ratio=0.05 -> warmup_steps=0.05 (same behaviour).",
    "DATA PROPERTIES KEPT AS IN THE ORIGINAL: no shuffle (validation = last 300 rows = Modify only), 36% of rows exceed 2048 tokens (923 fully masked, 156 partially cut), "
    "and 16 rows share schema content with the Test set (11 in train, 5 in eval). No Test row itself is used.",
)


# ------------------------------------------------------------------ the original script, read as code (not assumed)
def _call_kwargs(tree, name):
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) == name:
            out = {}
            for k in n.keywords:
                try:
                    out[k.arg] = ast.literal_eval(k.value)
                except ValueError:
                    out[k.arg] = "<expr:" + ast.unparse(k.value) + ">"
            return out
    return None


def original_source_problems(src):
    """Everything R0 relies on, checked against the ORIGINAL train_lora.py text. Empty list = all verified."""
    probs = []
    tree = ast.parse(src)
    ta, lc = _call_kwargs(tree, "TrainingArguments"), _call_kwargs(tree, "LoraConfig")
    if ta is None or lc is None:
        return ["TrainingArguments / LoraConfig call not found"]
    defaults = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument":
            for k in n.keywords:
                if k.arg == "default":
                    defaults[ast.literal_eval(n.args[0])] = ast.literal_eval(k.value)
    want_defaults = {"--model_name": P.MODEL, "--num_train_epochs": EPOCHS, "--per_device_train_batch_size": P.PER_DEVICE_BS,
                     "--gradient_accumulation_steps": P.GRAD_ACC, "--learning_rate": 2e-4, "--max_seq_length": P.MAX_LEN}
    for k, v in want_defaults.items():
        if defaults.get(k) != v:
            probs.append(f"argparse default {k}: expected {v!r}, found {defaults.get(k)!r}")
    fixed = {"lr_scheduler_type": "cosine", "warmup_steps": 0.05, "bf16": True, "logging_steps": 20, "eval_strategy": "epoch", "save_strategy": "epoch",
             "save_total_limit": 2, "load_best_model_at_end": True, "metric_for_best_model": "eval_loss"}
    for k, v in fixed.items():
        if ta.get(k) != v:
            probs.append(f"TrainingArguments.{k}: expected {v!r}, found {ta.get(k)!r}")
    for k in ("optim", "weight_decay", "seed", "max_grad_norm", "adam_beta1", "adam_beta2", "gradient_checkpointing", "data_seed", "max_steps",
              "label_smoothing_factor", "group_by_length", "train_sampling_strategy", "per_device_eval_batch_size", "resume_from_checkpoint"):
        if k in ta:
            probs.append(f"TrainingArguments sets {k}={ta[k]!r}; R0 assumes the library default")
    want_lora = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "bias": "none", "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}
    for k, v in want_lora.items():
        if lc.get(k) != v:
            probs.append(f"LoraConfig.{k}: expected {v!r}, found {lc.get(k)!r}")
    for needle, why in (("n_train = int(len(records) * 0.9)", "90/10 split"), ("records[:n_train]", "train = first part"), ("records[n_train:]", "eval = last part"),
                        ("tokenizer.pad_token = tokenizer.eos_token", "pad = eos"), ('tokenizer.padding_side = "right"', "right padding"),
                        ('"<|start_of_role|>assistant<|end_of_role|>"', "response template"), ("torch_dtype=torch.bfloat16", "bf16 weights"),
                        ('device_map="auto"', "device map"), ("truncation=True", "truncation"), ("apply_chat_template", "chat template"),
                        ("labels[:last_match] = [-100] * last_match", "mask up to and including the last template"), ("trainer.save_model(args.output_dir)", "final adapter save"),
                        ("get_peft_model(model, lora_config)", "fresh LoRA, no adapter loaded"), ("trainer.train()", "plain train(), no resume")):
        if needle not in src:
            probs.append(f"expected code not found ({why}): {needle}")
    for forbidden in ("shuffle", "random.", "manual_seed", "set_seed", "resume_from_checkpoint", "PeftModel", "from_pretrained(args.output_dir", "quantization", "load_in_4bit", "load_in_8bit", "gradient_checkpointing"):
        if forbidden in src:
            probs.append(f"unexpected construct in the original script: {forbidden}")
    return probs


# ------------------------------------------------------------------ the R0 data file
def row_problems(lines):
    """lines: raw JSONL lines (bytes) of the original-converter output."""
    probs = []
    if len(lines) != SOURCE_ROWS:
        return [f"expected {SOURCE_ROWS} rows, found {len(lines)}"]
    tasks = []
    for i, l in enumerate(lines):
        try:
            r = json.loads(l)
        except ValueError:
            return [f"row {i} is not JSON"]
        if sorted(r) != ["messages", "task_type"]:
            probs.append(f"row {i} keys {sorted(r)}")
        tasks.append(r.get("task_type"))
    expected = [t for t, n in TASK_BLOCKS for _ in range(n)]
    if tasks != expected:
        probs.append("task order is not create x1000, fix x1000, modify x1000")
    if int(len(lines) * 0.9) != N_TRAIN:
        probs.append("the original 90/10 split would not give 2700 train rows")
    elif set(tasks[N_TRAIN:]) != {"modify"} or len(tasks[N_TRAIN:]) != N_EVAL:
        probs.append("the last 300 rows (original validation set) are not all `modify`")
    return probs


def input_problems(data_path, manifest):
    probs = []
    if not os.path.isfile(data_path):
        return [f"missing {data_path}"]
    if P.sha256_file(data_path) != SOURCE_SHA256 or manifest.get("data_sha256") != SOURCE_SHA256:
        probs.append("R0 data file sha256 is not the original-converter render of the original 3K")
    probs += row_problems(P._lines(data_path))
    for k, v in (("n_train", N_TRAIN), ("n_eval", N_EVAL), ("epochs", EPOCHS), ("total_steps", TOTAL_STEPS)):
        if manifest.get(k) != v:
            probs.append(f"manifest {k}: expected {v}, found {manifest.get(k)}")
    if manifest.get("ab_split_used") is not False or manifest.get("new_4k_rows_used") is not False or manifest.get("test_rows_used") is not False:
        probs.append("manifest does not state that A/B split, new 4K rows and Test rows are unused")
    return probs


# ------------------------------------------------------------------ predicting where the loss correction can trigger (exact, from token counts + sampler order)
def check_orders(orders, n):
    for o in orders:
        if sorted(o) != list(range(n)):
            raise P.SmokeError("a sampler order is not a permutation of the training rows")


def predict_events(train_retained, orders, eval_retained):
    """train_retained[i] = supervised tokens of train row i (after truncation); orders[e] = row order the sampler yields in epoch e."""
    check_orders(orders, len(train_retained))
    per_epoch, zero_windows = [], []
    c = {"train_zero_count_substitutions": 0, "train_microbatches_without_targets": 0, "eval_batches_total": 0, "eval_batches_without_targets": 0}
    for e, order in enumerate(orders):
        mb = [sum(train_retained[i] for i in order[j:j + P.PER_DEVICE_BS]) for j in range(0, len(order), P.PER_DEVICE_BS)]
        wins = [mb[k:k + P.GRAD_ACC] for k in range(0, len(mb), P.GRAD_ACC)]
        ws = [sum(w) for w in wins]
        for wi, (w, s) in enumerate(zip(wins, ws)):
            if s == 0:
                zero_windows.append([e, wi])
                c["train_zero_count_substitutions"] += len(w)
        c["train_microbatches_without_targets"] += sum(1 for v in mb if v == 0)
        per_epoch.append({"microbatch_supervised": mb, "window_supervised": ws})
    eb = [sum(eval_retained[i:i + 8]) for i in range(0, len(eval_retained), 8)]   # eval is sequential, batch 8 (TrainingArguments default)
    c["eval_batches_total"] = len(eb) * len(orders)
    c["eval_batches_without_targets"] = sum(1 for v in eb if v == 0) * len(orders)
    return {"per_epoch": per_epoch, "zero_windows": zero_windows, "eval_batch_supervised": eb, "counters": c,
            "optimizer_steps": sum(len(p["window_supervised"]) for p in per_epoch),
            "train_supervised_per_epoch": sum(train_retained), "eval_supervised": sum(eval_retained),
            "rows_per_epoch": len(train_retained), "corrected_protocol_can_trigger": bool(zero_windows or c["eval_batches_without_targets"])}


def class_problems(table, token_stats_original_3k):
    """table: per-row dicts {index, class, retained} for all 3000 rows. Compared with the committed analysis of the original 3K."""
    from collections import Counter
    probs = []
    got = Counter(r["class"] for r in table)
    for k, v in TOKEN_STATS_ORIGINAL_3K.items():
        if got.get(k) != v:
            probs.append(f"class {k}: expected {v}, found {got.get(k)}")
    if set(got) - set(TOKEN_STATS_ORIGINAL_3K):
        probs.append(f"unexpected classes {sorted(set(got) - set(TOKEN_STATS_ORIGINAL_3K))}")
    want = token_stats_original_3k.get("supervised_tokens_retained")
    if want is not None and sum(r["retained"] for r in table) != want:
        probs.append(f"supervised tokens retained: expected {want}, found {sum(r['retained'] for r in table)}")
    return probs


# ------------------------------------------------------------------ wrapper integration
def r0_wrapper_argv(snapshot_dir, data_path, output_dir, report_json):
    """ONLY data path, output dir and model path are passed to the original train_lora.py: every hyperparameter is the original default.
    No --init-seed: the original leaves LoRA initialisation unseeded."""
    return ["--protocol", "corrected", "--trainer-class", "r0_trainer:R0Trainer", "--report-json", report_json,
            "--", "--data_path", data_path, "--output_dir", output_dir, "--model_name", snapshot_dir]


# ------------------------------------------------------------------ post-run verification
def _finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def check2(name, ok, detail="", essential=True):
    c = P.check(name, ok, detail)
    c["essential"] = essential
    return c


def verify_r0_run(prediction, o):
    """o: observations from run_r0.py. Essential checks decide success; non-essential ones are reported as warnings (they cannot change the training result)."""
    mbs, steps, ev = o.get("train_microbatches", []), o.get("steps", []), o.get("eval_microbatches", [])
    c = []
    c.append(check2("optimizer steps == 507 == global_step", len(steps) == TOTAL_STEPS == o.get("global_step") == prediction["optimizer_steps"], f"{len(steps)} / {o.get('global_step')}"))
    c.append(check2("train micro-batches == 3 x 1350", len(mbs) == EPOCHS * MICROBATCHES_PER_EPOCH, f"{len(mbs)}"))
    rows_per_epoch = [sum(m["rows"] for m in mbs[e * MICROBATCHES_PER_EPOCH:(e + 1) * MICROBATCHES_PER_EPOCH]) for e in range(EPOCHS)]
    c.append(check2("every epoch sees exactly the 2700 training rows (nothing skipped or filtered)", rows_per_epoch == [N_TRAIN] * EPOCHS, f"{rows_per_epoch}"))
    sup = [sum(m["shifted"] for m in mbs[e * MICROBATCHES_PER_EPOCH:(e + 1) * MICROBATCHES_PER_EPOCH]) for e in range(EPOCHS)]
    c.append(check2("supervised tokens per epoch equal the independently tokenized total (data, masking, truncation identity)", sup == [prediction["train_supervised_per_epoch"]] * EPOCHS, f"{sup} vs {prediction['train_supervised_per_epoch']}"))
    c.append(check2("all training losses finite", bool(mbs) and all(_finite(m.get("loss")) for m in mbs), ""))
    c.append(check2("all gradients finite", len(steps) == TOTAL_STEPS and all(s.get("grad_finite") is True and _finite(s.get("grad_norm")) for s in steps), ""))
    c.append(check2("LoRA weights finite after every step", len(steps) == TOTAL_STEPS and all(s.get("weights_finite") is True for s in steps), ""))
    sizes = o.get("dataset_sizes", {})
    c.append(check2("trainer datasets: 2700 train / 300 eval (original split)", sizes == {"train": N_TRAIN, "eval": N_EVAL}, f"{sizes}"))
    c.append(check2("trainable / total parameters equal the June log", (o.get("trainable_params"), o.get("all_params")) == (TRAINABLE_PARAMS, ALL_PARAMS), f"{o.get('trainable_params')} / {o.get('all_params')}"))
    pa = P.args_problems(o.get("training_args", {}), R0_EXPECTED_ARGS)
    c.append(check2("TrainingArguments equal the original (epochs 3)", not pa, "; ".join(pa)))
    rt = o.get("training_args", {})
    rp = [f"{k}: expected {v}, found {rt.get(k)}" for k, v in RUNTIME_DEFAULTS.items() if rt.get(k) != v]
    if rt.get("optim") not in OPTIM_ACCEPTED:
        rp.append(f"optim {rt.get('optim')!r} not in {OPTIM_ACCEPTED}")
    c.append(check2("optimizer family AdamW, no weight decay, clip 1.0, betas (0.9, 0.999)", not rp, "; ".join(rp)))
    of = o.get("optimizer_facts") or {}
    op = []
    if of.get("class") != OPTIMIZER_CLASS:
        op.append(f"class {of.get('class')!r}")
    if of.get("fused") not in (False, None):
        op.append(f"fused={of.get('fused')!r}")
    # the EFFECTIVE weight decay is the per-group value; optimizer.defaults["weight_decay"] is torch's constructor default (0.01) and is only recorded
    if of.get("param_group_weight_decays") != [0.0] or of.get("numel_by_effective_weight_decay") != {"0.0": of.get("trainable_numel_in_optimizer")}:
        op.append(f"effective weight decay: groups {of.get('param_group_weight_decays')!r}, numel by weight decay {of.get('numel_by_effective_weight_decay')!r}")
    if not of.get("trainable_numel_in_optimizer"):
        op.append("no trainable parameters in the optimizer")
    if of.get("betas") != [0.9, 0.999] or of.get("eps") != 1e-8 or of.get("amsgrad") not in (False, None):
        op.append(f"betas/eps/amsgrad {of.get('betas')!r}/{of.get('eps')!r}/{of.get('amsgrad')!r}")
    if of.get("lr") != P.EXPECTED_ARGS["learning_rate"]:
        op.append(f"lr {of.get('lr')!r}")
    c.append(check2("effective optimizer object is the original non-fused torch AdamW (read from the instantiated optimizer)", not op, "; ".join(op) or "missing optimizer_facts"))
    lp = P.lora_problems(o.get("lora_config", {}))
    c.append(check2("LoRA configuration equals the original", not lp, "; ".join(lp)))
    c.append(check2("single GPU, no offload", set(o.get("param_devices", [])) == {"cuda:0"} and set(o.get("hf_device_map_values", [0])) <= {0, "cuda:0"}, f"{o.get('param_devices')}"))
    em = o.get("eval_metrics_history", [])
    c.append(check2("3 evaluations, all eval_loss finite", len(em) == EPOCHS and all(_finite(m.get("eval_loss")) for m in em), f"{[m.get('eval_loss') for m in em]}"))
    esup = [sum(e["shifted"] for e in ev[i * len(prediction["eval_batch_supervised"]):(i + 1) * len(prediction["eval_batch_supervised"])]) for i in range(EPOCHS)]
    c.append(check2("supervised tokens in each evaluation equal the independently tokenized total", esup == [prediction["eval_supervised"]] * EPOCHS, f"{esup} vs {prediction['eval_supervised']}"))
    c.append(check2("best checkpoint recorded and final adapter files saved", bool(o.get("best_model_checkpoint")) and {"adapter_config.json", "adapter_model.safetensors"} <= set(o.get("adapter_files", [])), f"{o.get('best_model_checkpoint')}"))
    c.append(check2("peak GPU memory recorded", _finite(o.get("peak_allocated_bytes")) and o["peak_allocated_bytes"] > 0, ""))
    # sampler prediction: informational, the training itself is valid either way
    got = [m["shifted"] for m in mbs]
    want = [v for p in prediction["per_epoch"] for v in p["microbatch_supervised"]]
    c.append(check2("observed micro-batch order equals the predicted sampler order (3 epochs)", got == want, "see observations", essential=False))
    c.append(check2("zero-target counters equal the prediction", o.get("zero_stats") == prediction["counters"], f"observed {o.get('zero_stats')} predicted {prediction['counters']}", essential=False))
    return c


def r0_final_status(phase_results, checks):
    codes = {"preflight": ("FAILED_PREFLIGHT", 2), "training": ("FAILED_TRAINING", 3), "verification": ("FAILED_VERIFICATION", 4)}
    for phase, err in phase_results.items():
        if err:
            return codes[phase]
    if any(not c["ok"] and c.get("essential", True) for c in checks):
        return codes["verification"]
    return ("COMPLETED_WITH_WARNINGS", 0) if any(not c["ok"] for c in checks) else ("COMPLETED", 0)
