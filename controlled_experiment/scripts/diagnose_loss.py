#!/usr/bin/env python3
"""Isolated loss/gradient diagnostic for fully masked (all labels == -100) examples. CPU only, tiny RANDOM model.

Question answered, for the INSTALLED stack (record the versions in the output): what do transformers' Trainer + PEFT LoRA
do when a micro-batch / a whole gradient-accumulation window / an eval batch has no supervised tokens?

What is the same as original_training/scripts/train_lora.py: the Trainer class and its loss path (we only OBSERVE it),
PEFT LoRA with the same r / alpha / dropout / target modules, the same PaddingCollator (verbatim copy, a test enforces it),
per-device batch 2 x grad-accum 8, eval batch 8, max_grad_norm and optimizer defaults, bf16 off only because this runs on CPU.
Deliberate differences, all outside the loss path (documented in the output): tiny random Granite-style model (no weights are
downloaded), max_steps=1 (one optimizer step per case), constant LR without warmup (so a non-finite or finite update is
visible after a single step), a SequentialSampler so micro-batch composition is exact (the unmodified Trainer's sampler
type is reported separately), fp32.
Nothing is hidden: logging_nan_inf_filter=False, and every number comes from observers on compute_loss / training_step /
pre-optimizer-step, never from the logged loss.

Usage:  python3 diagnose_loss.py --out results.json     (CUDA is disabled by the script)
Needs torch, transformers, peft in the active environment; it does not install anything.
"""
import argparse
import json
import math
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only; must be set before torch is imported
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

PER_DEVICE_BS, GRAD_ACC, EVAL_BS = 2, 8, 8
WINDOW = PER_DEVICE_BS * GRAD_ACC  # 16 rows = one optimizer step
VOCAB = 64


# --- verbatim copy of original_training/scripts/train_lora.py::PaddingCollator (torch is passed in, as the original imports it) ---
class PaddingCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        import torch
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attention_mask),
            "labels": torch.tensor(labels),
        }
# ---------------------------------------------------------------------------------------------------------------------


def make_row(i, supervised):
    """Row of 10 or 12 tokens (exercises padding). Prompt = first 6 tokens (masked); answer = the rest, supervised iff `supervised`."""
    n = 10 if i % 2 == 0 else 12
    ids = [3 + ((i * 7 + k * 5) % (VOCAB - 3)) for k in range(n)]
    labels = [-100] * 6 + ids[6:] if supervised else [-100] * n
    return {"input_ids": ids, "attention_mask": [1] * n, "labels": labels}


def shifted_supervised(rows):
    """Number of supervised targets after the causal shift (position 0 never has a target): what num_items_in_batch should be."""
    return sum(1 for r in rows for x in r["labels"][1:] if x != -100)


def build_train_cases():
    """One optimizer-step window (16 rows = 8 micro-batches of 2, in order) per case."""
    sup = lambda i: make_row(i, True)
    msk = lambda i: make_row(i, False)
    cases = {
        "1_normal": [sup(i) for i in range(WINDOW)],
        "2_mixed_every_microbatch_has_one_masked": [msk(i) if i % 2 == 0 else sup(i) for i in range(WINDOW)],
        "3_one_fully_masked_microbatch_in_valid_window": [msk(0), msk(1)] + [sup(i) for i in range(2, WINDOW)],
        "4_entire_window_zero_valid_targets": [msk(i) for i in range(WINDOW)],
    }
    return cases


def build_eval_cases():
    sup = lambda i: make_row(i, True)
    msk = lambda i: make_row(i, False)
    return {
        "5a_eval_single_fully_masked_batch": [msk(i) for i in range(EVAL_BS)],
        "5b_eval_fully_masked_batch_plus_valid_batch": [msk(i) for i in range(EVAL_BS)] + [sup(i) for i in range(EVAL_BS)],
        "5c_eval_control_mixed_batch": [msk(i) if i % 2 == 0 else sup(i) for i in range(EVAL_BS)],
    }


def finite(x):
    return x is not None and not (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))


def verdict(rec):
    """Mechanical verdict from observations only."""
    loss_ok = all(finite(l) for l in rec["micro_batch_losses"]) and finite(rec.get("training_step_returns_last"))
    grads_ok = rec["grads_finite_before_optimizer_step"]
    params_ok = rec["trainable_params_finite_after_step"]
    return {"all_microbatch_losses_finite": loss_ok, "grads_finite_before_step": grads_ok,
            "params_finite_after_step": params_ok, "optimizer_step_safe": bool(loss_ok and grads_ok and params_ok)}


def run(out_path):
    import torch
    import transformers
    import peft
    from torch.utils.data import SequentialSampler
    from transformers import GraniteConfig, GraniteForCausalLM, Trainer, TrainingArguments, TrainerCallback, set_seed
    from peft import LoraConfig, TaskType, get_peft_model

    report = {"versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
                           "peft": peft.__version__},
              "cuda_visible": torch.cuda.is_available(),
              "deliberate_differences_from_train_lora": [
                  "tiny random Granite-style model (hidden 32, 2 layers, vocab 64); no weights downloaded",
                  "max_steps=1 per training case; constant LR 2e-4, no warmup/cosine (isolates the loss path)",
                  "SequentialSampler in the observing subclass so micro-batch composition is exact",
                  "fp32 on CPU instead of bf16 (the loss upcasts logits to float32 either way)",
                  "save/eval strategies off in training cases; eval cases call trainer.evaluate() directly"],
              "cases": {}}

    def new_model():
        set_seed(0)
        cfg = GraniteConfig(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                            num_key_value_heads=2, max_position_embeddings=64, pad_token_id=0, eos_token_id=1, bos_token_id=2)
        model = GraniteForCausalLM(cfg)
        lora = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                          lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM)
        return get_peft_model(model, lora)

    class Observer(TrainerCallback):
        def __init__(self):
            self.grads_finite, self.pre_steps, self.post_steps = None, 0, 0

        def on_pre_optimizer_step(self, args, state, control, model=None, **kw):
            self.pre_steps += 1
            self.grads_finite = None if model is None else all(
                bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.requires_grad and p.grad is not None)

        def on_optimizer_step(self, args, state, control, **kw):
            self.post_steps += 1

    class ObservingTrainer(Trainer):
        """Observes compute_loss / training_step; does not alter the loss. Only the sampler is replaced (sequential)."""
        obs = None

        def _get_train_sampler(self, *a, **k):
            return SequentialSampler(self.train_dataset)

        def compute_loss(self, model, inputs, *a, **k):
            nib = k.get("num_items_in_batch", a[1] if len(a) > 1 else None)
            labels = inputs["labels"]
            out = super().compute_loss(model, inputs, *a, **k)
            loss = out[0] if isinstance(out, tuple) else out
            self.obs["micro_batch_losses"].append(float(loss.detach().float()))
            self.obs["num_items_in_batch_seen"].append(None if nib is None else (int(nib) if not hasattr(nib, "item") else int(nib.item())))
            self.obs["micro_batch_shifted_supervised"].append(int((labels[:, 1:] != -100).sum()))
            return out

        def training_step(self, *a, **k):
            res = super().training_step(*a, **k)
            self.obs["training_step_returns"].append(float(res.detach().float()))
            return res

    def trainer_for(model, train_rows, eval_rows, seed_obs):
        args = TrainingArguments(
            output_dir=os.path.join(os.environ.get("TMPDIR", "/tmp"), "diag_loss_unused"), per_device_train_batch_size=PER_DEVICE_BS,
            per_device_eval_batch_size=EVAL_BS, gradient_accumulation_steps=GRAD_ACC, learning_rate=2e-4, lr_scheduler_type="constant",
            max_steps=1, bf16=False, use_cpu=True, logging_steps=1, logging_nan_inf_filter=False, eval_strategy="no", save_strategy="no",
            report_to="none", remove_unused_columns=False, dataloader_num_workers=0)
        t = ObservingTrainer(model=model, args=args, train_dataset=train_rows, eval_dataset=eval_rows, data_collator=PaddingCollator(0))
        t.obs = seed_obs
        return t

    for name, rows in build_train_cases().items():
        obs = {"micro_batch_losses": [], "num_items_in_batch_seen": [], "micro_batch_shifted_supervised": [], "training_step_returns": []}
        model = new_model()
        before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        t = trainer_for(model, rows, None, obs)
        cb = Observer()
        t.add_callback(cb)
        err = None
        try:
            t.train()
        except Exception as e:  # report, do not hide
            err = repr(e)
        changed = max((float((p.detach() - before[n]).abs().max()) for n, p in model.named_parameters() if p.requires_grad), default=0.0)
        rec = {"window_rows": len(rows), "expected_num_items_in_batch_shifted": shifted_supervised(rows),
               "model_accepts_loss_kwargs": getattr(t, "model_accepts_loss_kwargs", "attribute-missing"),
               "train_sampler_in_this_diagnostic": "SequentialSampler (observing subclass)",
               "num_items_in_batch_seen": obs["num_items_in_batch_seen"], "micro_batch_losses": obs["micro_batch_losses"],
               "micro_batch_shifted_supervised": obs["micro_batch_shifted_supervised"],
               "training_step_returns_last": obs["training_step_returns"][-1] if obs["training_step_returns"] else None,
               "optimizer_steps_observed": cb.post_steps, "grads_finite_before_optimizer_step": cb.grads_finite,
               "trainable_params_finite_after_step": all(bool(torch.isfinite(p).all()) for p in model.parameters() if p.requires_grad),
               "max_abs_param_change": changed, "exception": err}
        rec["verdict"] = verdict(rec)
        report["cases"][name] = rec

    for name, rows in build_eval_cases().items():
        obs = {"micro_batch_losses": [], "num_items_in_batch_seen": [], "micro_batch_shifted_supervised": [], "training_step_returns": []}
        model = new_model()
        t = trainer_for(model, rows[:PER_DEVICE_BS], rows, obs)
        err, metrics = None, {}
        try:
            metrics = t.evaluate()
        except Exception as e:
            err = repr(e)
        ev = metrics.get("eval_loss")
        report["cases"][name] = {"eval_rows": len(rows), "model_accepts_loss_kwargs": getattr(t, "model_accepts_loss_kwargs", "attribute-missing"),
                                 "num_items_in_batch_seen": obs["num_items_in_batch_seen"], "micro_batch_losses": obs["micro_batch_losses"],
                                 "micro_batch_shifted_supervised": obs["micro_batch_shifted_supervised"],
                                 "eval_loss": ev, "eval_loss_finite": finite(ev), "exception": err}

    # sampler of the UNMODIFIED Trainer (what the real run uses)
    try:
        model = new_model()
        args = TrainingArguments(output_dir=os.path.join(os.environ.get("TMPDIR", "/tmp"), "diag_loss_unused"), per_device_train_batch_size=PER_DEVICE_BS,
                                 use_cpu=True, report_to="none", remove_unused_columns=False)
        plain = Trainer(model=model, args=args, train_dataset=build_train_cases()["1_normal"], data_collator=PaddingCollator(0))
        report["unmodified_trainer_train_sampler"] = type(plain._get_train_sampler()).__name__
    except Exception as e:
        report["unmodified_trainer_train_sampler"] = f"could not determine: {e!r}"

    text = json.dumps(report, indent=2, sort_keys=True)
    with open(out_path, "x") as f:
        f.write(text + "\n")
    print("versions:", report["versions"], "| unmodified Trainer train sampler:", report["unmodified_trainer_train_sampler"])
    print(f'{"case":<52}{"accepts_kwargs":>15}{"num_items(seen)":>22}{"loss finite":>12}{"grads ok":>9}{"step safe":>10}{"eval finite":>12}')
    for name, r in report["cases"].items():
        if "verdict" in r:
            v = r["verdict"]
            seen = sorted(set(r["num_items_in_batch_seen"])) if r["num_items_in_batch_seen"] else r["num_items_in_batch_seen"]
            print(f'{name:<52}{str(r["model_accepts_loss_kwargs"]):>15}{str(seen)[:20]:>22}{str(v["all_microbatch_losses_finite"]):>12}'
                  f'{str(v["grads_finite_before_step"]):>9}{str(v["optimizer_step_safe"]):>10}{"-":>12}  (expected items {r["expected_num_items_in_batch_shifted"]})')
        else:
            print(f'{name:<52}{str(r["model_accepts_loss_kwargs"]):>15}{str(r["num_items_in_batch_seen"])[:20]:>22}{"-":>12}{"-":>9}{"-":>10}{str(r["eval_loss_finite"]):>12}')
    print("report:", out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="JSON report path (never overwritten)")
    a = ap.parse_args()
    try:
        import torch, transformers, peft  # noqa: F401
    except ImportError as e:
        raise SystemExit(f"required dependency missing: {e}. This script installs nothing; run it in the training environment.")
    run(a.out)


if __name__ == "__main__":
    main()
