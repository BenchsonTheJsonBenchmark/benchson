"""Regression tests for ZeroSafeTrainer against the REAL transformers Trainer + PEFT LoRA on a tiny random Granite-style model (CPU).
Needs the training stack (torch, transformers, peft); NOT runnable in the local VM. Without it every test is SKIPPED with the
message "NOT VERIFIED", never reported as passed. Run on BGU (CPU is enough, CUDA is disabled):
    python -W error::ResourceWarning -m unittest -v controlled_experiment.tests.test_zero_safe_trainer_torch
Written against the transformers 5.9.0 / peft 0.19.1 source; unexecuted until run on BGU."""
import os, sys, tempfile, unittest
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
try:
    import torch
    import transformers
    import peft
    HAVE, WHY = True, ""
except ImportError as e:  # pragma: no cover
    HAVE, WHY = False, str(e)

if HAVE:
    import torch.nn.functional as F
    from torch.utils.data import SequentialSampler
    from transformers import GraniteConfig, GraniteForCausalLM, Trainer, TrainerCallback, TrainingArguments, set_seed
    from peft import LoraConfig, TaskType, get_peft_model
    import diagnose_loss as D
    from zero_safe_trainer import ZeroSafeTrainer

    class Seq:
        def _get_train_sampler(self, *a, **k):
            return SequentialSampler(self.train_dataset)

    class Rec:
        """Outermost observer: records what Trainer hands to compute_loss and what comes back. Changes nothing."""
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            out = super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
            loss = out[0] if isinstance(out, tuple) else out
            if model.training:
                self.rec_losses.append(float(loss.detach().float()))
                self.rec_nibs.append(None if num_items_in_batch is None else int(num_items_in_batch))
            return out

    class PlainT(Rec, Seq, Trainer):
        pass

    class SafeT(Rec, Seq, ZeroSafeTrainer):
        pass

    class Obs(TrainerCallback):
        def __init__(self):
            self.grad_finite, self.grad_max, self.n_grads, self.snaps = [], [], [], []

        def on_pre_optimizer_step(self, args, state, control, model=None, **kw):
            g = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            self.n_grads.append(len(g))
            self.grad_finite.append(all(bool(torch.isfinite(x).all()) for x in g))
            self.grad_max.append(max((float(x.abs().max()) for x in g if bool(torch.isfinite(x).all())), default=0.0))

        def on_optimizer_step(self, args, state, control, model=None, **kw):
            self.snaps.append([p.detach().clone() for p in model.parameters() if p.requires_grad])

    def tiny_model(dropout=0.05):
        set_seed(0)
        cfg = GraniteConfig(vocab_size=D.VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                            num_key_value_heads=2, max_position_embeddings=64, pad_token_id=0, eos_token_id=1, bos_token_id=2)
        lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=dropout, bias="none", task_type=TaskType.CAUSAL_LM,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        return get_peft_model(GraniteForCausalLM(cfg), lora)

    def targs(tmp, max_steps):
        return TrainingArguments(output_dir=tmp, per_device_train_batch_size=D.PER_DEVICE_BS, per_device_eval_batch_size=D.EVAL_BS,
                                 gradient_accumulation_steps=D.GRAD_ACC, learning_rate=2e-4, lr_scheduler_type="constant", max_steps=max_steps,
                                 bf16=False, use_cpu=True, logging_steps=1, logging_nan_inf_filter=False, eval_strategy="no",
                                 save_strategy="no", report_to="none", remove_unused_columns=False, dataloader_num_workers=0)

    def train(cls, rows, steps, dropout=0.05):
        model = tiny_model(dropout)
        init = [p.detach().clone() for p in model.parameters() if p.requires_grad]
        with tempfile.TemporaryDirectory() as tmp:
            t = cls(model=model, args=targs(tmp, steps), train_dataset=rows, data_collator=D.PaddingCollator(0))
            t.rec_losses, t.rec_nibs = [], []
            obs = Obs()
            t.add_callback(obs)
            t.train()
        final = [p.detach().clone() for p in model.parameters() if p.requires_grad]
        return {"t": t, "model": model, "init": init, "final": final, "obs": obs, "losses": t.rec_losses, "nibs": t.rec_nibs}

    def evaluate(cls, eval_rows):
        model = tiny_model()
        with tempfile.TemporaryDirectory() as tmp:
            t = cls(model=model, args=targs(tmp, 1), train_dataset=eval_rows[:2], eval_dataset=eval_rows, data_collator=D.PaddingCollator(0))
            t.rec_losses, t.rec_nibs = [], []
            return t, t.evaluate()

    def same(a, b):
        return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))

    def finite_all(ps):
        return all(bool(torch.isfinite(p).all()) for p in ps)


@unittest.skipUnless(HAVE, f"NOT VERIFIED: training stack unavailable ({WHY}); run on BGU")
class T(unittest.TestCase):
    def window(self, name):
        return D.build_train_cases()[name]

    # ---- valid windows: bit-identical to the unmodified Trainer (loss, normalization, gradients, resulting weights) ----
    def test_valid_cases_bitwise_equal_to_plain_trainer(self):
        for name in ("1_normal", "2_mixed_every_microbatch_has_one_masked", "3_one_fully_masked_microbatch_in_valid_window"):
            with self.subTest(case=name):
                rows = self.window(name)
                a, b = train(PlainT, rows, 1), train(SafeT, rows, 1)
                self.assertTrue(all(map(lambda x: x == x and abs(x) != float("inf"), a["losses"])))
                self.assertEqual(a["losses"], b["losses"])
                self.assertEqual(a["nibs"], b["nibs"])
                self.assertEqual(a["nibs"], [D.shifted_supervised(rows)] * 8)       # window count == shifted count here
                self.assertTrue(same(a["final"], b["final"]))
                self.assertTrue(b["obs"].grad_finite[0] and finite_all(b["final"]))
                self.assertEqual(b["t"].zero_target_stats["train_zero_count_substitutions"], 0)

    def test_fully_masked_microbatch_counted_but_not_substituted(self):
        b = train(SafeT, self.window("3_one_fully_masked_microbatch_in_valid_window"), 1)
        self.assertEqual(b["losses"][0], 0.0)
        self.assertEqual(b["t"].zero_target_stats["train_microbatches_without_targets"], 1)
        self.assertEqual(b["t"].zero_target_stats["train_zero_count_substitutions"], 0)

    # ---- independent check that the loss and accumulation normalization were not replaced ----
    def test_loss_matches_independent_cross_entropy_and_accumulation(self):
        rows = self.window("3_one_fully_masked_microbatch_in_valid_window")
        model = tiny_model(dropout=0.0)
        col, n_items, ce = D.PaddingCollator(0), D.shifted_supervised(rows), []
        with torch.no_grad():
            model.train()
            for i in range(0, len(rows), D.PER_DEVICE_BS):
                bt = col(rows[i:i + D.PER_DEVICE_BS])
                logits = model(input_ids=bt["input_ids"], attention_mask=bt["attention_mask"]).logits.float()
                ce.append(float(F.cross_entropy(logits[:, :-1].reshape(-1, D.VOCAB), bt["labels"][:, 1:].reshape(-1), ignore_index=-100, reduction="sum")))
        b = train(SafeT, rows, 1, dropout=0.0)
        for got, want in zip(b["losses"], [c / n_items for c in ce]):
            self.assertAlmostEqual(got, want, places=6)
        self.assertAlmostEqual(sum(b["losses"]), sum(ce) / n_items, places=6)   # sum over micro-batches == window token mean

    # ---- the previously failing cases ----
    def test_plain_trainer_still_reproduces_the_nan(self):   # documents the strict historical behaviour on this stack
        a = train(PlainT, self.window("4_entire_window_zero_valid_targets"), 1)
        self.assertFalse(all(l == l and abs(l) != float("inf") for l in a["losses"]), "NaN not reproduced; stack behaves differently")
        # Gradient finiteness is deliberately NOT asserted non-finite: BGU (torch 2.9.1, transformers 5.9.0) showed the plain Trainer
        # reports a finite, zero grad_norm for this window even though the loss is NaN (cross_entropy backward zeroes ignored positions
        # before the inf upstream gradient from 1/0 can reach them). The corrected claim is "NaN loss, gradient not NaN-poisoned here".

    def test_plain_trainer_zero_window_gradient_is_observed_finite_zero(self):   # pins the OBSERVED behaviour, labelled as stack-specific
        a = train(PlainT, self.window("4_entire_window_zero_valid_targets"), 1)
        self.assertTrue(a["obs"].grad_finite[0], "observed on BGU: finite gradient; stack behaviour changed if this fails")
        self.assertEqual(a["obs"].grad_max[0], 0.0)

    def test_zero_window_is_finite_zero_gradient_and_no_weight_change(self):
        b = train(SafeT, self.window("4_entire_window_zero_valid_targets"), 1)
        self.assertEqual(b["nibs"], [0] * 8)                                   # Trainer really handed 0 (original count preserved in the record)
        self.assertEqual(b["losses"], [0.0] * 8)
        self.assertTrue(b["obs"].grad_finite[0])
        self.assertEqual(b["obs"].grad_max[0], 0.0)
        self.assertTrue(same(b["init"], b["final"]))                           # fresh optimizer + zero gradient: weights unchanged, not NaN
        self.assertEqual(b["t"].state.global_step, 1)                          # the step still happened (schedule/step count not altered)
        self.assertEqual(b["t"].zero_target_stats["train_zero_count_substitutions"], 8)

    def test_valid_zero_valid_updates_stay_finite_and_resume(self):
        rows = self.window("1_normal") + self.window("4_entire_window_zero_valid_targets") + self.window("2_mixed_every_microbatch_has_one_masked")
        b = train(SafeT, rows, 3)
        o = b["obs"]
        self.assertEqual(b["t"].state.global_step, 3)
        self.assertEqual(o.grad_finite, [True, True, True])
        self.assertEqual(o.grad_max[1], 0.0)                                    # zero-target window contributes exactly zero gradient
        self.assertTrue(all(finite_all(s) for s in o.snaps))
        self.assertTrue(all(l == l and abs(l) != float("inf") for l in b["losses"]))
        step1_only = train(PlainT, self.window("1_normal"), 1)
        self.assertTrue(same(o.snaps[0], step1_only["final"]))                  # step 1 identical to the unmodified Trainer
        self.assertFalse(same(o.snaps[1], o.snaps[2]))                          # training resumes after the zero window
        self.assertFalse(same(o.snaps[0], o.snaps[1]))                          # Adam momentum alone moves weights (documented, not a skipped step)

    # ---- evaluation aggregation ----
    def test_eval_5a_single_fully_masked_batch_is_an_explicit_error_not_nan(self):
        rows = D.build_eval_cases()["5a_eval_single_fully_masked_batch"]
        _, m = evaluate(PlainT, rows)
        self.assertFalse(m["eval_loss"] == m["eval_loss"] and abs(m["eval_loss"]) != float("inf"))
        with self.assertRaises(RuntimeError):
            evaluate(SafeT, rows)

    def test_eval_5b_masked_batch_plus_valid_batch_equals_valid_batch_alone(self):
        rows = D.build_eval_cases()["5b_eval_fully_masked_batch_plus_valid_batch"]
        _, plain = evaluate(PlainT, rows)
        self.assertFalse(plain["eval_loss"] == plain["eval_loss"] and abs(plain["eval_loss"]) != float("inf"))
        t, safe = evaluate(SafeT, rows)
        _, alone = evaluate(PlainT, rows[D.EVAL_BS:])
        self.assertTrue(safe["eval_loss"] == safe["eval_loss"] and abs(safe["eval_loss"]) != float("inf"))
        self.assertAlmostEqual(safe["eval_loss"], alone["eval_loss"], places=7)
        self.assertEqual(safe["eval_batches_without_targets"], 1)
        self.assertEqual((t.zero_target_stats["eval_batches_total"], t.zero_target_stats["eval_batches_without_targets"]), (2, 1))

    def test_eval_5c_control_is_exactly_the_original_metric(self):
        rows = D.build_eval_cases()["5c_eval_control_mixed_batch"]
        _, plain = evaluate(PlainT, rows)
        t, safe = evaluate(SafeT, rows)
        self.assertEqual(plain["eval_loss"], safe["eval_loss"])
        self.assertNotIn("eval_batches_without_targets", safe)
        self.assertEqual(t.zero_target_stats["eval_batches_without_targets"], 0)

    def test_eval_valid_only_dataset_is_exactly_the_original_metric(self):
        rows = [D.make_row(i, True) for i in range(16)]
        self.assertEqual(evaluate(PlainT, rows)[1]["eval_loss"], evaluate(SafeT, rows)[1]["eval_loss"])


if __name__ == "__main__":
    unittest.main()
