"""Effective-optimizer regression test for R0Trainer against the REAL transformers Trainer (CPU, tiny random Granite + the original LoRA config, no data, no weights).
Needs torch + transformers + peft; NOT runnable in the local VM: every test is SKIPPED with "NOT VERIFIED", never reported as passed. Run on BGU (CPU is enough):
    HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1 python -W error::ResourceWarning -m unittest -v controlled_experiment.tests.test_r0_trainer_torch
The fixture is the production model interface: PeftModel(GraniteForCausalLM) accepts loss kwargs (sum / num_items_in_batch path), which ZeroSafeMixin requires.
A plain nn.Module does not, and ZeroSafeMixin correctly refuses it (tested below, the requirement is never bypassed).
The tests check the INSTANTIATED torch optimizer object, not the argument, and fail if the optimizer was never constructed."""
import os, sys, tempfile, unittest
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
try:
    import torch
    from transformers import GraniteConfig, GraniteForCausalLM, Trainer, TrainingArguments, set_seed
    from transformers.pytorch_utils import is_torch_greater_or_equal_than_2_8
    from peft import LoraConfig, TaskType, get_peft_model
    HAVE, WHY = True, ""
except ImportError as e:  # pragma: no cover
    HAVE, WHY = False, str(e)

LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])


def tiny_peft_granite():
    set_seed(0)
    cfg = GraniteConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                        max_position_embeddings=64, pad_token_id=0, eos_token_id=1, bos_token_id=2)
    return get_peft_model(GraniteForCausalLM(cfg), LoraConfig(task_type=TaskType.CAUSAL_LM, **LORA))


def train_args(tmp, weight_decay=None):
    # the original script's settings that matter here; `optim` is deliberately NOT set, exactly as in the original
    return TrainingArguments(output_dir=tmp, per_device_train_batch_size=2, gradient_accumulation_steps=8, learning_rate=2e-4, lr_scheduler_type="cosine",
                             num_train_epochs=3, bf16=False, use_cpu=True, report_to="none", remove_unused_columns=False,
                             **({} if weight_decay is None else {"weight_decay": weight_decay}))


@unittest.skipUnless(HAVE, f"NOT VERIFIED: training stack not importable here ({WHY})")
class EffectiveOptimizer(unittest.TestCase):
    def build(self, cls, tmp, model=None, weight_decay=None):
        t = cls(model=model if model is not None else tiny_peft_granite(), args=train_args(tmp, weight_decay))
        t.create_optimizer()
        return t

    def test_library_default_is_what_the_stack_selects_and_r0_overrides_it(self):
        import r0_trainer as RT
        from zero_safe_trainer import ZeroSafeTrainer
        with tempfile.TemporaryDirectory() as tmp:
            plain = self.build(Trainer, tmp)
            # guard against a false positive: both trainers really use the production loss path and really built an optimizer
            self.assertTrue(plain.model_accepts_loss_kwargs)
            self.assertIsNotNone(plain.optimizer)
            want_default = "adamw_torch_fused" if is_torch_greater_or_equal_than_2_8 else "adamw_torch"
            self.assertEqual(plain.args.optim.value, want_default)
            self.assertIs(plain.optimizer.defaults.get("fused"), True if is_torch_greater_or_equal_than_2_8 else None)

            r0 = self.build(RT.R0Trainer, tmp)
            self.assertIsInstance(r0, ZeroSafeTrainer)
            self.assertTrue(r0.model_accepts_loss_kwargs)
            self.assertIsNotNone(r0.optimizer, "optimizer was never constructed")
            self.assertIsNotNone(r0.optimizer_facts, "create_optimizer hook was never reached")
            self.assertEqual(r0.args.optim.value, "adamw_torch")
            f = r0.optimizer_facts
            self.assertEqual(f["class"], "torch.optim.adamw.AdamW")
            self.assertIs(type(r0.optimizer), torch.optim.AdamW)
            self.assertIn(f["fused"], (False, None))
            self.assertEqual((f["lr"], f["betas"], f["eps"], f["amsgrad"]), (2e-4, [0.9, 0.999], 1e-8, False))
            # optimizer.defaults["weight_decay"] is torch's own AdamW constructor default; the Trainer does not pass weight_decay to the constructor
            import inspect
            self.assertEqual(f["defaults_weight_decay"], inspect.signature(torch.optim.AdamW).parameters["weight_decay"].default)
            # EFFECTIVE weight decay = per-group value: 0.0 for every parameter (TrainingArguments.weight_decay default 0.0)
            self.assertEqual(r0.args.weight_decay, 0.0)
            self.assertEqual(f["param_group_weight_decays"], [0.0])
            self.assertEqual(f["numel_by_effective_weight_decay"], {"0.0": f["trainable_numel_in_optimizer"]})
            lora_ab = [p for n, p in r0.model.named_parameters() if p.requires_grad and ("lora_A" in n or "lora_B" in n)]
            self.assertGreater(len(lora_ab), 0)
            wd_of = {id(p): g["weight_decay"] for g in r0.optimizer.param_groups for p in g["params"]}
            self.assertEqual({wd_of[id(p)] for p in lora_ab}, {0.0})
            self.assertNotIn(True, [g.get("fused") for g in r0.optimizer.param_groups])
            # the optimizer holds exactly the LoRA parameters of the original configuration
            held = sum(p.numel() for g in r0.optimizer.param_groups for p in g["params"])
            self.assertEqual(held, sum(p.numel() for p in r0.model.parameters() if p.requires_grad))
            self.assertGreater(held, 0)

    def test_lora_matrices_are_in_the_decay_group_so_zero_comes_from_the_argument_not_an_exclusion(self):
        import r0_trainer as RT
        with tempfile.TemporaryDirectory() as tmp:
            probe = self.build(RT.R0Trainer, tmp, weight_decay=0.01)       # sensitivity probe only; R0 itself never sets weight_decay
            wd_of = {id(p): g["weight_decay"] for g in probe.optimizer.param_groups for p in g["params"]}
            lora = [p for n, p in probe.model.named_parameters() if p.requires_grad and ("lora_A" in n or "lora_B" in n)]
            self.assertGreater(len(lora), 0)
            self.assertEqual({wd_of[id(p)] for p in lora}, {0.01})
            self.assertEqual(probe.args.optim.value, "adamw_torch")

    def test_zero_safe_requirement_is_not_bypassed(self):
        import r0_trainer as RT
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "ZeroSafeMixin requires model_accepts_loss_kwargs=True"):
                RT.R0Trainer(model=torch.nn.Sequential(torch.nn.Linear(4, 4)), args=train_args(tmp))

    def test_r0_trainer_rejects_a_missing_args_object(self):
        import r0_trainer as RT
        with self.assertRaisesRegex(RuntimeError, "needs the TrainingArguments"):
            RT.R0Trainer(model=tiny_peft_granite())


if __name__ == "__main__":
    unittest.main()
