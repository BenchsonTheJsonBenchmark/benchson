"""R2SmokeTrainer = R0Trainer (SmokeTrainer observers + ZeroSafeTrainer correction + adamw_torch) + read-only aLoRA observers. Needs torch + transformers + peft (BGU). Used only by run_r2_smoke.py
(--trainer-class r2_smoke_trainer:R2SmokeTrainer through the unmodified run_train_lora.py).

It changes no number. It only READS: for every real forward pass of the Trainer it records what PEFT's aLoRA variant received (the offsets, how many adapted modules ran it), the input ids and the first
supervised position of every row; at train begin/end it copies the LoRA tensors to the CPU to measure that they changed. Nothing is filtered, skipped or clamped.

This module also holds the two process-wide shims the smoke needs, both installed explicitly by run_r2_smoke.py before training and both recorded:
  * install_lora_config_patch(): the original train_lora.py builds `peft.LoraConfig(...)` with the plain LoRA recipe. The shim checks that those keywords are EXACTLY the recorded original recipe
    and then adds the single keyword alora_invocation_tokens=[100264, 78191, 100265]. Any other keyword or value makes it raise (fail closed). The original script is not edited.
  * install_recorder(): wraps `peft.tuners.lora.variants.ALoraLinearVariant.forward` with a pass-through that records (module, batch, length, offsets) and, for chosen modules, the per-position change
    the adapter made to the module output. The wrapper calls the original function with the same arguments and returns its result unchanged.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402
from transformers import TrainerCallback  # noqa: E402

import r2_smoke as S  # noqa: E402
from r0_trainer import R0Trainer  # noqa: E402


class Recorder:
    def __init__(self):
        self.active = True
        self.calls = []              # (module id, batch, length, offsets list or None)
        self.delta_ids = set()       # modules whose per-position adapter delta is captured (diagnostics only)
        self.delta = {}

    def reset(self):
        self.calls = []
        self.delta = {}


RECORDER = Recorder()
INJECTION = {"seen": None, "injected": False}


def install_recorder():
    from peft.tuners.lora.variants import ALoraLinearVariant
    if getattr(ALoraLinearVariant, "_r2_wrapped", False):
        return
    orig = ALoraLinearVariant.forward

    def wrapped(module, active_adapter, x, result, **kwargs):
        if RECORDER.active:
            offs = kwargs.get("alora_offsets")
            RECORDER.calls.append((id(module), int(result.shape[0]), int(result.shape[1]) if result.dim() == 3 else 1, None if offs is None else list(offs)))
            if id(module) in RECORDER.delta_ids:
                before = result.detach().clone()
                out = orig(module, active_adapter, x, result, **kwargs)
                RECORDER.delta[id(module)] = (out.detach().float() - before.float()).norm(dim=-1).cpu()      # [B, T]
                return out
        return orig(module, active_adapter, x, result, **kwargs)

    ALoraLinearVariant.forward = staticmethod(wrapped)
    ALoraLinearVariant._r2_wrapped = True
    ALoraLinearVariant._r2_original = staticmethod(orig)


def install_lora_config_patch():
    import peft
    if getattr(peft, "_r2_lora_patched", False):
        return
    orig = peft.LoraConfig

    def patched(*args, **kwargs):
        if args:
            raise RuntimeError("the original script passes LoraConfig keywords only; refusing to inject")
        probs = S.injected_config_problems(kwargs)
        if probs:
            raise RuntimeError("refusing to inject alora_invocation_tokens, the original LoraConfig is not the recorded recipe: " + "; ".join(probs))
        INJECTION["seen"] = {k: getattr(v, "value", v) for k, v in kwargs.items()}
        cfg = orig(**kwargs, alora_invocation_tokens=list(S.INVOCATION_IDS))
        INJECTION["injected"] = True
        return cfg

    peft.LoraConfig = patched
    peft._r2_lora_patched = True
    peft._r2_original_lora_config = orig


class WeightTracker(TrainerCallback):
    """Copies the trainable (LoRA) tensors to the CPU at the start and compares them at the end."""

    def __init__(self, store):
        self.store = store
        self.init = None

    def on_train_begin(self, args, state, control, model=None, **kw):
        self.init = {n: p.detach().to("cpu", copy=True).float() for n, p in model.named_parameters() if p.requires_grad}
        self.store["init_B_all_zero"] = all(bool((t == 0).all()) for n, t in self.init.items() if "lora_B" in n)

    def on_train_end(self, args, state, control, model=None, **kw):
        a_ch = b_ch = 0
        a_n = b_n = 0
        max_a = max_b = 0.0
        for n, p in model.named_parameters():
            if not p.requires_grad or self.init is None or n not in self.init:
                continue
            d = (p.detach().to("cpu").float() - self.init[n]).abs().max().item()
            if "lora_B" in n:
                b_n += 1
                b_ch += d > 0
                max_b = max(max_b, d)
            elif "lora_A" in n:
                a_n += 1
                a_ch += d > 0
                max_a = max(max_a, d)
        self.store["weights"] = {"n_A_tensors": a_n, "n_A_changed": int(a_ch), "n_B_tensors": b_n, "n_B_changed": int(b_ch), "max_abs_change_A": max_a, "max_abs_change_B": max_b,
                                 "B_initially_zero": bool(self.store.get("init_B_all_zero"))}


class R2SmokeTrainer(R0Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        install_recorder()                                           # idempotent; run_r2_smoke.py has normally done this already
        self.r2 = {"train_forwards": [], "eval_forwards": []}
        self.add_callback(WeightTracker(self.r2))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        RECORDER.reset()
        out = super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
        ids = inputs["input_ids"].detach().cpu().tolist()
        labels = inputs["labels"].detach().cpu().tolist()
        calls = list(RECORDER.calls)
        first_off = calls[0][3] if calls and calls[0][3] is not None else []
        rec = {"T": len(ids[0]), "B": len(ids), "n_calls": len(calls), "offsets": first_off, "distinct_offset_lists": len({repr(c[3]) for c in calls}) if calls else 0,
               "input_ids": ids, "first_supervised": [next((i for i, l in enumerate(row) if l != -100), None) for row in labels], "training": bool(model.training)}
        (self.r2["train_forwards"] if model.training else self.r2["eval_forwards"]).append(rec)
        return out
