"""SmokeTrainer = ZeroSafeTrainer + read-only observers for the R0 GPU engineering smoke test. Needs torch + transformers (BGU).

It records what the Trainer hands to compute_loss and what comes back, the gradient state before every optimizer step, and whether the
LoRA weights are finite after every step. It changes no number: the observers only read, and never filter NaN or Inf.
Loaded by run_train_lora.py via  --trainer-class smoke_trainer:SmokeTrainer
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
from transformers import TrainerCallback  # noqa: E402

from zero_safe_core import count_shifted_supervised  # noqa: E402
from zero_safe_trainer import ZeroSafeTrainer  # noqa: E402


class SmokeObserver(TrainerCallback):
    def __init__(self, store):
        self.store = store

    def on_pre_optimizer_step(self, args, state, control, model=None, optimizer=None, **kw):
        grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        finite = bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)
        sq = torch.zeros((), dtype=torch.float64, device=grads[0].device) if grads else None
        for g in grads:
            sq = sq + g.detach().double().pow(2).sum()
        self.store["steps"].append({"global_step_before": state.global_step, "n_grads": len(grads), "grad_finite": finite,
                                    "grad_norm": float(sq.sqrt()) if sq is not None else None,   # NaN/Inf stay NaN/Inf
                                    "lr": optimizer.param_groups[0]["lr"] if optimizer is not None else None})

    def on_step_end(self, args, state, control, model=None, **kw):
        ok = all(bool(torch.isfinite(p).all()) for p in model.parameters() if p.requires_grad)
        self.store["steps"][-1]["weights_finite"] = ok

    def on_evaluate(self, args, state, control, metrics=None, **kw):
        self.store["eval_metrics"] = dict(metrics or {})

    def on_save(self, args, state, control, **kw):
        self.store["saves"].append(state.global_step)


class SmokeTrainer(ZeroSafeTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.smoke = {"train_microbatches": [], "eval_microbatches": [], "steps": [], "eval_metrics": {}, "saves": []}
        self.add_callback(SmokeObserver(self.smoke))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        out = super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
        loss = out[0] if isinstance(out, tuple) else out
        rec = {"shifted": int(count_shifted_supervised(inputs["labels"])), "loss": float(loss.detach().float()),
               "nib": None if num_items_in_batch is None else int(num_items_in_batch),
               "rows": int(inputs["labels"].shape[0]), "len": int(inputs["labels"].shape[1])}
        (self.smoke["train_microbatches"] if model.training else self.smoke["eval_microbatches"]).append(rec)
        return out
