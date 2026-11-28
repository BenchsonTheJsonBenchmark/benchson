"""R0Trainer = SmokeTrainer + the ORIGINAL optimizer kernel. Needs torch + transformers (BGU). Used only by run_r0.py (--trainer-class r0_trainer:R0Trainer).

Why: the original train_lora.py never sets `optim`, so TrainingArguments takes the library default. In transformers 5.9.0 that default is evaluated when the
module is imported: "adamw_torch_fused" if torch >= 2.8 (BGU: torch 2.9.1), else "adamw_torch" (June: torch 2.6.0). The original script cannot be edited, so R0 sets
`args.optim = adamw_torch` on the TrainingArguments object it receives, before the Trainer is built. Smoke and A/B protocols do not use this class.
The effective optimizer is read back from the real torch optimizer object (class, fused, foreach, defaults) and reported; nothing is assumed.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers.training_args import OptimizerNames  # noqa: E402

from smoke_trainer import SmokeTrainer  # noqa: E402

R0_OPTIM = OptimizerNames.ADAMW_TORCH


def optimizer_facts(optimizer):
    """What the instantiated torch optimizer really is (never inferred from the arguments)."""
    d = optimizer.defaults
    by_wd = {}
    for g in optimizer.param_groups:
        by_wd[repr(g.get("weight_decay"))] = by_wd.get(repr(g.get("weight_decay")), 0) + sum(p.numel() for p in g["params"])
    return {"class": f"{type(optimizer).__module__}.{type(optimizer).__name__}", "fused": d.get("fused"), "foreach": d.get("foreach"),
            "lr": d.get("lr"), "betas": list(d.get("betas", ())), "eps": d.get("eps"), "amsgrad": d.get("amsgrad"),
            # `defaults["weight_decay"]` is torch.optim.AdamW's own constructor default (0.01): the Trainer does not pass weight_decay to the constructor.
            # It is NOT what is applied. Every param group carries its own value (Trainer: args.weight_decay for decay params, 0.0 for bias/LayerNorm).
            "defaults_weight_decay": d.get("weight_decay"),
            "param_group_weight_decays": sorted({g.get("weight_decay") for g in optimizer.param_groups}),
            "numel_by_effective_weight_decay": by_wd, "trainable_numel_in_optimizer": sum(by_wd.values())}


class R0Trainer(SmokeTrainer):
    def __init__(self, *args, **kwargs):
        targs = kwargs.get("args") if "args" in kwargs else (args[1] if len(args) > 1 else None)
        if targs is None:
            raise RuntimeError("R0Trainer needs the TrainingArguments object")
        targs.optim = R0_OPTIM
        super().__init__(*args, **kwargs)
        if self.args.optim != R0_OPTIM:
            raise RuntimeError(f"effective TrainingArguments.optim is {self.args.optim!r}, expected {R0_OPTIM!r}")
        self.optimizer_facts = None

    def create_optimizer(self, *a, **k):
        out = super().create_optimizer(*a, **k)
        opt = self.optimizer if getattr(self, "optimizer", None) is not None else out
        self.optimizer_facts = optimizer_facts(opt)
        return out
