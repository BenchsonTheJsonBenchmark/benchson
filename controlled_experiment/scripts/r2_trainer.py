"""R2Trainer = R1Trainer (= R0Trainer + read-only epoch snapshots; ZeroSafeTrainer corrected protocol, R0 optimizer) + a LIGHT audit of every real forward pass. Needs torch + transformers (BGU).
Used only by run_r2.py (--trainer-class r2_trainer:R2Trainer).

The audit wraps nothing new: it reuses the pass-through recorder of the verified smoke (r2_smoke_trainer.install_recorder), which only appends (module id, batch, length, offsets) per aLoRA call, and
compares each pass with r2_smoke.forward_record_problems through r2_full.ForwardAudit (counters only, no raw ids kept). It changes no number of the training. A pass that violates the activation
criteria is recorded; after MAX_OBSERVER_VIOLATIONS violating passes the training is aborted (the run then fails, it never continues silently with a broken activation).
The trainable-weight tracker of the smoke (A/B changed, B initially zero) is reused as is.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r2_full as F  # noqa: E402
import r2_smoke_trainer as RT  # noqa: E402
from r1_trainer import R1Trainer  # noqa: E402


class R2Trainer(R1Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        RT.install_recorder()                                        # idempotent; run_r2.py has normally done this already
        self.audit = F.ForwardAudit()
        self.r2 = {}
        self.add_callback(RT.WeightTracker(self.r2))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        RT.RECORDER.reset()
        out = super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
        ids = inputs["input_ids"].detach().cpu().tolist()
        labels = inputs["labels"].detach().cpu().tolist()
        self.audit.add(bool(model.training), ids, labels, list(RT.RECORDER.calls))
        if self.audit.exhausted():
            raise RuntimeError(f"aLoRA activation audit failed on {self.audit.n_violations} forward passes: {self.audit.violations[:2]}")
        return out
