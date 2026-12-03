"""R1Trainer = R0Trainer + a read-only epoch-end copy of the adapter files. Needs torch + transformers (BGU). Used only by run_r1.py (--trainer-class r1_trainer:R1Trainer).

Why: the original script keeps `save_total_limit=2` with `load_best_model_at_end`, so after training only the best and the last checkpoint exist. For the data-vs-compute analysis R1
needs the adapter after EVERY epoch (steps E, 2E, 3E of R1's schedule) next to R0's. The callback only COPIES adapter_config.json and adapter_model.safetensors of each freshly written
checkpoint into <run dir>/epoch_snapshots/; it never writes into the checkpoint, never deletes, and changes no number of the training.
"""
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import TrainerCallback  # noqa: E402

from r0_trainer import R0Trainer  # noqa: E402

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


class EpochSnapshotCallback(TrainerCallback):
    def __init__(self, store):
        self.store = store

    def on_save(self, args, state, control, **kw):
        src = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        dest_root = os.path.join(os.path.dirname(os.path.abspath(args.output_dir)), "epoch_snapshots")
        dest = os.path.join(dest_root, f"epoch-{len(self.store) + 1}-step-{state.global_step}")
        rec = {"epoch": len(self.store) + 1, "step": state.global_step, "dir": dest, "files": {}}
        try:
            os.makedirs(dest, exist_ok=False)
            for f in ADAPTER_FILES:
                shutil.copy2(os.path.join(src, f), os.path.join(dest, f))
                rec["files"][f] = os.path.getsize(os.path.join(dest, f))
        except OSError as e:            # a failed copy is recorded and reported by the (non-essential) check; it must never stop the training
            rec["error"] = repr(e)
        self.store.append(rec)


class R1Trainer(R0Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.epoch_snapshots = []
        self.add_callback(EpochSnapshotCallback(self.epoch_snapshots))
