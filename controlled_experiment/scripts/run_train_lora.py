#!/usr/bin/env python3
"""Run the UNMODIFIED original_training/scripts/train_lora.py under an explicit, recorded protocol (R0 and A/B).

  --protocol strict     no patch at all: the historical Trainer (a zero-target accumulation window / eval batch gives NaN)
  --protocol corrected  transformers.Trainer is replaced by ZeroSafeTrainer (zero_safe_core.py); identical numerics whenever targets exist
  --init-seed N         optional: transformers.set_seed(N) immediately before peft.get_peft_model (the original leaves LoRA init
                        unseeded; use the SAME N in every arm; omit to keep the original unseeded behaviour)
  --report-json PATH    protocol, versions, seed and zero-target counters, written with exclusive create
  --trainer-class M:C   (corrected only) use this subclass of ZeroSafeTrainer instead of ZeroSafeTrainer itself, e.g. smoke_trainer:SmokeTrainer
                        (read-only observers for the GPU smoke test); default zero_safe_trainer:ZeroSafeTrainer

Everything after `--` goes to train_lora.py unchanged (e.g. --data_path ... --output_dir ... --model_name <snapshot dir>).
Example:  python run_train_lora.py --protocol corrected --init-seed 42 --report-json r0_report.json -- --data_path d.jsonl --output_dir out
"""
import argparse
import hashlib
import json
import importlib
import os
import re
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_LORA = os.path.abspath(os.path.join(HERE, "..", "..", "original_training", "scripts", "train_lora.py"))


def parse_trainer_spec(spec):
    """'module:Class' -> (module, Class); None -> the default ZeroSafeTrainer. Only plain identifiers are accepted."""
    if spec is None:
        return "zero_safe_trainer", "ZeroSafeTrainer"
    mod, sep, cls = spec.partition(":")
    ident = r"^[A-Za-z_][A-Za-z0-9_]*$"
    if not sep or not re.match(ident, mod) or not re.match(ident, cls):
        raise SystemExit(f"--trainer-class must look like module:Class, got {spec!r}")
    return mod, cls


def main():
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", choices=("strict", "corrected"), required=True)
    ap.add_argument("--init-seed", type=int, default=None)
    ap.add_argument("--report-json", default=None)
    ap.add_argument("--trainer-class", default=None, help="module:Class, a subclass of ZeroSafeTrainer (corrected protocol only)")
    ap.add_argument("--train-script", default=TRAIN_LORA, help="path to the UNMODIFIED original train_lora.py (default: this repo's copy)")
    a = ap.parse_args(argv[:cut])
    train_args = argv[cut + 1:]
    train_script = os.path.abspath(a.train_script)
    if not os.path.isfile(train_script):
        raise SystemExit(f"original training script not found: {train_script}")

    import peft
    import torch
    import transformers
    report = {"protocol": a.protocol, "init_seed": a.init_seed, "train_lora_args": train_args, "train_script": a.train_script,
              "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}}
    with open(train_script, "rb") as f:
        report["train_script_sha256"] = hashlib.sha256(f.read()).hexdigest()  # expected da2fb654291706e590a86e7074350b412cc19b442dfd13b0e728858a31845154
    sys.path.insert(0, HERE)
    if a.trainer_class is not None and a.protocol != "corrected":
        raise SystemExit("--trainer-class requires --protocol corrected")
    if a.protocol == "corrected":
        from zero_safe_trainer import ZeroSafeTrainer
        mod, cls = parse_trainer_spec(a.trainer_class)
        chosen = getattr(importlib.import_module(mod), cls)
        if not (isinstance(chosen, type) and issubclass(chosen, ZeroSafeTrainer)):
            raise SystemExit(f"{a.trainer_class} is not a subclass of ZeroSafeTrainer")
        report["trainer_class"] = f"{mod}:{cls}"
        transformers.Trainer = chosen  # `from transformers import Trainer` inside train_lora.py now resolves to it
    if a.init_seed is not None:
        orig = peft.get_peft_model

        def seeded_get_peft_model(*args, **kwargs):
            transformers.set_seed(a.init_seed)
            return orig(*args, **kwargs)
        peft.get_peft_model = seeded_get_peft_model
    print(f"[run_train_lora] protocol={a.protocol} init_seed={a.init_seed} versions={report['versions']}", flush=True)
    sys.argv = [train_script] + train_args
    try:
        runpy.run_path(train_script, run_name="__main__")
    finally:
        if a.protocol == "corrected":
            from zero_safe_trainer import ZeroSafeTrainer as Z
            report["zero_target_counters"] = [t.zero_target_report() for t in Z.instances]
            print("[run_train_lora] zero-target counters:", report["zero_target_counters"], flush=True)
        if a.report_json:
            with open(a.report_json, "x") as f:
                json.dump(report, f, indent=2, sort_keys=True)
                f.write("\n")


if __name__ == "__main__":
    main()
