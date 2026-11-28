#!/usr/bin/env python3
"""R0 runner (BGU, one GPU): the UNMODIFIED original train_lora.py through run_train_lora.py --protocol corrected, with read-only observers (smoke_trainer.SmokeTrainer).

Only --data_path, --output_dir and --model_name are passed to the original script; every hyperparameter is the original default. No cleanup, no resume, no adapter loading:
the run directory is new (mkdir fails if it exists) and the training output directory inside it must not exist. NaN/Inf are never filtered.
Phases: preflight (r0_preflight.check --gpu) -> training -> verification (r0_plan.verify_r0_run against the prediction made in `prepare`).
Files in the run directory: run_metadata.json (before training), preflight.json, wrapper_report.json, observations.json, checks.json, status.json, train_output/.
Exit codes: 0 completed (warnings possible), 2 preflight, 3 training, 4 verification. status.json is always written.
"""
import argparse
import gc
import json
import os
import platform
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r0_plan as R  # noqa: E402
import r0_preflight as RP  # noqa: E402
import smoke_plan as P  # noqa: E402
import smoke_preflight as PF  # noqa: E402


def _val(x):
    return getattr(x, "value", x)


def collect(trainer, out_dir):
    import torch
    from peft import get_peft_model_state_dict  # noqa: F401  (import check only)
    model = trainer.model
    o = dict(trainer.smoke)
    a = trainer.args
    o["global_step"] = trainer.state.global_step
    o["zero_stats"] = trainer.zero_target_report()
    o["param_devices"] = sorted({str(p.device) for p in model.parameters()})
    hdm = getattr(model, "hf_device_map", None)
    o["hf_device_map_values"] = [0 if v == "0" else v for v in sorted({str(v) for v in hdm.values()})] if hdm else [0]
    o["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
    o["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(0)
    o["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    o["all_params"] = sum(p.numel() for p in model.parameters())
    o["dataset_sizes"] = {"train": len(trainer.train_dataset), "eval": len(trainer.eval_dataset)}
    keys = list(R.R0_EXPECTED_ARGS) + list(R.RUNTIME_DEFAULTS) + ["optim"]
    o["training_args"] = {k: _val(getattr(a, k)) for k in keys}
    o["training_args_full"] = json.loads(json.dumps(a.to_dict(), default=str))
    cfg = model.peft_config["default"]
    o["lora_config"] = {"r": cfg.r, "lora_alpha": cfg.lora_alpha, "lora_dropout": cfg.lora_dropout, "bias": cfg.bias, "target_modules": sorted(cfg.target_modules)}
    o["optimizer_facts"] = trainer.optimizer_facts
    o["best_model_checkpoint"] = trainer.state.best_model_checkpoint
    o["best_metric"] = trainer.state.best_metric
    o["log_history"] = trainer.state.log_history
    o["eval_metrics_history"] = [h for h in trainer.state.log_history if "eval_loss" in h]
    o["train_runtime_seconds"] = next((h["train_runtime"] for h in reversed(trainer.state.log_history) if "train_runtime" in h), None)
    ck = sorted(d for d in os.listdir(out_dir) if d.startswith("checkpoint-"))
    o["checkpoint_files"] = [f"{d}/{f}" for d in ck for f in sorted(os.listdir(os.path.join(out_dir, d)))]
    o["adapter_files"] = sorted(f for f in os.listdir(out_dir) if os.path.isfile(os.path.join(out_dir, f)))
    with open(os.path.join(out_dir, "adapter_config.json")) as f:
        saved = json.load(f)
    o["saved_adapter_config_problems"] = P.lora_problems({k: saved.get(k) for k in P.EXPECTED_LORA})
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs-dir", required=True)
    ap.add_argument("--out-base", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--snapshot-dir", default=None)
    A = ap.parse_args()
    run_dir = P.create_run_dir(os.path.abspath(A.out_base), A.run_id)
    snapshot = A.snapshot_dir or PF.default_snapshot_dir()
    out_dir = os.path.join(run_dir, "train_output")
    phases = {"preflight": None, "training": None, "verification": None}
    o, checks, trainer, t0 = {}, [], None, time.time()
    try:
        manifest, pre_checks, facts = RP.run_checks(A.inputs_dir, snapshot, gpu=True)
        P.write_json_exclusive(os.path.join(run_dir, "preflight.json"), {"checks": pre_checks, **facts})
        if not all(c["ok"] for c in pre_checks):
            phases["preflight"] = "failed: " + "; ".join(c["name"] for c in pre_checks if not c["ok"])
        else:
            import torch
            data_path = os.path.join(A.inputs_dir, manifest["data_file"])
            argv = R.r0_wrapper_argv(snapshot, data_path, out_dir, os.path.join(run_dir, "wrapper_report.json"))
            P.write_json_exclusive(os.path.join(run_dir, "run_metadata.json"), {
                "run_id": A.run_id, "started_unix": t0, "host": platform.node(), "python": sys.version, "versions": facts["versions"], "gpu": facts["gpu"],
                "wrapper_argv": argv, "manifest_sha256": P.sha256_file(os.path.join(A.inputs_dir, "r0_manifest.json")), "data_sha256": manifest["data_sha256"],
                "script_sha256": {n: P.sha256_file(os.path.join(HERE, n)) for n in RP.SCRIPTS if os.path.exists(os.path.join(HERE, n))},
                "original_train_lora_sha256": P.sha256_file(RP.TRAIN_LORA), "snapshot": snapshot, "deviations": list(R.DEVIATIONS),
                "torch_initial_seed_at_start": torch.initial_seed(), "lora_init_seeded": False,
                "env": {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_RESTART_COUNT", "SLURM_JOB_NODELIST", "CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE", "HF_HOME",
                                                      "HF_HUB_DISABLE_PROGRESS_BARS", "TQDM_DISABLE", "HF_DATASETS_CACHE")}})
            import run_train_lora
            from zero_safe_trainer import ZeroSafeTrainer
            if ZeroSafeTrainer.instances:
                raise RuntimeError("a Trainer already exists in this process")
            torch.cuda.reset_peak_memory_stats(0)
            old = sys.argv
            sys.argv = ["run_train_lora.py"] + argv
            try:
                run_train_lora.main()
            except (Exception, SystemExit) as e:
                phases["training"] = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            finally:
                sys.argv = old
            trainer = ZeroSafeTrainer.instances[-1] if ZeroSafeTrainer.instances else None
            if phases["training"] is None and trainer is None:
                phases["training"] = "no trainer instance was created"
            if phases["training"] is None:
                o = collect(trainer, out_dir)
                checks = R.verify_r0_run(manifest["prediction"], o)
                if o["saved_adapter_config_problems"]:
                    checks.append(R.check2("saved adapter_config.json equals the original LoRA settings", False, "; ".join(o["saved_adapter_config_problems"])))
                bad = [c["name"] for c in checks if not c["ok"] and c["essential"]]
                if bad:
                    phases["verification"] = f"{len(bad)} essential check(s) failed: " + "; ".join(bad)
    except (Exception, SystemExit) as e:   # recorded, never a silent pass
        phases["training" if phases["preflight"] is None and not o else "verification"] = f"unexpected {type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        try:
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        status, code = R.r0_final_status(phases, checks)
        warnings = [c["name"] for c in checks if not c["ok"] and not c["essential"]]
        for name, obj in (("observations.json", o), ("checks.json", checks),
                          ("status.json", {"status": status, "exit_code": code, "phases": phases, "warnings": warnings, "run_id": A.run_id,
                                           "wall_seconds": round(time.time() - t0, 1), "note": "R0 reproduction baseline; not the controlled 3K-vs-7K comparison"})):
            try:
                P.write_json_exclusive(os.path.join(run_dir, name), obj)
            except OSError as e:
                print(f"could not write {name}: {e}", file=sys.stderr)
        for c in checks:
            print(("PASS " if c["ok"] else ("FAIL " if c["essential"] else "WARN ")) + c["name"] + ("" if c["ok"] else f"  [{c['detail']}]"))
        print(f"R0 STATUS: {status} (exit {code}); run dir {run_dir}")
    sys.exit(code)


if __name__ == "__main__":
    main()
