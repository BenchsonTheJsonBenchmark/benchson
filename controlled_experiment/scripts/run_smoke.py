#!/usr/bin/env python3
"""R0 GPU engineering smoke test runner (BGU, one GPU). Not a scientific experiment; never mix its outputs with R0 / A/B results.

Phases: preflight -> training (the UNMODIFIED original train_lora.py through run_train_lora.py --protocol corrected, observers only)
        -> reload (PeftModel.from_pretrained on a fresh base model, same fixed input, before/after comparison)
        -> verification (smoke_plan.verify_run against the plan in the manifest).
Everything is written to a NEW run directory (mkdir fails if it exists); nothing is deleted or overwritten. NaN/Inf are never filtered.
Exit codes: 0 passed, 2 preflight, 3 training, 4 verification, 5 reload failure. status.json is always written.

  python run_smoke.py --inputs-dir smoke_inputs_v1 --out-base ~/ibm-benchson/smoke_runs --run-id smoke-$SLURM_JOB_ID
"""
import argparse
import gc
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reload_check as RC  # noqa: E402
import smoke_plan as P  # noqa: E402
import smoke_preflight as PF  # noqa: E402


def collect(trainer, out_dir):
    import torch
    from peft import get_peft_model_state_dict
    model = trainer.model
    o = dict(trainer.smoke)
    o["global_step"] = trainer.state.global_step
    o["zero_stats"] = trainer.zero_target_report()
    o["param_devices"] = sorted({str(p.device) for p in model.parameters()})
    hdm = getattr(model, "hf_device_map", None)
    o["hf_device_map_values"] = sorted({str(v) for v in hdm.values()}) if hdm else [0]
    o["hf_device_map_values"] = [0 if v == "0" else v for v in o["hf_device_map_values"]]
    o["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
    o["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(0)
    a = trainer.args
    o["training_args"] = {k: getattr(getattr(a, k), "value", getattr(a, k)) for k in P.EXPECTED_ARGS}
    cfg = model.peft_config["default"]
    o["lora_config"] = {"r": cfg.r, "lora_alpha": cfg.lora_alpha, "lora_dropout": cfg.lora_dropout, "bias": cfg.bias, "target_modules": sorted(cfg.target_modules)}
    ck = sorted(d for d in os.listdir(out_dir) if d.startswith("checkpoint-"))
    o["checkpoint_files"] = [f"{d}/{f}" for d in ck for f in sorted(os.listdir(os.path.join(out_dir, d)))]
    o["adapter_files"] = sorted(f for f in os.listdir(out_dir) if os.path.isfile(os.path.join(out_dir, f)))
    sd = get_peft_model_state_dict(model)
    o["lora_b_abs_sum"] = float(sum(v.detach().float().abs().sum() for k, v in sd.items() if "lora_B" in k))
    return o


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs-dir", required=True)
    ap.add_argument("--out-base", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--snapshot-dir", default=None)
    ap.add_argument("--init-seed", type=int, default=P.SEED, help="smoke only: seeds LoRA init so the smoke is reproducible (the original is unseeded)")
    ap.add_argument("--logit-atol", type=float, default=1e-3)
    ARGS = ap.parse_args()
    run_dir = P.create_run_dir(os.path.abspath(ARGS.out_base), ARGS.run_id)
    snapshot = ARGS.snapshot_dir or PF.default_snapshot_dir()
    out_dir = os.path.join(run_dir, "train_output")
    phases = {"preflight": None, "training": None, "reload": None, "verification": None}
    o, checks, trainer = {}, [], None
    try:
        pre = PF.run_preflight(snapshot, ARGS.inputs_dir)
        P.write_json_exclusive(os.path.join(run_dir, "preflight.json"), pre)
        if not pre["ok"]:
            phases["preflight"] = "failed: " + "; ".join(c["name"] for c in pre["checks"] if not c["ok"])
        else:
            import torch
            with open(os.path.join(ARGS.inputs_dir, "smoke_manifest.json")) as f:
                manifest = json.load(f)
            smoke_path = os.path.join(ARGS.inputs_dir, "smoke_r0_89rows.jsonl")
            import run_train_lora
            from zero_safe_trainer import ZeroSafeTrainer
            torch.cuda.reset_peak_memory_stats(0)
            old_argv = sys.argv
            sys.argv = ["run_train_lora.py"] + P.wrapper_argv(snapshot, smoke_path, out_dir, os.path.join(run_dir, "wrapper_report.json"), ARGS.init_seed)
            try:
                run_train_lora.main()
            except (Exception, SystemExit) as e:
                phases["training"] = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            finally:
                sys.argv = old_argv
            trainer = ZeroSafeTrainer.instances[-1] if ZeroSafeTrainer.instances else None
            if phases["training"] is None and trainer is None:
                phases["training"] = "no trainer instance was created"
            if phases["training"] is None:
                o = collect(trainer, out_dir)
                try:
                    batch, row = RC.load_fixed_input(ARGS.inputs_dir, manifest, snapshot, "cuda:0")
                    o["fixed_input_file_row"] = row
                    # Both models are evaluated in the SAME explicit modes (plain / bf16 autocast) through the unwrapped forward, see reload_check.py:
                    # Trainer's accelerate wrapper makes trainer.model run under implicit autocast, a fresh PeftModel does not.
                    uc_mem = RC.normalize_inference_config(trainer.model)   # Trainer.__init__ already set config.use_cache=False; made explicit and recorded
                    mem = {m: RC.forward_logits(trainer.model, batch, m) for m in RC.MODES}
                    with trainer.model.disable_adapter():
                        base_logits = RC.forward_logits(trainer.model, batch, "plain")
                    o["adapter_effect_max_abs_diff"] = RC.max_abs_diff(mem["plain"], base_logits)
                    o["adapter_digests_before"] = RC.adapter_digests(trainer.model)
                    o["model_facts_in_memory"] = RC.model_facts(trainer.model, uc_mem)
                    from peft import PeftModel
                    reloaded = PeftModel.from_pretrained(RC.load_base(snapshot), out_dir)
                    o["adapter_digests_after"] = RC.adapter_digests(reloaded)
                    uc_re = RC.normalize_inference_config(reloaded)          # a fresh load has the Granite default use_cache=True
                    aft = {m: RC.forward_logits(reloaded, batch, m) for m in RC.MODES}
                    o["model_facts_reloaded"] = RC.model_facts(reloaded, uc_re)
                    o["logit_max_abs_diff_plain"] = RC.max_abs_diff(mem["plain"], aft["plain"])
                    o["logit_max_abs_diff_autocast"] = RC.max_abs_diff(mem["autocast_bf16"], aft["autocast_bf16"])
                    o["path_sensitivity_max_abs_diff"] = {"in_memory": RC.max_abs_diff(mem["autocast_bf16"], mem["plain"]),
                                                          "reloaded": RC.max_abs_diff(aft["autocast_bf16"], aft["plain"])}   # information, not a check
                    del reloaded
                except (Exception, SystemExit) as e:
                    phases["reload"] = f"{type(e).__name__}: {e}"
                    traceback.print_exc()
                checks = P.verify_run(manifest, o, ARGS.logit_atol)
                bad = [c["name"] for c in checks if not c["ok"]]
                if bad:
                    phases["verification"] = f"{len(bad)} check(s) failed: " + "; ".join(bad)
    except (Exception, SystemExit) as e:   # anything unexpected is a recorded failure, never a silent pass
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
        status, code = P.final_status(phases)
        for name, obj in (("observations.json", o), ("checks.json", checks),
                          ("status.json", {"status": status, "exit_code": code, "phases": phases, "run_id": ARGS.run_id, "note": "engineering smoke test; not a scientific result"})):
            try:
                P.write_json_exclusive(os.path.join(run_dir, name), obj)
            except OSError as e:
                print(f"could not write {name}: {e}", file=sys.stderr)
        for c in checks:
            print(("PASS " if c["ok"] else "FAIL ") + c["name"] + ("" if c["ok"] else f"  [{c['detail']}]"))
        print(f"SMOKE STATUS: {status} (exit {code}); run dir {run_dir}")
    sys.exit(code)


if __name__ == "__main__":
    main()
