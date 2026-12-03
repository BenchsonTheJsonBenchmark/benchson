#!/usr/bin/env python3
"""R1 runner (BGU, one GPU): the UNMODIFIED original train_lora.py through run_train_lora.py --protocol corrected with R1Trainer (= R0Trainer + epoch snapshots).

Same as run_r0.py except for the data (r1_inputs_*/r1_manifest.json) and for the numbers the verification expects, which are read from that manifest (steps, micro-batches, split sizes).
Only --data_path, --output_dir and --model_name are passed to the original script; every hyperparameter is the original default. No cleanup, no resume, no adapter loading:
the run directory is new (mkdir fails if it exists) and the training output directory inside it must not exist. NaN/Inf are never filtered.
Phases: preflight (r1_preflight.check --gpu) -> training -> verification (r1_plan.verify_r1_run against the prediction made in `prepare`).
Files in the run directory: run_metadata.json, preflight.json, wrapper_report.json, observations.json, checks.json, status.json, train_output/, epoch_snapshots/.
Exit codes: 0 completed (warnings possible), 2 preflight (also: refused before anything was created), 3 training, 4 verification. status.json is always written once the run directory exists.

Two modes, never mixed (the mode is required; there is no default):
  --mode smoke  bounded GPU smoke: --inputs-dir = the smoke inputs (r1_smoke_inputs_v1, 144 + 16 rows, 27 optimizer steps, no overrides), --parent-inputs-dir = the full R1 inputs they were
                taken from; writes only under a directory named r1_smoke_runs with run ids r1smoke-<job>-r<n>.
  --mode full   the real experiment: --inputs-dir = the full R1 inputs (6250 + 695 rows, 1173 steps); refuses a smoke manifest; requires --smoke-run-dir = a COMPLETED smoke run made from the
                same manifest and the same scripts (r1_smoke.gate_problems); writes only under a directory named r1_runs with run ids r1-<job>-r<n>.
Whatever the mode, the Trainer the original script builds must be r1_trainer.R1Trainer, a subclass of zero_safe_trainer.ZeroSafeTrainer (the corrected protocol); this is verified after training.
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
import r1_plan as Q  # noqa: E402
import r1_preflight as RP  # noqa: E402
import r1_smoke as RS  # noqa: E402
import smoke_plan as P  # noqa: E402
import smoke_preflight as PF  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=("smoke", "full"))
    ap.add_argument("--inputs-dir", required=True)
    ap.add_argument("--parent-inputs-dir", default=None, help="smoke mode only: the full R1 inputs the smoke rows were taken from")
    ap.add_argument("--smoke-run-dir", default=None, help="full mode only: a COMPLETED smoke run directory (the gate)")
    ap.add_argument("--out-base", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--snapshot-dir", default=None)
    A = ap.parse_args()
    refuse = RS.run_location_problems(A.mode, A.out_base, A.run_id)
    if A.mode == "smoke" and (not A.parent_inputs_dir or A.smoke_run_dir):
        refuse.append("smoke mode needs --parent-inputs-dir and takes no --smoke-run-dir")
    if A.mode == "full" and (not A.smoke_run_dir or A.parent_inputs_dir):
        refuse.append("full mode needs --smoke-run-dir (a completed smoke run) and takes no --parent-inputs-dir")
    if not refuse:
        try:
            with open(os.path.join(A.inputs_dir, "r1_manifest.json")) as f:
                early = json.load(f)
            if A.mode == "smoke":
                refuse += RS.smoke_manifest_problems(early)
            else:
                refuse += RS.full_manifest_problems(early)
                with open(os.path.join(A.smoke_run_dir, "status.json")) as f:
                    sstatus = json.load(f)
                with open(os.path.join(A.smoke_run_dir, "run_metadata.json")) as f:
                    smeta = json.load(f)
                refuse += RS.gate_problems(sstatus, smeta, P.sha256_file(os.path.join(A.inputs_dir, "r1_manifest.json")), RS.current_hashes())
        except (OSError, ValueError) as e:
            refuse.append(f"cannot read the inputs or the smoke run: {e}")
    if refuse:
        print("R1 RUN REFUSED (nothing was created):\n  " + "\n  ".join(refuse), file=sys.stderr)
        sys.exit(2)
    run_dir = P.create_run_dir(os.path.abspath(A.out_base), A.run_id)
    snapshot = A.snapshot_dir or PF.default_snapshot_dir()
    out_dir = os.path.join(run_dir, "train_output")
    phases = {"preflight": None, "training": None, "verification": None}
    o, checks, trainer, t0, manifest = {}, [], None, time.time(), {}
    try:
        manifest, pre_checks, facts = RP.run_checks(A.inputs_dir, snapshot, gpu=True, mode=A.mode, parent_inputs_dir=A.parent_inputs_dir)
        P.write_json_exclusive(os.path.join(run_dir, "preflight.json"), {"checks": pre_checks, **facts})
        if not all(c["ok"] for c in pre_checks):
            phases["preflight"] = "failed: " + "; ".join(c["name"] for c in pre_checks if not c["ok"])
        else:
            import torch
            import run_r0 as RR                                   # collect(): the same observations R0 recorded
            data_path = os.path.join(A.inputs_dir, manifest["data_file"])
            argv = Q.r1_wrapper_argv(snapshot, data_path, out_dir, os.path.join(run_dir, "wrapper_report.json"))
            P.write_json_exclusive(os.path.join(run_dir, "run_metadata.json"), {
                "run_id": A.run_id, "mode": A.mode, "started_unix": t0, "host": platform.node(), "python": sys.version, "versions": facts["versions"], "gpu": facts["gpu"],
                "wrapper_argv": argv, "manifest_sha256": P.sha256_file(os.path.join(A.inputs_dir, "r1_manifest.json")), "data_sha256": manifest["data_sha256"],
                "script_sha256": {n: P.sha256_file(os.path.join(HERE, n)) for n in RP.SCRIPTS if os.path.exists(os.path.join(HERE, n))},
                "original_train_lora_sha256": P.sha256_file(RP.TRAIN_LORA), "snapshot": snapshot, "differences_from_r0": list(Q.DIFFERENCES_FROM_R0), "deviations_inherited_from_r0": list(R.DEVIATIONS),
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
                o = RR.collect(trainer, out_dir)
                o["epoch_adapter_snapshots"] = [s for s in getattr(trainer, "epoch_snapshots", []) if "error" not in s]
                o["epoch_adapter_snapshot_records"] = getattr(trainer, "epoch_snapshots", [])
                checks = Q.verify_r1_run(manifest["prediction"], o, manifest)
                from zero_safe_trainer import ZeroSafeTrainer as _Z
                o["trainer_facts"] = {"class": f"{type(trainer).__module__}:{type(trainer).__name__}", "mro": [f"{c.__module__}.{c.__name__}" for c in type(trainer).__mro__],
                                      "instances": len(_Z.instances), "zero_target_report": trainer.zero_target_report()}
                with open(os.path.join(run_dir, "wrapper_report.json")) as f:
                    checks += RS.trainer_identity_checks(o["trainer_facts"], json.load(f))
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
        status, code = Q.r1_final_status(phases, checks)
        warnings = [c["name"] for c in checks if not c["ok"] and not c["essential"]]
        for name, obj in (("observations.json", o), ("checks.json", checks),
                          ("status.json", {"status": status, "exit_code": code, "phases": phases, "warnings": warnings, "run_id": A.run_id, "mode": A.mode,
                                           "parent_manifest_sha256": (manifest.get("parent") or {}).get("manifest_sha256") if A.mode == "smoke" else None,
                                           "wall_seconds": round(time.time() - t0, 1),
                                           "n_train": manifest.get("n_train"), "n_val": manifest.get("n_val"), "total_steps": manifest.get("total_steps"),
                                           "note": ("R1 bounded GPU SMOKE (engineering check, not a result)" if A.mode == "smoke" else "R1 controlled scale-only run (R0 data + new rows)") + "; see controlled_experiment/R1_PLAN.md"})):
            try:
                P.write_json_exclusive(os.path.join(run_dir, name), obj)
            except OSError as e:
                print(f"could not write {name}: {e}", file=sys.stderr)
        for c in checks:
            print(("PASS " if c["ok"] else ("FAIL " if c["essential"] else "WARN ")) + c["name"] + ("" if c["ok"] else f"  [{c['detail']}]"))
        print(f"R1 STATUS: {status} (exit {code}); run dir {run_dir}")
    sys.exit(code)


if __name__ == "__main__":
    main()
