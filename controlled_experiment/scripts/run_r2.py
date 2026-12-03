#!/usr/bin/env python3
"""R2 FULL runner (BGU, one GPU): R1 recipe + alora_invocation_tokens=[100264, 78191, 100265] on the frozen full R1 inputs. The UNMODIFIED original train_lora.py runs through
run_train_lora.py --protocol corrected with R2Trainer (= R1Trainer + forward audit). Only --data_path, --output_dir and --model_name are passed; every hyperparameter is the original default.

Order: (1) refusals, including the prerequisite gate of r2_full.py (CPU check, smoke run COMPLETED with all checks, lm-eval probe PASS of that smoke run, hashes, manifests): nothing is created when
anything is refused; (2) new run directory + preflight (r1_preflight full mode, GPU); (3) training; (4) verification: the R1 verification of the run, the R2 trainer identity, the injected config,
the per-forward activation audit, the weight tracker, and the smoke's post-training matched-regime verification (reload of the saved adapter into a fresh base model, plain-vs-plain, S02/S02a-h, D, G)
on three probe rows taken from the frozen R1 training rows.
Files: run_metadata.json, gate.json, preflight.json, wrapper_report.json, observations.json, diagnostics.json, checks.json, checksums.json, status.json, train_output/, epoch_snapshots/.
Exit codes: 0 completed, 2 refused or preflight, 3 training, 4 verification. This script never evaluates on the Test set; evaluation is a separate later step.
"""
import argparse
import gc
import hashlib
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
import r2_alora_cpu_check as C  # noqa: E402
import r2_full as F  # noqa: E402
import r2_smoke as S  # noqa: E402
import smoke_plan as P  # noqa: E402
import smoke_preflight as PF  # noqa: E402


def chk(name, probs, essential=True, detail_ok=""):
    probs = [probs] if isinstance(probs, str) else list(probs)
    return {"name": name, "ok": not probs, "essential": essential, "detail": "; ".join(probs[:6]) if probs else detail_ok}


def full_probe_rows(lines, n_train, tok, tmam, n=3):
    """Three frozen R1 TRAINING rows with exactly one invocation and a bounded length (the smoke picker needs smoke-manifest keys, so this is its R1-manifest counterpart)."""
    rows = []
    for k in range(n_train):
        ids = list(tmam(json.loads(lines[k]), tok, C.MAX_LENGTH, list(S.INVOCATION_IDS))["input_ids"])
        occ = C.find_occurrences(ids, S.INVOCATION_IDS)
        if len(occ) == 1 and len(ids) <= 1200:
            rows.append({"file_row": k, "ids": ids, "start": occ[0]})
        if len(rows) == n:
            break
    return rows


def checksums(run_dir):
    out = {}
    for root, _, files in os.walk(run_dir):
        for fn in sorted(files):
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, run_dir)
            if rel == "checksums.json" or rel.startswith("train_output/checkpoint-") and not rel.endswith(("adapter_model.safetensors", "adapter_config.json")):
                continue
            if fn.endswith((".json", ".safetensors")) or fn in ("trainer_state.json",):
                out[rel] = P.sha256_file(full)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs-dir", required=True, help="the frozen FULL R1 inputs (r1_inputs_v1), read only")
    ap.add_argument("--smoke-run-dir", required=True, help="the COMPLETED R2 smoke run (e.g. r2smoke-25100700-r0) whose lm-eval probe passed")
    ap.add_argument("--smoke-inputs-dir", required=True)
    ap.add_argument("--cpu-check-summary", required=True)
    ap.add_argument("--out-base", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--snapshot-dir", default=None)
    A = ap.parse_args()
    refuse = F.run_location_problems(A.out_base, A.run_id)
    gate_probs, gate_facts = F.gate(A.inputs_dir, A.smoke_run_dir, A.smoke_inputs_dir, A.cpu_check_summary)
    refuse += gate_probs
    snapshot = A.snapshot_dir or PF.default_snapshot_dir()
    manifest, lines = {}, []
    if not refuse:
        try:
            with open(os.path.join(A.inputs_dir, "r1_manifest.json")) as f:
                manifest = json.load(f)
            lines = C.read_lines(os.path.join(A.inputs_dir, manifest["data_file"]))
            if len(lines) != manifest["n_train"] + manifest["n_val"]:
                refuse.append(f"data file has {len(lines)} rows, manifest says {manifest['n_train']} + {manifest['n_val']}")
        except (OSError, ValueError, KeyError) as e:
            refuse.append(f"cannot read the R1 inputs: {e}")
        if not os.path.isdir(os.path.abspath(A.out_base)):
            refuse.append(f"output base does not exist: {A.out_base}")
    if refuse:
        print("R2 FULL RUN REFUSED (nothing was created):\n  " + "\n  ".join(refuse), file=sys.stderr)
        sys.exit(2)
    run_dir = P.create_run_dir(os.path.abspath(A.out_base), A.run_id)
    out_dir = os.path.join(run_dir, "train_output")
    phases = {"preflight": None, "training": None, "verification": None}
    o, diag, checks, trainer, t0 = {}, {}, [], None, time.time()
    try:
        P.write_json_exclusive(os.path.join(run_dir, "gate.json"), {"verdict": "PASS", "facts": gate_facts, "script_sha256": F.current_hashes()})
        manifest, pre_checks, facts = RP.run_checks(A.inputs_dir, snapshot, gpu=True, mode="full")
        P.write_json_exclusive(os.path.join(run_dir, "preflight.json"), {"checks": pre_checks, **facts})
        if not all(c["ok"] for c in pre_checks):
            phases["preflight"] = "failed: " + "; ".join(c["name"] for c in pre_checks if not c["ok"])
        else:
            import torch
            import r2_smoke_trainer as RT
            import run_r0 as RR
            import run_r2_smoke as SM                                   # the verified matched-regime diagnostics, imported unchanged
            data_path = os.path.join(A.inputs_dir, manifest["data_file"])
            argv = F.wrapper_argv(snapshot, data_path, out_dir, os.path.join(run_dir, "wrapper_report.json"))
            ap_ = F.argv_problems(argv)
            if ap_:
                raise RuntimeError("; ".join(ap_))
            P.write_json_exclusive(os.path.join(run_dir, "run_metadata.json"), {
                "run_id": A.run_id, "purpose": F.PURPOSE, "started_unix": t0, "host": platform.node(), "python": sys.version, "versions": facts["versions"], "gpu": facts["gpu"],
                "wrapper_argv": argv, "manifest_sha256": P.sha256_file(os.path.join(A.inputs_dir, "r1_manifest.json")), "data_sha256": manifest["data_sha256"],
                "script_sha256": F.current_hashes(), "original_train_lora_sha256": P.sha256_file(RP.TRAIN_LORA), "snapshot": snapshot,
                "only_intended_change": {"alora_invocation_tokens": list(S.INVOCATION_IDS)}, "smoke_run": gate_facts.get("smoke_run"),
                "torch_initial_seed_at_start": torch.initial_seed(), "lora_init_seeded": False,
                "env": {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_RESTART_COUNT", "SLURM_JOB_NODELIST", "CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE", "HF_HOME",
                                                      "HF_HUB_DISABLE_PROGRESS_BARS", "TQDM_DISABLE", "HF_DATASETS_CACHE")}})
            RT.install_recorder()
            RT.install_lora_config_patch()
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
                o["peak_cuda_memory_allocated_bytes"] = int(torch.cuda.max_memory_allocated(0))
                o["peak_cuda_memory_reserved_bytes"] = int(torch.cuda.max_memory_reserved(0))
                checks = Q.verify_r1_run(manifest["prediction"], o, manifest)
                facts_t = {"class": f"{type(trainer).__module__}:{type(trainer).__name__}", "mro": [f"{c.__module__}.{c.__name__}" for c in type(trainer).__mro__],
                           "instances": len(ZeroSafeTrainer.instances), "zero_target_report": trainer.zero_target_report()}
                o["trainer_facts"] = facts_t
                names = {c.rpartition(".")[2] for c in facts_t["mro"]}
                checks.append(chk("R2T01 the Trainer is R2Trainer < R1Trainer < R0Trainer < SmokeTrainer < ZeroSafeTrainer (corrected protocol), exactly one instance",
                                  [] if {"R2Trainer", "R1Trainer", "R0Trainer", "ZeroSafeTrainer"} <= names and facts_t["instances"] == 1 else [f"mro {sorted(names)}, instances {facts_t['instances']}"]))
                cfg = trainer.model.peft_config["default"]
                cp = [] if list(cfg.alora_invocation_tokens or []) == list(S.INVOCATION_IDS) else [f"model config tokens {cfg.alora_invocation_tokens}"]
                cp += P.lora_problems(o["lora_config"])
                cp += [] if o["trainable_params"] == C.EXPECTED_TRAINABLE else [f"trainable parameters {o['trainable_params']:,} != {C.EXPECTED_TRAINABLE:,}"]
                checks.append(chk("R2T02 the model carries the aLoRA config, the original LoRA recipe and 31,129,600 trainable parameters", cp))
                checks.append(chk("R2T03 alora_invocation_tokens was injected into the ORIGINAL LoraConfig recipe, nothing else changed",
                                  ([] if RT.INJECTION["injected"] else ["no injection happened"]) + S.injected_config_problems(RT.INJECTION["seen"] or {}), detail_ok=json.dumps(RT.INJECTION["seen"], sort_keys=True)))
                saved = json.load(open(os.path.join(out_dir, "adapter_config.json")))
                checks.append(chk("R2T04 the saved adapter_config.json equals the original LoRA settings plus the aLoRA invocation tokens", S.saved_config_problems(saved)))
                summ = trainer.audit.summary()
                o["aLoRA_forward_audit"] = summ
                o["weights"] = trainer.r2.get("weights")
                checks.append(chk(f"R2T05 every real forward pass: PEFT passed the independently computed offsets to all 280 modules, supervised tokens inside the active window "
                                  f"({summ['train_forwards']} training, {summ['eval_forwards']} evaluation passes)", F.audit_problems(summ, manifest["n_train"], manifest["n_val"])))
                checks.append(chk("R2T06 LoRA A/B weights changed after the optimizer steps", S.weight_change_problems(trainer.r2.get("weights") or {})))
                ev = o.get("eval_metrics_history") or []
                checks.append(chk("R2T07 evaluation loss finite in every epoch", [] if ev and all(isinstance(h.get("eval_loss"), float) and h["eval_loss"] == h["eval_loss"] and abs(h["eval_loss"]) != float("inf") for h in ev) else ["missing or non-finite eval loss"]))
                checks.append(chk("R2T08 expected data and schedule: 6250 / 695 rows, 1173 optimizer steps",
                                  ([] if o["global_step"] == manifest["total_steps"] == F.RS.FULL_TOTAL_STEPS else [f"global_step {o['global_step']} vs manifest {manifest['total_steps']}"])
                                  + ([] if o["dataset_sizes"] == {"train": manifest["n_train"], "eval": manifest["n_val"]} else [f"dataset sizes {o['dataset_sizes']}"])))
                # matched-regime verification of the saved adapter (the smoke's verified code, unchanged)
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
                tok.pad_token, tok.padding_side = tok.eos_token, "right"
                tmam, _, _ = C.load_original(os.path.join(HERE, "..", "..", "original_training", "scripts", "train_lora.py"))
                prow = full_probe_rows(lines, manifest["n_train"], tok, tmam)
                if len(prow) < 3:
                    phases["verification"] = f"only {len(prow)} usable probe rows"
                else:
                    diag, dchecks = SM.diagnostics(trainer, snapshot, out_dir, prow, tok.eos_token_id, RT)
                    checks += dchecks
                bad = [c["name"] for c in checks if not c["ok"] and c["essential"]]
                if bad and phases["verification"] is None:
                    phases["verification"] = f"{len(bad)} essential check(s) failed: " + "; ".join(bad)
    except (Exception, SystemExit) as e:
        phases["training" if phases["preflight"] is None and not o else "verification"] = f"unexpected {type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        try:
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        status, code = Q.r1_final_status(phases, checks)
        warnings = [c["name"] for c in checks if not c["ok"] and not c["essential"]]
        for name, obj in (("observations.json", o), ("diagnostics.json", diag), ("checks.json", checks),
                          ("status.json", {"status": status, "exit_code": code, "phases": phases, "warnings": warnings, "run_id": A.run_id, "purpose": F.PURPOSE,
                                           "wall_seconds": round(time.time() - t0, 1), "n_train": manifest.get("n_train"), "n_val": manifest.get("n_val"), "total_steps": manifest.get("total_steps"),
                                           "evaluated": False, "note": "R2 aLoRA full TRAINING record. Not evaluated: the Test set is used only by the separate evaluation step."})):
            try:
                P.write_json_exclusive(os.path.join(run_dir, name), obj)
            except OSError as e:
                print(f"could not write {name}: {e}", file=sys.stderr)
        try:
            P.write_json_exclusive(os.path.join(run_dir, "checksums.json"), {"sha256": checksums(run_dir)})
        except OSError as e:
            print(f"could not write checksums.json: {e}", file=sys.stderr)
        for c in checks:
            print(("PASS " if c["ok"] else ("FAIL " if c["essential"] else "WARN ")) + c["name"] + ("" if c["ok"] else f"  [{c['detail']}]"))
        print(f"R2 FULL STATUS: {status} (exit {code}); run dir {run_dir}")
    sys.exit(code)


if __name__ == "__main__":
    main()
