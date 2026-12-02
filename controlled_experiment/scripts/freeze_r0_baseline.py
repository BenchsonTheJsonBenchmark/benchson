#!/usr/bin/env python3
"""Freeze the R0 baseline as ONE machine-readable record (stdlib only, read-only, writes a new JSON file with exclusive create).

It records, from files that exist (nothing typed by hand): the sha256 of every R0 training-run file, the facts of the training run (job, status, steps, losses, best checkpoint, data sha,
split, TrainingArguments, LoRA, optimizer), the adapter files (sha256 of the weights when they are present), the evaluation run (status, verification checks, the aggregates and the
comparison with June when the evaluation run directory is given), and the sha256 of the June reference files and of the original scripts. Missing inputs are listed under `not_provided`,
never guessed. Run it on the Mac for the parts that exist locally and again on BGU with --eval-run-dir and --adapter-dir for the complete record.

  python3 freeze_r0_baseline.py --r0-run-dir r0_results/r0-24563938-r0 --out controlled_experiment/manifests/r0_frozen_baseline.json
  python3 freeze_r0_baseline.py --r0-run-dir ~/ibm-benchson/r0_runs/r0-24563938-r0 --adapter-dir ~/ibm-benchson/r0_runs/r0-24563938-r0/train_output \\
      --eval-run-dir ~/ibm-benchson/eval_runs/eval-r0-25042347-r0 --out ~/ibm-benchson/r0_frozen_baseline_bgu.json
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
TRAIN_FILES = ("status.json", "checks.json", "observations.json", "run_metadata.json", "r0_manifest.json", "wrapper_report.json", "preflight.json")
EVAL_FILES = ("status.json", "command.json", "comparison_vs_june_v2.json", "r0_aggregates.json", "predictions.jsonl", "lm_eval.log")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def hashes(directory, names):
    return {n: sha(os.path.join(directory, n)) for n in names if os.path.isfile(os.path.join(directory, n))}


class ProvenanceError(Exception):
    """The training input / manifest provenance is missing or contradictory. Nothing is guessed or copied."""


def _data_path(argv, what):
    """The value of --data_path in an argument list; error when absent or ambiguous."""
    vals = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--data_path"]
    if len(vals) != 1:
        raise ProvenanceError(f"{what}: expected exactly one --data_path, found {len(vals)}")
    return vals[0]


def resolve_manifest(run_dir, override=None):
    """Locate the manifest of the dataset the training job really used and prove it belongs to that job.

    Training input path = --data_path recorded in run_metadata.json (wrapper_argv) AND wrapper_report.json (train_lora_args); they must agree. The manifest is
    --manifest if given, else r0_manifest.json next to that input file, else (only when the input directory is not reachable here, e.g. on the Mac) the copy inside the run directory.
    Whatever is found must match the hashes the job recorded: sha256(manifest) == run_metadata.manifest_sha256, manifest.data_sha256 == run_metadata.data_sha256, manifest.data_file == the input
    file name, and, when the input file is reachable, sha256(input file) == manifest.data_sha256. Returns (manifest dict, provenance record); raises ProvenanceError otherwise."""
    meta, wrap = load(os.path.join(run_dir, "run_metadata.json")), load(os.path.join(run_dir, "wrapper_report.json"))
    p_meta, p_wrap = _data_path(meta.get("wrapper_argv") or [], "run_metadata.json wrapper_argv"), _data_path(wrap.get("train_lora_args") or [], "wrapper_report.json train_lora_args")
    if p_meta != p_wrap:
        raise ProvenanceError(f"run_metadata.json and wrapper_report.json disagree on the training input: {p_meta} vs {p_wrap}")
    data_path, data_dir = p_meta, os.path.dirname(p_meta)
    if override:
        path, source = os.path.abspath(override), "override"
    elif os.path.isfile(os.path.join(data_dir, "r0_manifest.json")):
        path, source = os.path.join(data_dir, "r0_manifest.json"), "data_dir"
    elif not os.path.isdir(data_dir) and os.path.isfile(os.path.join(run_dir, "r0_manifest.json")):
        path, source = os.path.join(run_dir, "r0_manifest.json"), "run_dir_copy (training input directory not reachable here; accepted only if its sha256 equals the one the job recorded)"
    else:
        raise ProvenanceError(f"no manifest: expected {os.path.join(data_dir, 'r0_manifest.json')} (next to the training input recorded by the job); pass --manifest to point at it")
    if not os.path.isfile(path):
        raise ProvenanceError(f"manifest not found: {path}")
    man_sha = sha(path)
    man = load(path)
    checks = []

    def need(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            raise ProvenanceError(f"{name}: {detail} (manifest {path})")

    need("run_metadata.json records manifest_sha256", bool(meta.get("manifest_sha256")), "missing")
    need("manifest sha256 equals the one the job recorded", man_sha == meta.get("manifest_sha256"), f"{man_sha} vs recorded {meta.get('manifest_sha256')}")
    need("run_metadata.json records data_sha256", bool(meta.get("data_sha256")), "missing")
    need("manifest data_sha256 equals the one the job recorded", man.get("data_sha256") == meta.get("data_sha256"), f"{man.get('data_sha256')} vs recorded {meta.get('data_sha256')}")
    need("manifest data_file is the training input file", man.get("data_file") == os.path.basename(data_path), f"{man.get('data_file')} vs {os.path.basename(data_path)}")
    data_checked = os.path.isfile(data_path)
    if data_checked:
        need("training input file sha256 equals the manifest's", sha(data_path) == man.get("data_sha256"), f"{data_path}")
    need("script hash recorded by the wrapper equals the manifest's original_train_lora_sha256", wrap.get("train_script_sha256") == man.get("original_train_lora_sha256"),
         f"{wrap.get('train_script_sha256')} vs {man.get('original_train_lora_sha256')}")
    return man, {"manifest_path": path, "manifest_sha256": man_sha, "manifest_source": source, "training_input_path": data_path, "training_input_sha256_recomputed": data_checked,
                 "checks": checks}


def training_facts(run_dir, man, provenance):
    o, st, cks = load(os.path.join(run_dir, "observations.json")), load(os.path.join(run_dir, "status.json")), load(os.path.join(run_dir, "checks.json"))
    meta = load(os.path.join(run_dir, "run_metadata.json"))
    if (o.get("dataset_sizes") or {}) != {"train": man.get("n_train"), "eval": man.get("n_eval")} or o.get("global_step") != man.get("total_steps"):
        raise ProvenanceError(f"observations.json (sizes {o.get('dataset_sizes')}, steps {o.get('global_step')}) contradict the manifest (n_train {man.get('n_train')}, n_eval {man.get('n_eval')}, total_steps {man.get('total_steps')})")
    keep = ("num_train_epochs", "per_device_train_batch_size", "gradient_accumulation_steps", "learning_rate", "lr_scheduler_type", "warmup_steps", "bf16", "seed", "optim", "weight_decay",
            "max_grad_norm", "adam_beta1", "adam_beta2", "adam_epsilon", "eval_strategy", "save_strategy", "save_total_limit", "load_best_model_at_end", "metric_for_best_model")
    return {"run_id": st.get("run_id"), "status": st.get("status"), "exit_code": st.get("exit_code"), "slurm_job_id": (meta.get("env") or {}).get("SLURM_JOB_ID"),
            "essential_checks": {"total": sum(1 for c in cks if c.get("essential")), "passed": sum(1 for c in cks if c.get("essential") and c.get("ok"))},
            "warnings": st.get("warnings"), "global_step": o.get("global_step"), "dataset_sizes": o.get("dataset_sizes"), "eval_losses": [m.get("eval_loss") for m in o.get("eval_metrics_history", [])],
            "best_model_checkpoint": o.get("best_model_checkpoint"), "best_metric": o.get("best_metric"), "train_runtime_seconds": o.get("train_runtime_seconds"),
            "peak_allocated_bytes": o.get("peak_allocated_bytes"), "trainable_params": o.get("trainable_params"), "all_params": o.get("all_params"),
            "training_args": {k: (o.get("training_args_full") or {}).get(k, (o.get("training_args") or {}).get(k)) for k in keep}, "lora_config": o.get("lora_config"),
            "optimizer_facts": o.get("optimizer_facts"), "zero_stats": o.get("zero_stats"), "data_file": man.get("data_file"), "data_sha256": man.get("data_sha256"),
            "split": man.get("split"), "n_train": man.get("n_train"), "n_eval": man.get("n_eval"), "total_steps": man.get("total_steps"), "model": man.get("model"), "revision": man.get("revision"),
            "original_train_lora_sha256": man.get("original_train_lora_sha256"), "script_sha256": meta.get("script_sha256"), "versions": meta.get("versions"),
            "gpu": {k: (meta.get("gpu") or {}).get(k) for k in ("name", "compute_cap", "memory_total_mib", "driver_version")}, "lora_init_seeded": meta.get("lora_init_seeded"),
            "deviations": man.get("deviations")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--r0-run-dir", required=True)
    ap.add_argument("--adapter-dir", default=None, help="the saved final adapter (train_output of the training run)")
    ap.add_argument("--eval-run-dir", default=None)
    ap.add_argument("--repo", default=REPO, help="root holding original_training/ (default: derived from this script's location)")
    ap.add_argument("--reverify", default=None, help="the <eval-run-dir>.reverify.json written by verify_eval_run.py (hashed and embedded)")
    ap.add_argument("--manifest", default=None, help="explicit r0_manifest.json of the training input (default: resolved from the job's recorded training input path)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    repo = os.path.abspath(a.repo)
    run = os.path.abspath(a.r0_run_dir)
    rec = {"format": "r0-frozen-baseline/1", "purpose": "frozen record of the verified R0 baseline; every value below is read from the named files", "not_provided": []}
    try:
        man, prov = resolve_manifest(run, a.manifest)
        facts = training_facts(run, man, prov)
    except (ProvenanceError, OSError, ValueError, KeyError) as e:
        print(f"FREEZE FAILED, provenance: {e}", file=sys.stderr)
        return 2
    rec["training_run"] = {"dir_name": os.path.basename(run), "file_sha256": hashes(run, TRAIN_FILES), "log_sha256": hashes(run, [f for f in os.listdir(run) if f.endswith(".out")]),
                           "facts": facts, "manifest_provenance": prov}
    to = os.path.join(run, "train_output")
    ck = sorted(d for d in os.listdir(to) if d.startswith("checkpoint-")) if os.path.isdir(to) else []
    rec["training_run"]["checkpoints"] = {d: hashes(os.path.join(to, d), sorted(os.listdir(os.path.join(to, d)))) for d in ck}
    adapter_dir = os.path.abspath(a.adapter_dir) if a.adapter_dir else to
    ah = hashes(adapter_dir, ADAPTER_FILES) if os.path.isdir(adapter_dir) else {}
    rec["adapter"] = {"dir": adapter_dir, "file_sha256": ah, "weights_present": "adapter_model.safetensors" in ah}
    if "adapter_config.json" in ah:
        rec["adapter"]["config"] = load(os.path.join(adapter_dir, "adapter_config.json"))
    if not rec["adapter"]["weights_present"]:
        rec["not_provided"].append("adapter_model.safetensors (weights are on BGU; run this script there with --adapter-dir)")
    if a.eval_run_dir:
        ev = os.path.abspath(a.eval_run_dir)
        rec["evaluation_run"] = {"dir_name": os.path.basename(ev), "file_sha256": hashes(ev, EVAL_FILES), "status": load(os.path.join(ev, "status.json")) if os.path.isfile(os.path.join(ev, "status.json")) else None}
        lo = os.path.join(ev, "lm_eval_out")
        rec["evaluation_run"]["lm_eval_out_sha256"] = {os.path.relpath(os.path.join(d, n), ev): sha(os.path.join(d, n)) for d, _, ns in sorted(os.walk(lo)) for n in sorted(ns)} if os.path.isdir(lo) else {}
        if a.reverify:
            rec["evaluation_run"]["reverify_sha256"] = sha(a.reverify)
            rec["evaluation_run"]["reverify"] = load(a.reverify)
        else:
            rec["not_provided"].append("reverify report (run verify_eval_run.py and pass --reverify)")
        for n in ("r0_aggregates.json", "comparison_vs_june_v2.json"):
            if os.path.isfile(os.path.join(ev, n)):
                rec["evaluation_run"][n[:-5]] = load(os.path.join(ev, n))
    else:
        rec["not_provided"].append("evaluation run directory (job 25042347 is on BGU; run this script there with --eval-run-dir)")
    ref = os.path.join(repo, "original_training", "reference")
    rec["june_reference_sha256"] = hashes(ref, sorted(os.listdir(ref))) if os.path.isdir(ref) else {}
    rec["slurm_job_ids"] = {"training": (rec["training_run"]["facts"] or {}).get("slurm_job_id"), "evaluation": (os.path.basename(os.path.abspath(a.eval_run_dir)).split("-")[2] if a.eval_run_dir and os.path.basename(os.path.abspath(a.eval_run_dir)).count("-") >= 3 else None)}
    scripts = os.path.join(repo, "original_training", "scripts")
    rec["original_script_sha256"] = hashes(scripts, ("train_lora.py", "prepare_benchson_data.py", "train_alora.py")) if os.path.isdir(scripts) else {}
    with open(a.out, "x", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, sort_keys=True, default=str)
        f.write("\n")
    print(f"wrote {a.out}; not provided: {rec['not_provided']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
