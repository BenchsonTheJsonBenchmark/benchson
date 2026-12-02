"""R0 benchmark evaluation runner (EVALUATION ONLY).

Runs the original Benchson protocol (`lm_eval --tasks benchson_tiers`, same flags as June, 21 tier tasks, TEST split) against the R0 adapter, or against the base model
(--mode base, control). It contains no training code, never writes into the adapter directory, and reads only the test split.

Exit codes: 0 completed (or completed with non-essential warnings), 2 preflight failed, 3 lm-eval failed, 4 verification failed.
--smoke-limit N evaluates N rows per task and is NOT comparable to June; the status is then SMOKE_ONLY_COMPLETED.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import smoke_plan as P
import eval_r0_plan as E
import eval_r0_preflight as PF


def write_json(path, obj):
    with open(path, "x") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
        f.write("\n")


def build_predictions(samples):
    rows = []
    for t in sorted(samples):
        for s in sorted(samples[t], key=lambda x: x.get("doc_id", 0)):
            fr = s.get("filtered_resps") or s.get("resps")
            while isinstance(fr, list) and fr:
                fr = fr[0]
            doc = s.get("doc") or {}
            rows.append({"task": t, "doc_id": s.get("doc_id"), "name": doc.get("name"), "prediction": fr, "target": s.get("target"),
                         "doc_hash": s.get("doc_hash"), "prompt_hash": s.get("prompt_hash"), "target_hash": s.get("target_hash"),
                         **{m: s[m] for m in E.METRICS if m in s}})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("r0", "base"), default="r0")
    ap.add_argument("--adapter-dir", help="required for --mode r0; read-only")
    ap.add_argument("--out-base", required=True, help="existing absolute directory; the run directory <out-base>/<run-id> must not exist")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--snapshot-dir", help="local HF snapshot of the pinned base revision (completeness check only)")
    ap.add_argument("--smoke-limit", type=int)
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--pin-revision", action="store_true", help="adds revision=<pinned sha> to model_args (a documented deviation from June's 'main'); default off")
    ap.add_argument("--repo", default=PF.REPO)
    args = ap.parse_args(argv)
    if args.mode == "r0" and not args.adapter_dir:
        ap.error("--adapter-dir is required for --mode r0")
    adapter = os.path.abspath(args.adapter_dir) if args.mode == "r0" else None

    run_dir = P.create_run_dir(args.out_base, args.run_id)
    status = {"mode": args.mode, "smoke_limit": args.smoke_limit, "started_unix": time.time(), "adapter_dir": adapter, "phases": {}}
    phases = status["phases"]

    def finish(code_name, code, checks=()):
        status.update({"status": code_name, "finished_unix": time.time(), "checks": list(checks)})
        write_json(os.path.join(run_dir, "status.json"), status)
        print(code_name)
        return code

    snapshot = args.snapshot_dir or PF.default_snapshot_dir()          # always checked on BGU: an incomplete or mismatched cache must stop the run before any model load
    prep = PF.prepare(os.path.join(run_dir, "prep"), args.repo, adapter, snapshot, args.pin_revision, load_tasks=True, gpu=True, require_runtime=True)
    for c in prep["checks"]:
        print(("PASS " if c["ok"] else "FAIL ") + c["name"] + ("" if c["ok"] else f"  -> {c['detail']}"))
    if not prep["ok"]:
        phases["preflight"] = "failed"
        return finish("FAILED_PREFLIGHT", 2, prep["checks"])
    if args.preflight_only:
        return finish("PREFLIGHT_ONLY_OK", 0, prep["checks"])

    margs = E.model_args(adapter, args.pin_revision)
    probs = E.margs_problems(margs, adapter) if not args.pin_revision else []
    if probs:
        phases["preflight"] = "; ".join(probs)
        return finish("FAILED_PREFLIGHT", 2)
    out_dir = os.path.join(run_dir, "lm_eval_out")
    argv_ = E.lm_eval_argv(margs, prep["tasks_dir"], out_dir, args.smoke_limit)
    cmd = [sys.executable, "-m", "lm_eval", *argv_]
    write_json(os.path.join(run_dir, "command.json"), {"cmd": cmd, "env": {k: os.environ.get(k) for k in ("HF_HOME", "HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "CUDA_VISIBLE_DEVICES")},
                                                      "adapter_sha256_before": E.adapter_snapshot(adapter) if adapter else None, "prepare_facts": prep["facts"],
                                                      "pin_revision": args.pin_revision, "model_provenance": E.model_provenance(snapshot)})
    before = E.adapter_snapshot(adapter) if adapter else None
    with open(os.path.join(run_dir, "lm_eval.log"), "x") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        phases["evaluation"] = f"lm_eval exited with {rc}"
        return finish("FAILED_EVALUATION", 3)
    after = E.adapter_snapshot(adapter) if adapter else None

    try:
        res_files, smp_files = E.find_outputs(out_dir)
        if len(res_files) != 1:
            raise P.SmokeError(f"expected exactly one results file, found {len(res_files)}")
        res = json.loads(E._read(res_files[0]))
        samples = {t: E.read_samples(f) for t, f in E.samples_by_task(smp_files).items()}
        june = json.loads(E._read(PF.paths(args.repo)["ref"]["v2"]))
        utils_src = E._read(PF.paths(args.repo)["utils"])
        june_base = json.loads(E._read(PF.paths(args.repo)["ref"]["base"]))
        exp = E.expected_inputs(adapter, snapshot, june_base)
        exp_problems = exp.pop("problems")
        preds = build_predictions(samples)
        checks = E.verify_eval(june, res, samples, before, after, adapter, utils_src, mode=args.mode, smoke_limit=args.smoke_limit, pin_revision=args.pin_revision,
                               predictions=preds, **exp)
        if exp_problems:
            checks.append({"name": "expected-value derivation from the adapter and base model files", "ok": False, "essential": adapter is not None, "detail": "; ".join(exp_problems)})
        with open(os.path.join(run_dir, "predictions.jsonl"), "x", encoding="utf-8") as f:
            for r in preds:
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        if args.smoke_limit is None:
            cmp_ = E.compare(june, res)
            if args.mode == "r0":
                flags = {t: [int(s["exact_match"]) for s in samples[t]] for t in E.hard_tasks()}
                kn = {t: (E.june_baseline(june)["per_task"][t]["k"], E.june_baseline(june)["per_task"][t]["n"]) for t in E.hard_tasks()}
                cmp_["bootstrap_test_sampling_only"] = E.bootstrap_difference(flags, kn)
            write_json(os.path.join(run_dir, "comparison_vs_june_v2.json"), cmp_)
            write_json(os.path.join(run_dir, "r0_aggregates.json"), E.june_baseline(res))
    except (OSError, ValueError, KeyError, P.SmokeError) as e:
        phases["verification"] = repr(e)
        return finish("FAILED_VERIFICATION", 4)
    name, code = E.eval_final_status(phases, checks, smoke=args.smoke_limit is not None)
    for c in checks:
        print(("PASS " if c["ok"] else ("FAIL " if c["essential"] else "WARN ")) + c["name"] + ("" if c["ok"] else f"  -> {c['detail']}"))
    return finish(name, code, checks)


if __name__ == "__main__":
    sys.exit(main())
