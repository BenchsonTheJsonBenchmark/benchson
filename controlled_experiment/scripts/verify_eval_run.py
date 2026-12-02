"""Re-verify a finished R0 (or base-control) evaluation run offline, on CPU, from its run directory. READ-ONLY: it never runs lm-eval, loads no model, needs no GPU, no network and no
packages beyond the standard library; it writes one new JSON report next to (not inside) the run directory and refuses to overwrite anything.

It applies the same `verify_eval` the runner applies, to the files the run left behind (lm_eval_out/results_*.json, samples_*.jsonl, predictions.jsonl, command.json, status.json), plus:
  * the adapter directory is hashed NOW and compared with `adapter_sha256_before` recorded in command.json before the run (adapter unchanged since before the evaluation);
  * expected parameter count = June's base-run count + the adapter's tensor element count (safetensors header), cross-checked against the count derived from the base model's config.json and
    the adapter's r / target_modules;
  * base-model identity from the local snapshot (name = pinned revision, complete, refs/main) because lm-eval reports no model_sha offline.

Usage: python scripts/verify_eval_run.py --run-dir <run dir> [--adapter-dir <dir>] [--snapshot-dir <dir>] [--repo <repo>] [--out <new json>]
Exit codes: 0 no essential check failed (warnings and skips possible), 4 an essential check failed, 2 input unreadable.
"""
import argparse
import json
import os
import sys

import smoke_plan as P
import eval_r0_plan as E
import eval_r0_preflight as PF


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--adapter-dir", help="default: the adapter_dir recorded in the run's status.json")
    ap.add_argument("--snapshot-dir", help="default: the pinned snapshot in the local HF cache")
    ap.add_argument("--repo", default=PF.REPO)
    ap.add_argument("--out", help="default: <run-dir>.reverify.json (must not exist)")
    args = ap.parse_args(argv)
    run_dir = os.path.abspath(args.run_dir.rstrip("/"))
    out_path = os.path.abspath(args.out) if args.out else run_dir + ".reverify.json"
    if os.path.exists(out_path):
        print(f"refusing to overwrite {out_path}")
        return 2
    if os.path.commonpath([run_dir, out_path]) == run_dir:
        print("the report must be written outside the run directory")
        return 2
    try:
        status = json.loads(E._read(os.path.join(run_dir, "status.json")))
        command = json.loads(E._read(os.path.join(run_dir, "command.json")))
        mode = status["mode"]
        smoke_limit = status.get("smoke_limit")
        res_files, smp_files = E.find_outputs(os.path.join(run_dir, "lm_eval_out"))
        if len(res_files) != 1:
            raise P.SmokeError(f"expected exactly one results file, found {len(res_files)}")
        res = json.loads(E._read(res_files[0]))
        samples = {t: E.read_samples(f) for t, f in E.samples_by_task(smp_files).items()}
        preds = E.read_samples(os.path.join(run_dir, "predictions.jsonl"))
        pp = PF.paths(args.repo)
        june = json.loads(E._read(pp["ref"]["v2"]))
        june_base = json.loads(E._read(pp["ref"]["base"]))
        utils_src = E._read(pp["utils"])
    except (OSError, ValueError, KeyError, P.SmokeError) as e:
        print(f"cannot read the run: {e!r}")
        return 2
    adapter = os.path.abspath(args.adapter_dir) if args.adapter_dir else status.get("adapter_dir")
    if mode == "r0" and not adapter:
        print("no adapter directory recorded; pass --adapter-dir")
        return 2
    margs_str = next((a for a in command["cmd"] if "pretrained=" in a), "")
    pin = "revision=" in margs_str
    before = command.get("adapter_sha256_before")
    after = E.adapter_snapshot(adapter) if mode == "r0" else None
    snapshot = os.path.abspath(args.snapshot_dir) if args.snapshot_dir else PF.default_snapshot_dir()
    exp = E.expected_inputs(adapter if mode == "r0" else None, snapshot, june_base)
    exp_problems = exp.pop("problems")
    recorded = command.get("model_provenance")
    if recorded and recorded.get("snapshot_dir") and os.path.basename(recorded["snapshot_dir"].rstrip("/")) != os.path.basename(snapshot.rstrip("/")):
        exp_problems.append("snapshot recorded at run time differs from the one checked now")
    checks = E.verify_eval(june, res, samples, before, after, adapter, utils_src, mode=mode, smoke_limit=smoke_limit, pin_revision=pin, predictions=preds, **exp)
    if exp_problems:
        checks.append({"name": "expected-value derivation from the adapter and base model files", "ok": False, "essential": mode == "r0", "detail": "; ".join(exp_problems)})
    failed = [c for c in checks if not c["ok"] and c["essential"]]
    for c in checks:
        tag = "SKIP " if c.get("skipped") else ("PASS " if c["ok"] else ("FAIL " if c["essential"] else "WARN "))
        print(tag + c["name"] + ("" if c["ok"] and not c.get("skipped") else f"  -> {c['detail']}"))
    report = {"run_dir": run_dir, "mode": mode, "smoke_limit": smoke_limit, "recorded_status": status.get("status"), "pin_revision": pin, "adapter_dir": adapter,
              "adapter_sha256_before": before, "adapter_sha256_now": after, "snapshot_dir": snapshot, "provenance_now": exp["provenance"], "checks": checks,
              "essential_failures": [c["name"] for c in failed], "task_hash_selfcheck": E.task_hash_selfcheck(samples, res),
              "verdict": "SMOKE_ONLY_VERIFIED" if (smoke_limit is not None and not failed) else ("VERIFIED" if not failed else "FAILED_VERIFICATION")}
    with open(out_path, "x") as f:
        json.dump(report, f, indent=2, sort_keys=True, default=str)
        f.write("\n")
    print(report["verdict"], "->", out_path)
    return 4 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
