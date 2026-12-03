#!/usr/bin/env python3
"""R1 evaluation: identify and freeze the R1 final adapter (CPU, stdlib only, reads the training run, hashes the adapter files, writes ONE new JSON, loads no model).

  python eval_r1_preflight.py identify --train-run-dir ~/ibm-benchson/r1_runs/r1-25046669-r0 --adapter-dir ~/ibm-benchson/r1_runs/r1-25046669-r0/train_output \\
         --out ~/ibm-benchson/eval_runs_r1/identity-r1-25046669.json [--r0-eval-run-dir ~/ibm-benchson/eval_runs/eval-r0-25042347-r0]

Checks (all must pass, exit 2 otherwise): the adapter is the final adapter of the completed FULL R1 run (not a checkpoint, epoch snapshot, smoke or R0 adapter); the run recorded 6250/695 rows and 1173
steps and no failed phase; the adapter is plain LoRA of the original recipe with a complete safetensors file; it differs from R0's adapter; the planned lm-eval command equals R0's (when --r0-eval-run-dir is
given, the command.json that run recorded). If the output file does not exist it is created; if it exists (a retry) it is reused only when it equals, field for field, the record that would be written now, otherwise the run aborts. Nothing existing is modified. The evaluation job re-hashes the adapter against this file before it starts.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_r0_plan as E  # noqa: E402
import eval_r1_plan as Q  # noqa: E402
import smoke_plan as P  # noqa: E402


def _json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def identify(train_run_dir, adapter_dir, out, r0_eval_run_dir=None):
    checks = []

    def add(name, probs):
        checks.append({"name": name, "ok": not probs, "detail": "; ".join(probs)})

    run = os.path.realpath(train_run_dir)
    add("adapter location: exactly <r1_runs>/r1-<job>-r<k>/train_output of the full R1 job", Q.adapter_location_problems(adapter_dir, train_run_dir))
    try:
        status, meta = _json(os.path.join(run, "status.json")), _json(os.path.join(run, "run_metadata.json"))
        obs = _json(os.path.join(run, "observations.json")) if os.path.isfile(os.path.join(run, "observations.json")) else {}
    except (OSError, ValueError) as e:
        add("training run files readable (status.json, run_metadata.json)", [repr(e)])
        return {"ok": False, "checks": checks}, None
    add("training run: completed FULL run, 6250 / 695 rows, 1173 steps, no failed phase, wrapper output dir = this adapter", Q.train_run_problems(status, meta, adapter_dir, os.path.basename(run)))
    add("adapter: plain LoRA of the original recipe, complete safetensors, pinned base revision", E.adapter_problems(adapter_dir) if os.path.isdir(adapter_dir) else ["adapter directory missing"])
    try:
        files = E.adapter_snapshot(adapter_dir)
        cfg = _json(os.path.join(adapter_dir, "adapter_config.json"))
    except (OSError, ValueError) as e:
        add("adapter files hashable", [repr(e)])
        return {"ok": False, "checks": checks}, None
    add("adapter differs from R0's adapter", [] if files.get("adapter_model.safetensors") != Q.R0_ADAPTER_SHA256 else ["same sha256 as R0's adapter_model.safetensors"])
    snaps = sorted(os.listdir(os.path.join(run, "epoch_snapshots"))) if os.path.isdir(os.path.join(run, "epoch_snapshots")) else []
    argv = Q.r1_lm_eval_argv(os.path.realpath(adapter_dir), "<TASKS>", "<OUT>")
    if r0_eval_run_dir:
        try:
            r0cmd = _json(os.path.join(r0_eval_run_dir, "command.json"))["cmd"]
            add("planned lm-eval command equals R0's recorded command (except adapter, task directory, output path)", Q.protocol_problems(argv, r0cmd))
        except (OSError, ValueError, KeyError) as e:
            add("R0 evaluation command readable", [repr(e)])
    ident = Q.build_identity(run, adapter_dir, files, cfg, status, meta, obs, snaps)
    ident["planned_lm_eval_argv_normalised"] = Q._normalised(argv, None)
    ident["r0_eval_run_compared"] = os.path.realpath(r0_eval_run_dir) if r0_eval_run_dir else None
    ok = all(c["ok"] for c in checks)
    if ok:
        if os.path.lexists(out):
            # retry: reuse the frozen record only when it equals what would be written now; never overwrite, never delete
            try:
                with open(out, encoding="utf-8") as f:
                    existing = json.load(f)
            except (OSError, ValueError) as e:
                existing, probs = None, [f"the existing identity record is unreadable or corrupted: {e!r}"]
            else:
                probs = Q.existing_identity_problems(existing, ident)
            add("existing identity record equals the current training run, adapter hashes, manifest and evaluation configuration (reused, not rewritten)", probs)
            ok = not probs
        else:
            P.write_json_exclusive(out, ident)
    return {"ok": ok, "checks": checks}, ident


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("identify")
    a.add_argument("--train-run-dir", required=True)
    a.add_argument("--adapter-dir", required=True)
    a.add_argument("--out", required=True, help="created if absent; an existing record is reused only if it matches exactly, never overwritten")
    a.add_argument("--r0-eval-run-dir", default=None)
    args = ap.parse_args(argv)
    rep, ident = identify(args.train_run_dir, args.adapter_dir, os.path.abspath(args.out), args.r0_eval_run_dir)
    for c in rep["checks"]:
        print(("PASS " if c["ok"] else "FAIL ") + c["name"] + ("" if c["ok"] else f"  -> {c['detail']}"))
    if rep["ok"]:
        print(f"adapter_model.safetensors sha256 {ident['adapter_model_sha256']}")
        print(f"best_model_checkpoint {ident['best_model_checkpoint']} (best_metric {ident['best_metric']}); global_step {ident['global_step']}; epoch snapshot dirs {ident['epoch_snapshot_dirs_present']}")
        print(f"identity record: {args.out}")
    print("R1 ADAPTER IDENTITY OK" if rep["ok"] else "R1 ADAPTER IDENTITY FAILED")
    return 0 if rep["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
