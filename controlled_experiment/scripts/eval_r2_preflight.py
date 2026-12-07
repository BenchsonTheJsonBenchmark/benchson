#!/usr/bin/env python3
"""R2 evaluation, CPU preflight (stdlib + R0's preflight; reads only, loads no model, generates nothing).

  python eval_r2_preflight.py identify --train-run-dir ~/ibm-benchson/r2_runs/r2-25101417-r0 --adapter-dir <that>/train_output --out ~/ibm-benchson/eval_runs_r2/identity-r2-25101417.json [--r0-eval-run-dir ...]
  python eval_r2_preflight.py prepare  --out-dir <new dir> --adapter-dir <adapter> --default-snapshot --pin-revision --load-tasks --require-runtime --repo <root>

identify: the adapter is the final adapter of the completed FULL R2 run (status COMPLETED, no warnings, every training check passing, checksums equal, 6250/695/1173), is the aLoRA of the recorded recipe,
differs from R0's, equals the best checkpoint when that directory is present, and the planned lm-eval command equals R0's. Freezes the record (new file; a retry reuses it only if identical).
prepare: R0's own evaluation preflight, run with R0's adapter guard replaced in memory by the aLoRA-aware one (everything else in R0's preflight is unchanged).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_r0_plan as E  # noqa: E402
import eval_r0_preflight as PF  # noqa: E402
import eval_r2_plan as Q  # noqa: E402
import smoke_plan as P  # noqa: E402


def _json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def install_adapter_guard():
    E.adapter_problems = Q.adapter_problems


def identify(train_run_dir, adapter_dir, out, r0_eval_run_dir=None, retro_record=None):
    checks = []

    def add(name, probs):
        checks.append({"name": name, "ok": not probs, "detail": "; ".join(probs)})

    run = os.path.realpath(train_run_dir)
    add("adapter location: exactly <r2_runs>/r2-<job>-r<k>/train_output of the full R2 job", Q.adapter_location_problems(adapter_dir, train_run_dir))
    try:
        status, meta = _json(os.path.join(run, "status.json")), _json(os.path.join(run, "run_metadata.json"))
        tchecks, sums = _json(os.path.join(run, "checks.json")), _json(os.path.join(run, "checksums.json"))
        gate = _json(os.path.join(run, "gate.json"))
        obs = _json(os.path.join(run, "observations.json"))
        files = E.adapter_snapshot(adapter_dir)
        cfg = _json(os.path.join(adapter_dir, "adapter_config.json"))
        retro = _json(retro_record) if retro_record else None
        retro_sha = P.sha256_file(retro_record) if retro_record else None
    except (OSError, ValueError) as e:
        add("training run files readable (status, run_metadata, checks, checksums, gate, observations, adapter)", [repr(e)])
        return {"ok": False, "checks": checks}, None
    add("training run: clean COMPLETED full run, all checks passing, checksums equal, 6250 / 695 rows, 1173 steps", Q.train_run_problems(status, meta, tchecks, sums, files, adapter_dir, os.path.basename(run), gate, retro, run))
    add("adapter: aLoRA of the recorded recipe (invocation tokens), complete safetensors, pinned base revision", Q.adapter_problems(adapter_dir))
    add("adapter differs from R0's adapter", [] if files.get("adapter_model.safetensors") != Q.Q.R0_ADAPTER_SHA256 else ["same sha256 as R0's adapter_model.safetensors"])
    snaps = sorted(os.listdir(os.path.join(run, "epoch_snapshots"))) if os.path.isdir(os.path.join(run, "epoch_snapshots")) else []
    best_dir = obs.get("best_model_checkpoint")
    best_sha = None
    if best_dir and os.path.isfile(os.path.join(best_dir, "adapter_model.safetensors")):
        best_sha = P.sha256_file(os.path.join(best_dir, "adapter_model.safetensors"))
    ident = Q.build_identity(run, adapter_dir, files, cfg, status, meta, obs, snaps, best_sha, retro_sha if status.get("status") != "COMPLETED" else None)
    add("final adapter equals the adapter of the Trainer's best checkpoint (when that directory is present)", Q.best_checkpoint_problems(ident))
    argv = Q.r2_lm_eval_argv(os.path.realpath(adapter_dir), "<TASKS>", "<OUT>")
    if r0_eval_run_dir:
        try:
            add("planned lm-eval command equals R0's recorded command (except adapter, task directory, output path)", Q.protocol_problems(argv, _json(os.path.join(r0_eval_run_dir, "command.json"))["cmd"]))
        except (OSError, ValueError, KeyError) as e:
            add("R0 evaluation command readable", [repr(e)])
    ident["planned_lm_eval_argv_normalised"] = Q.Q._normalised(argv, None)
    ident["r0_eval_run_compared"] = os.path.realpath(r0_eval_run_dir) if r0_eval_run_dir else None
    ok = all(c["ok"] for c in checks)
    if ok:
        if os.path.lexists(out):
            try:
                existing, probs = _json(out), None
                probs = Q.existing_identity_problems(existing, ident)
            except (OSError, ValueError) as e:
                probs = [f"the existing identity record is unreadable or corrupted: {e!r}"]
            add("existing identity record equals the current training run and adapter (reused, not rewritten)", probs)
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
    a.add_argument("--out", required=True)
    a.add_argument("--r0-eval-run-dir", default=None)
    a.add_argument("--retro-record", default=None, help="r2_retro_verification.json: only for a run whose status is FAILED_VERIFICATION because of the historical R2T05 clause (job 25101417)")
    p = sub.add_parser("prepare")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--adapter-dir", required=True)
    p.add_argument("--default-snapshot", action="store_true")
    p.add_argument("--snapshot-dir")
    p.add_argument("--pin-revision", action="store_true")
    p.add_argument("--load-tasks", action="store_true")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--require-runtime", action="store_true")
    p.add_argument("--repo", default=PF.REPO)
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        install_adapter_guard()
        fwd = ["prepare", "--out-dir", args.out_dir, "--adapter-dir", args.adapter_dir, "--repo", args.repo]
        for flag, on in (("--default-snapshot", args.default_snapshot), ("--pin-revision", args.pin_revision), ("--load-tasks", args.load_tasks), ("--gpu", args.gpu), ("--require-runtime", args.require_runtime)):
            if on:
                fwd.append(flag)
        if args.snapshot_dir:
            fwd += ["--snapshot-dir", args.snapshot_dir]
        return PF.main(fwd)
    rep, ident = identify(args.train_run_dir, args.adapter_dir, os.path.abspath(args.out), args.r0_eval_run_dir, args.retro_record)
    for c in rep["checks"]:
        print(("PASS " if c["ok"] else "FAIL ") + c["name"] + ("" if c["ok"] else f"  -> {c['detail']}"))
    if rep["ok"]:
        print(f"adapter_model.safetensors sha256 {ident['adapter_model_sha256']}")
        print(f"best_model_checkpoint {ident['best_model_checkpoint']} (best_metric {ident['best_metric']}); global_step {ident['global_step']}; alora tokens {ident['adapter_config']['alora_invocation_tokens']}")
        print(f"identity record: {args.out}")
    print("R2 ADAPTER IDENTITY OK" if rep["ok"] else "R2 ADAPTER IDENTITY FAILED")
    return 0 if rep["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
