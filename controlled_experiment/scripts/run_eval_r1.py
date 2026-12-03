"""R1 benchmark evaluation runner (EVALUATION ONLY): a guard around the UNCHANGED R0 evaluation runner (run_eval_r0.main, --mode r0 = "adapter attached").

Before anything is created it refuses unless: the results location is <...>/eval_runs_r1/eval-r1-<job>-r<n> (never eval_runs, where R0's evaluation lives); the adapter is the final adapter of the completed
full R1 training run; the adapter files are byte-identical to the identity record frozen by `eval_r1_preflight.py identify`. It then runs R0's runner with exactly R0's settings (no --limit, no --smoke-limit,
revision pinned as in R0) and writes r1_context.json (the identity record) into the new run directory. Same exit codes as run_eval_r0.py; 2 also means "refused, nothing was created".
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_r0_plan as E  # noqa: E402
import eval_r1_plan as Q  # noqa: E402
import run_eval_r0 as R  # noqa: E402
import smoke_plan as P  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-run-dir", required=True)
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--identity-json", required=True)
    ap.add_argument("--out-base", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--snapshot-dir", default=None)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--preflight-only", action="store_true", help="R0 runner's preflight (loads no model, generates nothing)")
    args = ap.parse_args(argv)
    refuse = Q.eval_location_problems(args.out_base, args.run_id) + Q.adapter_location_problems(args.adapter_dir, args.train_run_dir)
    ident = None
    try:
        with open(args.identity_json, encoding="utf-8") as f:
            ident = json.load(f)
        refuse += Q.identity_problems(ident, E.adapter_snapshot(args.adapter_dir), args.adapter_dir)
    except (OSError, ValueError) as e:
        refuse.append(f"cannot read the identity record or the adapter: {e!r}")
    if refuse:
        print("R1 EVALUATION REFUSED (nothing was created):\n  " + "\n  ".join(refuse), file=sys.stderr)
        return 2
    adapter = os.path.abspath(args.adapter_dir)
    a = ["--mode", "r0", "--adapter-dir", adapter, "--out-base", os.path.abspath(args.out_base), "--run-id", args.run_id, "--repo", args.repo, "--pin-revision"]
    if args.snapshot_dir:
        a += ["--snapshot-dir", args.snapshot_dir]
    if args.preflight_only:
        a.append("--preflight-only")
    code = R.main(a)
    run_dir = os.path.join(os.path.abspath(args.out_base), args.run_id)
    if os.path.isdir(run_dir):
        try:
            P.write_json_exclusive(os.path.join(run_dir, "r1_context.json"), {"identity": ident, "identity_json": os.path.abspath(args.identity_json), "evaluation_exit_code": code,
                                                                            "note": "R1 evaluation = the unchanged R0 evaluation protocol applied to the R1 final adapter"})
        except OSError as e:
            print(f"could not write r1_context.json: {e}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
