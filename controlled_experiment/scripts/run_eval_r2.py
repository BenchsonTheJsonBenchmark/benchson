"""R2 benchmark evaluation runner (EVALUATION ONLY): a guard around the UNCHANGED R0 evaluation runner (run_eval_r0.main, --mode r0 = "adapter attached"), as run_eval_r1.py is for R1.

Before anything is created it refuses unless: results go to <...>/eval_runs_r2/eval-r2-<job>-r<n>; the adapter is the final adapter of the completed FULL R2 training run (clean COMPLETED, every training
check passing, checksums equal); the adapter files are byte-identical to the identity record frozen by `eval_r2_preflight.py identify`. It then runs R0's runner with exactly R0's settings (no --limit,
revision pinned), with two in-memory substitutions that exist only in this process: R0's adapter guard (which rejects aLoRA by design) is replaced by the aLoRA-aware one, and the lm-eval subprocess is
started through r2_lm_eval_entry.py (= `python -m lm_eval`, identical arguments, plus a pass-through counter on PEFT's aLoRA variant). After the run the counters must show offsets [3] for every prefill row
(450 documents x 280 modules, one offset per batch row) and every decode step, never None.
--preflight-only (GPU) = R0's preflight (loads no model) PLUS the batch-8 activation probe (r2_eval_batch_probe.py: production command with --limit 2, observed vs plain run, base control, fault
injection), written to <run dir>/batch_probe/batch_probe.json. A full run requires --batch-probe-json = a PASS probe of THIS adapter made with the current instrumentation code. Files added to the run directory: r2_observer.json, r2_context.json. Exit codes as run_eval_r0.py; 2 also = refused, nothing created;
4 also = the activation audit failed.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_r0_plan as E  # noqa: E402
import eval_r2_plan as Q  # noqa: E402
import eval_r2_preflight as PRE  # noqa: E402
import r2_eval_batch_probe as BP  # noqa: E402
import run_eval_r0 as R  # noqa: E402
import smoke_plan as P  # noqa: E402

ENTRY = os.path.join(HERE, "r2_lm_eval_entry.py")


class SubprocessShim:
    """Stands in for the `subprocess` module of run_eval_r0 only: rewrites `[python, -m, lm_eval, ...]` into `[python, r2_lm_eval_entry.py, ...]` and nothing else."""

    def __init__(self, obs_path, record):
        self.obs_path, self.record = obs_path, record

    def __getattr__(self, name):
        # everything except run() is the real subprocess module's own attribute (run_eval_r0 uses subprocess.STDOUT; a shim exposing only run() failed there, job 25129450)
        return getattr(subprocess, name)

    def run(self, cmd, **kw):
        if list(cmd[1:3]) != ["-m", "lm_eval"]:
            raise RuntimeError(f"unexpected command {cmd[:3]}")
        new = [cmd[0], ENTRY, *cmd[3:]]
        self.record.update({"recorded_cmd": list(cmd), "executed_cmd": new})
        kw["env"] = {**os.environ, "R2_EVAL_OBSERVER_JSON": self.obs_path}
        return subprocess.run(new, **kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-run-dir", required=True)
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--identity-json", required=True)
    ap.add_argument("--out-base", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--snapshot-dir", default=None)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--retro-record", default=None, help="r2_retro_verification.json (valid, re-derived here) for a training run whose only failure is the historical R2T05 clause (job 25101417)")
    ap.add_argument("--batch-probe-json", default=None, help="full run: batch_probe.json (verdict PASS) of this adapter, from a preflight-only run")
    args = ap.parse_args(argv)
    refuse = Q.eval_location_problems(args.out_base, args.run_id) + Q.adapter_location_problems(args.adapter_dir, args.train_run_dir)
    ident = None
    try:
        run = os.path.realpath(args.train_run_dir)

        def j(n):
            with open(os.path.join(run, n), encoding="utf-8") as f:
                return json.load(f)
        files = E.adapter_snapshot(args.adapter_dir)
        retro = retro_sha = None
        if args.retro_record:
            with open(args.retro_record, encoding="utf-8") as f:
                retro = json.load(f)
            retro_sha = P.sha256_file(args.retro_record)
        refuse += Q.train_run_problems(j("status.json"), j("run_metadata.json"), j("checks.json"), j("checksums.json"), files, args.adapter_dir, os.path.basename(run), j("gate.json"), retro, run)
        refuse += Q.adapter_problems(args.adapter_dir)
        with open(args.identity_json, encoding="utf-8") as f:
            ident = json.load(f)
        refuse += Q.identity_problems(ident, files, args.adapter_dir, retro_sha)
        if not args.preflight_only:
            if not args.batch_probe_json:
                refuse.append("a full evaluation needs --batch-probe-json: a PASS batch-8 activation probe of this adapter (run the GPU preflight first)")
            else:
                with open(args.batch_probe_json, encoding="utf-8") as f:
                    probe = json.load(f)
                now = {n: P.sha256_file(os.path.join(HERE, n)) for n in Q.PROBE_SCRIPTS}
                refuse += Q.probe_binding_problems(probe, files.get("adapter_model.safetensors"), files.get("adapter_config.json"), now)
    except (OSError, ValueError) as e:
        refuse.append(f"cannot read the training run, the identity record or the adapter: {e!r}")
    if refuse:
        print("R2 EVALUATION REFUSED (nothing was created):\n  " + "\n  ".join(refuse), file=sys.stderr)
        return 2
    PRE.install_adapter_guard()
    run_dir = os.path.join(os.path.abspath(args.out_base), args.run_id)
    rec = {}
    R.subprocess = SubprocessShim(os.path.join(run_dir, "r2_observer.json"), rec)
    a = ["--mode", "r0", "--adapter-dir", os.path.abspath(args.adapter_dir), "--out-base", os.path.abspath(args.out_base), "--run-id", args.run_id, "--repo", args.repo, "--pin-revision"]
    if args.snapshot_dir:
        a += ["--snapshot-dir", args.snapshot_dir]
    if args.preflight_only:
        a.append("--preflight-only")
    code = R.main(a)
    final = code
    ctx = {"identity": ident, "identity_json": os.path.abspath(args.identity_json), "r0_runner_exit_code": code, "recorded_cmd": rec.get("recorded_cmd"), "executed_cmd": rec.get("executed_cmd")}
    if os.path.isdir(run_dir) and not args.preflight_only and code == 0:
        probs = Q.executed_cmd_problems(rec.get("recorded_cmd"), rec.get("executed_cmd"), ENTRY)
        try:
            with open(os.path.join(run_dir, "r2_observer.json"), encoding="utf-8") as f:
                obs = json.load(f)
        except (OSError, ValueError) as e:
            obs, probs = None, probs + [f"activation observer file unreadable: {e!r}"]
        probs += Q.observer_problems(obs)
        ctx.update({"activation_audit_problems": probs, "activation_audit_ok": not probs})
        if probs:
            final = 4
            print("R2 ACTIVATION AUDIT FAILED:\n  " + "\n  ".join(probs), file=sys.stderr)
        else:
            print("R2 ACTIVATION AUDIT PASS: offsets [3] for every prefill row and every decode step, never None")
    if os.path.isdir(run_dir) and args.preflight_only and code == 0:
        probe_dir = os.path.join(run_dir, "batch_probe")
        pa = ["--repo", args.repo, "--adapter-dir", os.path.abspath(args.adapter_dir), "--out-dir", probe_dir]
        if args.snapshot_dir:
            pa += ["--snapshot-dir", args.snapshot_dir]
        pcode = BP.main(pa)
        ctx.update({"batch_probe_exit_code": pcode, "batch_probe_json": os.path.join(probe_dir, "batch_probe.json")})
        final = 0 if pcode == 0 else 4
    if os.path.isdir(run_dir):
        ctx["evaluation_exit_code"] = final
        try:
            P.write_json_exclusive(os.path.join(run_dir, "r2_context.json"), ctx)
        except OSError as e:
            print(f"could not write r2_context.json: {e}", file=sys.stderr)
    return final


if __name__ == "__main__":
    sys.exit(main())
