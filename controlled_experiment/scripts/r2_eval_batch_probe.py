#!/usr/bin/env python3
"""R2 batch-8 lm-eval ACTIVATION PROBE (BGU, one GPU, evaluation environment: lm-eval 0.4.10 + peft 0.19.1). An engineering check, NOT an evaluation result.

It closes the gap left by the batch-size-1 smoke probe: the real evaluation uses `--batch_size 8` (left-padded batches of prompts of different lengths, partial last batch, decode with finished rows kept in
the batch). It runs THE PRODUCTION COMMAND (the arguments of eval_r0_plan.lm_eval_argv, unchanged: all 21 tasks, chat template, greedy, 2048 new tokens, 4x-newline stop, batch 8, bf16, pinned revision) with
exactly one addition, `--limit 2` (2 documents per task = 42 documents = 5 batches of 8 and one of 2), three times:
  A  adapter, through r2_lm_eval_entry.py (the observer used by the real evaluation): per pass the batch rows B, the padded length T and the offsets PEFT passed to the aLoRA variant;
  B  adapter, plain `python -m lm_eval` (no instrumentation): its request arguments and generated responses must equal A's, document for document;
  C  base model without adapter, through the observer, one task (8 documents): zero aLoRA calls, and the activation verdict must FAIL on it (a genuine missing activation is detected).
It then verifies (eval_r2_plan.batch_probe_problems, recomputed from the raw record): offsets [3] for every row of every prefill pass and every decode step; the prefill passes cover each document exactly
once in each of the 280 modules (the 450 x 280 invariant becomes docs x 280 here); several padded lengths, real padding and a partial batch occurred; every prompt ends with the invocation sequence (text and
token ids); and that 11 injected faults in a copy of the real observer record are each detected. Writes <out-dir>/batch_probe.json (exclusive). Exit codes: 0 PASS, 2 FAIL, 3 refused.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from importlib import metadata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_r0_plan as E  # noqa: E402
import eval_r0_preflight as PF  # noqa: E402
import eval_r2_plan as Q  # noqa: E402
import r2_lmeval_probe as LP  # noqa: E402  (context_of only; the file itself is not modified)
import smoke_plan as P  # noqa: E402

ENTRY = os.path.join(HERE, "r2_lm_eval_entry.py")
CONTROL_TASK = "benchson_create_Glaiveai2K"
CONTROL_DOCS = 8


def sha(path):
    return P.sha256_file(path)


def run_lm_eval(entry, margs, tasks_dir, out_dir, limit, obs_path, log_path, task=None):
    argv = E.lm_eval_argv(margs, tasks_dir, out_dir, limit)
    if task:
        argv[argv.index("--tasks") + 1] = task
    cmd = [sys.executable] + ([ENTRY] if entry else ["-m", "lm_eval"]) + argv
    env = dict(os.environ)
    env.pop("R2_EVAL_OBSERVER_JSON", None)
    if entry:
        env["R2_EVAL_OBSERVER_JSON"] = obs_path
    with open(log_path, "x") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    return rc, cmd


def read_samples(out_dir):
    _, smp = E.find_outputs(out_dir)
    return {t: E.read_samples(f) for t, f in E.samples_by_task(smp).items()}


def rows_of(samples):
    return [{"task": t, "doc_id": s["doc_id"], "arguments": s.get("arguments"), "resps": s.get("resps")} for t, ss in sorted(samples.items()) for s in ss]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--adapter-dir", required=True, help="an R2 aLoRA adapter (read only): the final adapter to be evaluated, or the smoke adapter for an early, non-binding check")
    ap.add_argument("--out-dir", required=True, help="a NEW directory under a directory named eval_runs_r2")
    ap.add_argument("--snapshot-dir", default=None)
    a = ap.parse_args(argv)
    out_dir = os.path.abspath(a.out_dir)
    ref = []
    if os.path.exists(out_dir):
        ref.append(f"output directory already exists: {out_dir}")
    if Q.EVAL_OUT_DIRNAME not in out_dir.split(os.sep):
        ref.append(f"the probe output must live under a directory named {Q.EVAL_OUT_DIRNAME}")
    ref += Q.adapter_problems(a.adapter_dir)
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        ref.append("HF_HUB_OFFLINE=1 is required")
    try:
        versions = {n: metadata.version(n) for n in ("lm_eval", "peft", "torch", "transformers")}
    except metadata.PackageNotFoundError as e:
        versions = {}
        ref.append(f"required package missing: {e}")
    if versions and versions["lm_eval"] != E.LM_EVAL_VERSION:
        ref.append(f"lm-eval {versions['lm_eval']} != {E.LM_EVAL_VERSION}")
    if ref:
        print("R2 BATCH PROBE REFUSED (nothing was created):\n  " + "\n  ".join(ref), file=sys.stderr)
        return 3
    from transformers import AutoTokenizer
    snap = a.snapshot_dir or PF.default_snapshot_dir()
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    os.makedirs(out_dir)
    p = PF.paths(a.repo)
    tasks_dir = os.path.join(out_dir, "tasks")
    table = E.derive_task_dir(p["tasks_src"], tasks_dir, p["test"])
    dprobs = E.derived_problems(p["tasks_src"], tasks_dir, table)
    if dprobs:
        print("derived task directory differs from the expected one:\n  " + "\n  ".join(dprobs), file=sys.stderr)
        return 3
    adapter = os.path.abspath(a.adapter_dir)
    margs_a, margs_b = E.model_args(adapter, True), E.model_args(None, True)
    runs = {}
    for name, entry, margs, limit, task in (("observed", True, margs_a, Q.BATCH_PROBE_LIMIT, None), ("plain", False, margs_a, Q.BATCH_PROBE_LIMIT, None), ("control", True, margs_b, CONTROL_DOCS, CONTROL_TASK)):
        od = os.path.join(out_dir, f"run_{name}")
        rc, cmd = run_lm_eval(entry, margs, tasks_dir, od, limit, os.path.join(out_dir, f"observer_{name}.json"), os.path.join(out_dir, f"lm_eval_{name}.log"), task)
        runs[name] = {"rc": rc, "cmd": cmd, "out": od}
        if rc != 0:
            print(f"lm_eval run {name!r} exited with {rc}; see {out_dir}/lm_eval_{name}.log", file=sys.stderr)
            return 2
    obs_a = json.load(open(os.path.join(out_dir, "observer_observed.json")))
    obs_c = json.load(open(os.path.join(out_dir, "observer_control.json")))
    smp_a, smp_p, smp_c = (read_samples(runs[n]["out"]) for n in ("observed", "plain", "control"))
    samples = []
    for t, ss in sorted(smp_a.items()):
        for s in ss:
            ctx = LP.context_of(s)
            ids = tok(ctx)["input_ids"] if isinstance(ctx, str) else []
            samples.append({"task": t, "doc_id": s["doc_id"], "prompt_tokens": len(ids) or None, "last_ids": ids[-len(Q.INV):] if ids else None,
                            "ends_with_invocation_text": bool(isinstance(ctx, str) and ctx.endswith(LP.INV_TEXT))})
    cprobs, pv = Q.compare_samples(rows_of(smp_a), rows_of(smp_p))
    rec = {"purpose": "R2 batch-8 lm-eval activation probe", "batch_size": Q.BATCH_SIZE, "limit": Q.BATCH_PROBE_LIMIT, "adapter_dir": adapter, "adapter_model_sha256": sha(os.path.join(adapter, "adapter_model.safetensors")),
           "adapter_config_sha256": sha(os.path.join(adapter, "adapter_config.json")), "versions": versions, "script_sha256": {n: sha(os.path.join(HERE, n)) for n in Q.PROBE_SCRIPTS},
           "adapter": {"observer": obs_a, "samples": samples, "geometry": Q.prefill_geometry(obs_a)},
           "plain_vs_observed": {**pv, "problems": cprobs},
           "base_control": {"docs": sum(len(v) for v in smp_c.values()), "variant_calls": sum(c["n"] for c in obs_c["calls"]), "observer": obs_c},
           "verifier_selftest": Q.mutation_selftest(obs_a, n_rows=len(samples)),
           "commands": {k: v["cmd"] for k, v in runs.items()},
           "note": "engineering probe; no score is a result (--limit 2 per task). Production arguments otherwise unchanged."}
    probs = Q.batch_probe_problems(rec)
    rec["problems"], rec["verdict"] = probs, "PASS" if not probs else "FAIL"
    with open(os.path.join(out_dir, "batch_probe.json"), "x") as f:
        json.dump(rec, f, indent=1, sort_keys=True, default=str)
        f.write("\n")
    g = rec["adapter"]["geometry"]
    print(f"{rec['verdict']} R2 batch-8 activation probe: {len(samples)} docs, prefill passes {g['passes']:.0f}, padded lengths {g['T_values']}, batch sizes {g['B_values']}"
          + ("" if not probs else "; " + "; ".join(probs[:4])))
    return 0 if not probs else 2


if __name__ == "__main__":
    sys.exit(main())
