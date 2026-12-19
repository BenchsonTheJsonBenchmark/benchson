"""Extended Test Set V2 evaluation runner (EVALUATION ONLY; never trains, never writes into an adapter directory, never downloads).

Evaluates a base model (--kind base) or an EXISTING adapter (--kind r0 | r1 | r2) on the frozen 2,100-example dataset with the unchanged R0/R1/R2 lm-eval protocol. The historical
runners (run_eval_r0 / r1 / r2) and their 450-row checks are untouched; this is a separate entry point.

  --dry-run         CPU only, creates nothing under --out-base: verifies the dataset against its manifest, the adapter identity (r1/r2), derives the task directory in a temporary directory,
                    builds the example map and prints the exact lm-eval command. Never imports lm_eval, torch or transformers.
  --preflight-only  BGU: everything above plus lm-eval / GPU / tokenizer checks (loads no model, generates nothing). Creates the run directory.
  (neither)         full evaluation: lm-eval subprocess, then per-example predictions (example id, family, tier, dataset revision, metrics, run metadata), aggregates and verification.

Results go only to <...>/eval_runs_extv2/extv2-<kind>-<slurm job>-r<attempt>/ (a new directory; nothing is overwritten). Exit codes: 0 ok, 2 refused/preflight failed, 3 lm-eval failed, 4 verification failed, 5 response cache refused, 143 interrupted by SIGTERM (preemption).

Response cache (base, r0, r1 only, NEVER r2): --response-cache-base <out-base>/response_cache runs lm-eval with --use_cache on an identity-bound, single-writer sqlite cache (extv2_cache.py), so a
preempted job loses no completed inference. No scientific parameter changes; the final validation of all 2,100 example ids is unchanged.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_r0_plan as E  # noqa: E402
import eval_r1_plan as Q1  # noqa: E402
import extv2_cache as C  # noqa: E402
import extv2_eval as X  # noqa: E402
import smoke_plan as P  # noqa: E402

OUT_DIRNAME = "eval_runs_extv2"
RUN_RE = re.compile(r"^extv2-(base|r0|r1|r2)-([1-9][0-9]*)-r(0|[1-9][0-9]{0,5})$")


def location_problems(out_base, run_id, kind):
    probs = []
    if os.path.basename(os.path.normpath(out_base)) != OUT_DIRNAME:
        probs.append(f"results must go under a directory named {OUT_DIRNAME} (never eval_runs / eval_runs_r1 / eval_runs_r2): {out_base!r}")
    m = RUN_RE.match(run_id or "")
    if not m or m.group(1) != kind:
        probs.append(f"run id must be extv2-{kind}-<slurm job>-r<attempt>, got {run_id!r}")
    return probs


def adapter_problems(kind, adapter_dir, train_run_dir, identity_json, retro_record=None):
    """The adapter must be the same final adapter that the historical evaluation used (R0: pinned sha256; R1/R2: location + frozen identity record)."""
    if kind == "base":
        return [] if not adapter_dir else ["--adapter-dir is not allowed with --kind base"]
    if not adapter_dir:
        return [f"--adapter-dir is required for --kind {kind}"]
    probs = []
    files = E.adapter_snapshot(adapter_dir)
    if kind == "r0":
        if files.get("adapter_model.safetensors") != Q1.R0_ADAPTER_SHA256:
            probs.append("R0 adapter_model.safetensors sha256 differs from the pinned R0 adapter")
        return probs
    if not train_run_dir or not identity_json:
        return [f"--train-run-dir and --identity-json are required for --kind {kind}"]
    try:
        with open(identity_json, encoding="utf-8") as f:
            ident = json.load(f)
    except (OSError, ValueError) as e:
        return [f"identity record unreadable: {e!r}"]
    if kind == "r1":
        return Q1.adapter_location_problems(adapter_dir, train_run_dir) + Q1.identity_problems(ident, files, adapter_dir)
    import eval_r2_plan as Q2
    # same gate as the historical R2 evaluation (run_eval_r2.py): the completed training run's own records, the adapter, the identity record and, for job 25101417, the retrospective verification record
    run = os.path.realpath(train_run_dir)

    def j(n):
        with open(os.path.join(run, n), encoding="utf-8") as f:
            return json.load(f)
    retro = retro_sha = None
    if retro_record:
        with open(retro_record, encoding="utf-8") as f:
            retro = json.load(f)
        retro_sha = P.sha256_file(retro_record)
    return (Q2.adapter_location_problems(adapter_dir, train_run_dir)
            + Q2.train_run_problems(j("status.json"), j("run_metadata.json"), j("checks.json"), j("checksums.json"), files, adapter_dir, os.path.basename(run), j("gate.json"), retro, run)
            + Q2.adapter_problems(adapter_dir) + Q2.identity_problems(ident, files, adapter_dir, retro_sha))


def probe(a, adapter, ds, src, margs):
    """GPU probe with the longest frozen examples: same model, adapter, batch size and generation budget as the evaluation, tiny row count. Never used for results."""
    import shutil
    if not a.features_jsonl:
        print("--probe-longest needs --features-jsonl", file=sys.stderr)
        return 2
    import eval_r0_preflight as PF
    run_dir = P.create_run_dir(os.path.abspath(a.out_base), a.run_id)
    pdir = os.path.join(run_dir, "probe_dataset")
    tasks, shas, ids = X.probe_dataset(ds, a.features_jsonl, pdir, a.probe_longest)
    table = X.derive_task_dir(src, os.path.join(run_dir, "tasks"), pdir, sha_override=shas)
    snap = a.snapshot_dir or PF.default_snapshot_dir()
    cfg = json.load(open(os.path.join(snap, "config.json"), encoding="utf-8"))
    out_dir = os.path.join(run_dir, "lm_eval_out")
    argv_ = ["--model", "hf", "--model_args", margs, "--tasks", ",".join(tasks), "--include_path", os.path.join(run_dir, "tasks"), "--apply_chat_template", "--log_samples",
             "--output_path", out_dir, "--batch_size", E.BATCH_SIZE, "--device", "cuda:0"]
    cmd = [sys.executable, "-m", "lm_eval", *argv_]
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits", "-l", "2"], stdout=open(os.path.join(run_dir, "gpu_memory.csv"), "x"), stderr=subprocess.DEVNULL)
    t0 = time.time()
    runner = subprocess
    if a.kind == "r2":                                   # aLoRA needs the activation-aware guard and the observer entry point, as in the real evaluation
        import eval_r2_preflight as PRE2
        import run_eval_r2 as R2
        PRE2.install_adapter_guard()
        runner = R2.SubprocessShim(os.path.join(run_dir, "r2_observer.json"), {})
    with open(os.path.join(run_dir, "lm_eval.log"), "x") as log:
        rc = runner.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    smi.terminate()
    peak = None
    try:
        peak = max(int(l.split(",")[0]) for l in open(os.path.join(run_dir, "gpu_memory.csv")) if l.strip())
    except (OSError, ValueError):
        pass
    log_txt = open(os.path.join(run_dir, "lm_eval.log"), errors="replace").read()
    _res, smp = E.find_outputs(out_dir)
    n = sum(len(E.read_samples(f)) for f in smp)
    rep = {"exit_code": rc, "rows_requested": len(ids), "rows_with_samples": n, "oom_in_log": "out of memory" in log_txt.lower(), "seconds": time.time() - t0, "gpu_memory_peak_mib": peak,
           "max_position_embeddings": cfg.get("max_position_embeddings"), "tasks": tasks, "example_ids": ids, "max_gen_toks": X.GEN_TOKS_V2, "batch_size": E.BATCH_SIZE}
    rep["ok"] = rc == 0 and n == len(ids) and not rep["oom_in_log"]
    P.write_json_exclusive(os.path.join(run_dir, "probe_report.json"), rep)
    print(json.dumps({k: rep[k] for k in ("ok", "exit_code", "rows_with_samples", "gpu_memory_peak_mib", "seconds")}))
    return 0 if rep["ok"] else 3


def _raise_exit(signum, frame):
    raise SystemExit(128 + signum)


def close_cache(cache, run_id, log_path, outcome, status):
    """Records what the response cache did in this attempt (request-level counts, kept apart from the unique example count that only the final validation can state), then releases the lock."""
    try:
        try:
            text = open(log_path, errors="replace").read()
        except OSError:
            text = ""
        db_after = C.inspect_db(cache["dir"])
        acc, probs = C.accounting(C.parse_counts(text), cache["db_before"], db_after)
        if db_after["integrity"] != "ok":
            probs.append(f"cache database integrity after the run: {db_after['integrity']}")
        C.append_attempt(cache["dir"], {"event": "end", "run_id": run_id, "outcome": outcome, "time_unix": time.time(), **acc})
        status["cache"] = {"identity_sha256": cache["identity_sha256"], "dir": cache["dir"], "outcome": outcome, **acc, "previous_attempts": cache["previous_attempts"], "attempt_history": C.attempts(cache["dir"]),
                           "resumed": bool(acc.get("requests_from_cache")), "numerical_note": "responses taken from the cache are identical to those of the interrupted attempt; requests generated after a resume are batched differently from an uninterrupted run (batch 8, bf16) and may differ in rare tokens"}
        return probs
    finally:
        C.release_lock(cache["lock"])


def load_groups(path):
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        return {r["example_id"]: {k: v for k, v in r.items() if k != "example_id"} for r in map(json.loads, f) if r}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=("base", "r0", "r1", "r2"), required=True)
    ap.add_argument("--dataset-dir", required=True, help="the extracted frozen V2 dataset directory (contains manifest.json, create|fix|modify/test.jsonl)")
    ap.add_argument("--adapter-dir")
    ap.add_argument("--train-run-dir")
    ap.add_argument("--identity-json")
    ap.add_argument("--retro-record", help="r2 only: r2_retro_verification.json (re-derived by the gate) for the training run whose only failure is the historical R2T05 clause (job 25101417)")
    ap.add_argument("--groups-jsonl", help="groups.jsonl of extv2_stratification.py (length / difficulty groups, joined by example id)")
    ap.add_argument("--out-base", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--snapshot-dir")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--features-jsonl", help="features.jsonl of extv2_stratification.py (longest-example probe)")
    ap.add_argument("--probe-longest", type=int, metavar="N", help="GPU memory/context probe: evaluate the N longest rows of each family (batch 8, V2 generation budget); creates a probe run directory, no full evaluation")
    ap.add_argument("--token-verification-json", help="token_verification.json of extv2_verify_tokens.py (required for a full run)")
    ap.add_argument("--groups-manifest", help="frozen groups_manifest.json (required for a full run; its sha256 must equal the one recorded in the token verification)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--response-cache-base", help="<out-base>/response_cache: persistent lm-eval response cache (base, r0, r1 only; refused for r2)")
    ap.add_argument("--batch-probe-json", help="r2 full run: PASS batch-8 activation probe of this adapter (as for the historical R2 evaluation)")
    a = ap.parse_args(argv)

    refuse = location_problems(a.out_base, a.run_id, a.kind) + X.dataset_problems(a.dataset_dir)
    try:
        refuse += adapter_problems(a.kind, a.adapter_dir, a.train_run_dir, a.identity_json, a.retro_record)
    except (OSError, ValueError) as e:
        refuse.append(f"cannot read the adapter: {e!r}")
    full = not (a.preflight_only or a.dry_run or a.probe_longest)
    if full and not refuse:
        try:
            with open(a.token_verification_json or "", encoding="utf-8") as f:
                tv = json.load(f)
            if not tv.get("ok") or tv.get("dataset_revision") != X.DATASET_REVISION:
                refuse.append("token verification did not pass for this dataset revision (re-run extv2_verify_tokens.py on BGU)")
            if not a.groups_manifest or P.sha256_file(a.groups_manifest) != tv.get("groups_manifest_sha256"):
                refuse.append("groups manifest missing or its sha256 differs from the one verified on BGU")
        except (OSError, ValueError):
            refuse.append("a full run needs --token-verification-json (extv2_verify_tokens.py on BGU) and --groups-manifest")
    if a.kind == "r2" and (full or (a.dry_run and a.batch_probe_json)) and not refuse:
        try:
            import eval_r2_plan as Q2
            if not a.batch_probe_json:
                refuse.append("an r2 full evaluation needs --batch-probe-json: a PASS batch-8 activation probe of this adapter (run the GPU preflight with run_eval_r2.py first)")
            else:
                with open(a.batch_probe_json, encoding="utf-8") as f:
                    batch_probe = json.load(f)
                files = E.adapter_snapshot(a.adapter_dir)
                now = {n: P.sha256_file(os.path.join(HERE, n)) for n in Q2.PROBE_SCRIPTS}
                refuse += Q2.probe_binding_problems(batch_probe, files.get("adapter_model.safetensors"), files.get("adapter_config.json"), now)
        except (OSError, ValueError) as e:
            refuse.append(f"cannot read the batch probe: {e!r}")
    if a.response_cache_base:
        if a.kind == "r2":
            refuse.append("response caching is disabled for r2 (its activation audit needs a real forward pass for every document)")
        elif os.path.realpath(a.response_cache_base) != os.path.join(os.path.realpath(a.out_base), "response_cache"):
            refuse.append("--response-cache-base must be <out-base>/response_cache")
    if refuse:
        print("EXTV2 EVALUATION REFUSED (nothing was created):\n  " + "\n  ".join(refuse), file=sys.stderr)
        return 2
    adapter = os.path.abspath(a.adapter_dir) if a.adapter_dir else None
    ds = os.path.abspath(a.dataset_dir)
    src = os.path.join(os.path.abspath(a.repo), "lm_eval_tasks")
    groups = load_groups(a.groups_jsonl)
    margs = E.model_args(adapter, pin_revision=True)

    if a.dry_run:
        tmp = tempfile.mkdtemp(prefix="extv2_dry_")
        table = X.derive_task_dir(src, os.path.join(tmp, "tasks"), ds)
        emap = X.example_map(ds)
        probs = X.task_dir_problems(src, os.path.join(tmp, "tasks"), ds, table)
        argv_ = X.lm_eval_argv(margs, os.path.join(tmp, "tasks"), "<run dir>/lm_eval_out")
        cache_rep = None
        if a.response_cache_base:
            try:
                import eval_r0_preflight as PF0
                ident = C.identity(a.kind, adapter, a.snapshot_dir or PF0.default_snapshot_dir(), margs)
                cache_rep = {"identity_sha256": C.identity_sha(ident), "directory": C.cache_dir_for(a.response_cache_base, a.kind, ident), "runtime": ident["runtime"]}
            except (C.CacheError, OSError, ValueError) as e:
                probs.append(f"response cache identity: {e}")
        rep = {"ok": not probs, "problems": probs, "response_cache": cache_rep, "rows": len(emap), "tasks": len(X.expected_task_counts()), "task_counts": X.expected_task_counts(),
               "dataset_revision": X.DATASET_REVISION, "max_gen_toks": X.GEN_TOKS_V2, "lm_eval_command": [sys.executable, "-m", "lm_eval", *argv_], "kind": a.kind, "groups_joined": groups is not None and len(groups)}
        print(json.dumps(rep, indent=1, sort_keys=True))
        return 0 if rep["ok"] else 2

    if a.probe_longest:
        return probe(a, adapter, ds, src, margs)
    run_dir = P.create_run_dir(os.path.abspath(a.out_base), a.run_id)
    status = {"kind": a.kind, "dataset_revision": X.DATASET_REVISION, "started_unix": time.time(), "adapter_dir": adapter, "phases": {}}

    def finish(name, code, checks=()):
        status.update({"status": name, "finished_unix": time.time(), "checks": list(checks)})
        P.write_json_exclusive(os.path.join(run_dir, "status.json"), status)
        print(name)
        return code

    table = X.derive_task_dir(src, os.path.join(run_dir, "tasks"), ds)
    emap = X.example_map(ds)
    with open(os.path.join(run_dir, "example_map.jsonl"), "x", encoding="utf-8") as f:
        for m in emap:
            f.write(json.dumps(m, sort_keys=True) + "\n")
    import eval_r0_preflight as PF
    snap = a.snapshot_dir or PF.default_snapshot_dir()
    tp = X.task_dir_problems(src, os.path.join(run_dir, "tasks"), ds, table)
    checks = [P.check("derived task directory differs from lm_eval_tasks only in the 3 dataset blocks, max_gen_toks 2048 -> 4096 and one utils.py copy", not tp, "; ".join(tp[:3]))]
    checks += PF.runtime_checks(load_tasks=True, gpu=True, tasks_dir=os.path.join(run_dir, "tasks"), require_runtime=True, snapshot_dir=snap, expected_counts=X.expected_task_counts())
    for c in checks:
        print(("PASS " if c["ok"] else "FAIL ") + c["name"] + ("" if c["ok"] else f"  -> {c['detail']}"))
    if not all(c["ok"] for c in checks if c.get("essential", True)):
        return finish("FAILED_PREFLIGHT", 2, checks)
    if a.preflight_only:
        return finish("PREFLIGHT_ONLY_OK", 0, checks)

    cache = None
    if a.response_cache_base:
        try:
            ident = C.identity(a.kind, adapter, snap, margs)
            cdir = C.open_cache_dir(a.response_cache_base, a.kind, ident)
            lock = C.acquire_lock(cdir, os.environ.get("SLURM_JOB_ID", "0"), os.environ.get("SLURM_RESTART_COUNT", "0"), a.run_id)
        except (C.CacheError, OSError, ValueError) as e:
            status["phases"]["cache"] = repr(e)
            return finish("FAILED_CACHE", 5, checks)
        db_before = C.inspect_db(cdir)
        if db_before["integrity"] != "ok":
            C.release_lock(lock)
            status["phases"]["cache"] = f"cache database failed its integrity check: {db_before['integrity']}"
            return finish("FAILED_CACHE", 5, checks)
        cache = {"dir": cdir, "lock": lock, "identity_sha256": C.identity_sha(ident), "db_before": db_before, "previous_attempts": len(C.attempts(cdir))}
        C.append_attempt(cdir, {"event": "start", "run_id": a.run_id, "job_id": os.environ.get("SLURM_JOB_ID"), "restart": os.environ.get("SLURM_RESTART_COUNT", "0"), "host": lock["me"]["host"],
                                "time_unix": time.time(), "db_entries": db_before["entries"], "journal_leftover": db_before["journal_leftover"], "identity_sha256": cache["identity_sha256"]})
    out_dir = os.path.join(run_dir, "lm_eval_out")
    cmd = [sys.executable, "-m", "lm_eval", *X.lm_eval_argv(margs, os.path.join(run_dir, "tasks"), out_dir)]
    if cache:
        cmd += ["--use_cache", C.prefix(cache["dir"])]
    before = E.adapter_snapshot(adapter) if adapter else None
    runner = subprocess
    if a.kind == "r2":
        import eval_r2_preflight as PRE2
        import run_eval_r2 as R2
        PRE2.install_adapter_guard()
        rec = {}
        runner = R2.SubprocessShim(os.path.join(run_dir, "r2_observer.json"), rec)
    P.write_json_exclusive(os.path.join(run_dir, "command.json"), {"cmd": cmd, "adapter_sha256_before": before, "dataset_revision": X.DATASET_REVISION, "model_provenance": E.model_provenance(snap),
                                                            "response_cache": cache and {"dir": cache["dir"], "identity_sha256": cache["identity_sha256"]}})
    rc, interrupted, cache_probs = None, None, []
    old_term = signal.signal(signal.SIGTERM, _raise_exit)
    try:
        with open(os.path.join(run_dir, "lm_eval.log"), "x") as log:
            rc = runner.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    except BaseException as e:                            # SIGTERM (preemption) arrives as SystemExit; lm-eval's child is killed by subprocess.run
        interrupted = e
    finally:
        signal.signal(signal.SIGTERM, old_term)
        if cache:
            cache_probs = close_cache(cache, a.run_id, os.path.join(run_dir, "lm_eval.log"), "interrupted" if interrupted is not None else f"lm_eval_exit_{rc}", status)
    if interrupted is not None:
        finish("INTERRUPTED", 143, checks)
        raise interrupted
    if rc != 0:
        return finish("FAILED_EVALUATION", 3, checks)
    after = E.adapter_snapshot(adapter) if adapter else None
    audit = []
    if a.kind == "r2":
        import eval_r2_plan as Q2
        audit = Q2.executed_cmd_problems(rec.get("recorded_cmd"), rec.get("executed_cmd"), R2.ENTRY)
        try:
            with open(os.path.join(run_dir, "r2_observer.json"), encoding="utf-8") as f:
                audit += Q2.observer_problems(json.load(f), n_rows=X.TOTAL_ROWS)      # 2,100 documents x 280 modules (the historical default is 450)
        except (OSError, ValueError) as e:
            audit.append(f"activation observer file unreadable: {e!r}")
        status["activation_audit_problems"] = audit
    try:
        _res, smp = E.find_outputs(out_dir)
        samples = {t: E.read_samples(f) for t, f in E.samples_by_task(smp).items()}
        meta = {"kind": a.kind, "run_id": a.run_id, "adapter_sha256": (before or {}).get("adapter_model.safetensors"), "model_args": margs, "protocol": "R0/R1/R2 protocol with max_gen_toks 4096 (historical 2048)", "max_gen_toks": X.GEN_TOKS_V2}
        rows, probs = X.predictions_from_samples(samples, emap, ds, meta, groups)
        if before != after:
            probs.append("adapter files changed during the evaluation")
        probs += cache_probs
        if cache:
            status["cache"]["unique_example_ids_validated"] = len({r["example_id"] for r in rows}) if not probs else None
            status["cache"]["unique_example_ids_expected"] = X.TOTAL_ROWS
        probs += [f"r2 activation audit: {x}" for x in audit]
        with open(os.path.join(run_dir, "predictions.jsonl"), "x", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        agg = {m: X.aggregates(rows, m) for m in ("exact_match", "schema_compliance", "json_validity", "semantic_fidelity")}
        if groups:
            agg["groups_exact_match"] = {k: X.group_means(rows, k) for k in ("len_quartile", "len_abs", "len_abs3", "struct3")}
        agg["origin_exact_match"] = {o: X.aggregates(rows, "exact_match", lambda r, o=o: r["origin"] == o).get("rowweighted_overall") for o in ("original", "new")}
        P.write_json_exclusive(os.path.join(run_dir, "aggregates.json"), agg)
    except (OSError, ValueError, KeyError, P.SmokeError) as e:
        status["phases"]["verification"] = repr(e)
        return finish("FAILED_VERIFICATION", 4, checks)
    if probs:
        status["phases"]["verification"] = "; ".join(probs[:10])
        return finish("FAILED_VERIFICATION", 4, checks)
    return finish("COMPLETED", 0, checks)


if __name__ == "__main__":
    sys.exit(main())
