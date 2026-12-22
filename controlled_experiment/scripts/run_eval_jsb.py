"""JSONSchemaBench external evaluation runner (EVALUATION ONLY; never trains, never writes into an adapter directory, never downloads).

Evaluates the base model (--kind base) or an EXISTING adapter (--kind r0 | r1; R2/aLoRA is out of scope) on the 1,531 official lm-eval JSB test examples
(Github_easy/medium/hard, official 2-shot prompt) with ONE real generation budget per run (--budget 256 official-style, or 4096 extended). The two budgets are two
separate inference runs with separate caches; 256 is never derived from the 4096 run. The clean populations (training_clean 1,000 / strict_unseen 907) are
selected afterwards from the frozen manifest.

  --dry-run         CPU only, creates nothing under --out-base: verifies the JSB files and the frozen manifest, the adapter identity, derives the task directory in a
                    temporary directory and prints the exact lm-eval command. Never imports lm_eval, torch or transformers.
  --preflight-only  BGU: everything above plus lm-eval / GPU / tokenizer / format-checker checks (loads no model, generates nothing). Creates the run directory.
  --smoke           24 documents (8 per subset: 6 first strict-unseen + 2 longest schemas), separate cache identity; validates correctness, memory and logging only.
  (none)            full evaluation of the 1,531 examples.

Results go only to <...>/eval_runs_jsb/jsb[smoke]-<kind>-b<budget>-<slurm job>-r<attempt>/ (a new directory). Exit codes: 0 ok, 2 refused/preflight failed, 3 lm-eval
failed, 4 verification failed, 5 response-cache problem, 143 interrupted. The response cache reuses the generic helpers of extv2_cache.py (identity-bound, single writer,
requeue-safe); it is a different cache base and a different identity format, so the two can never mix.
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
import extv2_cache as C  # noqa: E402
import jsb_eval as J  # noqa: E402
import jsb_manifests as M  # noqa: E402
import run_eval_extv2 as RX  # noqa: E402  (adapter_problems / close_cache only; the module is not modified)
import smoke_plan as P  # noqa: E402

RUN_RE = re.compile(r"^jsb(smoke)?-(base|r0|r1)-b(256|4096)-([1-9][0-9]*)-r(0|[1-9][0-9]{0,5})$")


def location_problems(out_base, run_id, kind, budget, smoke):
    probs = []
    if os.path.basename(os.path.normpath(out_base)) != J.OUT_DIR_NAME:
        probs.append(f"results must go under a directory named {J.OUT_DIR_NAME} (never an ExtV2 or historical result directory): {out_base!r}")
    m = RUN_RE.match(run_id or "")
    if not m or m.group(2) != kind or int(m.group(3)) != budget or bool(m.group(1)) != bool(smoke):
        probs.append(f"run id must be jsb{'smoke' if smoke else ''}-{kind}-b{budget}-<slurm job>-r<attempt>, got {run_id!r}")
    return probs


def make_tokenizer(snapshot_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(snapshot_dir, local_files_only=True)
    return lambda text: tok.encode(text, add_special_tokens=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=("base", "r0", "r1"), required=True)
    ap.add_argument("--budget", type=int, choices=J.BUDGETS, required=True, help="max_gen_toks: 256 (official-style) or 4096 (extended); a real inference setting, never a truncation")
    ap.add_argument("--adapter-dir")
    ap.add_argument("--train-run-dir")
    ap.add_argument("--identity-json")
    ap.add_argument("--jsb-dir", required=True, help="directory with <Subset>/{train,val,test}-00000-of-00001.parquet of the pinned JSB revision and its SHA256SUMS_jsb_5bd0f46.txt")
    ap.add_argument("--manifest-dir", required=True, help="frozen controlled_experiment/jsb_eval/frozen")
    ap.add_argument("--out-base", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--snapshot-dir")
    ap.add_argument("--response-cache-base", help="<out-base>/response_cache")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-fewshot-as-multiturn", action="store_true", help="put the two demonstrations into the single user turn instead of separate chat turns")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    a = ap.parse_args(argv)

    refuse = location_problems(a.out_base, a.run_id, a.kind, a.budget, a.smoke) + J.dataset_problems(a.jsb_dir, a.manifest_dir)
    try:
        refuse += RX.adapter_problems(a.kind, a.adapter_dir, a.train_run_dir, a.identity_json)
    except (OSError, ValueError) as e:
        refuse.append(f"cannot read the adapter: {e!r}")
    if a.response_cache_base and os.path.realpath(a.response_cache_base) != os.path.join(os.path.realpath(a.out_base), "response_cache"):
        refuse.append("--response-cache-base must be <out-base>/response_cache")
    if refuse:
        print("JSB EVALUATION REFUSED (nothing was created):\n  " + "\n  ".join(refuse), file=sys.stderr)
        return 2
    multiturn = not a.no_fewshot_as_multiturn
    adapter = os.path.abspath(a.adapter_dir) if a.adapter_dir else None
    jsb = os.path.abspath(a.jsb_dir)
    man_dir = os.path.abspath(a.manifest_dir)
    manifest = J.read_manifest(man_dir)
    pop = json.load(open(os.path.join(man_dir, "populations.json"), encoding="utf-8"))
    margs = E.model_args(adapter, pin_revision=True)
    expected = J.smoke_doc_ids(manifest, J.longest_docs(jsb)) if a.smoke else None
    n_expected = sum(len(v) for v in expected.values()) if expected else len(manifest)

    def ident_for(snap):
        return J.identity(a.kind, adapter, snap, margs, a.budget, P.sha256_file(os.path.join(man_dir, "manifest.jsonl")), pop["inputs"]["jsb_test_parquet_sha256"],
                          table, multiturn, a.smoke)

    if a.dry_run:
        tmp = tempfile.mkdtemp(prefix="jsb_dry_")
        table = J.derive_task_dir(os.path.join(tmp, "tasks"), jsb, a.budget)
        argv_ = J.lm_eval_argv(margs, os.path.join(tmp, "tasks"), "<run dir>/lm_eval_out", multiturn, expected, "<cache>/responses" if a.response_cache_base else None)
        probs, cache_rep = [], None
        if a.response_cache_base:
            try:
                import eval_r0_preflight as PF0
                ident = ident_for(a.snapshot_dir or PF0.default_snapshot_dir())
                cache_rep = {"identity_sha256": C.identity_sha(ident), "directory": C.cache_dir_for(a.response_cache_base, a.kind, ident), "runtime": ident["runtime"]}
            except (C.CacheError, OSError, ValueError) as e:
                probs.append(f"response cache identity: {e}")
        rep = {"ok": not probs, "problems": probs, "response_cache": cache_rep, "examples": n_expected, "budget": a.budget, "smoke": a.smoke, "populations": pop["counts"],
               "generation_kwargs": J.generation_kwargs(a.budget), "fewshot_as_multiturn": multiturn, "derived_tasks_sha256": table, "lm_eval_command": [sys.executable, "-m", "lm_eval", *argv_]}
        print(json.dumps(rep, indent=1, sort_keys=True))
        return 0 if rep["ok"] else 2

    run_dir = P.create_run_dir(os.path.abspath(a.out_base), a.run_id)
    status = {"kind": a.kind, "budget": a.budget, "smoke": a.smoke, "started_unix": time.time(), "adapter_dir": adapter, "phases": {}, "populations": pop["counts"]}

    def finish(name, code, checks=()):
        status.update({"status": name, "finished_unix": time.time(), "checks": list(checks)})
        P.write_json_exclusive(os.path.join(run_dir, "status.json"), status)
        print(name)
        return code

    table = J.derive_task_dir(os.path.join(run_dir, "tasks"), jsb, a.budget)
    if expected:
        P.write_json_exclusive(os.path.join(run_dir, "smoke_samples.json"), expected)
    import eval_r0_preflight as PF
    snap = a.snapshot_dir or PF.default_snapshot_dir()
    checks = PF.runtime_checks(load_tasks=False, gpu=True, require_runtime=True, snapshot_dir=snap)
    try:
        from lm_eval.tasks import TaskManager
        tm = TaskManager(include_path=os.path.join(run_dir, "tasks"))
        have = set(getattr(tm, "all_tasks", None) or getattr(tm, "task_index", {}))
        checks.append(P.check("lm-eval resolves the three derived JSB tasks", set(J.TASKS) <= have, f"missing {sorted(set(J.TASKS) - have)}"))
    except Exception as e:                                                   # noqa: BLE001 - reported as a failed check
        checks.append(P.check("lm-eval task loading", False, repr(e)))
    try:
        inv = J.format_inventory()
        status["format_inventory"] = inv
        checks.append(P.check("jsonschema FormatChecker inventory recorded (the metric depends on it)", bool(inv["formats_checked"]), f"{len(inv['formats_checked'])} formats, sha256 {inv['sha256'][:12]}"))
    except Exception as e:                                                   # noqa: BLE001
        checks.append(P.check("jsonschema FormatChecker inventory", False, repr(e)))
    for c in checks:
        print(("PASS " if c["ok"] else "FAIL ") + c["name"] + ("" if c["ok"] else f"  -> {c['detail']}"))
    if not all(c["ok"] for c in checks if c.get("essential", True)):
        return finish("FAILED_PREFLIGHT", 2, checks)
    if a.preflight_only:
        return finish("PREFLIGHT_ONLY_OK", 0, checks)

    cache = None
    if a.response_cache_base:
        try:
            ident = ident_for(snap)
            ident["format_inventory_sha256"] = status["format_inventory"]["sha256"]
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
    cmd = [sys.executable, "-m", "lm_eval", *J.lm_eval_argv(margs, os.path.join(run_dir, "tasks"), out_dir, multiturn, expected, C.prefix(cache["dir"]) if cache else None)]
    before = E.adapter_snapshot(adapter) if adapter else None
    P.write_json_exclusive(os.path.join(run_dir, "command.json"), {"cmd": cmd, "adapter_sha256_before": before, "model_provenance": E.model_provenance(snap), "derived_tasks_sha256": table,
                                                            "generation_kwargs": J.generation_kwargs(a.budget), "fewshot_as_multiturn": multiturn,
                                                            "response_cache": cache and {"dir": cache["dir"], "identity_sha256": cache["identity_sha256"]}})
    rc, interrupted, cache_probs = None, None, []
    old_term = signal.signal(signal.SIGTERM, RX._raise_exit)
    try:
        with open(os.path.join(run_dir, "lm_eval.log"), "x") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    except BaseException as e:                            # SIGTERM (preemption) arrives as SystemExit
        interrupted = e
    finally:
        signal.signal(signal.SIGTERM, old_term)
        if cache:
            cache_probs = _close_cache(cache, a.run_id, os.path.join(run_dir, "lm_eval.log"), "interrupted" if interrupted is not None else f"lm_eval_exit_{rc}", status, n_expected)
    if interrupted is not None:
        finish("INTERRUPTED", 143, checks)
        raise interrupted
    if rc != 0:
        return finish("FAILED_EVALUATION", 3, checks)
    after = E.adapter_snapshot(adapter) if adapter else None
    try:
        _res, smp = E.find_outputs(out_dir)
        samples = {t: E.read_samples(f) for t, f in E.samples_by_task(smp).items()}
        meta = {"kind": a.kind, "run_id": a.run_id, "adapter_sha256": (before or {}).get("adapter_model.safetensors"), "model_args": margs, "smoke": a.smoke,
                "manifest_sha256": P.sha256_file(os.path.join(man_dir, "manifest.jsonl")), "protocol": "JSB lm-eval 0.4.10 official 2-shot, derived tasks, budget %d" % a.budget}
        rows, probs = J.predictions_from_samples(samples, manifest, a.budget, meta, tokenize=make_tokenizer(snap), expected_docs=expected)
        if before != after:
            probs.append("adapter files changed during the evaluation")
        if len(rows) != n_expected and not probs:
            probs.append(f"{len(rows)} prediction rows, expected {n_expected}")
        probs += cache_probs
        with open(os.path.join(run_dir, "predictions.jsonl"), "x", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        P.write_json_exclusive(os.path.join(run_dir, "aggregates.json"), J.aggregates(rows))
        status["token_stats"] = _token_stats(rows)
    except (OSError, ValueError, KeyError, P.SmokeError) as e:
        status["phases"]["verification"] = repr(e)
        return finish("FAILED_VERIFICATION", 4, checks)
    if probs:
        status["phases"]["verification"] = "; ".join(probs[:10])
        return finish("FAILED_VERIFICATION", 4, checks)
    return finish("COMPLETED", 0, checks)


def _close_cache(cache, run_id, log_path, outcome, status, total_expected):
    """Same accounting as extv2's close_cache but with this run's expected request count (1,531, or 24 for a smoke run)."""
    try:
        try:
            text = open(log_path, errors="replace").read()
        except OSError:
            text = ""
        db_after = C.inspect_db(cache["dir"])
        acc, probs = C.accounting(C.parse_counts(text), cache["db_before"], db_after, total_expected=total_expected)
        if db_after["integrity"] != "ok":
            probs.append(f"cache database integrity after the run: {db_after['integrity']}")
        C.append_attempt(cache["dir"], {"event": "end", "run_id": run_id, "outcome": outcome, "time_unix": time.time(), **acc})
        status["cache"] = {"identity_sha256": cache["identity_sha256"], "dir": cache["dir"], "outcome": outcome, **acc, "previous_attempts": cache["previous_attempts"],
                           "attempt_history": C.attempts(cache["dir"]), "resumed": bool(acc.get("requests_from_cache")),
                           "numerical_note": "responses taken from the cache equal those of the interrupted attempt; requests generated after a resume are batched differently from an uninterrupted run (batch 8, bf16, left padding)"}
        return probs
    finally:
        C.release_lock(cache["lock"])


def _token_stats(rows):
    def q(xs, p):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))] if xs else None
    out = {}
    for s in M.SUBSETS:
        sel = [r for r in rows if r["subset"] == s]
        pt = [r["prompt_tokens"] for r in sel if r["prompt_tokens"] is not None]
        gt = [r["generated_tokens"] for r in sel if r["generated_tokens"] is not None]
        out[s] = {"n": len(sel), "prompt_tokens": {"max": max(pt) if pt else None, "median": q(pt, .5), "p90": q(pt, .9)},
                  "generated_tokens": {"max": max(gt) if gt else None, "median": q(gt, .5), "p90": q(gt, .9)},
                  "finish_length": sum(r["finish_reason_inferred"] == "length" for r in sel)}
    return out


if __name__ == "__main__":
    sys.exit(main())
