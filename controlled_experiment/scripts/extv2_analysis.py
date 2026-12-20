"""Extended Test V2 analysis library: run loading, integrity checks, paired cluster bootstrap, strata, sensitivity sets and an error taxonomy.

Definitions are NOT redefined here: families, tiers, the nine Hard tasks, task names, the expected task sizes, the frozen dataset revision and the V2 decoding
protocol come from `extv2_eval` (which re-exports the historical protocol constants). Frozen group labels (length, structural complexity) are read from the frozen
groups directory and are never recomputed. Nothing in a run directory or in the frozen directory is modified.

Statistics (all paired on identical example ids, difference = A - B):
- clusters = canonical schema identity (`schema_hash`); whole clusters are resampled with replacement, so examples that share a schema (across families) stay together;
- macro-averaged endpoints (Hard-9 and All-21 unweighted means) are recomputed inside every bootstrap replicate from per-task means; a replicate in which a required task has
  no example is discarded and counted (`valid_resamples`), the definition is never changed;
- percentile 95% intervals; the p value is the two-sided bootstrap sign p value (share of replicates on the other side of zero, with +1 smoothing); it is an
  approximate, descriptive-inferential quantity, adjusted with Holm inside each declared family of tests;
- exact McNemar (sign test on discordant pairs) is supplementary: it assumes independent pairs and ignores schema clustering.
Requires numpy.
"""
import glob
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict

import numpy as np

import eval_r0_plan as E
import extv2_eval as X

FAMILIES = X.FAMILIES
TIERS = tuple(sorted(E.ALL_TIERS))
HARD_TIERS = X.HARD_TIERS
TASKS = [X.task_name(f, t) for f in FAMILIES for t in TIERS]
TASK_IX = {t: i for i, t in enumerate(TASKS)}
HARD_MASK = np.array([any(t.endswith("_" + h) for h in HARD_TIERS) for t in TASKS])
FAM_MASK = {f: np.array([t.startswith(f"benchson_{f}_") for t in TASKS]) for f in FAMILIES}
ALL_MASK = np.ones(len(TASKS), dtype=bool)
BINARY = ("exact_match", "json_validity", "schema_compliance")
CONTINUOUS = ("semantic_fidelity", "change_fidelity")
METRICS = BINARY + CONTINUOUS
EXPECTED_ADAPTER_SHA256 = {
    "r0": "09c1a1c4df847133178598baddb9436800a45500753be1548be276861ad05c6e",
    "r1": "0d7042036d1be9db47a5e8063beb60f64ea0969f927bf1d5f96fb7bac3b1e594",
}
EXPECTED_BASE = {"pretrained": "ibm-granite/granite-4.1-3b", "revision": "c0650403e44e78ec0262dab1c90914c65b196c4e"}
EXPECTED_ADAPTER_DIR = {"r0": "r0_runs/r0-24563938-r0/train_output", "r1": "r1_runs/r1-25046669-r0/train_output"}
EXPECTED_FLAGGED, EXPECTED_LONG_REFS, EXPECTED_ORIGINAL, EXPECTED_NEW = 14, 8, 436, 1664
LONG_REF_TOKENS = 2048


# ------------------------------------------------------------------ loading
def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_SAMPLE_RE = re.compile(r"^samples_(.+)_\d{4}-\d{2}-\d{2}T[\d.\-]+\.jsonl$")


def load_run(run_dir):
    """Reads one finished run directory. change_fidelity (not stored in predictions.jsonl) is joined from the lm-eval samples through (task, doc_id)."""
    run_dir = os.path.abspath(run_dir)
    run = {"dir": run_dir, "name": os.path.basename(run_dir)}
    for key, fn in (("status", "status.json"), ("command", "command.json"), ("aggregates", "aggregates.json")):
        with open(os.path.join(run_dir, fn), encoding="utf-8") as fh:
            run[key] = json.load(fh)
    run["example_map"] = read_jsonl(os.path.join(run_dir, "example_map.jsonl"))
    run["rows"] = read_jsonl(os.path.join(run_dir, "predictions.jsonl"))
    key = {(m["task"], m["doc_id"]): m["example_id"] for m in run["example_map"]}
    samples, extra = {}, {"gen_args": Counter(), "n_per_task": Counter()}
    for path in sorted(glob.glob(os.path.join(run_dir, "lm_eval_out", "*", "samples_*.jsonl"))):
        m = _SAMPLE_RE.match(os.path.basename(path))
        task = m.group(1)
        for s in read_jsonl(path):
            eid = key.get((task, s["doc_id"]))
            samples[eid] = {k: s.get(k) for k in METRICS + ("doc_hash", "prompt_hash", "target_hash")}
            ga = ((s.get("arguments") or {}).get("gen_args_0") or {}).get("arg_1")
            extra["gen_args"][json.dumps(ga, sort_keys=True)] += 1
            extra["n_per_task"][task] += 1
    run["samples"], run["sample_extra"] = samples, extra
    results = glob.glob(os.path.join(run_dir, "lm_eval_out", "*", "results_*.json"))
    run["lm_eval_results"] = json.load(open(results[0], encoding="utf-8")) if len(results) == 1 else None
    for r in run["rows"]:
        s = samples.get(r["example_id"]) or {}
        r["change_fidelity"] = s.get("change_fidelity")
    run["by_id"] = {r["example_id"]: r for r in run["rows"]}
    return run


def load_frozen(groups_dir):
    groups_dir = os.path.abspath(groups_dir)
    out = {"dir": groups_dir, "groups": {}, "features": {}}
    for r in read_jsonl(os.path.join(groups_dir, "groups.jsonl")):
        out["groups"][r["example_id"]] = r
    for r in read_jsonl(os.path.join(groups_dir, "features.jsonl")):
        out["features"][r["example_id"]] = r
    sums = {}
    for line in open(os.path.join(groups_dir, "SHA256SUMS.txt"), encoding="utf-8"):
        if line.strip():
            h, f = line.split(None, 1)
            sums[f.strip().lstrip("*")] = h
    out["sha_problems"] = [f for f, h in sums.items() if sha256_file(os.path.join(groups_dir, f)) != h]
    out["sha_files"] = sorted(sums)
    out["schema_of"] = {i: f["schema_hash"] for i, f in out["features"].items()}
    return out


# ------------------------------------------------------------------ integrity
def _chk(checks, name, ok, detail=""):
    checks.append({"name": name, "ok": bool(ok), "detail": str(detail)[:600]})


def _normalise_cmd(cmd):
    """Command line without run-specific paths (output dir, task dir, cache prefix, adapter path)."""
    out, skip = [], False
    for i, a in enumerate(cmd):
        if skip:
            skip = False
            out.append("<path>")
            continue
        if a in ("--include_path", "--output_path", "--use_cache"):
            out.append(a)
            skip = True
        elif a == "--model_args":
            out.append(a)
            skip = True
        else:
            out.append(a)
    return out


def _model_args(cmd):
    d = {}
    if "--model_args" in cmd:
        for kv in cmd[cmd.index("--model_args") + 1].split(","):
            k, _, v = kv.partition("=")
            d[k] = v
    return d


def _tasks_dir_hash(run_dir):
    """Hash of every yaml and utils.py in the derived task directory (the compiled pycache files are ignored)."""
    h, n = hashlib.sha256(), 0
    base = os.path.join(run_dir, "tasks")
    for root, _dirs, files in sorted(os.walk(base)):
        for f in sorted(files):
            if f.endswith((".yaml", ".py")):
                p = os.path.join(root, f)
                h.update(os.path.relpath(p, base).encode())
                h.update(bytes.fromhex(sha256_file(p)))
                n += 1
    return h.hexdigest(), n


def cache_history_problems(cache, total=2100):
    """Arithmetic and continuity checks of status.json['cache'] (does not trust any single field)."""
    probs, hist = [], cache.get("attempt_history") or []
    if not hist or len(hist) % 2:
        return ["attempt history is empty or has an odd number of events"]
    prev_after, restarts = 0, []
    for i in range(0, len(hist), 2):
        s, e = hist[i], hist[i + 1]
        if s.get("event") != "start" or e.get("event") != "end":
            probs.append(f"events {i},{i + 1} are not a start/end pair")
            continue
        if s.get("run_id") != e.get("run_id"):
            probs.append(f"start/end run ids differ at attempt {i // 2}")
        restarts.append(int(s["restart"]))
        if s["db_entries"] != prev_after:
            probs.append(f"attempt {i // 2}: starts with {s['db_entries']} cached entries, previous attempt ended with {prev_after}")
        if e["db_entries_before"] != s["db_entries"]:
            probs.append(f"attempt {i // 2}: db_entries_before differs from the start record")
        if e["requests_from_cache"] != e["db_entries_before"]:
            probs.append(f"attempt {i // 2}: requests_from_cache {e['requests_from_cache']} != entries available {e['db_entries_before']}")
        if e["requests_from_cache"] + e["requests_generated_now"] != e["requests_total"] or e["requests_total"] != total:
            probs.append(f"attempt {i // 2}: cached + generated != {total}")
        if e["db_entries_after"] < e["db_entries_before"]:
            probs.append(f"attempt {i // 2}: the cache shrank")
        if s["identity_sha256"] != cache.get("identity_sha256"):
            probs.append(f"attempt {i // 2}: identity differs")
        if s.get("journal_leftover"):
            probs.append(f"attempt {i // 2}: journal leftover")
        prev_after = e["db_entries_after"]
    if restarts != list(range(len(restarts))):
        probs.append(f"restart numbers are not 0..n-1: {restarts}")
    if hist[-1].get("outcome") != "lm_eval_exit_0":
        probs.append("last attempt did not end with lm_eval_exit_0")
    if any(h.get("outcome") == "lm_eval_exit_0" for h in hist[1:-1:2]):
        probs.append("a non-final attempt reports success")
    if prev_after != total:
        probs.append(f"final cache has {prev_after} entries, expected {total}")
    if len({h.get("job_id") for h in hist if h.get("event") == "start"}) != 1:
        probs.append("attempts belong to different jobs")
    if cache.get("previous_attempts") != len(hist) - 2:
        probs.append(f"previous_attempts {cache.get('previous_attempts')} != events before the last attempt {len(hist) - 2}")
    return probs


def integrity_checks(runs, frozen, dataset_dir=None, archive=None):
    """Returns a list of {name, ok, detail}. Nothing is repaired or excluded; the caller must stop when any check fails."""
    checks = []
    for k, arch in enumerate(archive if isinstance(archive, list) else [archive] if archive else []):
        _chk(checks, "results archive sha256 equals the recorded checksum" + (f" ({os.path.basename(arch['path'])})" if arch.get("path") else ""),
             arch["actual"] == arch["expected"], arch["actual"])
    _chk(checks, "frozen groups directory files match its SHA256SUMS.txt", not frozen["sha_problems"] and len(frozen["sha_files"]) == 4, frozen["sha_problems"] or frozen["sha_files"])
    feats, grp = frozen["features"], frozen["groups"]
    _chk(checks, "frozen groups and features cover the same 2,100 example ids", set(feats) == set(grp) and len(grp) == X.TOTAL_ROWS, f"{len(grp)} groups, {len(feats)} features")
    origin = Counter(f["origin"] for f in feats.values())
    flagged = [i for i, f in feats.items() if f["structure_only_flag"]]
    longref = [i for i, f in feats.items() if f["reference_tokens"] > LONG_REF_TOKENS]
    _chk(checks, "sensitivity sets: 436 originals, 1,664 new, 14 structure-only flagged (all original), 8 references over 2,048 tokens",
         origin == {"original": EXPECTED_ORIGINAL, "new": EXPECTED_NEW} and len(flagged) == EXPECTED_FLAGGED and all(feats[i]["origin"] == "original" for i in flagged)
         and len(longref) == EXPECTED_LONG_REFS, f"{dict(origin)} flagged={len(flagged)} longref={len(longref)}")
    emap_ref = None
    if dataset_dir:
        emap_ref = X.example_map(dataset_dir)
        _chk(checks, "frozen groups schema hashes equal the dataset's example_index", all(feats[m["example_id"]]["schema_hash"] == m["schema_hash"] for m in emap_ref), "")
    for name, run in runs.items():
        p = f"[{name}] "
        rows, st, cmd = run["rows"], run["status"], run["command"]
        ids = [r["example_id"] for r in rows]
        _chk(checks, p + "status COMPLETED, every recorded check ok, dataset revision pinned",
             st.get("status") == "COMPLETED" and all(c["ok"] for c in st["checks"]) and st.get("dataset_revision") == X.DATASET_REVISION and cmd.get("dataset_revision") == X.DATASET_REVISION,
             f"{st.get('status')} checks={len(st['checks'])}")
        _chk(checks, p + "2,100 prediction rows with 2,100 unique example ids", len(rows) == X.TOTAL_ROWS and len(set(ids)) == X.TOTAL_ROWS, f"{len(rows)} rows {len(set(ids))} unique")
        _chk(checks, p + "700 rows per family", all(Counter(r["family"] for r in rows)[f] == 700 for f in FAMILIES), dict(Counter(r["family"] for r in rows)))
        want = X.expected_task_counts()
        _chk(checks, p + "21 tasks with the frozen task sizes", dict(Counter(r["task"] for r in rows)) == want, "")
        _chk(checks, p + "example ids equal the frozen group ids", set(ids) == set(grp), "")
        _chk(checks, p + "dataset revision in every row and in example_map",
             all(r["dataset_revision"] == X.DATASET_REVISION for r in rows) and all(m["dataset_revision"] == X.DATASET_REVISION for m in run["example_map"]), "")
        bad_groups = [r["example_id"] for r in rows if r.get("groups") != {k: v for k, v in grp[r["example_id"]].items() if k != "example_id"}] if set(ids) == set(grp) else ["n/a"]
        _chk(checks, p + "group labels in the predictions equal the frozen groups (no recomputation)", not bad_groups, f"{len(bad_groups)} differ")
        _chk(checks, p + "origin and schema identity equal the frozen features",
             all(r["origin"] == feats[r["example_id"]]["origin"] for r in rows) and all(m["schema_hash"] == feats[m["example_id"]]["schema_hash"] for m in run["example_map"]), "")
        if emap_ref is not None:
            _chk(checks, p + "example_map equals the map rebuilt from the frozen dataset (document hashes)", run["example_map"] == emap_ref, "")
        vals_ok = True
        for r in rows:
            for m in ("exact_match", "json_validity", "schema_compliance", "semantic_fidelity"):
                v = r.get(m)
                if v is None or isinstance(v, bool) or not math.isfinite(v) or not 0 <= v <= 1 or (m in BINARY and v not in (0, 1)):
                    vals_ok = False
        _chk(checks, p + "metric values are present, finite, in [0,1] and binary where defined", vals_ok, "")
        _chk(checks, p + "exact match implies valid JSON and schema compliance", all(r["json_validity"] == 1 and r["schema_compliance"] == 1 for r in rows if r["exact_match"] == 1),
             sum(1 for r in rows if r["exact_match"] == 1 and not (r["json_validity"] == 1 and r["schema_compliance"] == 1)))
        cf = [r["change_fidelity"] for r in rows]
        _chk(checks, p + "change_fidelity is defined for every fix and modify row and for no create row",
             all((r["change_fidelity"] is not None) == (r["family"] in ("fix", "modify")) for r in rows), Counter((r["family"], r["change_fidelity"] is not None) for r in rows))
        same = all(all(abs((run["samples"][r["example_id"]].get(m) or 0) - (r.get(m) or 0)) < 1e-12 for m in METRICS if m != "change_fidelity")
                   and run["samples"][r["example_id"]].get("prompt_hash") == r["prompt_hash"] for r in rows if r["example_id"] in run["samples"])
        _chk(checks, p + "metrics and prompt hashes in predictions.jsonl equal the raw lm-eval samples (all rows)", same and len(run["samples"]) == X.TOTAL_ROWS, f"{len(run['samples'])} samples")
        res = run["lm_eval_results"]
        if res:
            per = defaultdict(list)
            for r in rows:
                per[r["task"]].append(r["exact_match"])
            diffs = [abs(res["results"][t]["exact_match,none"] - sum(v) / len(v)) for t, v in per.items()]
            _chk(checks, p + "lm-eval per-task exact match equals the recomputed means; n-samples equal the task sizes",
                 max(diffs) < 1e-9 and all(res["n-samples"][t]["effective"] == n for t, n in want.items()) and res.get("lm_eval_version") == "0.4.10", f"max diff {max(diffs):.2e}")
        ga = run["sample_extra"]["gen_args"]
        want_ga = json.dumps({k: X.V2_GEN_KWARGS[k] for k in ("until", "max_gen_toks", "do_sample", "temperature")}, sort_keys=True)
        _chk(checks, p + "every logged sample used the V2 generation arguments (greedy, temperature 0, 4096 tokens, stop four newlines)", set(ga) == {want_ga} and sum(ga.values()) == X.TOTAL_ROWS, dict(ga))
        c = cmd["cmd"]
        _chk(checks, p + "command: lm_eval hf, benchson_tiers, chat template, batch 8, log samples, cache prefix inside the run's cache directory",
             c[1:3] == ["-m", "lm_eval"] and c[c.index("--tasks") + 1] == "benchson_tiers" and "--apply_chat_template" in c and c[c.index("--batch_size") + 1] == "8" and "--log_samples" in c
             and c[c.index("--use_cache") + 1].startswith(cmd["response_cache"]["dir"] + "/"), "")
        ma = _model_args(c)
        kind = st.get("kind")
        _chk(checks, p + "base model id and revision equal the pinned values", ma.get("pretrained") == EXPECTED_BASE["pretrained"] and ma.get("revision") == EXPECTED_BASE["revision"], ma)
        if kind == "base":
            _chk(checks, p + "base run: no adapter anywhere (no peft model argument, no adapter directory or hash in the command, status or rows)",
                 "peft" not in ma and st.get("adapter_dir") is None and not cmd.get("adapter_sha256_before") and {r["run"].get("adapter_sha256") for r in rows} == {None}, ma)
        if kind in EXPECTED_ADAPTER_SHA256:
            sha = cmd["adapter_sha256_before"].get("adapter_model.safetensors")
            row_sha = {r["run"]["adapter_sha256"] for r in rows}
            _chk(checks, p + f"adapter identity: adapter_model.safetensors sha256 equals the pinned {kind} value; run metadata in every row agrees",
                 sha == EXPECTED_ADAPTER_SHA256[kind] and row_sha == {sha}, sha)
            _chk(checks, p + "adapter location equals the pinned training run", ma.get("peft", "").endswith(EXPECTED_ADAPTER_DIR[kind]) and st["adapter_dir"].endswith(EXPECTED_ADAPTER_DIR[kind]), ma.get("peft"))
        _chk(checks, p + "rows carry kind, max_gen_toks 4096 and this run id", {(r["run"]["kind"], r["run"]["max_gen_toks"], r["run"]["run_id"]) for r in rows} == {(kind, 4096, run["name"])}, "")
        probs = cache_history_problems(st["cache"])
        _chk(checks, p + "cache and preemption history: arithmetic, continuity, final state", not probs, probs or f"{len(st['cache']['attempt_history']) // 2} attempts")
        _chk(checks, p + "cache accounting: 2,100 unique example ids validated, cache directory bound to this run's identity",
             st["cache"]["unique_example_ids_validated"] == 2100 and st["cache"]["identity_sha256"] == cmd["response_cache"]["identity_sha256"] and st["cache"]["dir"] == cmd["response_cache"]["dir"], "")
    names = list(runs)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            A, B = runs[names[a]], runs[names[b]]
            tag = f"[{names[a]} vs {names[b]}] "
            probs = X.identical_inputs_problems(A["rows"], B["rows"])
            _chk(checks, tag + "identical example ids, prompt, reference and document hashes and dataset revision", not probs, probs)
            _chk(checks, tag + "identical example_map (doc ids, document hashes, schema hashes)", A["example_map"] == B["example_map"], "")
            _chk(checks, tag + "identical frozen group labels per example", all(ra["example_id"] in B["by_id"] and ra.get("groups") == B["by_id"][ra["example_id"]].get("groups") for ra in A["rows"]), "")
            ha, na = _tasks_dir_hash(A["dir"])
            hb, nb = _tasks_dir_hash(B["dir"])
            _chk(checks, tag + "derived lm-eval task directories (yaml and utils.py) are byte-identical", ha == hb and na == nb, f"{na} files")
            _chk(checks, tag + "identical decoding and runtime command (apart from run-specific paths and the adapter path)", _normalise_cmd(A["command"]["cmd"]) == _normalise_cmd(B["command"]["cmd"])
                 and {k: v for k, v in _model_args(A["command"]["cmd"]).items() if k != "peft"} == {k: v for k, v in _model_args(B["command"]["cmd"]).items() if k != "peft"}, "")
            _chk(checks, tag + "identical base-model provenance, tokenizer and chat template",
                 A["command"]["model_provenance"] == B["command"]["model_provenance"] and (A["lm_eval_results"] or {}).get("chat_template_sha") == (B["lm_eval_results"] or {}).get("chat_template_sha"), "")
            _chk(checks, tag + "different adapters (a run without adapter differs from every adapter run) and separate response caches",
                 (A["command"].get("adapter_sha256_before") or {}).get("adapter_model.safetensors") != (B["command"].get("adapter_sha256_before") or {}).get("adapter_model.safetensors")
                 and A["status"]["cache"]["identity_sha256"] != B["status"]["cache"]["identity_sha256"] and A["status"]["cache"]["dir"] != B["status"]["cache"]["dir"], "")
    return checks


# ------------------------------------------------------------------ bootstrap machinery
def _seed(base, label):
    return int(hashlib.sha256(f"{base}:{label}".encode()).hexdigest()[:8], 16)


def macro(mask):
    mask = np.asarray(mask, dtype=bool)

    def fn(num, den):
        with np.errstate(invalid="ignore", divide="ignore"):
            return (num[..., mask] / den[..., mask]).mean(-1)
    return fn


def rowmean(mask):
    mask = np.asarray(mask, dtype=bool)

    def fn(num, den):
        with np.errstate(invalid="ignore", divide="ignore"):
            return num[..., mask].sum(-1) / den[..., mask].sum(-1)
    return fn


def contrast(mask_hi, mask_lo):
    hi, lo = rowmean(mask_hi), rowmean(mask_lo)
    return lambda num, den: hi(num, den) - lo(num, den)


def hard9_endpoint():
    return macro(HARD_MASK)


def _arrays(rows_by_id, ids, metric, schema_of):
    clusters = {}
    cl, tk, val = [], [], []
    for i in ids:
        r = rows_by_id[i]
        v = r.get(metric)
        cl.append(clusters.setdefault(schema_of[i], len(clusters)))
        tk.append(TASK_IX[r["task"]])
        val.append(np.nan if v is None else float(v))
    return np.array(cl), np.array(tk), np.array(val), len(clusters)


def _sums(cl, tk, val, C):
    S, N = np.zeros((C, len(TASKS))), np.zeros((C, len(TASKS)))
    ok = ~np.isnan(val)
    np.add.at(S, (cl[ok], tk[ok]), val[ok])
    np.add.at(N, (cl[ok], tk[ok]), 1.0)
    return S, N


def paired_bootstrap(rows_a, rows_b, ids, schema_of, endpoints, b=10000, seed=0, label=""):
    """endpoints: {name: (metric, fn, relative_ok)}; fn(num, den) -> value (per task sums over resampled clusters). Same replicate weights for every endpoint and both models.
    Returns {name: {a, b, diff, rel, ci95, rel_ci95, p, valid_resamples, n_clusters, n_examples}}."""
    ids = sorted(ids)
    rows_a = {r["example_id"]: r for r in rows_a} if isinstance(rows_a, list) else rows_a
    rows_b = {r["example_id"]: r for r in rows_b} if isinstance(rows_b, list) else rows_b
    if set(rows_a) != set(rows_b):
        raise ValueError("the two runs do not cover identical example ids")
    out = {}
    arrays = {}
    for name, (metric, fn, rel_ok) in endpoints.items():
        if metric not in arrays:
            cl, tk, va, C = _arrays(rows_a, ids, metric, schema_of)
            _cl, _tk, vb, _C = _arrays(rows_b, ids, metric, schema_of)
            arrays[metric] = (_sums(cl, tk, va, C), _sums(cl, tk, vb, C), C)
    Cs = {v[2] for v in arrays.values()}
    C = Cs.pop()
    rng = np.random.default_rng(_seed(seed, label))
    reps = {n: ([], []) for n in endpoints}
    done = 0
    while done < b:
        m = min(2000, b - done)
        W = rng.multinomial(C, np.full(C, 1.0 / C), size=m).astype(float)
        for name, (metric, fn, rel_ok) in endpoints.items():
            (SA, NA), (SB, NB), _ = arrays[metric]
            reps[name][0].append(fn(W @ SA, W @ NA))
            reps[name][1].append(fn(W @ SB, W @ NB))
        done += m
    for name, (metric, fn, rel_ok) in endpoints.items():
        (SA, NA), (SB, NB), _ = arrays[metric]
        with np.errstate(invalid="ignore", divide="ignore"):
            pa, pb = float(fn(SA.sum(0), NA.sum(0))), float(fn(SB.sum(0), NB.sum(0)))
        ra, rb = np.concatenate(reps[name][0]), np.concatenate(reps[name][1])
        d = ra - rb
        ok = np.isfinite(d)
        d = d[ok]
        rec = {"a": pa, "b": pb, "diff": pa - pb, "n_clusters": C, "n_examples": len(ids), "bootstrap": b, "valid_resamples": int(ok.sum())}
        if d.size:
            rec["ci95"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
            lo, hi = int((d <= 0).sum()), int((d >= 0).sum())
            rec["p"] = float(min(1.0, 2 * (min(lo, hi) + 1) / (d.size + 1)))
        else:
            rec["ci95"], rec["p"] = [float("nan")] * 2, float("nan")
        if rel_ok and pb:
            with np.errstate(invalid="ignore", divide="ignore"):
                rr = (ra[ok] - rb[ok]) / rb[ok]
            rr = rr[np.isfinite(rr)]
            rec["rel"] = (pa - pb) / pb
            rec["rel_ci95"] = [float(np.percentile(rr, 2.5)), float(np.percentile(rr, 97.5))] if rr.size else [float("nan")] * 2
        out[name] = rec
    return out


def holm(pvals):
    """Holm step-down adjustment of {name: p}. Returns {name: adjusted p}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, adj, run = len(items), {}, 0.0
    for k, (name, p) in enumerate(items):
        run = max(run, min(1.0, (m - k) * p))
        adj[name] = run
    return adj


def paired_counts(rows_a, rows_b, ids, metric="exact_match"):
    A, B = {r["example_id"]: r for r in rows_a}, {r["example_id"]: r for r in rows_b}
    both = sum(1 for i in ids if A[i][metric] == 1 and B[i][metric] == 1)
    neither = sum(1 for i in ids if A[i][metric] == 0 and B[i][metric] == 0)
    a_only = sum(1 for i in ids if A[i][metric] == 1 and B[i][metric] == 0)
    b_only = sum(1 for i in ids if A[i][metric] == 0 and B[i][metric] == 1)
    return {"both_correct": both, "both_incorrect": neither, "a_only": a_only, "b_only": b_only, "n": len(ids)}


def overall_endpoints():
    """Declared endpoint registry: name -> (metric, fn, relative_ok, tier) with tier in primary / secondary."""
    ep = {"hard9_unweighted_em": ("exact_match", macro(HARD_MASK), True, "primary"),
          "all21_unweighted_em": ("exact_match", macro(ALL_MASK), True, "secondary"),
          "rowweighted_em": ("exact_match", rowmean(ALL_MASK), True, "secondary"),
          "hard9_rowweighted_em": ("exact_match", rowmean(HARD_MASK), True, "secondary")}
    for m in ("json_validity", "schema_compliance", "semantic_fidelity"):
        ep[f"hard9_unweighted_{m}"] = (m, macro(HARD_MASK), True, "secondary")
        ep[f"all21_unweighted_{m}"] = (m, macro(ALL_MASK), True, "secondary")
        ep[f"rowweighted_{m}"] = (m, rowmean(ALL_MASK), True, "secondary")
    fm = FAM_MASK["fix"] | FAM_MASK["modify"]
    ep["rowweighted_change_fidelity_fix_modify"] = ("change_fidelity", rowmean(fm), True, "secondary")
    ep["unweighted_change_fidelity_fix_modify_tasks"] = ("change_fidelity", macro(fm), True, "secondary")
    return ep


def subset_ids(feats, kind):
    """Sensitivity subsets from the frozen features (never recomputed)."""
    allids = set(feats)
    flagged = {i for i, f in feats.items() if f["structure_only_flag"]}
    longref = {i for i, f in feats.items() if f["reference_tokens"] > LONG_REF_TOKENS}
    return {"all": allids, "original": {i for i in allids if feats[i]["origin"] == "original"}, "new": {i for i in allids if feats[i]["origin"] == "new"},
            "excl_flagged": allids - flagged, "excl_long_refs": allids - longref, "excl_both": allids - flagged - longref}[kind]


# ------------------------------------------------------------------ error taxonomy
def categorise(r):
    """Deterministic failure category from the existing metrics only (no re-validation)."""
    if r["exact_match"] == 1:
        return "correct"
    if r["json_validity"] == 0:
        return "invalid_json"
    if r["schema_compliance"] == 0:
        return "schema_violation"
    if r["family"] in ("fix", "modify") and r.get("change_fidelity") == 1:
        return "valid_correct_change_other_differences"
    if r["family"] in ("fix", "modify"):
        return "valid_wrong_change"
    return "valid_content_mismatch"


def text_features(r):
    p = r.get("prediction") or ""
    t = r.get("target") or ""
    return {"empty": not p.strip(), "code_fence": "```" in p, "len_ratio": (len(p) / len(t)) if t else None}


def representative(rows_a, rows_b, ids, direction, family, k, seed):
    """Pre-registered selection without judgement: the k examples with the smallest sha256(seed:example_id) inside the cell."""
    A, B = {r["example_id"]: r for r in rows_a}, {r["example_id"]: r for r in rows_b}
    cell = [i for i in ids if A[i]["family"] == family and ((direction == "a_only" and A[i]["exact_match"] == 1 and B[i]["exact_match"] == 0)
                                                           or (direction == "b_only" and A[i]["exact_match"] == 0 and B[i]["exact_match"] == 1))]
    return sorted(cell, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())[:k]


def invalid_json_form(r):
    """Observed form of an invalid-JSON prediction (parser message and position only; no hypothesis about the cause).
    delimiter_at_end / delimiter_inside: "Expecting ',' delimiter" near the end of the text or earlier; extra_closing_brackets: a complete JSON value followed only by closing
    brackets and whitespace; extra_data_other: a complete JSON value followed by other text; property_name; other."""
    p = r.get("prediction") or ""
    try:
        json.loads(p)
        return "parses_as_json"
    except json.JSONDecodeError as e:
        msg = e.msg
        if msg.startswith("Extra data"):
            try:
                _obj, end = json.JSONDecoder().raw_decode(p.lstrip())
            except json.JSONDecodeError:
                return "other"
            rest = p.lstrip()[end:]
            return "extra_closing_brackets" if rest.strip() and set(rest.strip()) <= set("}]") else "extra_data_other"
        if msg.startswith("Expecting ',' delimiter"):
            return "delimiter_at_end" if e.pos >= len(p) - 3 else "delimiter_inside"
        if msg.startswith("Expecting property name"):
            return "property_name"
        return "other"


def invalid_json_forms(rows):
    out = {f: Counter() for f in FAMILIES}
    for r in rows:
        if r["json_validity"] == 0:
            out[r["family"]][invalid_json_form(r)] += 1
    return {f: dict(c) for f, c in out.items()}
