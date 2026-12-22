"""JSONSchemaBench (JSB) external evaluation: task derivation, run configuration, cache identity and per-example predictions.

Separate from the Extended Test V2 code (extv2_*.py are NOT modified; only their generic helpers are imported). Design decisions:
  * The official lm-eval 0.4.10 tasks `jsonschema_bench_{easy,medium,hard}` are the ground truth. The derived tasks `jsb_eval_*` differ ONLY in
    (a) the dataset block: local parquet files of the pinned JSB revision instead of an unpinned hub download, (b) the task/tag names and the include
    target, (c) `generation_kwargs` written out explicitly. The explicit values are exactly lm-eval's implicit defaults (temperature 0, no sampling,
    until ["\\n\\n"], max_gen_toks 256) for the official-style budget; the extended budget changes ONLY max_gen_toks. The test suite proves that the
    derived 256 configuration equals the implicit defaults of the official task.
  * Two real inference budgets, never one truncated into the other: 256 (official-style) and 4096 (extended).
  * One inference over the 1,531 official examples per (model, budget); the clean populations are subsets selected afterwards by manifest.
  * Responses are cached per full identity (model, adapter, dataset revision + manifest, prompt configuration, budget, runtime).
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_r0_plan as E  # noqa: E402
import extv2_cache as C  # noqa: E402  (generic helpers only: identity_sha, cache_dir_for, open_cache_dir, locks, attempts, runtime_versions)
import jsb_manifests as M  # noqa: E402
import smoke_plan as P  # noqa: E402

FORMAT = "jsb-response-cache/1"
CACHE_KINDS = ("base", "r0", "r1")                       # r2/aLoRA is out of scope
BUDGETS = (256, 4096)
OFFICIAL_BUDGET = 256
UNTIL = ["\n\n"]
BATCH_SIZE = 8
OUT_DIR_NAME = "eval_runs_jsb"
CACHE_DIR_NAME = "jsb_cache"
TASKS = tuple(f"jsb_eval_{M.TASK_OF[s]}" for s in M.SUBSETS)
TASK_SUBSET = dict(zip(TASKS, M.SUBSETS))
GROUP_TAG = "jsb_eval"
SMOKE_DOCS_PER_SUBSET = 8


class JsbError(Exception):
    pass


def prompt_config(fewshot_as_multiturn=True):
    """Everything that shapes the prompt text (except the model's own chat template, which the identity pins through the tokenizer files)."""
    return {"num_fewshot": 2, "fewshot_sampler": "first_n", "demonstrations": "official inline samples 0 and 1 of jsonschema_bench_easy.yaml",
            "apply_chat_template": True, "fewshot_as_multiturn": bool(fewshot_as_multiturn), "description": "official", "target_delimiter": " ",
            "doc_to_text": "official", "upstream_task_sha256": {k: M.UPSTREAM_SHA256[k] for k in sorted(M.UPSTREAM_SHA256) if k.startswith("jsonschema_bench")}}


def generation_kwargs(budget):
    if budget not in BUDGETS:
        raise JsbError(f"budget must be one of {BUDGETS}")
    return {"temperature": 0.0, "do_sample": False, "max_gen_toks": budget, "until": list(UNTIL)}


# ---------------------------------------------------------------- derived lm-eval tasks
def _replace_once(text, old, new, what):
    if text.count(old) != 1:
        raise JsbError(f"{what}: expected exactly one occurrence of {old!r}, found {text.count(old)}")
    return text.replace(old, new)


def derive_task_dir(dst_dir, parquet_dir, budget, upstream_dir=M.UPSTREAM_DIR):
    """Writes the three derived task YAMLs and the byte-identical metrics.py into the (new) directory `dst_dir`. Returns {file: sha256} for the record.
    `parquet_dir` holds <Subset>/{train,val,test}-00000-of-00001.parquet of the pinned JSB revision."""
    M.check_upstream(upstream_dir)
    if os.path.exists(dst_dir):
        raise JsbError(f"refusing to overwrite {dst_dir}")
    gk = generation_kwargs(budget)
    with open(os.path.join(upstream_dir, "jsonschema_bench_easy.yaml"), encoding="utf-8") as f:
        easy = f.read()
    easy = _replace_once(easy, "task: jsonschema_bench_easy\n", "task: jsb_eval_easy\n", "easy task name")
    easy = _replace_once(easy, "tag:\n  - jsonschema_bench\n", f"tag:\n  - {GROUP_TAG}\n", "easy tag")
    easy = _replace_once(easy, "dataset_path: epfl-dlab/JSONSchemaBench\n", "dataset_path: parquet\n", "easy dataset_path")
    easy = _replace_once(easy, "dataset_name: Github_easy\n", _dataset_kwargs("Github_easy", parquet_dir), "easy dataset_name")
    easy = _insert_generation_kwargs(easy, gk)
    out = {"jsb_eval_easy.yaml": easy}
    for sub in ("medium", "hard"):
        s = f"Github_{sub}"
        out[f"jsb_eval_{sub}.yaml"] = f"include: jsb_eval_easy.yaml\ntask: jsb_eval_{sub}\n" + _dataset_kwargs(s, parquet_dir, name=False)
    os.makedirs(dst_dir)
    table = {}
    for name, text in out.items():
        with open(os.path.join(dst_dir, name), "w", encoding="utf-8") as f:
            f.write(text)
        table[name] = hashlib.sha256(text.replace(json.dumps(os.path.join(parquet_dir, "")).strip('"'), "<JSB_DIR>/").encode()).hexdigest()   # location-independent
    with open(os.path.join(upstream_dir, "metrics.py"), "rb") as src, open(os.path.join(dst_dir, "metrics.py"), "wb") as dst:
        data = src.read()
        dst.write(data)
    table["metrics.py"] = hashlib.sha256(data).hexdigest()
    return table


def _dataset_kwargs(subset, parquet_dir, name=True):
    d = os.path.join(parquet_dir, subset)
    files = {sp: os.path.join(d, f"{sp}-00000-of-00001.parquet") for sp in ("train", "val", "test")}
    block = "dataset_kwargs:\n  data_files:\n" + "".join(f"    {sp}: {json.dumps(p)}\n" for sp, p in files.items())
    return block


def _insert_generation_kwargs(text, gk):
    anchor = "output_type: generate_until\n"
    block = ("generation_kwargs:\n  until:\n" + "".join(f"    - {json.dumps(u)}\n" for u in gk["until"]) +
             f"  do_sample: false\n  temperature: 0.0\n  max_gen_toks: {gk['max_gen_toks']}\n")
    return _replace_once(text, anchor, anchor + block, "output_type anchor")


# ---------------------------------------------------------------- lm-eval command
def lm_eval_argv(margs, tasks_dir, out_dir, fewshot_as_multiturn=True, samples=None, use_cache_prefix=None):
    a = ["--model", "hf", "--model_args", margs, "--tasks", ",".join(TASKS), "--include_path", tasks_dir, "--apply_chat_template"]
    if fewshot_as_multiturn:
        a.append("--fewshot_as_multiturn")
    a += ["--log_samples", "--output_path", out_dir, "--batch_size", str(BATCH_SIZE), "--device", "cuda:0"]
    if samples:                                          # {task: [doc ids]} as an inline JSON string: lm-eval 0.4.10 parses --samples as JSON, not as a file path
        a += ["--samples", json.dumps(samples, sort_keys=True, separators=(",", ":"))]
    if use_cache_prefix:
        a += ["--use_cache", use_cache_prefix]
    return a


def smoke_doc_ids(rows, longest_by_subset):
    """24 documents: per subset the first 6 strict-unseen doc ids plus the 2 longest-schema official docs (longest_by_subset: {subset: [doc_id,...] by descending length})."""
    out = {}
    for s in M.SUBSETS:
        ids = [r["doc_id"] for r in rows if r["subset"] == s and r["populations"]["strict_unseen"]][:SMOKE_DOCS_PER_SUBSET - 2]
        for d in longest_by_subset[s]:
            if d not in ids and len(ids) < SMOKE_DOCS_PER_SUBSET:
                ids.append(d)
        out[f"jsb_eval_{M.TASK_OF[s]}"] = sorted(ids)
    return out


# ---------------------------------------------------------------- cache identity
def identity(kind, adapter_dir, snapshot_dir, margs, budget, manifest_sha256, parquet_sha256, task_table, fewshot_as_multiturn=True, smoke=False, versions=None):
    """Complete identity a cached response belongs to. Separate caches for every model/adapter, dataset revision + manifest, prompt configuration and generation budget."""
    if kind not in CACHE_KINDS:
        raise C.CacheError(f"response caching is not allowed for kind {kind!r}")
    probs = P.snapshot_problems(snapshot_dir)
    if probs:
        raise C.CacheError("base model snapshot incomplete: " + "; ".join(probs[:3]))
    if (kind == "base") != (not adapter_dir):
        raise C.CacheError("an adapter is required for r0/r1 and forbidden for base")
    prov = E.model_provenance(snapshot_dir)
    small = {n: P.sha256_file(os.path.join(snapshot_dir, n)) for n in C.TOKENIZER_FILES if os.path.isfile(os.path.join(snapshot_dir, n))}
    pc = prompt_config(fewshot_as_multiturn)
    return {"format": FORMAT, "kind": kind, "smoke": bool(smoke), "model": P.MODEL, "model_revision": P.REVISION,
            "snapshot": {"refs_main": prov["refs_main"], "files": {n: v["blob"] + ":" + str(v["size"]) for n, v in prov["files"].items()}, "tokenizer_and_config_sha256": small},
            "adapter_sha256": E.adapter_snapshot(adapter_dir) if adapter_dir else None,
            "dataset": {"name": "epfl-dlab/JSONSchemaBench", "revision": M.JSB_REVISION, "test_parquet_sha256": parquet_sha256, "manifest_sha256": manifest_sha256},
            "prompt_config": pc, "prompt_config_sha256": C.identity_sha(pc),
            "generation": {"budget": budget, "generation_kwargs": generation_kwargs(budget), "batch_size": BATCH_SIZE, "model_args": margs},
            "derived_tasks_sha256": task_table,
            "runtime": versions if versions is not None else C.runtime_versions()}


# ---------------------------------------------------------------- per-example predictions
def _first(x):
    while isinstance(x, list) and x:
        x = x[0]
    return x


def _context_and_kwargs(sample):
    a = sample.get("arguments")
    if isinstance(a, dict):
        a = a.get("gen_args_0", {})
        return a.get("arg_0"), a.get("arg_1")
    if isinstance(a, list) and a:
        return a[0][0], a[0][1]
    return None, None


def predictions_from_samples(samples_by_task, manifest_rows, budget, run_meta, tokenize=None, expected_docs=None):
    """samples_by_task: {task: [lm-eval sample dicts]}. Returns (rows, problems). Validates coverage (all official doc ids, or exactly `expected_docs`
    {task: [doc_id,...]} for a smoke run) and that every document equals the manifest row (canonical content hash). `tokenize(text) -> list` counts tokens:
    prompt_tokens is the rendered prompt as sent (the chat template already applied by lm-eval), generated_tokens re-tokenizes the stored response (the stop string
    is not part of it). Finish reason / stop condition are INFERRED from these counts (lm-eval does not log them): `length` when generated_tokens is within 2 of
    the budget, else `stop_or_eos`."""
    by_key = {(r["subset"], r["doc_id"]): r for r in manifest_rows}
    rows, probs = [], []
    for task in TASKS:
        sub = TASK_SUBSET[task]
        ss = sorted(samples_by_task.get(task, []), key=lambda s: s["doc_id"])
        want = sorted(expected_docs[task]) if expected_docs else list(range(sum(1 for k in by_key if k[0] == sub)))
        got = [s["doc_id"] for s in ss]
        if got != want:
            probs.append(f"{task}: doc ids {got[:3]}...({len(got)}) differ from expected ({len(want)})")
            continue
        for s in ss:
            m = by_key[(sub, s["doc_id"])]
            doc = s["doc"]
            if doc.get("unique_id") != m["unique_id"] or hashlib.sha256(doc["json_schema"].encode("utf-8")).hexdigest() != m["schema_text_sha256"]:
                probs.append(f"{task} doc {s['doc_id']}: document (id or schema text hash) differs from the frozen manifest")
                continue
            resp = _first(s.get("filtered_resps") or s.get("resps"))
            resp = resp if isinstance(resp, str) else ""
            ctx, gk = _context_and_kwargs(s)
            ptok = len(tokenize(ctx)) if (tokenize and isinstance(ctx, str)) else None
            gtok = len(tokenize(resp)) if tokenize else None
            if gk is not None and gk.get("max_gen_toks") != budget:
                probs.append(f"{task} doc {s['doc_id']}: logged max_gen_toks {gk.get('max_gen_toks')} != budget {budget}")
            finish = None if gtok is None else ("length" if gtok >= budget - 2 else "stop_or_eos")
            rows.append({"example_key": m["example_key"], "subset": sub, "doc_id": s["doc_id"], "budget": budget, "content_hash": m["content_hash"],
                         "populations": m["populations"], "json_validity": float(s["json_validity"]), "schema_compliance": float(s["schema_compliance"]),
                         "prediction": resp, "prompt_tokens": ptok, "generated_tokens": gtok, "finish_reason_inferred": finish,
                         "stop_sequences": gk.get("until") if isinstance(gk, dict) else None, "doc_hash": s.get("doc_hash"), "prompt_hash": s.get("prompt_hash"),
                         "target_hash": s.get("target_hash"), **{k: run_meta[k] for k in sorted(run_meta)}})
    return rows, probs


# ---------------------------------------------------------------- environment facts that change the metric
def format_inventory():
    """Format names the metric's FormatChecker actually validates in this environment. `schema_compliance` depends on which optional jsonschema format
    libraries are installed (e.g. rfc3339-validator for date-time), so the inventory is part of the cache identity and is compared across runs."""
    import importlib
    jsonschema = importlib.import_module("jsonschema")
    names = sorted(jsonschema.FormatChecker().checkers.keys())
    return {"jsonschema": getattr(jsonschema, "__version__", None) or _version("jsonschema"), "formats_checked": names, "sha256": C.identity_sha(names)}


def _version(name):
    from importlib import metadata
    return metadata.version(name)


# ---------------------------------------------------------------- dataset / manifest integrity
def read_manifest(manifest_dir):
    with open(os.path.join(manifest_dir, "manifest.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _sums(path):
    with open(path, encoding="utf-8") as f:
        return {n: h for h, n in (line.split() for line in f if line.strip())}


def dataset_problems(jsb_dir, manifest_dir):
    """The JSB parquet files must be the pinned revision's (all 9 used files against the revision's SHA256SUMS) and the manifest must be the frozen one."""
    probs = []
    try:
        with open(os.path.join(manifest_dir, "populations.json"), encoding="utf-8") as f:
            pop = json.load(f)
        sums = _sums(os.path.join(manifest_dir, "SHA256SUMS.txt"))
        for n in ("manifest.jsonl", "populations.json"):
            if sums.get(n) != P.sha256_file(os.path.join(manifest_dir, n)):
                probs.append(f"manifest directory: {n} differs from its SHA256SUMS.txt")
        if pop.get("manifest_sha256") != sums.get("manifest.jsonl"):
            probs.append("populations.json does not describe this manifest.jsonl")
        if pop.get("counts") != {"official": 1531, "training_clean": 1000, "strict_unseen": 907}:
            probs.append(f"frozen counts are {pop.get('counts')}, expected official 1531 / training_clean 1000 / strict_unseen 907")
        if pop["inputs"]["jsb_dataset_revision"] != M.JSB_REVISION:
            probs.append("manifest was built for another JSB revision")
    except (OSError, ValueError, KeyError) as e:
        return [f"manifest directory unreadable: {e!r}"]
    try:
        ref = {n.lstrip("./"): h for n, h in _sums(os.path.join(jsb_dir, "SHA256SUMS_jsb_5bd0f46.txt")).items()}
        for s in M.SUBSETS:
            for sp in ("train", "val", "test"):
                rel = f"{s}/{sp}-00000-of-00001.parquet"
                path = os.path.join(jsb_dir, rel)
                if not os.path.isfile(path):
                    probs.append(f"missing {rel}")
                elif P.sha256_file(path) != ref.get(rel):
                    probs.append(f"{rel} differs from the revision's SHA256SUMS")
            if pop["inputs"]["jsb_test_parquet_sha256"].get(s) != ref.get(f"{s}/test-00000-of-00001.parquet"):
                probs.append(f"{s}: manifest test parquet hash differs from the revision's SHA256SUMS")
    except (OSError, ValueError) as e:
        probs.append(f"JSB checksum file unreadable: {e!r}")
    return probs


def longest_docs(jsb_dir, n=2):
    import pyarrow.parquet as pq
    out = {}
    for s in M.SUBSETS:
        t = pq.read_table(os.path.join(jsb_dir, s, "test-00000-of-00001.parquet"), columns=["json_schema"]).to_pylist()
        order = sorted(range(len(t)), key=lambda i: (-len(t[i]["json_schema"]), i))
        out[s] = order[:n]
    return out


def aggregates(rows):
    """Plain means per population x subset (the paired bootstrap lives in analyze_jsb.py)."""
    out = {}
    for pop in M.POPULATIONS:
        out[pop] = {}
        for sub in ("all",) + M.SUBSETS:
            sel = [r for r in rows if r["populations"][pop] and (sub == "all" or r["subset"] == sub)]
            out[pop][sub] = {"n": len(sel), **{m: (sum(r[m] for r in sel) / len(sel) if sel else None) for m in ("schema_compliance", "json_validity")},
                             "finish_length_fraction": (sum(r["finish_reason_inferred"] == "length" for r in sel) / len(sel) if sel and sel[0]["finish_reason_inferred"] else None)}
    return out
