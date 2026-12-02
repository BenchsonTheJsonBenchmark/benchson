"""R0 benchmark evaluation: planning and verification (stdlib only; no model, no GPU, no network, no lm-eval import).

Everything here is derived from the original artifacts (original_training/reference/results_*.json, lm_eval_tasks/, the published manifest). Anything the artifacts do
not state is NOT filled in: it is reported as unverified by the callers.
"""
import ast
import glob
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import struct
import textwrap

import smoke_plan as P

FAMILIES = ("create", "fix", "modify")
HARD_TIERS = ("Github_medium", "Github_hard", "schemas")           # lm_eval_tasks/benchson_hard.yaml (3 tiers x 3 families = the nine configurations)
ALL_TIERS = ("Github_easy", "Github_medium", "Github_hard", "Glaiveai2K", "Kubernetes", "Snowplow", "schemas")
ROWS_PER_FAMILY, TEST_ROWS = 150, 450
JUNE_README_SCORES = {"mean": 0.684, "create": 0.474, "fix": 0.772, "modify": 0.806}
PUBLISHED_REVISION = "7962b0947f7d96eb3a0e6b9b928d939c7f3061a6"
TEST_FILE_SHA256 = {"create": "fd00290eec86a10495f93532770857511b87a9666253e210b612f6f87cd524dd", "fix": "26cb2ce11fb653bbd255523e1dd00356a5a596f252abcf8d02e9724e1542af1b",
                    "modify": "a77be98191a72cef974647fc288082ac4d6c05152daf56cfde661ffaa2084b82"}      # = published_manifest.json source_file_sha256 (checked by the tests)
REQUIRED_KEYS = {"create": {"schema", "reference_json"}, "fix": {"schema", "erroneous_json", "valid_json"}, "modify": {"schema", "data", "instructions", "ground_truth"}}
GEN_KWARGS = {"until": ["\n\n\n\n"], "max_gen_toks": 2048, "do_sample": False, "temperature": 0.0}
LM_EVAL_VERSION = "0.4.10"
ADAPTER_PARAMS, BASE_PARAMS = 3433966080, 3402836480              # model_num_parameters recorded by June (adapter run / base run)
BATCH_SIZE = "8"
METRICS = ("json_validity", "schema_compliance", "semantic_fidelity", "exact_match", "change_fidelity")
DATASET_LINES_RE = re.compile(r"^dataset_path: aviv1ron1/Benchson\ndataset_name: (create|fix|modify)\n", re.M)
FORBIDDEN_IN_RUNNER = ("Trainer", "get_peft_model", "merge_and_unload", "save_pretrained", "resume_from_checkpoint", "optimizer", ".backward(", "rmtree",
                       "os.remove", "os.unlink", "snapshot_download", "hf_hub_download", "huggingface-cli")


def task_name(family, tier):
    return f"benchson_{family}_{tier}"


def hard_tasks():
    return [task_name(f, t) for f in FAMILIES for t in HARD_TIERS]


def all_tasks():
    return [task_name(f, t) for f in FAMILIES for t in sorted(ALL_TIERS)]


# ---------------------------------------------------------------- June baseline, recomputed from the artifact
def june_baseline(res):
    """res: parsed results_*.json. Tier values must be integer counts k/n; returns every aggregate so none is taken from a README."""
    per = {}
    for t in all_tasks():
        p = res["results"][t]["exact_match,none"]
        n = res["n-samples"][t]["effective"]
        k = p * n
        if abs(k - round(k)) > 1e-9:
            raise P.SmokeError(f"{t}: exact_match {p} x n {n} is not an integer count")
        per[t] = {"p": p, "n": n, "k": round(k), "stderr": res["results"][t].get("exact_match_stderr,none")}
    fam_unw = {f: sum(per[task_name(f, t)]["p"] for t in HARD_TIERS) / 3 for f in FAMILIES}
    fam_w = {f: sum(per[task_name(f, t)]["k"] for t in HARD_TIERS) / sum(per[task_name(f, t)]["n"] for t in HARD_TIERS) for f in FAMILIES}
    hk = sum(per[t]["k"] for t in hard_tasks())
    hn = sum(per[t]["n"] for t in hard_tasks())
    return {"per_task": per, "hard_unweighted_family": fam_unw, "hard_unweighted_mean": sum(fam_unw.values()) / 3, "hard_rowweighted_family": fam_w,
            "hard_rowweighted_overall": hk / hn, "hard_rows": hn, "all21_rowweighted": sum(v["k"] for v in per.values()) / sum(v["n"] for v in per.values()),
            "all_rows": sum(v["n"] for v in per.values())}


def baseline_problems(res, readme=JUNE_README_SCORES):
    try:
        b = june_baseline(res)
    except (KeyError, P.SmokeError) as e:
        return [f"baseline not computable: {e!r}"]
    probs = []
    got = dict(b["hard_unweighted_family"], mean=b["hard_unweighted_mean"])
    for k, want in readme.items():
        if round(got[k], 3) != want:
            probs.append(f"{k}: recomputed {got[k]:.4f} (unweighted mean of the 3 hard tiers) vs reported {want}")
    if b["all_rows"] != TEST_ROWS or b["hard_rows"] != 260:
        probs.append(f"row counts: all {b['all_rows']} (want {TEST_ROWS}), hard {b['hard_rows']} (want 260)")
    return probs


def june_protocol(res):
    c = res["config"]
    cfgs = res["configs"]
    gens = {json.dumps(v.get("generation_kwargs"), sort_keys=True) for v in cfgs.values()}
    return {"model": c["model"], "model_args": c["model_args"], "model_dtype": c["model_dtype"], "model_sha": c["model_sha"], "model_revision": c["model_revision"],
            "num_parameters": c["model_num_parameters"], "batch_size": c["batch_size"], "device": c["device"], "limit": c["limit"], "bootstrap_iters": c["bootstrap_iters"],
            "gen_kwargs_cli": c["gen_kwargs"], "seeds": [c["random_seed"], c["numpy_seed"], c["torch_seed"], c["fewshot_seed"]], "use_cache": c["use_cache"],
            "generation_kwargs_per_task": sorted(gens), "num_fewshot": sorted({v["num_fewshot"] for v in cfgs.values()}), "output_type": sorted({v["output_type"] for v in cfgs.values()}),
            "repeats": sorted({v["repeats"] for v in cfgs.values()}), "test_split": sorted({v["test_split"] for v in cfgs.values()}),
            "dataset_path_recorded": sorted({v["dataset_path"] for v in cfgs.values()}), "chat_template_sha": res["chat_template_sha"],
            "fewshot_as_multiturn": res["fewshot_as_multiturn"], "system_instruction": res["system_instruction"], "max_length": res["max_length"],
            "tokenizer_eos_token": res["tokenizer_eos_token"], "tokenizer_pad_token": res["tokenizer_pad_token"], "eot_token_id": res["eot_token_id"],
            "transformers_version": res["transformers_version"], "lm_eval_version": res["lm_eval_version"], "task_hashes": res["task_hashes"],
            "n_samples": {t: v["effective"] for t, v in res["n-samples"].items()}, "date_unix": res["date"], "total_evaluation_time_seconds": res["total_evaluation_time_seconds"],
            "env": res["pretty_env_info"].splitlines()[:6]}


def protocol_problems(f):
    p = []
    if f["generation_kwargs_per_task"] != [json.dumps(GEN_KWARGS, sort_keys=True)]:
        p.append(f"generation kwargs differ across tasks or from the repo YAML: {f['generation_kwargs_per_task']}")
    for k, want in (("batch_size", BATCH_SIZE), ("limit", None), ("num_fewshot", [0]), ("output_type", ["generate_until"]), ("repeats", [1]), ("test_split", ["test"]),
                    ("model_dtype", "torch.bfloat16"), ("model_sha", P.REVISION), ("fewshot_as_multiturn", True), ("system_instruction", None), ("gen_kwargs_cli", {})):
        if f[k] != want:
            p.append(f"{k}: {f[k]!r} != {want!r}")
    if f["chat_template_sha"] != P.CHAT_TEMPLATE_SHA256:
        p.append("chat template sha differs from the one verified for the R0 tokenizer")
    return p


# ---------------------------------------------------------------- the repo task code vs the code June embedded in its results
def _functions(src):
    tree = ast.parse(src)
    return {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef)}


def embedded_code_problems(res, utils_src):
    """June's results embed the source of every task's doc_to_text / doc_to_target / process_results / process_docs. They must equal lm_eval_tasks/utils.py."""
    fn = _functions(utils_src)
    probs = []
    for t, c in res["configs"].items():
        fam = t.split("_")[1]
        for key, name in (("doc_to_text", f"doc_to_text_{fam}"), ("doc_to_target", f"doc_to_target_{fam}"), ("process_results", f"process_results_{fam}")):
            if name not in fn:
                probs.append(f"utils.py has no {name}")
            elif textwrap.dedent(c[key]).strip() != fn[name].strip():
                probs.append(f"{t}.{key} differs from utils.py::{name}")
        if "doc_tier(doc) == tier" not in c["process_docs"]:
            probs.append(f"{t}.process_docs is not the tier filter")
    return probs


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


# ---------------------------------------------------------------- task YAML handling (original files are never edited; a derived copy is)
def _code_lines(text):
    return [l for l in text.splitlines() if not l.lstrip().startswith("#")]


def yaml_generation_problems(text):
    code = "\n".join(_code_lines(text))
    probs = []
    for needle in ('until: ["\\n\\n\\n\\n"]', "max_gen_toks: 2048", "do_sample: false", "temperature: 0.0", "output_type: generate_until", "test_split: test"):
        if needle not in code:
            probs.append(f"missing in base YAML: {needle}")
    for bad in ("train_split", "validation_split", "fewshot_split", "num_fewshot", "training_split", "limit"):
        if re.search(rf"^{bad}\b", code, re.M):
            probs.append(f"unexpected key in base YAML: {bad}")
    return probs


def patch_base_yaml(text, family, test_path):
    """Replaces exactly the two hub-dataset lines with a local JSON file of the TEST split. Nothing else changes."""
    if not os.path.isabs(test_path) or os.path.basename(test_path) != "test.jsonl":
        raise P.SmokeError(f"test data path must be an absolute path to a test.jsonl: {test_path!r}")
    m = DATASET_LINES_RE.findall("\n".join(_code_lines(text)) + "\n")
    if m != [family] or len(DATASET_LINES_RE.findall(text)) != 1:
        raise P.SmokeError(f"expected exactly one hub dataset block for {family}")
    new = f"dataset_path: json\ndataset_kwargs:\n  data_files:\n    test: {json.dumps(test_path)}\n"
    return DATASET_LINES_RE.sub(lambda _m: new, text, count=1)


FUNC_RE = re.compile(r"!function\s+([A-Za-z_][\w.]*)")
INCLUDE_RE = re.compile(r"^include:\s*(\S+)\s*$")


def _yaml_files(d):
    return sorted(os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs if f.endswith(".yaml"))


def function_references(tasks_dir):
    """Every `!function <module>.<name>` in the YAMLs of tasks_dir, with the file lm-eval 0.4.x will import for it: <directory of the YAML containing the tag>/<module>.py
    (observed in the 0.4.10 traceback `.../tiers/utils.py`; same rule in the 0.4.x import_function: yaml_path.parent / f"{module_name}.py")."""
    refs = []
    for y in _yaml_files(tasks_dir):
        for line in _code_lines(_read(y)):
            for m in FUNC_RE.finditer(line.split(" #")[0]):
                parts = m.group(1).split(".")
                module, func = ".".join(parts[:-1]), parts[-1]
                refs.append({"yaml": y, "ref": m.group(1), "module": module, "function": func,
                             "expected_file": os.path.normpath(os.path.join(os.path.dirname(y), module + ".py")) if module else None})
    return refs


def _toplevel_names(path):
    tree = ast.parse(_read(path))
    names = set()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.Assign):
            names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    return names


def _dynamic_names(path):
    """Names a module defines once executed, the way lm-eval executes it (importlib.util.spec_from_file_location + exec_module; nothing is registered in sys.modules).
    Needed because utils.py creates the keep_<tier> functions with globals()[...] in a loop, which no static scan can see."""
    spec = importlib.util.spec_from_file_location("_benchson_task_module_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {n for n in dir(mod) if not n.startswith("__")}


def function_reference_problems(tasks_dir):
    """Static, CPU-only: every !function must point to an existing .py that defines the function, every include: must exist. Catches the failure that otherwise appears only inside the GPU job."""
    probs, cache = [], {}
    rel = lambda p: os.path.relpath(p, tasks_dir)                        # noqa: E731
    for r in function_references(tasks_dir):
        if not r["module"]:
            probs.append(f"{rel(r['yaml'])}: !function {r['ref']} has no module part")
            continue
        f = r["expected_file"]
        if not os.path.isfile(f):
            probs.append(f"{rel(r['yaml'])}: !function {r['ref']} resolves to {rel(f)}, which does not exist")
            continue
        try:
            if f not in cache:
                cache[f] = _toplevel_names(f)
        except SyntaxError as e:
            probs.append(f"{rel(f)} is not valid Python: {e}")
            continue
        if r["function"] not in cache[f]:
            try:                                                         # not a top-level def: it may be created at import time (globals()[...]); executing the module decides
                if ("dyn", f) not in cache:
                    cache[("dyn", f)] = _dynamic_names(f)
                found = r["function"] in cache[("dyn", f)]
            except Exception as e:                                       # noqa: BLE001 - a module that cannot even be imported is exactly what this check must report
                probs.append(f"{rel(f)} cannot be imported: {type(e).__name__}: {e}")
                continue
            if not found:
                probs.append(f"{rel(r['yaml'])}: {rel(f)} does not define {r['function']}")
    for y in _yaml_files(tasks_dir):
        for line in _code_lines(_read(y)):
            m = INCLUDE_RE.match(line)
            if m and not os.path.isfile(os.path.normpath(os.path.join(os.path.dirname(y), m.group(1)))):
                probs.append(f"{rel(y)}: include {m.group(1)} does not exist")
    return probs


def derive_task_dir(src_dir, dst_dir, test_files):
    """dst_dir must not exist. Copies utils.py, groups, tiers byte-identically; patches only the three base YAMLs. Returns the provenance table."""
    for fam in FAMILIES:                                                 # independent of data_problems: no derived task may ever point at a file that is not the published test split
        f = test_files.get(fam)
        if not f or os.path.basename(f) != "test.jsonl" or not os.path.isfile(f) or P.sha256_file(f) != TEST_FILE_SHA256[fam]:
            raise P.SmokeError(f"{fam}: not the published test split (name or sha256); no task directory was created")
    os.makedirs(dst_dir)
    os.makedirs(os.path.join(dst_dir, "tiers"))
    table = {}
    names = ["utils.py", "benchson.yaml", "benchson_hard.yaml", "benchson_tiers.yaml"] + [f"benchson_{f}.yaml" for f in FAMILIES]
    names += [os.path.join("tiers", n) for n in sorted(os.listdir(os.path.join(src_dir, "tiers"))) if n.endswith(".yaml")]
    for rel in names:
        with open(os.path.join(src_dir, rel), "rb") as f:
            raw = f.read()
        out, patched = raw, False
        if rel in {f"benchson_{f}.yaml" for f in FAMILIES}:
            fam = rel[len("benchson_"):-len(".yaml")]
            probs = yaml_generation_problems(raw.decode())
            if probs:
                raise P.SmokeError("; ".join(probs))
            out, patched = patch_base_yaml(raw.decode(), fam, test_files[fam]).encode(), True
        with open(os.path.join(dst_dir, rel), "xb") as f:
            f.write(out)
        table[rel] = {"source_sha256": hashlib.sha256(raw).hexdigest(), "derived_sha256": hashlib.sha256(out).hexdigest(), "patched": patched}
    # lm-eval imports `!function utils.<name>` from <yaml dir>/utils.py. The tier YAMLs live in tiers/ and the original tiers/ holds no utils.py, so the module is placed there
    # as a byte-identical copy of lm_eval_tasks/utils.py (same code, same functions); nothing else is added.
    for f in sorted({r["expected_file"] for r in function_references(dst_dir) if r["expected_file"] and not os.path.isfile(r["expected_file"])}):
        rel = os.path.relpath(f, dst_dir)
        if os.path.basename(f) != "utils.py":
            raise P.SmokeError(f"unresolvable !function module {rel}: only a copy of utils.py can be supplied")
        with open(os.path.join(src_dir, "utils.py"), "rb") as fh:
            raw = fh.read()
        with open(f, "xb") as fh:
            fh.write(raw)
        sha = hashlib.sha256(raw).hexdigest()
        table[rel] = {"source_sha256": sha, "derived_sha256": sha, "patched": False, "added_from": "utils.py"}
    probs = function_reference_problems(dst_dir)
    if probs:
        raise P.SmokeError("derived task directory has unresolved references: " + "; ".join(probs[:3]))
    return table


def derived_problems(src_dir, dst_dir, table):
    probs = []
    for rel, e in table.items():
        s, d = os.path.join(src_dir, rel), os.path.join(dst_dir, rel)
        if not os.path.exists(d):
            probs.append(f"missing derived file {rel}")
            continue
        if P.sha256_file(d) != e["derived_sha256"]:
            probs.append(f"derived file changed since it was written: {rel}")
        if e.get("added_from"):
            if P.sha256_file(os.path.join(src_dir, e["added_from"])) != e["source_sha256"]:
                probs.append(f"{rel}: no longer a copy of {e['added_from']}")
            continue
        if os.path.exists(s) and P.sha256_file(s) != e["source_sha256"]:
            probs.append(f"original file changed: {rel}")
        if not e["patched"] and e["source_sha256"] != e["derived_sha256"]:
            probs.append(f"unpatched file differs from the original: {rel}")
        if e["patched"]:
            a, b = _read(s).splitlines(), _read(d).splitlines()
            removed = [l for l in a if l not in b]
            added = [l for l in b if l not in a]
            if len(removed) != 2 or not removed[0].startswith("dataset_path: aviv1ron1") or not removed[1].startswith("dataset_name:") or len(added) != 4:
                probs.append(f"{rel}: more than the dataset lines differ")
    probs += function_reference_problems(dst_dir)
    return probs


# ---------------------------------------------------------------- data
def sha_lines(path):
    with open(path, "rb") as f:
        return [l for l in f.read().split(b"\n") if l]


def tier_of(row):
    return row.get("subset") or row.get("source")


def data_problems(paths, june_n, published_manifest=None):
    """paths: {family: path to test.jsonl}. Test split only, byte-identical to the published files, row/tier counts equal June's n-samples."""
    probs = []
    for fam in FAMILIES:
        p = paths.get(fam)
        if p:                                                            # the name is judged first and independently of existence, so a train/validation path is always named as such
            parts = os.path.normpath(p).split(os.sep)
            if os.path.basename(p) != "test.jsonl" or any(x in ("train.jsonl", "validation.jsonl") or x.startswith("train_") for x in parts):
                probs.append(f"{fam}: not a test.jsonl path ({p})")
        if not p or not os.path.isfile(p):
            probs.append(f"{fam}: test file missing")
            continue
        sha = P.sha256_file(p)
        if sha != TEST_FILE_SHA256[fam]:
            probs.append(f"{fam}: sha256 {sha} is not the published test split")
        if published_manifest and published_manifest["source_file_sha256"].get(f"{fam}/test.jsonl") != sha:
            probs.append(f"{fam}: differs from published_manifest.json")
        rows = []
        for l in sha_lines(p):
            try:
                rows.append(json.loads(l))
            except ValueError:
                probs.append(f"{fam}: a row is not JSON")
                break
        if len(rows) != ROWS_PER_FAMILY:
            probs.append(f"{fam}: {len(rows)} rows, expected {ROWS_PER_FAMILY}")
        miss = [i for i, r in enumerate(rows) if not REQUIRED_KEYS[fam] <= set(r)]
        if miss:
            probs.append(f"{fam}: rows {miss[:5]} lack required keys {sorted(REQUIRED_KEYS[fam])}")
        counts = {}
        for r in rows:
            counts[tier_of(r)] = counts.get(tier_of(r), 0) + 1
        want = {t: june_n[task_name(fam, t)] for t in ALL_TIERS}
        if counts != want:
            probs.append(f"{fam}: tier counts {counts} differ from June n-samples {want}")
        if len({r.get("name") for r in rows}) != len(rows):
            probs.append(f"{fam}: duplicate names")
    return probs


def source_of_tiers(rows_by_family):
    """Documents that Github_* tiers are Benchson instances built from JSONSchemaBench schemas and `schemas` from JSONSchemaStore; none is a JSONSchemaBench task."""
    out = {}
    for fam, rows in rows_by_family.items():
        for r in rows:
            out.setdefault(tier_of(r), set()).add(r.get("source"))
    return {t: sorted(v) for t, v in out.items()}


# ---------------------------------------------------------------- command line (identical to the original run; only paths are ours)
def model_args(adapter_dir=None, pin_revision=False):
    s = f"pretrained={P.MODEL}"
    if pin_revision:
        s += f",revision={P.REVISION}"
    if adapter_dir:
        s += f",peft={adapter_dir}"
    return s


def lm_eval_argv(margs, tasks_dir, output_dir, smoke_limit=None):
    a = ["--model", "hf", "--model_args", margs, "--tasks", "benchson_tiers", "--include_path", tasks_dir, "--apply_chat_template", "--log_samples",
         "--output_path", output_dir, "--batch_size", BATCH_SIZE, "--device", "cuda:0"]
    if smoke_limit is not None:
        if not isinstance(smoke_limit, int) or smoke_limit < 1:
            raise P.SmokeError("smoke limit must be a positive integer")
        a += ["--limit", str(smoke_limit)]
    return a


def margs_problems(s, adapter_dir=None):
    kv = dict(x.split("=", 1) for x in s.split(","))
    probs = [f"unexpected model_args key {k}" for k in kv if k not in ("pretrained", "peft", "revision")]
    if kv.get("pretrained") != P.MODEL:
        probs.append("pretrained must be the hub id used in June (resolved offline from the local cache)")
    if kv.get("peft") != adapter_dir:
        probs.append("peft path differs from the adapter under evaluation")
    return probs


# ---------------------------------------------------------------- adapter / tokenizer / memory
def adapter_files(adapter_dir):
    return sorted(f for f in os.listdir(adapter_dir) if os.path.isfile(os.path.join(adapter_dir, f)))


def adapter_snapshot(adapter_dir):
    return {f: P.sha256_file(os.path.join(adapter_dir, f)) for f in adapter_files(adapter_dir)}


def adapter_problems(adapter_dir, out_dirs=()):
    probs = []
    if not os.path.isdir(adapter_dir):
        return [f"adapter directory missing: {adapter_dir}"]
    real = os.path.realpath(adapter_dir)
    for d in out_dirs:
        r = os.path.realpath(d)
        if real == r or real.startswith(r + os.sep) or r.startswith(real + os.sep):
            probs.append(f"adapter directory overlaps an output directory: {d}")
    for f in ("adapter_config.json", "adapter_model.safetensors"):
        if not os.path.isfile(os.path.join(adapter_dir, f)):
            probs.append(f"missing {f}")
    if probs:
        return probs
    cfg = json.loads(_read(os.path.join(adapter_dir, "adapter_config.json")))
    probs += P.lora_problems(cfg)
    if cfg.get("peft_type") != "LORA" or cfg.get("alora_invocation_tokens") is not None or cfg.get("modules_to_save") is not None or cfg.get("use_dora"):
        probs.append("adapter_config is not the plain LoRA of the original recipe")
    if os.path.basename(str(cfg.get("base_model_name_or_path", "")).rstrip("/")) != P.REVISION:
        probs.append("adapter base_model_name_or_path is not the pinned model revision")
    bad = P.safetensors_problem(os.path.join(adapter_dir, "adapter_model.safetensors"))
    if bad:
        probs.append(f"adapter_model.safetensors: {bad}")
    return probs


def template_problems(tokenizer_template):
    """June's results store only the sha256 of the chat template, so that is what is compared."""
    if hashlib.sha256(tokenizer_template.encode()).hexdigest() != P.CHAT_TEMPLATE_SHA256:
        return ["tokenizer chat template sha256 differs from the one June used"]
    return []


def kv_cache_bytes(cfg, tokens, batch, dtype_bytes=2):
    layers = cfg["num_hidden_layers"]
    kv = cfg.get("num_key_value_heads") or cfg["num_attention_heads"]
    hd = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    return 2 * layers * kv * hd * dtype_bytes * tokens * batch


def load_utils(path):
    spec = importlib.util.spec_from_file_location("benchson_lm_eval_utils", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- reading lm-eval output
def find_outputs(out_dir):
    res = sorted(glob.glob(os.path.join(out_dir, "**", "results_*.json"), recursive=True))
    smp = sorted(glob.glob(os.path.join(out_dir, "**", "samples_*.jsonl"), recursive=True))
    return res, smp


def samples_by_task(sample_files):
    out = {}
    for f in sample_files:
        m = re.match(r"samples_(.+)_\d{4}-\d{2}-\d{2}T[\d\-.]+\.jsonl$", os.path.basename(f))
        if not m:
            raise P.SmokeError(f"unrecognised samples file name {f}")
        out[m.group(1)] = f
    return out


def read_samples(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def _finite01(x):
    return isinstance(x, (int, float)) and math.isfinite(x) and 0.0 <= x <= 1.0


MODES = ("r0", "base")


def safetensors_header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n))


def adapter_numel(adapter_dir):
    """Number of elements in the adapter's tensors, read from the safetensors header only (no weights loaded). Returns (count, problems)."""
    probs = []
    try:
        header = safetensors_header(os.path.join(adapter_dir, "adapter_model.safetensors"))
    except (OSError, ValueError, struct.error) as e:
        return None, [f"adapter header unreadable: {e!r}"]
    total = 0
    for name, v in header.items():
        if name == "__metadata__":
            continue
        if "lora_A" not in name and "lora_B" not in name:
            probs.append(f"unexpected tensor in the adapter: {name}")
        total += math.prod(v["shape"])
    return total, probs


def lora_numel_from_config(model_cfg, r, target_modules):
    """Expected LoRA element count from the base model's config.json and the adapter's (r, target_modules): per layer, per target module, r x (in + out)."""
    h, layers, nh = model_cfg["hidden_size"], model_cfg["num_hidden_layers"], model_cfg["num_attention_heads"]
    kv = model_cfg.get("num_key_value_heads") or nh
    hd = model_cfg.get("head_dim") or h // nh
    inter = model_cfg["intermediate_size"]
    dims = {"q_proj": (h, nh * hd), "k_proj": (h, kv * hd), "v_proj": (h, kv * hd), "o_proj": (nh * hd, h), "gate_proj": (h, inter), "up_proj": (h, inter), "down_proj": (inter, h)}
    unknown = [m for m in target_modules if m not in dims]
    if unknown:
        raise P.SmokeError(f"cannot derive the LoRA size for target modules {unknown}")
    return layers * sum(r * (dims[m][0] + dims[m][1]) for m in target_modules)


def model_provenance(snapshot_dir):
    """Facts about the local snapshot that stand in for lm-eval's `model_sha` (which lm-eval cannot resolve offline). Blob names in the HF cache are content hashes for LFS files."""
    base = os.path.dirname(os.path.dirname(os.path.normpath(snapshot_dir)))
    try:
        refs = _read(os.path.join(base, "refs", "main")).strip()
    except OSError:
        refs = None
    files = {}
    if os.path.isdir(snapshot_dir):
        for n in sorted(os.listdir(snapshot_dir)):
            p = os.path.join(snapshot_dir, n)
            if os.path.isfile(p):
                files[n] = {"blob": os.path.basename(os.path.realpath(p)), "size": os.path.getsize(p)}
    return {"snapshot_dir": snapshot_dir, "refs_main": refs, "problems": P.snapshot_problems(snapshot_dir), "files": files}


def model_identity_problems(rc, pin_revision, provenance):
    """Which base-model revision was evaluated. Never accepts an arbitrary revision: a reported model_sha must be the pinned one; if lm-eval reports none, an explicit pinned
    `revision=` plus a complete snapshot of that revision (or revision 'main' with refs/main = pinned) must be shown by provenance recorded or re-read from the local cache."""
    probs = []
    ma = rc.get("model_args") or {}
    rev = ma.get("revision")
    if rev is not None and rev != P.REVISION:
        probs.append(f"model_args revision {rev!r} is not the pinned revision {P.REVISION}")
    if pin_revision is True and rev != P.REVISION:
        probs.append("the run was meant to pin the revision but model_args carries none")
    if pin_revision is False and rev is not None:
        probs.append("model_args carries a revision although the run was not meant to pin one")
    sha = rc.get("model_sha")
    if sha:
        if sha != P.REVISION:
            probs.append(f"model_sha {sha} is not the pinned revision")
        return probs
    prov = provenance or {}
    if not prov:
        return probs + ["lm-eval reports no model_sha and no snapshot provenance is available"]
    if os.path.basename(str(prov.get("snapshot_dir", "")).rstrip("/")) != P.REVISION:
        probs.append("provenance: snapshot directory is not named after the pinned revision")
    if prov.get("problems"):
        probs.append("provenance: snapshot incomplete: " + "; ".join(prov["problems"][:2]))
    if rev is None and prov.get("refs_main") != P.REVISION:
        probs.append(f"revision 'main' was used but refs/main is {prov.get('refs_main')!r}, not the pinned revision")
    mr = rc.get("model_revision")
    if rev is not None and mr not in (None, "", rev, "main"):      # 'main' tolerated: lm-eval may echo its default; the revision actually loaded is the one in model_args + the snapshot
        probs.append(f"model_revision {mr!r} differs from the revision in model_args")
    if rev is None and mr not in (None, "", "main"):
        probs.append(f"model_revision {mr!r} is unexpected without a pinned revision")
    return probs


def model_args_problems(ma, mode, adapter_dir):
    probs = [f"unexpected model_args key {k!r}" for k in ma if k not in ("pretrained", "revision", "peft")]
    if ma.get("pretrained") != P.MODEL:
        probs.append(f"pretrained is {ma.get('pretrained')!r}, expected {P.MODEL!r}")
    if mode == "r0":
        if ma.get("peft") != adapter_dir:
            probs.append(f"peft is {ma.get('peft')!r}, expected the adapter under test {adapter_dir!r}")
    elif "peft" in ma:
        probs.append("base-model control must not load an adapter")
    return probs


def task_hash_selfcheck(samples, res):
    """Informational. Assumed lm-eval algorithm (unverified here): task hash = sha256 of the concatenation of doc_hash + prompt_hash + target_hash over the logged samples, in order.
    True for a task if this run's own per-sample hashes reproduce its reported task_hash. It says nothing about June."""
    out = {}
    for t, ss in samples.items():
        try:
            h = hashlib.sha256("".join(s["doc_hash"] + s["prompt_hash"] + s["target_hash"] for s in ss).encode("utf-8")).hexdigest()
        except KeyError:
            out[t] = None
            continue
        out[t] = h == (res.get("task_hashes") or {}).get(t)
    return out


def expected_row_counts(june, smoke_limit):
    jn = {t: v["effective"] for t, v in june["n-samples"].items()}
    return {t: (n if smoke_limit is None else min(smoke_limit, n)) for t, n in jn.items()}


def predictions_problems(rows, expected):
    probs = []
    by = {}
    for r in rows:
        by.setdefault(r.get("task"), []).append(r.get("doc_id"))
    if sorted(t for t in by if t) != sorted(expected):
        probs.append(f"tasks in predictions: {len(by)}, expected {len(expected)}")
    for t, n in expected.items():
        ids = by.get(t, [])
        if len(ids) != n or sorted(i for i in ids if isinstance(i, int)) != list(range(n)):
            probs.append(f"{t}: {len(ids)} predictions, expected doc ids 0..{n - 1}")
    if len(rows) != sum(expected.values()):
        probs.append(f"{len(rows)} predictions in total, expected {sum(expected.values())}")
    return probs


def expected_inputs(adapter_dir, snapshot_dir, june_base):
    """Everything verify_eval needs that comes from files rather than from the run: June's base-run results, the adapter's tensor element count (safetensors header), the same count
    derived independently from the base model's config.json and the adapter's r / target_modules, and the snapshot provenance. Reads only; no weights are loaded."""
    kw = {"june_base": june_base, "provenance": model_provenance(snapshot_dir) if snapshot_dir else None, "adapter_numel_value": None, "adapter_config_numel": None, "problems": []}
    if adapter_dir:
        n, probs = adapter_numel(adapter_dir)
        kw["adapter_numel_value"] = n if not probs else None
        kw["problems"] += probs
        try:
            acfg = json.loads(_read(os.path.join(adapter_dir, "adapter_config.json")))
            mcfg = json.loads(_read(os.path.join(snapshot_dir, "config.json")))
            kw["adapter_config_numel"] = lora_numel_from_config(mcfg, int(acfg["r"]), list(acfg["target_modules"]))
        except (OSError, ValueError, KeyError, TypeError, P.SmokeError) as e:
            kw["problems"].append(f"config-derived adapter size unavailable: {e!r}")
    return kw


def verify_eval(june, res, samples, adapter_before, adapter_after, adapter_dir, utils_src, mode="r0", smoke_limit=None, june_base=None, adapter_numel_value=None,
                adapter_config_numel=None, provenance=None, pin_revision=None, predictions=None):
    """june, res: parsed results JSONs (June v2 reference, this run). samples: {task: [sample dicts]}. mode: 'r0' (adapter attached) or 'base' (control); anything else is an error,
    because an unrecognised mode must never fall through to the other branch. Returns checks; each has `essential`."""
    if mode not in MODES:
        raise P.SmokeError(f"unknown evaluation mode {mode!r}; expected one of {MODES}")

    def c2(name, ok, detail="", essential=True, skipped=False):
        x = P.check(name, bool(ok), detail)
        x["essential"] = essential
        if skipped:
            x["skipped"] = True
        return x
    jc, rc = june["config"], res["config"]
    exp = expected_row_counts(june, smoke_limit)
    out = []
    tasks = [t for t in res.get("results", {}) if t != "benchson_tiers"]
    out.append(c2("21 tier tasks evaluated (3 families x 7 tiers)", sorted(tasks) == sorted(all_tasks()), f"{len(tasks)} tasks"))
    ns = res.get("n-samples", {})
    jorig = {t: v["original"] for t, v in june["n-samples"].items()}
    out.append(c2("n-samples: all 450 test rows present per task, effective rows = June's (full run) or min(limit, n) (smoke)",
                  all(ns.get(t, {}).get("original") == jorig[t] and ns.get(t, {}).get("effective") == exp[t] for t in all_tasks()) and sum(jorig.values()) == TEST_ROWS,
                  f"limit={rc.get('limit')}"))
    out.append(c2(f"limit recorded by lm-eval is {smoke_limit}", rc.get("limit") == smoke_limit, f"limit={rc.get('limit')}"))
    out.append(c2(f"per-example samples: every task has exactly its expected rows ({sum(exp.values())} in total)",
                  set(samples) == set(all_tasks()) and all(len(samples[t]) == exp[t] for t in all_tasks()), f"{sum(len(v) for v in samples.values())} samples"))
    ids_ok = all(sorted(s.get("doc_id") for s in samples[t]) == list(range(exp[t])) for t in samples if t in exp and samples[t] and "doc_id" in samples[t][0])
    out.append(c2("each task's doc ids are 0..n-1, each once", ids_ok, ""))
    if predictions is not None:
        pp = predictions_problems(predictions, exp)
        out.append(c2("predictions.jsonl: all 21 tasks, the expected number of rows, each doc id once", not pp, "; ".join(pp[:3])))
    fixed = (("model is hf", rc.get("model") == "hf"), ("batch_size 8", rc.get("batch_size") == BATCH_SIZE), ("dtype bfloat16", rc.get("model_dtype") == jc["model_dtype"]),
             ("bootstrap_iters equal", rc.get("bootstrap_iters") == jc["bootstrap_iters"]),
             ("seeds equal", [rc.get(k) for k in ("random_seed", "numpy_seed", "torch_seed", "fewshot_seed")] == [jc[k] for k in ("random_seed", "numpy_seed", "torch_seed", "fewshot_seed")]),
             ("no CLI generation overrides", rc.get("gen_kwargs") == {}), ("device cuda:0", rc.get("device") == "cuda:0"))
    for name, ok in fixed:
        out.append(c2(f"config: {name}", ok, ""))
    ip = model_identity_problems(rc, pin_revision, provenance)
    how = "lm-eval model_sha" if rc.get("model_sha") else "snapshot provenance (lm-eval reported no model_sha)"
    out.append(c2(f"base model revision is the pinned {P.REVISION[:8]}... (via {how})", not ip, "; ".join(ip)))
    mp = model_args_problems(rc.get("model_args") or {}, mode, adapter_dir)
    out.append(c2("model_args: hub id pretrained, optional pinned revision, and peft = the adapter under test" if mode == "r0" else "model_args: base model only (no adapter)", not mp, "; ".join(mp)))
    base_params = ((june_base or {}).get("config") or {}).get("model_num_parameters", BASE_PARAMS)
    got = rc.get("model_num_parameters")
    if mode == "base":
        out.append(c2(f"model_num_parameters == {base_params} (June's base-model run)", got == base_params, f"{got}"))
    elif adapter_numel_value is None:
        out.append(c2("model_num_parameters == base parameters + adapter tensor elements", False, "adapter tensor size could not be derived; no expected value is assumed"))
    else:
        want = base_params + adapter_numel_value
        out.append(c2(f"model_num_parameters == {base_params} (June base) + {adapter_numel_value} (adapter tensors) = {want}", got == want, f"{got}"))
        out.append(c2("adapter tensor elements equal the size derived from the base model config.json and adapter r / target_modules",
                      adapter_config_numel is not None and adapter_config_numel == adapter_numel_value,
                      f"from config {adapter_config_numel}, from tensors {adapter_numel_value}" if adapter_config_numel is not None else "not derivable (base config.json or adapter_config.json unreadable)"))
        out.append(c2("model_num_parameters equals June's v2 adapter run (same LoRA shape)", got == jc["model_num_parameters"], f"{got} vs {jc['model_num_parameters']}", essential=False))
    out.append(c2("chat template identical to June's (sha256)", res.get("chat_template_sha") == june["chat_template_sha"] == P.CHAT_TEMPLATE_SHA256, ""))
    out.append(c2("chat template applied: fewshot_as_multiturn and system_instruction as in June", res.get("fewshot_as_multiturn") == june["fewshot_as_multiturn"] and res.get("system_instruction") == june["system_instruction"], ""))
    out.append(c2("tokenizer special tokens and max_length as in June", all(res.get(k) == june[k] for k in ("tokenizer_eos_token", "tokenizer_pad_token", "eot_token_id", "max_length")), ""))
    cfg_ok = all(rc_t.get("generation_kwargs") == GEN_KWARGS and rc_t.get("num_fewshot") == 0 and rc_t.get("output_type") == "generate_until" and rc_t.get("test_split") == "test" and rc_t.get("repeats") == 1
                 for rc_t in res.get("configs", {}).values()) and bool(res.get("configs"))
    out.append(c2("every task: greedy, max_gen_toks 2048, until 4x newline, 0-shot, test split", cfg_ok, ""))
    funcs = _functions(utils_src)
    code_ok = all(textwrap.dedent(c[k]).strip() == funcs.get(f"{k}_{t.split('_')[1]}", "").strip() for t, c in res.get("configs", {}).items() for k in ("doc_to_text", "doc_to_target", "process_results"))
    out.append(c2("prompt and scoring entry functions in this run equal those embedded in June's results", code_ok and bool(res.get("configs")), ""))
    nonfin = [(t, m) for t in tasks for m in METRICS if f"{m},none" in res["results"][t] and not _finite01(res["results"][t][f"{m},none"])]
    out.append(c2("all metrics finite and within [0, 1]", not nonfin, f"{nonfin[:3]}"))
    if samples:
        mism = [t for t, ss in samples.items() if ss and "exact_match" in ss[0] and abs(sum(s["exact_match"] for s in ss) / len(ss) - res["results"].get(t, {}).get("exact_match,none", float("nan"))) > 1e-9]
        out.append(c2("per-example exact_match averages to the reported tier score", not mism, f"{mism[:3]}"))
    if mode == "r0":
        out.append(c2("adapter directory unchanged by the evaluation (file set and sha256)", bool(adapter_before) and adapter_before == adapter_after, "before/after differ or the record is missing"))
    else:
        out.append(c2("no adapter in the base-model control", adapter_before is None and adapter_after is None, ""))
    sc = task_hash_selfcheck(samples, res)
    checkable = {t: v for t, v in sc.items() if v is not None}
    out.append(c2("this run's own per-sample hashes reproduce its task_hashes (assumed lm-eval algorithm; informational)",
                  all(v is True for v in checkable.values()), f"mismatch for {[t for t, v in checkable.items() if v is not True][:3]}" if checkable else "no per-sample hashes logged: skipped",
                  essential=False, skipped=not checkable))
    if smoke_limit is None:
        diff = sorted(t for t in june["task_hashes"] if (res.get("task_hashes") or {}).get(t) != june["task_hashes"][t])
        out.append(c2("task_hashes equal June's (same test docs, rendered prompts and targets)", not diff, f"differ for {len(diff)} of {len(june['task_hashes'])} tasks: {diff[:3]}", essential=False))
    else:
        out.append(c2("task_hashes equal June's: not comparable under --limit (the hash covers only the sampled docs); decided by the full run", True,
                      "skipped, not evidence of equality", essential=False, skipped=True))
    out.append(c2("lm-eval version equal to June's", res.get("lm_eval_version") == june["lm_eval_version"], f"{res.get('lm_eval_version')} vs {june['lm_eval_version']}", essential=False))
    out.append(c2("transformers version equal to June's evaluation", res.get("transformers_version") == june["transformers_version"], f"{res.get('transformers_version')}", essential=False))
    return out


def eval_final_status(phases, checks, smoke=False):
    codes = {"preflight": ("FAILED_PREFLIGHT", 2), "evaluation": ("FAILED_EVALUATION", 3), "verification": ("FAILED_VERIFICATION", 4)}
    for k, err in phases.items():
        if err:
            return codes[k]
    if any((not c["ok"]) and c.get("essential", True) for c in checks):
        return codes["verification"]
    if smoke:
        return "SMOKE_ONLY_COMPLETED", 0
    return ("COMPLETED_WITH_WARNINGS", 0) if any(not c["ok"] for c in checks) else ("COMPLETED", 0)


# ---------------------------------------------------------------- comparison with June
def compare(june, res):
    jb, rb = june_baseline(june), june_baseline(res)
    rows = []
    for t in all_tasks():
        a, b = jb["per_task"][t], rb["per_task"][t]
        rows.append({"task": t, "hard": t in hard_tasks(), "n": a["n"], "june_k": a["k"], "r0_k": b["k"], "june_em": a["p"], "r0_em": b["p"], "diff": b["p"] - a["p"]})
    keys = ("hard_unweighted_family", "hard_unweighted_mean", "hard_rowweighted_family", "hard_rowweighted_overall", "all21_rowweighted")
    return {"rows": rows, **{k: {"june": jb[k], "r0": rb[k]} for k in keys}}


def bootstrap_difference(r0_flags, june_kn, b=10000, seed=0):
    """Test-set sampling noise only. r0_flags: {task: [0/1 per doc]} for the nine hard tasks; june_kn: {task: (k, n)}.
    R0: resample the task's documents; June: Bernoulli(k/n) per document (its per-example results are not available). Independent, unpaired; the
    differences are R0 minus June. Does NOT include run-to-run (initialisation / hardware) variance."""
    rng = random.Random(seed)
    tasks = hard_tasks()
    stats = {"mean": [], **{f: [] for f in FAMILIES}}
    for _ in range(b):
        fam = {f: [] for f in FAMILIES}
        for t in tasks:
            flags = r0_flags[t]
            k, n = june_kn[t]
            r0 = sum(flags[rng.randrange(len(flags))] for _ in range(len(flags))) / len(flags)
            jn = sum(1 for _ in range(n) if rng.random() < k / n) / n
            fam[t.split("_")[1]].append(r0 - jn)
        fm = {f: sum(v) / 3 for f, v in fam.items()}
        for f in FAMILIES:
            stats[f].append(fm[f])
        stats["mean"].append(sum(fm.values()) / 3)
    out = {}
    for k, v in stats.items():
        v.sort()
        out[k] = {"lo95": v[int(0.025 * b)], "median": v[b // 2], "hi95": v[int(0.975 * b) - 1], "p_r0_greater": sum(1 for x in v if x > 0) / b}
    return out
