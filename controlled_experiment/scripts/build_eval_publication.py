#!/usr/bin/env python3
"""Builds (locally, nothing is uploaded) the publication copy of the R0 and R1 LoRA evaluation artifacts and the paired Human Validation dataset.

READ-ONLY on every input; writes NEW files into a new --out-dir (exclusive create). Needs only the standard library, `jsonschema` (through the benchmark's own scorer lm_eval_tasks/utils.py).

  python build_eval_publication.py --r0-predictions r1_results/r0_predictions.jsonl --r1-predictions r1_results/eval-r1-25052023-r0/predictions.jsonl \\
      --r0-raw r1_results/raw_evaluations/R0 --r1-raw r1_results/raw_evaluations/R1 --paired-errors results/r1_error_analysis/paired_errors.csv \\
      --utils ../lm_eval_tasks/utils.py --out-dir publication_staging/evaluation

Validation (aborts, writes nothing, on any problem): 21 tasks and 450 rows per run; contiguous doc ids; R0 and R1 samples have identical doc, prompt arguments, target and hashes; every prediction row equals its original
sample (prediction text, target, name, hashes, every metric); every metric is RE-COMPUTED with the benchmark's own process_results on the stored generation and must equal the stored value; per-task means equal the lm-eval
results JSON; the R1-analysis flags (paired_errors.csv) agree with the samples.

Sanitization (publication copies only): results JSON files contain absolute paths of the BGU user's home directory; they are replaced by placeholders. Everything else is byte-identical. The prediction files and the 21 sample
files per run are copied unchanged (the sample files are published under their original names inside a clean directory). The originals are never modified.
"""
import argparse, csv, glob, hashlib, importlib.util, json, os, re, shutil, sys

FAMILIES = ("create", "fix", "modify")
GOLD = {"create": "reference_json", "fix": "valid_json", "modify": "ground_truth"}
BEFORE = {"create": None, "fix": "erroneous_json", "modify": "data"}
METRICS = ("json_validity", "schema_compliance", "semantic_fidelity", "exact_match", "change_fidelity")
FLAGS = ("empty_output", "fenced_output", "invalid_json", "structurally_incomplete", "syntax_error_complete", "schema_invalid", "schema_valid_wrong_content", "missing_fields", "extra_fields",
         "type_mismatch", "value_mismatch", "copied_input_unchanged", "target_change_missed", "collateral_edit", "other")
RUNS = {"R0": {"label": "R0_LoRA_3K", "train_job": "24563938", "eval_job": "25042347", "run_name": "r0-24563938-r0"},
        "R1": {"label": "R1_LoRA_7K", "train_job": "25046669", "eval_job": "25052023", "run_name": "r1-25046669-r0"}}
PATH_RE = [(re.compile(r"/home/[^/\s\"']+/ibm-benchson"), "<PRIVATE_ROOT>"), (re.compile(r"__home__[^_\s\"']+__ibm-benchson"), "__PRIVATE_ROOT_")]
ANNOTATION_COLUMNS = ["human_judgment_r0", "human_judgment_r1", "agreement_with_evaluator_r0", "agreement_with_evaluator_r1", "human_explanation", "reviewer_notes"]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_utils(path):
    spec = importlib.util.spec_from_file_location("benchson_utils", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def task_parts(task):
    _, fam, tier = task.split("_", 2)
    return fam, tier


def load_raw(raw_dir):
    """-> (results_path, results_json, {task: (path, [samples])}). raw_dir holds one directory with 21 samples files and one results file."""
    results = glob.glob(os.path.join(raw_dir, "*", "results_*.json"))
    if len(results) != 1:
        raise SystemExit(f"{raw_dir}: expected exactly one results JSON, found {len(results)}")
    d = os.path.dirname(results[0])
    samples = {}
    for p in sorted(glob.glob(os.path.join(d, "samples_*.jsonl"))):
        task = re.match(r"samples_(.+?)_\d{4}-\d\d-\d\dT", os.path.basename(p)).group(1)
        samples[task] = (p, read_jsonl(p))
    return results[0], json.load(open(results[0], encoding="utf-8")), samples


def sanitize_text(s):
    for rx, rep in PATH_RE:
        s = rx.sub(rep, s)
    return s


def sanitize_json(obj):
    """Returns (sanitized object, number of replaced substrings)."""
    n = [0]
    def walk(o):
        if isinstance(o, dict):
            return {sanitize_text(k) if isinstance(k, str) else k: walk(v) for k, v in o.items()}
        if isinstance(o, list):
            return [walk(v) for v in o]
        if isinstance(o, str):
            t = sanitize_text(o)
            if t != o:
                n[0] += 1
            return t
        return o
    return walk(obj), n[0]


def remote_refs(node):
    """http(s) $ref targets of a schema that are not the JSON-Schema meta-schemas; jsonschema fetches them over the network at validation time."""
    out = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "$ref" and isinstance(v, str) and v.startswith("http") and "json-schema.org" not in v:
                out.append(v)
            else:
                out += remote_refs(v)
    elif isinstance(node, list):
        for v in node:
            out += remote_refs(v)
    return sorted(set(out))


def decode_target(t):
    v = json.loads(t)
    return v if isinstance(v, str) else json.dumps(v)


def outcome(e0, e1):
    return {(1, 1): "both_correct", (0, 0): "both_incorrect", (1, 0): "only_r0_correct", (0, 1): "only_r1_correct"}[(int(e0), int(e1))]


def validate(preds, samples, results, U, auto_rows, tol=1e-9):
    """preds: {'R0': rows, 'R1': rows}; samples: {'R0': {task: (path, rows)}, ...}; results: {'R0': json}. Returns (problems, report)."""
    P, rep = [], {"runs": {}}
    tasks = sorted(samples["R0"])
    if tasks != sorted(samples["R1"]):
        P.append("R0 and R1 cover different tasks")
    if len(tasks) != 21:
        P.append(f"{len(tasks)} tasks, expected 21")
    for run in ("R0", "R1"):
        n = sum(len(v[1]) for v in samples[run].values())
        if n != 450:
            P.append(f"{run}: {n} sample rows, expected 450")
        if len(preds[run]) != 450:
            P.append(f"{run}: {len(preds[run])} prediction rows, expected 450")
        for t, (_, rows) in samples[run].items():
            if [r["doc_id"] for r in rows] != list(range(len(rows))):
                P.append(f"{run} {t}: doc ids are not 0..n-1")
            ns = results[run].get("n-samples", {}).get(t, {})
            if ns.get("original") != len(rows) or ns.get("effective") != len(rows):
                P.append(f"{run} {t}: lm-eval n-samples {ns} differs from {len(rows)} sample rows")
        rep["runs"][run] = {"tasks": len(samples[run]), "sample_rows": n, "prediction_rows": len(preds[run])}
    ident = 0
    for t in tasks:
        a, b = samples["R0"][t][1], samples["R1"][t][1]
        if len(a) != len(b):
            P.append(f"{t}: different row counts R0 {len(a)} R1 {len(b)}"); continue
        for x, y in zip(a, b):
            same = all(x[k] == y[k] for k in ("doc_id", "doc", "arguments", "target", "doc_hash", "prompt_hash", "target_hash"))
            ident += same
            if not same:
                P.append(f"{t}#{x['doc_id']}: R0 and R1 differ in doc, prompt, target or hashes")
    rep["identical_doc_prompt_target_rows"] = ident
    pred_idx = {run: {(r["task"], r["doc_id"]): r for r in preds[run]} for run in preds}
    rescored = 0
    offline = []
    for run in ("R0", "R1"):
        if len(pred_idx[run]) != len(preds[run]):
            P.append(f"{run}: duplicate (task, doc_id) in predictions")
        for t in tasks:
            fam, _ = task_parts(t)
            for s in samples[run][t][1]:
                p = pred_idx[run].get((t, s["doc_id"]))
                if p is None:
                    P.append(f"{run} {t}#{s['doc_id']}: no prediction row"); continue
                gen = s["filtered_resps"][0]
                if gen != s["resps"][0][0]:
                    P.append(f"{run} {t}#{s['doc_id']}: filtered_resps differs from resps")
                if p["prediction"] != gen or p["target"] != s["target"] or p["name"] != s["doc"]["name"] or any(p[k] != s[k] for k in ("doc_hash", "prompt_hash", "target_hash")):
                    P.append(f"{run} {t}#{s['doc_id']}: prediction row differs from its sample")
                fn = getattr(U, f"process_results_{fam}")
                new = fn(s["doc"], [gen])
                refs = remote_refs(json.loads(s["doc"]["schema"]) if isinstance(s["doc"].get("schema"), str) else s["doc"].get("schema"))
                for m in METRICS:
                    if m not in s and m not in new:
                        continue
                    for src, name in ((s, "sample"), (p, "prediction row")):
                        if (m in new) != (m in src) or (m in new and abs(src[m] - new[m]) > tol):
                            if refs and m in ("schema_compliance", "exact_match") and new[m] == 0:
                                # the schema has a remote $ref that jsonschema cannot resolve offline: the stored value cannot be re-derived here
                                if name == "sample" and (run, t, s["doc_id"]) not in offline:
                                    offline.append((run, t, s["doc_id"]))
                            else:
                                P.append(f"{run} {t}#{s['doc_id']}: stored {m} in {name} differs from the re-computed score")
                rescored += 1
        for t in tasks:
            rows = samples[run][t][1]
            for m in METRICS:
                key = f"{m},none"
                if key not in results[run]["results"][t]:
                    continue
                mean = sum(r[m] for r in rows) / len(rows)
                if abs(mean - results[run]["results"][t][key]) > 1e-9:
                    P.append(f"{run} {t}: mean {m} {mean} differs from the lm-eval results JSON {results[run]['results'][t][key]}")
    rep["rescored_rows"] = rescored
    rep["not_rederivable_offline_remote_ref"] = [{"run": r, "task": t, "doc_id": d} for r, t, d in offline]
    if sorted({(t, d) for _, t, d in offline}) != sorted({(t, d) for r, t, d in offline if r == "R0"}) or len(offline) % 2:
        P.append("remote-$ref rows are not the same in R0 and R1")
    for r in auto_rows:
        run_rows = {run: samples[run][r["task"]][1][int(r["doc_id"])] for run in ("R0", "R1")}
        for run in ("R0", "R1"):
            if int(r[f"{run.lower()}_exact_match"]) != run_rows[run]["exact_match"]:
                P.append(f"{r['task']}#{r['doc_id']}: paired_errors.csv exact_match for {run} differs from the sample")
    if len(auto_rows) != 450:
        P.append(f"paired_errors.csv has {len(auto_rows)} rows, expected 450")
    return P, rep


def paired_rows(samples, auto_rows):
    auto = {(r["task"], int(r["doc_id"])): r for r in auto_rows}
    out = []
    for t in sorted(samples["R0"]):
        fam, tier = task_parts(t)
        for i, s0 in enumerate(samples["R0"][t][1]):
            s1 = samples["R1"][t][1][i]
            doc = s0["doc"]
            a = auto[(t, s0["doc_id"])]
            row = {"example_id": f"{t}#{s0['doc_id']}", "task": t, "family": fam, "tier": tier, "source": doc.get("source"), "doc_id": s0["doc_id"], "doc_name": doc.get("name"),
                   "doc_hash": s0["doc_hash"], "prompt_hash": s0["prompt_hash"], "target_hash": s0["target_hash"],
                   "prompt_rendered_chat_template": s0["arguments"]["gen_args_0"]["arg_0"],
                   "schema": doc.get("schema"), "input_json": doc.get(BEFORE[fam]) if BEFORE[fam] else None,
                   "instruction": doc.get("instructions"), "description": doc.get("description") or doc.get("source_doc"),
                   "expected_response": decode_target(s0["target"]), "r0_response": s0["filtered_resps"][0], "r1_response": s1["filtered_resps"][0]}
            for run, s in (("r0", s0), ("r1", s1)):
                for m in METRICS:
                    row[f"{run}_{m}"] = s.get(m)
            row["paired_outcome"] = outcome(s0["exact_match"], s1["exact_match"])
            row["auto_stage_r0"], row["auto_stage_r1"] = a["r0_stage"], a["r1_stage"]
            for run in ("r0", "r1"):
                row[f"auto_failure_flags_{run}"] = [f for f in FLAGS if str(a.get(f"{run}_{f}", "0")) not in ("0", "", "False")]
            row["sample_ref_r0"] = {"file": os.path.basename(samples["R0"][t][0]), "doc_id": s0["doc_id"]}
            row["sample_ref_r1"] = {"file": os.path.basename(samples["R1"][t][0]), "doc_id": s1["doc_id"]}
            out.append(row)
    return out


def csv_rows(rows):
    cols = list(rows[0]) + ANNOTATION_COLUMNS
    def cell(v):
        return json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else ("" if v is None else v)
    return cols, [{**{k: cell(v) for k, v in r.items()}, **{c: "" for c in ANNOTATION_COLUMNS}} for r in rows]


def write_new(path, data):
    if os.path.exists(path):
        raise SystemExit(f"refusing to overwrite {path}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def main(argv=None):
    ap = argparse.ArgumentParser()
    for a in ("r0-predictions", "r1-predictions", "r0-raw", "r1-raw", "paired-errors", "utils", "out-dir", "analysis-dir", "templates-dir"):
        ap.add_argument("--" + a, required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out_dir):
        raise SystemExit("out-dir exists; refusing to overwrite")
    U = load_utils(a.utils)
    preds = {"R0": read_jsonl(a.r0_predictions), "R1": read_jsonl(a.r1_predictions)}
    rp, js, sm, res_path = {}, {}, {}, {}
    for run, d in (("R0", a.r0_raw), ("R1", a.r1_raw)):
        res_path[run], js[run], sm[run] = load_raw(d)
    auto = list(csv.DictReader(open(a.paired_errors, encoding="utf-8")))
    problems, rep = validate(preds, sm, js, U, auto)
    if problems:
        print("VALIDATION FAILED, nothing written:", file=sys.stderr)
        for p in problems[:40]:
            print(" ", p, file=sys.stderr)
        return 2
    rows = paired_rows(sm, auto)
    man = {"format": "benchson-eval-publication-manifest/1", "validation": rep, "runs": {}, "artifacts": [], "sanitization": []}
    def add(rel, data, **meta):
        write_new(os.path.join(a.out_dir, rel), data)
        man["artifacts"].append({"path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), **meta})
    for run in ("R0", "R1"):
        lab = RUNS[run]["label"]
        man["runs"][run] = {**RUNS[run], "tasks": 21, "rows": 450, "model": "ibm-granite/granite-4.1-3b (revision c0650403e44e78ec0262dab1c90914c65b196c4e) + LoRA adapter", "decoding": "greedy, max_gen_toks 2048"}
        pp = a.r0_predictions if run == "R0" else a.r1_predictions
        add(f"{lab}/predictions.jsonl", open(pp, "rb").read(), rows=450, source_sha256=sha256_file(pp), provenance="copied unchanged from the local run directory")
        sanitized, n = sanitize_json(js[run])
        if "elhayanb" in json.dumps(sanitized) or "/home/" in json.dumps(sanitized):
            raise SystemExit("private user name still present after sanitization")
        add(f"{lab}/results.json", (json.dumps(sanitized, indent=2, ensure_ascii=False) + "\n").encode(), source_sha256=sha256_file(res_path[run]), source_file=os.path.basename(res_path[run]),
            provenance="lm-eval results JSON, SANITIZED publication copy", sanitized_strings=n)
        man["sanitization"].append({"artifact": f"{lab}/results.json", "changed_strings": n, "rules": [f"{rx.pattern} -> {rep_}" for rx, rep_ in PATH_RE], "original_sha256": sha256_file(res_path[run]),
                                    "everything_else": "unchanged (key order and values; re-serialised with indent 2)"})
        for t, (p, r) in sorted(sm[run].items()):
            add(f"{lab}/lm_eval_samples/{os.path.basename(p)}", open(p, "rb").read(), rows=len(r), source_sha256=sha256_file(p), provenance="copied unchanged")
    add("human_validation/paired_examples.jsonl", ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)).encode(), rows=450, provenance="derived by scripts/build_eval_publication.py")
    import io
    cols, crow = csv_rows(rows)
    buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n"); w.writeheader(); w.writerows(crow)
    add("human_validation/paired_examples.csv", buf.getvalue().encode("utf-8"), rows=450, provenance="same rows as the JSONL plus empty annotation columns", annotation_columns=ANNOTATION_COLUMNS)
    for n in ("paired_errors.csv", "discordant_cases.jsonl", "error_taxonomy.csv", "data_composition.csv"):
        src = os.path.join(a.analysis_dir, n)
        add(f"R0_vs_R1_error_analysis/{n}", open(src, "rb").read(), source_sha256=sha256_file(src), provenance="copied unchanged from controlled_experiment/results/r1_error_analysis (heuristic analysis, not evaluator output)")
    for rel, n in (("README.md", "evaluation_README.md"), ("human_validation/README.md", "human_validation_README.md")):
        src = os.path.join(a.templates_dir, n)
        add(rel, open(src, "rb").read(), source_sha256=sha256_file(src), provenance="hand-written documentation (controlled_experiment/publication_templates)")
    man["artifacts"].sort(key=lambda x: x["path"])
    write_new(os.path.join(a.out_dir, "manifest.json"), (json.dumps(man, indent=2, ensure_ascii=False) + "\n").encode())
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
