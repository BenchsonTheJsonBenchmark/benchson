#!/usr/bin/env python3
"""Paired error analysis R0 vs R1 on the 450 original Benchson test rows (21 lm-eval tasks). READ-ONLY on every input; writes NEW files into a new --out-dir. Needs only the standard library and
`jsonschema` (the same library the benchmark's scoring uses); it imports the benchmark's own scoring code (lm_eval_tasks/utils.py) and never re-implements a metric.

  python analyze_r1_errors.py --r0-predictions controlled_experiment/r1_results/r0_predictions.jsonl --r1-predictions controlled_experiment/r1_results/eval-r1-25052023-r0/predictions.jsonl \\
        --test-dir data_published/7962b0947f7d/original_files --utils lm_eval_tasks/utils.py --out-dir controlled_experiment/results/r1_error_analysis

Pairing (aborts on any mismatch): both runs cover the same 450 (task, doc_id); name, doc_hash, prompt_hash and target_hash agree between the runs; every prediction row maps to exactly one row of the
published TEST file (doc_id = position among that family's rows of the tier, as lm-eval filters them), its name equals the row's name, and the target equals the benchmark's own doc_to_target of
that row. Metrics: every stored metric is recomputed with the benchmark's process_results on the stored prediction text and must equal the stored value (otherwise the analysis stops).

Failure analysis uses INDEPENDENT flags, not an exclusive taxonomy. For a prediction p, reference r (the gold JSON), schema s:
  empty_output / fenced_output           text empty / wrapped in a ``` fence (the benchmark strips fences before parsing)
  invalid_json                           the benchmark's parse_json returns None
  structurally_incomplete                invalid_json AND an unterminated string or unclosed bracket at the end of the text (cut off or unfinished); the cause (token limit / stop sequence) is not observable
  syntax_error_complete                  invalid_json AND brackets balanced (a syntax error in a finished text)
  schema_invalid                         valid JSON that jsonschema rejects (the violated keyword of jsonschema's best match is recorded)
  schema_valid_wrong_content             valid, schema-compliant, but not every reference leaf recovered (exact_match 0)
  missing_fields / extra_fields          reference leaf paths absent from p / leaf paths of p absent from r
  type_mismatch / value_mismatch         path present in both with a different JSON type / same type but a different value
  copied_input_unchanged                 (fix, modify) p equals the input document and differs from the reference
  target_change_missed / collateral_edit (fix, modify) change_fidelity < 1 / a reference leaf outside the changed paths is not reproduced
`stage` is the benchmark's own metric pipeline in order (no_output / invalid_json / schema_invalid / schema_valid_wrong_content / correct), not a classification of causes.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_r1 as C  # noqa: E402  (sign_test)

FAMILIES = ("create", "fix", "modify")
GOLD = {"create": "reference_json", "fix": "valid_json", "modify": "ground_truth"}
BEFORE = {"create": None, "fix": "erroneous_json", "modify": "data"}
METRICS = ("json_validity", "schema_compliance", "semantic_fidelity", "exact_match", "change_fidelity")
HARD = ("Github_medium", "Github_hard", "schemas")
OUTCOMES = ("both_correct", "r0_only_correct", "r1_only_correct", "both_wrong")
STAGES = ("no_output", "invalid_json", "schema_invalid", "schema_valid_wrong_content", "correct")


class AnalysisError(Exception):
    pass


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_utils(path):
    spec = importlib.util.spec_from_file_location("benchson_scoring_utils", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def task_parts(task):
    """benchson_<family>_<tier> -> (family, tier); tiers contain no underscore except none of the seven (Github_easy has one), so split once after the family."""
    _, fam, tier = task.split("_", 2)
    return fam, tier


# ------------------------------------------------------------------ documents and pairing
def load_test_docs(test_dir):
    """{family: [row dicts in file order]} from <test_dir>/<family>/test.jsonl."""
    out = {}
    for fam in FAMILIES:
        p = os.path.join(test_dir, fam, "test.jsonl")
        if not os.path.isfile(p):
            raise AnalysisError(f"missing test file {p}")
        out[fam] = read_jsonl(p)
    return out


def tier_of(row):
    return row.get("subset") or row.get("source")


def doc_for(docs, task, doc_id):
    fam, tier = task_parts(task)
    rows = [r for r in docs[fam] if tier_of(r) == tier]
    if not 0 <= doc_id < len(rows):
        raise AnalysisError(f"{task}: doc_id {doc_id} out of range (tier has {len(rows)} rows)")
    return rows[doc_id]


def pair_runs(r0, r1, docs, U):
    """Returns a list of dicts {key, doc, p0, p1}. Raises AnalysisError on any pairing problem."""
    key = lambda r: (r["task"], r["doc_id"])  # noqa: E731
    for name, rows in (("R0", r0), ("R1", r1)):
        if len({key(r) for r in rows}) != len(rows):
            raise AnalysisError(f"{name}: duplicate (task, doc_id)")
    a, b = {key(r): r for r in r0}, {key(r): r for r in r1}
    if set(a) != set(b):
        raise AnalysisError(f"R0 and R1 do not cover the same rows: {len(set(a) ^ set(b))} differ")
    if len(a) != 450:
        raise AnalysisError(f"expected 450 rows, found {len(a)}")
    index = {}
    for fam in FAMILIES:
        for r in docs[fam]:
            index.setdefault((fam, tier_of(r)), []).append(r)
    used = Counter()
    out = []
    for k in sorted(a):
        p0, p1 = a[k], b[k]
        for f in ("name", "doc_hash", "prompt_hash", "target_hash", "target"):
            if p0.get(f) != p1.get(f):
                raise AnalysisError(f"{k}: {f} differs between R0 and R1")
        doc = doc_for(docs, k[0], k[1])
        fam = task_parts(k[0])[0]
        if doc.get("name") != p0.get("name"):
            raise AnalysisError(f"{k}: prediction name {p0.get('name')!r} is not the test row's name {doc.get('name')!r}")
        want = getattr(U, f"doc_to_target_{fam}")(doc)
        if p0.get("target") != want:
            raise AnalysisError(f"{k}: stored target differs from the benchmark's doc_to_target of the test row")
        used[(fam, tier_of(doc), doc["name"])] += 1
        out.append({"key": k, "family": fam, "tier": task_parts(k[0])[1], "doc": doc, "p0": p0, "p1": p1})
    if any(v != 1 for v in used.values()) or len(used) != 450:
        raise AnalysisError("test rows are not mapped one-to-one")
    return out


def remote_refs(node):
    """URLs of remote $ref targets in a schema (jsonschema resolves them over the network at validation time)."""
    out = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "$ref" and isinstance(v, str) and "://" in v and not v.startswith("#"):
                out.append(v)
            else:
                out += remote_refs(v)
    elif isinstance(node, list):
        for v in node:
            out += remote_refs(v)
    return out


def doc_remote_refs(doc, U):
    try:
        return sorted(set(remote_refs(U._obj(doc.get("schema")))))
    except (ValueError, TypeError):
        return []


def metric_problems(rows, U):
    """Stored metrics must equal the benchmark's own recomputation on the stored prediction text.
    Returns (problems, unverifiable). `unverifiable`: rows whose schema has a REMOTE $ref and whose only differences are schema_compliance stored 1 / recomputed 0 (and the exact_match derived from it):
    offline, jsonschema cannot resolve the reference, so the stored value (the scoring run had network access) cannot be re-verified here. Anything else is a problem."""
    probs, unver = [], []
    for r in rows:
        refs = doc_remote_refs(r["doc"], U)
        for run, p in (("R0", r["p0"]), ("R1", r["p1"])):
            fn = getattr(U, f"process_results_{r['family']}")
            got = fn(r["doc"], [p["prediction"]])
            diff = {m: (p.get(m), v) for m, v in got.items() if p.get(m) is None or abs(float(p.get(m)) - float(v)) > 1e-9}
            if diff and refs and set(diff) <= {"schema_compliance", "exact_match"} and all(d[0] == 1 and d[1] == 0 for d in diff.values()) and "schema_compliance" in diff:
                unver.append({"run": run, "task": r["key"][0], "doc_id": r["key"][1], "name": r["doc"].get("name"), "remote_refs": refs, "stored": {m: d[0] for m, d in diff.items()},
                              "recomputed_offline": {m: d[1] for m, d in diff.items()}})
                continue
            for m, (sv, v) in diff.items():
                probs.append(f"{run} {r['key']}: {m} stored {sv!r}, recomputed {v!r}")
            for m in METRICS:
                if m not in got and p.get(m) is not None:
                    probs.append(f"{run} {r['key']}: unexpected stored {m}")
    return probs, unver


# ------------------------------------------------------------------ failure analysis
def scan_incomplete(text):
    """True if, scanning JSON string / bracket structure, the text ends inside a string or with an unclosed {[ (it was cut off or never finished)."""
    stack, in_str, esc = [], False, False
    for ch in text or "":
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
    return in_str or bool(stack)


def jtype(v):
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, (int, float)):
        return "number"
    if v is None:
        return "null"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "array"
    return "object"


def fmt_path(p):
    return "/" + "/".join(str(x) for x in p)


def schema_violation(parsed, schema):
    import jsonschema
    try:
        jsonschema.validate(instance=parsed, schema=schema)
        return None
    except jsonschema.ValidationError as e:
        return e.validator
    except Exception:                                                # malformed schema / unresolvable $ref (the benchmark counts it as not compliant)
        return "schema_error"


def classify(family, doc, prediction, U, metrics):
    """metrics: the stored (and verified) metric dict of this prediction. Returns the independent flags and details."""
    text = prediction or ""
    schema = U._obj(doc.get("schema"))
    ref = U._obj(doc.get(GOLD[family], doc.get("reference_json")))
    before = U._obj(doc.get(BEFORE[family])) if BEFORE[family] else None
    parsed = U.parse_json(text)
    valid = parsed is not None
    compliant = bool(metrics["schema_compliance"])
    em = bool(metrics["exact_match"])
    f = {"empty_output": not text.strip(), "fenced_output": text.strip().startswith("```"), "invalid_json": not valid}
    f["structurally_incomplete"] = (not valid) and bool(text.strip()) and scan_incomplete(text)
    f["syntax_error_complete"] = (not valid) and bool(text.strip()) and not f["structurally_incomplete"]
    f["schema_invalid"] = valid and not compliant
    f["schema_valid_wrong_content"] = valid and compliant and not em
    f["schema_violation_keyword"] = schema_violation(parsed, schema) if f["schema_invalid"] else None
    miss, extra, tmis, vmis = [], [], [], []
    if valid:
        for path, rv in U._iter_leaves(ref):
            found, ov = U._navigate(parsed, path)
            if not found:
                miss.append(path)
            elif jtype(rv) != jtype(ov):
                tmis.append(path)
            elif not U._values_equal(rv, ov):
                vmis.append(path)
        for path, _ in U._iter_leaves(parsed):
            if not U._navigate(ref, path)[0]:
                extra.append(path)
    f.update({"missing_fields": bool(miss), "extra_fields": bool(extra), "type_mismatch": bool(tmis), "value_mismatch": bool(vmis),
              "n_missing": len(miss), "n_extra": len(extra), "n_type_mismatch": len(tmis), "n_value_mismatch": len(vmis),
              "example_paths": {k: [fmt_path(p) for p in v[:3]] for k, v in (("missing", miss), ("extra", extra), ("type_mismatch", tmis), ("value_mismatch", vmis)) if v}})
    f["copied_input_unchanged"] = bool(valid and before is not None and U._values_equal(before, parsed) and not U._values_equal(ref, parsed))
    f["target_change_missed"] = bool(valid and before is not None and (metrics.get("change_fidelity") is not None) and metrics["change_fidelity"] < 1)
    coll = False
    if valid and before is not None:
        changed = U.changed_paths(before, ref)
        for path, rv in U._iter_leaves(ref):
            if path in changed:
                continue
            found, ov = U._navigate(parsed, path)
            if not found or not U._values_equal(rv, ov):
                coll = True
                break
    f["collateral_edit"] = coll
    f["stage"] = "correct" if em else ("no_output" if f["empty_output"] else "invalid_json" if f["invalid_json"] else "schema_invalid" if f["schema_invalid"] else "schema_valid_wrong_content")
    cause = [k for k in ("invalid_json", "schema_invalid", "missing_fields", "extra_fields", "type_mismatch", "value_mismatch") if f[k]]
    f["other"] = (not em) and not cause                              # a failure no deterministic flag explains (expected never to occur)
    return f


FLAGS = ("empty_output", "fenced_output", "invalid_json", "structurally_incomplete", "syntax_error_complete", "schema_invalid", "schema_valid_wrong_content", "missing_fields", "extra_fields",
         "type_mismatch", "value_mismatch", "copied_input_unchanged", "target_change_missed", "collateral_edit", "other")


def outcome(em0, em1):
    return "both_correct" if em0 and em1 else "r0_only_correct" if em0 else "r1_only_correct" if em1 else "both_wrong"


# ------------------------------------------------------------------ analysis
def doc_size(doc, family):
    gold = doc.get(GOLD[family], doc.get("reference_json"))
    return {"schema_chars": len(doc["schema"]) if isinstance(doc.get("schema"), str) else len(json.dumps(doc.get("schema"))), "target_chars": len(gold) if isinstance(gold, str) else len(json.dumps(gold))}


def input_fields(family, doc):
    if family == "create":
        return {"description": doc.get("description"), "source_doc": doc.get("source_doc")}
    if family == "fix":
        return {"erroneous_json": doc.get("erroneous_json"), "description": doc.get("description")}
    return {"data": doc.get("data"), "instructions": doc.get("instructions")}


def analyse(pairs, U):
    rows = []
    for pr in pairs:
        fam, doc = pr["family"], pr["doc"]
        rec = {"task": pr["key"][0], "family": fam, "tier": pr["tier"], "hard": pr["tier"] in HARD, "source": doc.get("source"), "doc_id": pr["key"][1], "name": doc.get("name"), **doc_size(doc, fam)}
        rec["has_description"] = bool(doc.get("description") or doc.get("source_doc")) if fam == "create" else None
        for run, p in (("r0", pr["p0"]), ("r1", pr["p1"])):
            m = {k: p.get(k) for k in METRICS}
            c = classify(fam, doc, p["prediction"], U, m)
            rec[run] = {"metrics": m, "flags": c, "prediction": p["prediction"], "pred_chars": len(p["prediction"] or "")}
        rec["outcome"] = outcome(rec["r0"]["metrics"]["exact_match"], rec["r1"]["metrics"]["exact_match"])
        rec["_doc"] = doc
        rows.append(rec)
    return rows


def table(rows, keyfn):
    t = defaultdict(lambda: dict.fromkeys(OUTCOMES, 0))
    for r in rows:
        t[keyfn(r)][r["outcome"]] += 1
    out = {}
    for k, c in sorted(t.items(), key=lambda kv: str(kv[0])):
        n = sum(c.values())
        out[str(k)] = {**c, "n": n, "r0_correct": c["both_correct"] + c["r0_only_correct"], "r1_correct": c["both_correct"] + c["r1_only_correct"],
                       "net_r1_minus_r0": c["r1_only_correct"] - c["r0_only_correct"], "sign_test_p": C.sign_test(c["r1_only_correct"], c["r0_only_correct"])}
    return out


def stage_counts(rows, run):
    return dict(Counter(r[run]["flags"]["stage"] for r in rows))


def flag_prevalence(rows, run):
    """Prevalence of each independent flag among the FAILED predictions of `run` (denominator = number of failures)."""
    fails = [r for r in rows if not r[run]["metrics"]["exact_match"]]
    return {"failures": len(fails), **{k: sum(1 for r in fails if r[run]["flags"][k]) for k in FLAGS}}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def summarize(rows):
    s = {"rows": len(rows), "overall": table(rows, lambda r: "all")["all"], "by_family": table(rows, lambda r: r["family"]), "by_task": table(rows, lambda r: r["task"]),
         "by_family_tier": table(rows, lambda r: f"{r['family']}/{r['tier']}"), "by_family_source": table(rows, lambda r: f"{r['family']}/{r['source']}"),
         "by_family_hard": table(rows, lambda r: f"{r['family']}/{'hard9' if r['hard'] else 'easy'}")}
    s["stages"] = {fam: {run: stage_counts([r for r in rows if r["family"] == fam], run) for run in ("r0", "r1")} for fam in FAMILIES}
    s["stages"]["all"] = {run: stage_counts(rows, run) for run in ("r0", "r1")}
    s["failure_flags"] = {fam: {run: flag_prevalence([r for r in rows if r["family"] == fam], run) for run in ("r0", "r1")} for fam in FAMILIES}
    s["failure_flags"]["all"] = {run: flag_prevalence(rows, run) for run in ("r0", "r1")}
    disc = [r for r in rows if r["outcome"] in ("r0_only_correct", "r1_only_correct")]
    s["discordant"] = {"count": len(disc), "regressions_r0_only_correct": sum(1 for r in disc if r["outcome"] == "r0_only_correct"), "gains_r1_only_correct": sum(1 for r in disc if r["outcome"] == "r1_only_correct")}
    s["discordant_failure_stage"] = {fam: {"regressions_r1_failure_stage": dict(Counter(r["r1"]["flags"]["stage"] for r in disc if r["family"] == fam and r["outcome"] == "r0_only_correct")),
                                           "gains_r0_failure_stage": dict(Counter(r["r0"]["flags"]["stage"] for r in disc if r["family"] == fam and r["outcome"] == "r1_only_correct"))} for fam in FAMILIES}
    s["discordant_failure_flags"] = {fam: {"regressions_r1": flag_prevalence([r for r in disc if r["family"] == fam and r["outcome"] == "r0_only_correct"], "r1"),
                                          "gains_r0": flag_prevalence([r for r in disc if r["family"] == fam and r["outcome"] == "r1_only_correct"], "r0")} for fam in FAMILIES}
    # the failures that persist (both wrong): did the failure mode change?
    bw = [r for r in rows if r["outcome"] == "both_wrong"]
    s["both_wrong_stage_transitions"] = {fam: dict(Counter(f"{r['r0']['flags']['stage']} -> {r['r1']['flags']['stage']}" for r in bw if r["family"] == fam)) for fam in FAMILIES}
    # sizes of the documents behind each outcome (established measurement, not a cause)
    s["document_size_by_outcome"] = {fam: {o: {"n": sum(1 for r in rows if r["family"] == fam and r["outcome"] == o),
                                              "mean_schema_chars": mean(r["schema_chars"] for r in rows if r["family"] == fam and r["outcome"] == o),
                                              "mean_target_chars": mean(r["target_chars"] for r in rows if r["family"] == fam and r["outcome"] == o)} for o in OUTCOMES} for fam in FAMILIES}
    s["output_length_chars"] = {fam: {run: {"mean_all": mean(r[run]["pred_chars"] for r in rows if r["family"] == fam),
                                            "mean_failed": mean(r[run]["pred_chars"] for r in rows if r["family"] == fam and not r[run]["metrics"]["exact_match"])} for run in ("r0", "r1")} for fam in FAMILIES}
    cr = [r for r in rows if r["family"] == "create"]
    s["create_grounding"] = {str(g): table([r for r in cr if r["has_description"] == g], lambda r: "x")["x"] for g in (True, False) if any(r["has_description"] == g for r in cr)}
    s["create_hard3"] = {t: {"r0_correct": sum(r["r0"]["metrics"]["exact_match"] for r in cr if r["tier"] == t), "r1_correct": sum(r["r1"]["metrics"]["exact_match"] for r in cr if r["tier"] == t),
                             "n": sum(1 for r in cr if r["tier"] == t)} for t in HARD}
    s["metric_means"] = {fam: {run: {m: mean(r[run]["metrics"][m] for r in rows if r["family"] == fam and r[run]["metrics"].get(m) is not None) for m in METRICS} for run in ("r0", "r1")} for fam in FAMILIES}
    # fixed counts the task description quotes
    o = s["overall"]
    s["reproduces_reported_numbers"] = {"both_correct": o["both_correct"] == 315, "r1_only_correct": o["r1_only_correct"] == 34, "r0_only_correct": o["r0_only_correct"] == 22, "both_wrong": o["both_wrong"] == 79,
                                        "sign_test_p_0.1409": abs(o["sign_test_p"] - 0.1409) < 5e-4, "r0_correct_337": o["r0_correct"] == 337, "r1_correct_349": o["r1_correct"] == 349}
    return s


def representatives(rows, k=3):
    """Deterministic: per (family, direction), the k smallest documents (schema + target characters) so cases are readable; ties broken by task and doc id."""
    out = {}
    for fam in FAMILIES:
        for o, label in (("r0_only_correct", "regression"), ("r1_only_correct", "improvement")):
            cand = sorted((r for r in rows if r["family"] == fam and r["outcome"] == o), key=lambda r: (r["schema_chars"] + r["target_chars"], r["task"], r["doc_id"]))
            out[f"{fam}/{label}"] = [{"task": r["task"], "doc_id": r["doc_id"], "name": r["name"]} for r in cand[:k]]
    return out


# ------------------------------------------------------------------ outputs
def paired_csv_rows(rows):
    out = []
    for r in rows:
        row = {"task": r["task"], "family": r["family"], "tier": r["tier"], "source": r["source"], "hard9": r["hard"], "doc_id": r["doc_id"], "name": r["name"], "outcome": r["outcome"],
               "has_description": r["has_description"], "schema_has_remote_ref": int(bool(r.get("remote_refs"))), "schema_chars": r["schema_chars"], "target_chars": r["target_chars"]}
        for run in ("r0", "r1"):
            m, f = r[run]["metrics"], r[run]["flags"]
            row.update({f"{run}_exact_match": m["exact_match"], f"{run}_json_valid": m["json_validity"], f"{run}_schema_compliant": m["schema_compliance"], f"{run}_semantic_fidelity": m["semantic_fidelity"],
                        f"{run}_change_fidelity": m.get("change_fidelity"), f"{run}_stage": f["stage"], f"{run}_pred_chars": r[run]["pred_chars"],
                        f"{run}_schema_violation_keyword": f["schema_violation_keyword"],
                        **{f"{run}_{k}": int(bool(f[k])) for k in FLAGS},
                        **{f"{run}_{k}": f[k] for k in ("n_missing", "n_extra", "n_type_mismatch", "n_value_mismatch")}})
        out.append(row)
    return out


def discordant_records(rows):
    out = []
    for r in rows:
        if r["outcome"] not in ("r0_only_correct", "r1_only_correct"):
            continue
        doc = r["_doc"]
        rec = {"task": r["task"], "family": r["family"], "tier": r["tier"], "source": r["source"], "doc_id": r["doc_id"], "name": r["name"], "outcome": r["outcome"],
               "schema": doc.get("schema"), "input": input_fields(r["family"], doc), "expected_output": doc.get(GOLD[r["family"]], doc.get("reference_json"))}
        for run in ("r0", "r1"):
            rec[f"{run}_prediction"] = r[run]["prediction"]
            rec[f"{run}_exact_match"] = r[run]["metrics"]["exact_match"]
            rec[f"{run}_json_valid"] = r[run]["metrics"]["json_validity"]
            rec[f"{run}_schema_compliant"] = r[run]["metrics"]["schema_compliance"]
            rec[f"{run}_metrics"] = r[run]["metrics"]
            rec[f"{run}_error_flags"] = {k: v for k, v in r[run]["flags"].items() if k not in ("stage",)}
            rec[f"{run}_stage"] = r[run]["flags"]["stage"]
        out.append(rec)
    return out


def taxonomy_csv_rows(summary):
    out = []
    for fam in (*FAMILIES, "all"):
        for run in ("r0", "r1"):
            fl = summary["failure_flags"][fam][run]
            for k in FLAGS:
                out.append({"scope": fam, "run": run, "failures": fl["failures"], "flag": k, "count": fl[k], "share_of_failures": (fl[k] / fl["failures"]) if fl["failures"] else None})
            for st, n in sorted(summary["stages"][fam][run].items()):
                out.append({"scope": fam, "run": run, "failures": fl["failures"], "flag": f"stage:{st}", "count": n, "share_of_failures": None if st == "correct" else (n / fl["failures"] if fl["failures"] else None)})
    return out


def write_csv(path, rows):
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--r0-predictions", required=True)
    ap.add_argument("--r1-predictions", required=True)
    ap.add_argument("--test-dir", required=True, help="directory with <family>/test.jsonl (the published TEST split)")
    ap.add_argument("--utils", required=True, help="lm_eval_tasks/utils.py (the benchmark's scoring code)")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    U = load_utils(a.utils)
    pairs = pair_runs(read_jsonl(a.r0_predictions), read_jsonl(a.r1_predictions), load_test_docs(a.test_dir), U)
    probs, unverifiable = metric_problems(pairs, U)
    if probs:
        raise AnalysisError(f"{len(probs)} stored metrics differ from the benchmark's recomputation, first: {probs[:3]}")
    rows = analyse(pairs, U)
    for r, pr in zip(rows, pairs):
        r["remote_refs"] = doc_remote_refs(pr["doc"], U)
    s = summarize(rows)
    s["remote_ref_schemas"] = {"rows": [{"task": r["task"], "doc_id": r["doc_id"], "outcome": r["outcome"], "r0_exact_match": r["r0"]["metrics"]["exact_match"], "r1_exact_match": r["r1"]["metrics"]["exact_match"],
                                         "remote_refs": r["remote_refs"]} for r in rows if r["remote_refs"]],
                               "metric_recomputation_unverifiable_offline": unverifiable,
                               "note": "stored schema_compliance of these rows depends on network access to the referenced schema at scoring time; for the rows listed under metric_recomputation_unverifiable_offline "
                                       "the stored value (1) was used as is, everything else about them was recomputed and verified"}
    s["representative_cases"] = representatives(rows)
    s["inputs_sha256"] = {"r0_predictions": sha256_file(a.r0_predictions), "r1_predictions": sha256_file(a.r1_predictions), "utils": sha256_file(a.utils),
                          **{f"test_{f}": sha256_file(os.path.join(a.test_dir, f, "test.jsonl")) for f in FAMILIES}}
    s["pairing"] = {"rows": 450, "checked": ["same (task, doc_id) set", "name", "doc_hash", "prompt_hash", "target_hash", "target", "one-to-one mapping to the published test rows",
                                              "name equals the test row's name", "target equals the benchmark's doc_to_target", "all stored metrics equal the benchmark's recomputation"]}
    s["unavailable"] = ["generation length in tokens / whether the 2048-token limit or the stop sequence ended a generation (not recorded in predictions.jsonl)",
                        "per-example logits / loss (not recorded)", "run-to-run variance (one training run per arm)"]
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "summary.json"), "x") as f:
        json.dump(s, f, indent=1, sort_keys=True)
        f.write("\n")
    write_csv(os.path.join(a.out_dir, "paired_errors.csv"), paired_csv_rows(rows))
    with open(os.path.join(a.out_dir, "discordant_cases.jsonl"), "x", encoding="utf-8") as f:
        for rec in discordant_records(rows):
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    write_csv(os.path.join(a.out_dir, "error_taxonomy.csv"), taxonomy_csv_rows(s))
    print(json.dumps({k: s[k] for k in ("overall", "by_family", "discordant", "reproduces_reported_numbers")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
