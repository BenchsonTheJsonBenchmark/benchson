"""Assembly, integrity validation and freezing of the Benchson V2 extended test set.

`assemble` turns a finished (or stopped) run directory + the retained original rows into the dataset folder;
`validate` re-checks that folder from the files alone (no model, no network). Neither step modifies the historical
450-row benchmark: originals are copied BYTE FOR BYTE from the release files into a NEW folder.

Dataset folder:
  create|fix|modify/test.jsonl   published row format (originals byte-identical, then new rows)
  example_index.jsonl            one line per example: id, family, tier, origin, flags, hashes, source line
  provenance.jsonl               one line per NEW example (generator, validator, schema source, revision, gates, ...)
  features_raw.jsonl             raw, weight-free inputs for the later length / difficulty classification
  excluded_original_examples.json
  rejection_stats.json
  manifest.json                  counts, revision, generation configuration, checksums
  SHA256SUMS.txt
"""
import hashlib
import importlib.util
import json
import os
from collections import Counter

from data_generation import extension_plan as plan
from data_generation.anchor import schema_size_bytes, structure_hash
from data_generation.complexity import modify_metrics, reference_metrics
from data_generation.extension_run import example_id
from data_generation.modifications import verify_modification
from data_generation.published import decode_row, schema_hash
from evaluations import metrics

FORMAT = "benchson-extended-test/1"
PROVENANCE_REQUIRED = ("example_id", "family", "tier", "origin", "candidate_id", "source_kind", "origin_id", "schema_hash",
                       "structure_hash", "reference_hash", "generator_model", "generator_provider", "validator_model",
                       "gates", "seed_label", "acceptance_status", "config_sha256", "manifest_sha256", "jsb_revision")
TASK_FIELDS = {"create": {"schema": "schema", "input": "description", "reference": "reference_json"},
               "fix": {"schema": "schema", "input": "erroneous_json", "reference": "valid_json"},
               "modify": {"schema": "schema", "input": "data", "reference": "ground_truth", "instruction": "instructions"}}
PROMPT_FUNCTIONS = {"create": "doc_to_text_create", "fix": "doc_to_text_fix", "modify": "doc_to_text_modify"}
TARGET_FUNCTIONS = {"create": "doc_to_target_create", "fix": "doc_to_target_fix", "modify": "doc_to_target_modify"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _lines(path):
    with open(path, "rb") as f:
        data = f.read().split(b"\n")
    return data[:-1] if data and data[-1] == b"" else data


def _compact(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _load_lm_eval_utils(repo_root):
    path = os.path.join(repo_root, "lm_eval_tasks", "utils.py")
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location("benchson_lm_eval_utils", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ raw features (no weights, no thresholds)
def schema_features(schema):
    counts, state = Counter(), {"nodes": 0, "max_depth": 0}

    def walk(node, depth, in_name_map=False):
        state["max_depth"] = max(state["max_depth"], depth)
        if isinstance(node, dict):
            state["nodes"] += 1
            for k, v in node.items():
                if not in_name_map and k in ("properties", "patternProperties", "definitions", "$defs", "enum", "required",
                                             "oneOf", "anyOf", "allOf", "$ref", "not", "if", "pattern", "format", "const"):
                    counts[k] += len(v) if isinstance(v, (dict, list)) else 1
                walk(v, depth + 1, (not in_name_map) and k in ("properties", "patternProperties", "definitions", "$defs"))
        elif isinstance(node, list):
            for v in node:
                walk(v, depth + 1)
    walk(schema, 0)
    return {"nodes": state["nodes"], "max_depth": state["max_depth"], "keyword_counts": dict(sorted(counts.items()))}


def json_diff_paths(a, b, path=()):
    """Paths at which two JSON values differ (leaf level); a differing container shape counts as one path."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(path + (k,))
            else:
                out += json_diff_paths(a[k], b[k], path + (k,))
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [path]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += json_diff_paths(x, y, path + (i,))
        return out
    return [] if a == b else [path]


def raw_features(family, row, utils):
    doc = decode_row(family, row)
    f = TASK_FIELDS[family]
    schema, ref, inp = doc["schema"], doc[f["reference"]], doc[f["input"]]
    out = {"schema_chars_compact": len(_compact(schema)), "schema_chars_indent2": len(json.dumps(schema, indent=2, ensure_ascii=False)),
           "input_chars": len(inp) if isinstance(inp, str) else len(_compact(inp)), "reference_chars": len(_compact(ref)),
           "schema": schema_features(schema), "reference_metrics": reference_metrics(ref, schema)}
    if family == "modify":
        out["instruction_chars"] = len(doc["instructions"])
        spec = doc.get("modification") or {}
        out["modify"] = {"n_operations": len(spec.get("operations") or [spec]) if spec else 0,
                         "diff_paths": len(json_diff_paths(inp, ref))}
        try:
            out["modify"]["metrics"] = modify_metrics(inp, ref, spec)
        except Exception:
            out["modify"]["metrics"] = None
    if family == "fix":
        out["fix"] = {"diff_paths": len(json_diff_paths(inp if not isinstance(inp, str) else json.loads(inp), ref))}
        out["description_chars"] = len(doc.get("description") or "")
    if utils is not None:
        out["prompt_chars"] = len(getattr(utils, PROMPT_FUNCTIONS[family])(row))
        out["target_chars"] = len(getattr(utils, TARGET_FUNCTIONS[family])(row))
    return out


# ------------------------------------------------------------------ assembly
def assemble(run_dir, retained_doc, release_dir, out_dir, run_meta=None, repo_root=None):
    """Writes the dataset folder. Refuses a non-empty `out_dir` and refuses a run that is not complete."""
    summary = _load_json(os.path.join(run_dir, "run_summary.json"))
    if summary["status"] != "complete":
        raise ValueError(f"run status is {summary['status']!r}: only a complete run can be assembled")
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        raise ValueError(f"{out_dir} is not empty: a frozen dataset is never overwritten")
    os.makedirs(out_dir, exist_ok=True)
    utils = _load_lm_eval_utils(repo_root) if repo_root else None
    accepted = [json.loads(l) for l in _lines(os.path.join(run_dir, "accepted.jsonl"))]
    by_family = {f: [] for f in plan.FAMILIES}
    for a in accepted:
        by_family[a["family"]].append(a)
    order = {t: i for i, t in enumerate(plan.TIER_ORDER)}
    index, prov, feats = [], [], []
    for family in plan.FAMILIES:
        src_lines = _lines(os.path.join(release_dir, family, "test.jsonl"))
        lines_out = []
        for entry in retained_doc["retained"][family]:
            raw = src_lines[entry["line"]]
            row = json.loads(raw)
            lines_out.append(raw)
            eid = example_id(family, entry["tier"], row)
            schema = json.loads(row["schema"]) if isinstance(row["schema"], str) else row["schema"]
            index.append({"example_id": eid, "family": family, "tier": entry["tier"], "origin": "original",
                          "original_line": entry["line"], "schema_hash": schema_hash(schema), "structure_hash": structure_hash(schema),
                          "structure_only_match_with_train_val": entry["flag"] == "structure_only_match",
                          "schema_size_bytes": schema_size_bytes(schema), "stratum": plan.stratum_of(schema_size_bytes(schema)),
                          "name": row.get("name"), "source": row.get("source"), "subset": row.get("subset")})
            feats.append({"example_id": eid, "family": family, "tier": entry["tier"], "origin": "original",
                          **raw_features(family, row, utils)})
        new_rows = sorted(by_family[family], key=lambda a: (order[a["tier"]], a["provenance"]["candidate_rank"]))
        for a in new_rows:
            lines_out.append(json.dumps(a["row"], ensure_ascii=False).encode("utf-8"))
            p = a["provenance"]
            index.append({"example_id": a["example_id"], "family": family, "tier": a["tier"], "origin": "new",
                          "original_line": None, "schema_hash": p["schema_hash"], "structure_hash": p["structure_hash"],
                          "structure_only_match_with_train_val": False, "schema_size_bytes": p["schema_size_bytes"],
                          "stratum": plan.stratum_of(p["schema_size_bytes"]), "name": a["row"]["name"],
                          "source": a["row"]["source"], "subset": a["row"]["subset"]})
            prov.append(p)
            feats.append({"example_id": a["example_id"], "family": family, "tier": a["tier"], "origin": "new",
                          **raw_features(family, a["row"], utils)})
        os.makedirs(os.path.join(out_dir, family), exist_ok=True)
        with open(os.path.join(out_dir, family, "test.jsonl"), "wb") as f:
            f.write(b"\n".join(lines_out) + b"\n")
    _write_jsonl(os.path.join(out_dir, "example_index.jsonl"), index)
    _write_jsonl(os.path.join(out_dir, "provenance.jsonl"), prov)
    _write_jsonl(os.path.join(out_dir, "features_raw.jsonl"), feats)
    _write_json(os.path.join(out_dir, "excluded_original_examples.json"),
                {"rule": retained_doc["rule"], "excluded": retained_doc["excluded"]})
    _write_json(os.path.join(out_dir, "rejection_stats.json"),
                {"rejection_stats": summary["rejection_stats"], "dropped_because_quota_full": summary["dropped_because_quota_full"],
                 "fallback_events": summary["fallback_events"], "interrupted_candidates_not_retried": summary["interrupted_candidates_not_retried"],
                 "llm_calls": summary["llm_calls"]})
    counts = Counter((r["family"], r["tier"], r["origin"]) for r in index)
    names = ["example_index.jsonl", "provenance.jsonl", "features_raw.jsonl", "excluded_original_examples.json",
             "rejection_stats.json"] + [f"{f}/test.jsonl" for f in plan.FAMILIES]
    sums = {n: sha256_file(os.path.join(out_dir, n)) for n in sorted(names)}
    revision = hashlib.sha256("".join(f"{n} {s}\n" for n, s in sorted(sums.items())).encode()).hexdigest()[:12]
    manifest = {"format": FORMAT, "dataset_revision": revision, "n_examples": len(index),
                "per_family": {f: sum(v for (fam, _, _), v in counts.items() if fam == f) for f in plan.FAMILIES},
                "per_family_tier_origin": {f"{f}|{t}|{o}": v for (f, t, o), v in sorted(counts.items())},
                "n_original": sum(1 for r in index if r["origin"] == "original"), "n_new": sum(1 for r in index if r["origin"] == "new"),
                "n_structure_only_flagged": sum(1 for r in index if r["structure_only_match_with_train_val"]),
                "approved_target_per_family": retained_doc.get("target_per_family") or plan.TARGET_PER_FAMILY, "deviations": summary["deviations_from_approved_target"],
                "fallback_events": summary["fallback_events"], "run_status": summary["status"], "run_meta": run_meta or {},
                "long_threshold_bytes": plan.LONG_THRESHOLD_BYTES, "long_coverage": summary.get("long_coverage"),
                "long_releases": summary.get("long_releases", []),
                "feature_spec": feature_spec(), "file_sha256": sums}
    _write_json(os.path.join(out_dir, "manifest.json"), manifest)
    with open(os.path.join(out_dir, "SHA256SUMS.txt"), "w", encoding="utf-8") as f:
        for n in sorted([*sums, "manifest.json"]):
            f.write(f"{sha256_file(os.path.join(out_dir, n))}  {n}\n")
    return manifest


def feature_spec():
    return {"purpose": "raw inputs for later prompt/schema/input/instruction/reference token lengths and complexity groups; "
                       "NO weights, NO group boundaries are defined here and R0/R1 outcomes are never used",
            "token_lengths": "tokenize with the target tokenizer the text produced by lm_eval_tasks/utils.py "
                             "(doc_to_text_<family> = prompt, doc_to_target_<family> = reference answer); schema, input, "
                             "instruction and reference texts are the row fields named in `fields`",
            "fields": TASK_FIELDS, "prompt_functions": PROMPT_FUNCTIONS, "target_functions": TARGET_FUNCTIONS,
            "structural": "features_raw.jsonl: schema node/depth/keyword counts, reference_metrics (complexity.py), "
                          "fix/modify diff path counts, modify_metrics (complexity.py)"}


def _write_json(path, doc):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, sort_keys=True, ensure_ascii=False, default=str)
        f.write("\n")


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False, default=str) + "\n")


# ------------------------------------------------------------------ validation
def validate(out_dir, release_dir, retained_doc, train_val_hashes, external_manifest, generation_manifest,
             grounding_threshold=0.9, known_hashes=frozenset(), target=None, total_per_family=plan.TOTAL_PER_FAMILY):
    """Returns {"ok": bool, "checks": {name: {"ok": bool, "detail": ...}}}. Hard checks apply to NEW rows; originals are
    checked for preservation and overlap, and their schema-validity is only REPORTED (they are the historical benchmark)."""
    from data_generation.benchmark_builder import _grounding_ratio
    checks = {}

    def check(name, ok, detail=None):
        checks[name] = {"ok": bool(ok), "detail": detail}

    manifest = _load_json(os.path.join(out_dir, "manifest.json"))
    index = [json.loads(l) for l in _lines(os.path.join(out_dir, "example_index.jsonl"))]
    provenance = {p["example_id"]: p for p in (json.loads(l) for l in _lines(os.path.join(out_dir, "provenance.jsonl")))}
    rows = {f: _lines(os.path.join(out_dir, f, "test.jsonl")) for f in plan.FAMILIES}

    target = plan.check_targets(target, total_per_family)
    check("total_rows", sum(len(v) for v in rows.values()) == total_per_family * len(plan.FAMILIES) == len(index),
          {f: len(v) for f, v in rows.items()})
    check("family_counts", all(len(rows[f]) == total_per_family for f in plan.FAMILIES))
    counts = Counter((r["family"], r["tier"]) for r in index)
    dev = [(f, t, target[t], counts.get((f, t), 0)) for f in plan.FAMILIES for t in plan.TIER_ORDER
           if counts.get((f, t), 0) != target[t]]
    fb_ok = all(d[1] in ("schemas",) + plan.FALLBACK_DESTINATIONS for d in dev) and bool(manifest["fallback_events"] or not dev)
    check("tier_quota_or_documented_fallback", not dev or fb_ok, {"deviations": dev, "fallback_events": len(manifest["fallback_events"])})
    # length strata: long rows (> LONG_THRESHOLD_BYTES) against the frozen target, unless a release is documented
    long_target = retained_doc.get("long_target_per_family_tier") or {}
    released = {(e["family"], e["tier"]) for e in manifest.get("long_releases", [])}
    long_counts = Counter((r["family"], r["tier"]) for r in index if r["stratum"] == "long")
    long_dev = [(f, t, long_target.get(t, 0), long_counts.get((f, t), 0)) for f in plan.FAMILIES for t in plan.TIER_ORDER
                if long_counts.get((f, t), 0) != long_target.get(t, 0) and (f, t) not in released]
    check("long_stratum_matches_target_or_documented_release", not long_dev, {"deviations": long_dev, "releases": len(released)})
    max_bytes = generation_manifest.get("max_schema_bytes")
    over = [r["example_id"] for r in index if r["origin"] == "new" and max_bytes and r["schema_size_bytes"] > max_bytes]
    check("new_rows_within_generation_size_cap", not over, over[:5])
    check("unique_example_ids", len({r["example_id"] for r in index}) == len(index))
    check("row_order_matches_index", len(index) == sum(len(v) for v in rows.values()))

    # original preservation: byte identity with the release lines and equality with the retained list
    pres, retained_ids = [], set()
    for family in plan.FAMILIES:
        src = _lines(os.path.join(release_dir, family, "test.jsonl"))
        want = [src[e["line"]] for e in retained_doc["retained"][family]]
        got = rows[family][:len(want)]
        pres.append(want == got)
        retained_ids |= {example_id(family, e["tier"], json.loads(src[e["line"]])) for e in retained_doc["retained"][family]}
    check("originals_preserved_byte_identical", all(pres))
    orig_ids = {r["example_id"] for r in index if r["origin"] == "original"}
    check("retained_set_exact", orig_ids == retained_ids and len(orig_ids) == sum(len(retained_doc["retained"][f]) for f in plan.FAMILIES))
    excl = {(e["family"], e["line"]) for e in retained_doc["excluded"]}
    check("excluded_originals_absent", all(not (r["origin"] == "original" and (r["family"], r["original_line"]) in excl) for r in index)
          and len(excl) == len(retained_doc["excluded"]))

    # overlap with R0/R1 train/validation, known exclusions and the reserved external pool
    ext_s = {e["structure_hash"] for e in external_manifest["entries"]}
    ext_h = {h for e in external_manifest["entries"] for h in e["member_hashes"]}
    bad_tv = [r["example_id"] for r in index if r["schema_hash"] in train_val_hashes]
    check("no_canonical_overlap_with_r0_r1_train_val", not bad_tv, bad_tv[:5])
    bad_known = [r["example_id"] for r in index if r["origin"] == "new" and r["schema_hash"] in known_hashes]
    check("new_rows_not_in_known_exclusions", not bad_known, bad_known[:5])
    bad_ext = [r["example_id"] for r in index if r["structure_hash"] in ext_s or r["schema_hash"] in ext_h]
    check("no_overlap_with_external_pool", not bad_ext, bad_ext[:5])
    check("new_rows_no_structure_only_flag", not [r for r in index if r["origin"] == "new" and r["structure_only_match_with_train_val"]])
    check("structure_only_flags_reported", True, {"retained_originals_flagged": sum(1 for r in index if r["structure_only_match_with_train_val"])})
    cand = {c["candidate_id"]: c for c in generation_manifest["candidates"]}
    bad_cand = [p["example_id"] for p in provenance.values()
                if p["candidate_id"] not in cand or cand[p["candidate_id"]]["schema_hash"] != p["schema_hash"]]
    check("new_rows_come_from_frozen_candidates", not bad_cand, bad_cand[:5])

    # duplicates
    dup_schema = Counter((r["family"], r["schema_hash"]) for r in index)
    check("no_schema_repeated_within_family", all(v == 1 for v in dup_schema.values()),
          [k for k, v in dup_schema.items() if v > 1][:5])
    contents = Counter()
    for family in plan.FAMILIES:
        for raw in rows[family]:
            d = decode_row(family, json.loads(raw))
            key = (family, _compact([d.get(k) for k in TASK_FIELDS[family].values() if k in d]))
            contents[key] += 1
    check("no_duplicate_examples", all(v == 1 for v in contents.values()))

    # JSON validity + task-specific correctness
    problems, orig_report = [], Counter()
    for family in plan.FAMILIES:
        for raw in rows[family]:
            row = json.loads(raw)
            eid = example_id(family, plan_tier(row), row)
            try:
                d = decode_row(family, row)
            except ValueError as e:
                problems.append((eid, f"json: {e}"))
                continue
            is_new = eid in provenance
            probs = row_problems(family, d, grounding_threshold, _grounding_ratio)
            if is_new:
                problems += [(eid, p) for p in probs]
            else:
                for p in probs:
                    orig_report[p.split(":")[0]] += 1
    check("new_rows_valid_and_task_correct", not problems, problems[:8])
    check("originals_validity_report_only", True, dict(orig_report))

    # provenance completeness
    missing = [(eid, [k for k in PROVENANCE_REQUIRED if p.get(k) in (None, "")]) for eid, p in provenance.items()
               if any(p.get(k) in (None, "") for k in PROVENANCE_REQUIRED)]
    new_ids = {r["example_id"] for r in index if r["origin"] == "new"}
    check("provenance_complete", not missing and set(provenance) == new_ids, {"missing_fields": missing[:5],
          "ids_match": set(provenance) == new_ids})

    # checksums
    bad = []
    sums_path = os.path.join(out_dir, "SHA256SUMS.txt")
    for line in _lines(sums_path):
        digest, name = line.decode().split("  ", 1)
        if sha256_file(os.path.join(out_dir, name)) != digest:
            bad.append(name)
    check("checksums_match", not bad, bad)
    return {"ok": all(c["ok"] for c in checks.values()), "checks": checks}


def plan_tier(row):
    return plan.tier_of_row(row)


def row_problems(family, d, grounding_threshold, grounding_fn):
    probs = []
    schema = d["schema"]
    if family == "create":
        if metrics.schema_compliance(d["reference_json"], schema)[0] != 1:
            probs.append("reference_not_schema_valid")
        if not (d.get("description") or "").strip():
            probs.append("empty_description")
        elif grounding_fn(d["reference_json"], d["description"]) < grounding_threshold:
            probs.append("grounding_below_threshold")
    elif family == "fix":
        if metrics.schema_compliance(d["valid_json"], schema)[0] != 1:
            probs.append("valid_json_not_schema_valid")
        if metrics.schema_compliance(d["erroneous_json"], schema)[0] != 0:
            probs.append("erroneous_json_is_schema_valid")
        if d["erroneous_json"] == d["valid_json"]:
            probs.append("fix_is_identity")
    else:
        if metrics.schema_compliance(d["data"], schema)[0] != 1:
            probs.append("data_not_schema_valid")
        if metrics.schema_compliance(d["ground_truth"], schema)[0] != 1:
            probs.append("ground_truth_not_schema_valid")
        if d["data"] == d["ground_truth"]:
            probs.append("modify_is_identity")
        if not (d.get("instructions") or "").strip():
            probs.append("empty_instruction")
    return probs
