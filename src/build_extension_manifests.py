"""Builds the FROZEN pool manifests for the Benchson V2 extended test set (offline, no model, no network).

Outputs (default `outputs/extended_test_v2/frozen/`, never inside the downloaded JSONSchemaBench folder):
  generation_candidates.json            ranked candidate schemas per tier (primary / reserve / fallback reserve)
  generation_candidate_schemas.jsonl    the schema content of every candidate (hash-verified at run time)
  external_jsb_pool.json                schemas kept back for the external JSONSchemaBench experiment
  retained_originals.json               which of the 450 historical rows are retained / excluded, quota table
  pool_build_report.json                counts, exclusion reasons, reconciliation of the `schemas` inventory
  FROZEN_SHA256SUMS.txt                 checksums of the files above

Re-running must reproduce the same bytes; an existing frozen file with different content is refused (no overwrite).

    python3 src/build_extension_manifests.py --jsb-dir outputs/jsb_full_5bd0f46 --source-root <r1 inputs dir>
"""
import argparse
import glob
import hashlib
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from data_generation import extension_plan as plan
from data_generation import extension_pool as pool
from data_generation.anchor import schema_size_bytes, structure_hash
from data_generation.published import schema_hash, sha256_file

JSB_REVISION = "5bd0f4640badc6f3f02df796421d21cb0ca0b141"


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def as_schema(value):
    return json.loads(value) if isinstance(value, str) else value


def verify_jsb_checksums(jsb_dir):
    sums = os.path.join(jsb_dir, f"SHA256SUMS_jsb_{JSB_REVISION[:7]}.txt")
    problems, n = [], 0
    with open(sums, "r", encoding="utf-8") as f:
        for line in f:
            digest, rel = line.split(None, 1)
            rel = rel.strip()
            path = os.path.join(jsb_dir, rel)
            n += 1
            if not os.path.isfile(path) or sha256_file(path) != digest:
                problems.append(rel)
    if problems:
        raise SystemExit(f"JSONSchemaBench checksum mismatch for: {problems}")
    return {"checked_files": n, "checksum_file_sha256": sha256_file(sums)}


def jsb_rows(jsb_dir):
    import pyarrow.parquet as pq          # only needed by this offline builder
    for sub in pool.JSB_SUBSETS:
        for split in ("train", "val", "test"):
            table = pq.read_table(os.path.join(jsb_dir, sub, f"{split}-00000-of-00001.parquet"))
            for r in table.to_pylist():
                try:
                    schema = json.loads(r["json_schema"])
                except (TypeError, ValueError):
                    schema = None
                yield {"kind": "jsb", "subset": sub, "split": split, "unique_id": r["unique_id"], "schema": schema}


def local_rows(repo_root):
    for path in sorted(glob.glob(os.path.join(repo_root, "data", "schemas", "*", "*.json"))):
        try:
            with open(path, "r", encoding="utf-8") as f:
                schema = json.load(f)
        except (OSError, ValueError):
            schema = None
        rel = os.path.relpath(path, repo_root)
        yield {"kind": "local", "subset": None, "split": "local", "path": rel,
               "unique_id": "schemas__" + os.path.splitext(os.path.basename(path))[0], "file_sha256": sha256_file(path),
               "schema": schema}


def known_exclusions(repo_root, release_dir):
    """Every schema already used anywhere in Benchson: the 7K release train + the 450 test rows + the published reserved sets."""
    hashes, structs, origins = set(), set(), {}
    for split in ("train", "test"):
        n = 0
        for family in plan.FAMILIES:
            for row in read_jsonl(os.path.join(release_dir, family, f"{split}.jsonl")):
                s = as_schema(row["schema"])
                hashes.add(schema_hash(s))
                structs.add(structure_hash(s))
                n += 1
        origins[f"release_7k_{split}_rows"] = n
    for path in glob.glob(os.path.join(repo_root, "data_published", "*", "reserved_schemas.json")):
        with open(path, "r", encoding="utf-8") as f:
            reserved = json.load(f)
        for split in ("train", "test"):
            hashes |= set(reserved["schema_hashes"].get(split, []))
        origins["reserved_schemas_file_sha256"] = sha256_file(path)
    return hashes, structs, origins


def r01_train_val(source_root, repo_root):
    """The exact R0/R1 training + validation schema hashes (rebuilt with the frozen R1 plan)."""
    sys.path.insert(0, os.path.join(repo_root, "controlled_experiment", "scripts"))
    import r1_plan as P
    rows7, render3, test_hashes = P.load_sources(P.source_paths(source_root))
    res = P.build_split(rows7, render3, test_hashes)
    idx = list(res["train_idx"]) + list(res["val_idx"])
    hashes = {res["schema_hash"][i] for i in idx}
    structs = {structure_hash(as_schema(rows7[i]["row"]["schema"])) for i in idx}
    return hashes, structs, {"r1_train_rows": len(res["train_idx"]), "r1_val_rows": len(res["val_idx"]), "exact": True}


def train_val_sets(source_root, repo_root, release_dir):
    """Exact R0/R1 train+validation hashes with `source_root`; otherwise the 7K release train rows (a superset, flagged)."""
    if source_root:
        return r01_train_val(os.path.abspath(source_root), repo_root)
    hashes, structs = set(), set()
    for family in plan.FAMILIES:
        for row in read_jsonl(os.path.join(release_dir, family, "train.jsonl")):
            s = as_schema(row["schema"])
            hashes.add(schema_hash(s))
            structs.add(structure_hash(s))
    return hashes, structs, {"exact": False, "note": "7K release train rows (superset of R0/R1 train+validation)"}


def write_frozen(path, text):
    data = text.encode("utf-8")
    if os.path.exists(path):
        with open(path, "rb") as f:
            if f.read() != data:
                raise SystemExit(f"{path} already exists with different content: frozen files are never overwritten")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", default=os.getcwd())
    ap.add_argument("--jsb-dir", default="outputs/jsb_full_5bd0f46")
    ap.add_argument("--release-dir", default="release/scale-only-7k")
    ap.add_argument("--source-root", default=None, help="R1 input tree (see controlled_experiment/scripts/r1_plan.source_paths); "
                    "without it the retained-original rule falls back to the 7K release train rows (superset, flagged)")
    ap.add_argument("--out-dir", default="outputs/extended_test_v2/frozen")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-schema-bytes", type=int, default=pool.DEFAULT_MAX_SCHEMA_BYTES)
    ap.add_argument("--p-central", type=float, default=0.60)
    ap.add_argument("--p-floor", type=float, default=0.40)
    ap.add_argument("--margin", type=float, default=1.10)
    ap.add_argument("--fallback-reserve", type=int, default=40)
    ap.add_argument("--target-json", default=None,
                    help="UNIT TESTS ONLY: a miniature per-family target ({tier: n}); the approved 2,100-row design is the default")
    ap.add_argument("--long-share", type=float, default=plan.DEFAULT_LONG_SHARE,
                    help="target share of long schemas (> %d compact bytes) in every family" % plan.LONG_THRESHOLD_BYTES)
    ap.add_argument("--p-central-long", type=float, default=0.50, help="assumed per-schema acceptance of long schemas (central)")
    ap.add_argument("--p-floor-long", type=float, default=0.30, help="assumed per-schema acceptance of long schemas (floor)")
    ap.add_argument("--allow-jss-test-for-schemas", action="store_true",
                    help="use JsonSchemaStore TEST classes as last-resort `schemas` candidates (default: keep them for external evaluation)")
    args = ap.parse_args(argv)

    root = os.path.abspath(args.repo_root)
    jsb_dir, release = os.path.join(root, args.jsb_dir), os.path.join(root, args.release_dir)
    out = os.path.join(root, args.out_dir)
    checks = verify_jsb_checksums(jsb_dir)

    excl_h, excl_s, excl_origin = known_exclusions(root, release)
    tv_h, tv_s, tv_info = train_val_sets(args.source_root, root, release)

    originals = {f: read_jsonl(os.path.join(release, f, "test.jsonl")) for f in plan.FAMILIES}
    split = plan.retained_split(originals, tv_h, tv_s, schema_hash, structure_hash)
    size_of_row = lambda row: schema_size_bytes(as_schema(row["schema"]))
    hist_total, hist_long = Counter(), Counter()
    for family in plan.FAMILIES:
        for row in originals[family]:
            hist_total[plan.tier_of_row(row)] += 1
            hist_long[plan.tier_of_row(row)] += size_of_row(row) > plan.LONG_THRESHOLD_BYTES
    target = json.loads(args.target_json) if args.target_json else None
    total_per_family = sum(target.values()) if target else plan.TOTAL_PER_FAMILY
    long_target, long_details = plan.long_targets(hist_total, hist_long, target, total_per_family, share=args.long_share)
    table = plan.quota_table(split["retained"], target, total_per_family, size_fn=size_of_row, long_target=long_target)
    budget = plan.candidate_budget(table, args.p_central, args.p_floor, args.margin, args.fallback_reserve,
                                   args.p_central_long, args.p_floor_long)

    rows = list(jsb_rows(jsb_dir)) + list(local_rows(root))
    meta = {"jsb_dataset": "epfl-dlab/JSONSchemaBench", "jsb_revision": JSB_REVISION, "jsb_checks": checks,
            "exclusion_sources": excl_origin, "r01_train_val": tv_info}
    gen, cand_schemas, ext, report = pool.build_manifests(
        rows, excl_h, excl_s, budget, seed=args.seed, max_bytes=args.max_schema_bytes,
        allow_jss_test_for_schemas=args.allow_jss_test_for_schemas, meta=meta)

    schema_lines = "".join(json.dumps({"candidate_id": cid, "schema_hash": schema_hash(s), "schema": s}, sort_keys=True,
                                      ensure_ascii=False) + "\n" for cid, s in sorted(cand_schemas.items()))
    gen["candidate_schemas_file"] = {"name": "generation_candidate_schemas.jsonl",
                                     "sha256": hashlib.sha256(schema_lines.encode("utf-8")).hexdigest()}
    retained_doc = {
        "format": "benchson-extension-retained/1", "rule": "exclude rows whose canonical schema hash is in R0/R1 train or "
        "validation; flag rows matching only by structural fingerprint (retained, sensitivity set)",
        "r01_train_val": tv_info, "quota_table": table, "target_per_family": plan.check_targets(target, total_per_family),
        "total_per_family": total_per_family, "long_threshold_bytes": plan.LONG_THRESHOLD_BYTES,
        "long_target_per_family_tier": long_target, "long_target_details": long_details,
        "historical_450": {"rows_by_tier": dict(hist_total), "long_rows_by_tier": dict(hist_long)},
        "retained": {f: [{"line": ln, "tier": plan.tier_of_row(r), "name": r.get("name"), "flag": flag}
                         for ln, r, flag in split["retained"][f]] for f in plan.FAMILIES},
        "excluded": split["excluded"],
        "n_retained": {f: len(split["retained"][f]) for f in plan.FAMILIES},
        "n_structure_only_flagged": sum(1 for f in plan.FAMILIES for _, _, fl in split["retained"][f] if fl)}
    report["retained_summary"] = {"n_retained": retained_doc["n_retained"], "n_excluded": len(split["excluded"]),
                                  "n_structure_only_flagged": retained_doc["n_structure_only_flagged"]}
    report["candidate_budget"] = budget

    files = {"generation_candidates.json": gen, "external_jsb_pool.json": ext, "retained_originals.json": retained_doc,
             "pool_build_report.json": report}
    for name, doc in files.items():
        write_frozen(os.path.join(out, name), json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    write_frozen(os.path.join(out, "generation_candidate_schemas.jsonl"), schema_lines)
    sums = "".join(f"{sha256_file(os.path.join(out, n))}  {n}\n" for n in sorted([*files, "generation_candidate_schemas.jsonl"]))
    write_frozen(os.path.join(out, "FROZEN_SHA256SUMS.txt"), sums)
    print(json.dumps({"out_dir": out, "candidates": gen["counts_by_tier_role"], "external": ext["counts_by_tier_official_test"],
                      "retained": report["retained_summary"], "reconciliation": report["reconciliation_schemas_tier"],
                      "shortfall_vs_budget": report["shortfall_vs_budget"]}, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
