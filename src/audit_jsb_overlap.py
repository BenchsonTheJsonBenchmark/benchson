"""Read-only schema provenance and overlap audit for the Benchson 3K / 7K training sets.

Compares schemas of the original 3K train, the 4K new rows, the 7K train and the 450-row Test split, per task, under separate
identity criteria, and (when the data is supplied) against the JSONSchemaBench (JSB) corpus. No network, no model, no writes except
into a NEW --out-dir. It never modifies datasets and never invents a result: when an input is absent the comparison is reported as
NOT ESTABLISHED, never as zero overlap.

Identity criteria (kept separate everywhere):
  content   sha256 of the canonical schema: json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False)  [published.schema_hash]
  id        record_id = "<source>__<subset>__<name>" (for JSB rows `name` is the JSB unique_id)                  [published.record_id]
  source    (subset, unique_id) of rows whose `source` field is "jsonschemabench"
  structure sha256 of the canonical schema with descriptive annotations removed (APPROXIMATE similarity)         [anchor.structure_hash]

    PYTHONPATH=src python3 src/audit_jsb_overlap.py --out-dir outputs/jsb_overlap_audit_20261118 \
        [--local-pool data/jsb_schemas/test] [--schemas-pool data/schemas/test] [--jsb-dir <dir of <subset>__<split>.jsonl>]

--jsb-fingerprints <file> accepts a compact fingerprint file (format benchson-jsb-fingerprints/1: per-split corpus sizes, the Benchson ids found in each JSB split,
and the JSB rows whose 12-hex content hash equals a Benchson schema content) when the full JSB schemas cannot be moved to the machine.
--jsb-dir expects files named <subset>__<split>.jsonl (e.g. Github_hard__test.jsonl), one {"unique_id":..., "json_schema": "<string>"} per line,
exported from epfl-dlab/JSONSchemaBench at a pinned revision. Without it no statement about the upstream corpus is made.
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data_generation.anchor import structure_hash                       # noqa: E402
from data_generation.published import TASKS, decode_row, record_id, schema_hash, sha256_file   # noqa: E402

JSB = "jsonschemabench"


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def load_pool(path):
    """Directory of one-JSON-per-schema files -> {(subset, name): schema} for wrapper records and {file stem: schema} otherwise."""
    out = {}
    if not path or not os.path.isdir(path):
        return None
    for fn in sorted(os.listdir(path)):
        if fn.endswith(".json"):
            d = json.load(open(os.path.join(path, fn), encoding="utf-8"))
            if isinstance(d, dict) and "schema" in d and "name" in d:
                out[(d.get("subset"), d["name"])] = d["schema"]
            else:
                out[(None, fn[:-5])] = d
    return out


def load_jsb(path):
    """-> {(subset, split): {unique_id: schema}} or None."""
    if not path or not os.path.isdir(path):
        return None
    out = {}
    for fn in sorted(os.listdir(path)):
        if fn.endswith(".jsonl") and "__" in fn:
            subset, split = fn[:-6].rsplit("__", 1)
            d = {}
            for r in rows(os.path.join(path, fn)):
                s = r["json_schema"]
                d[r["unique_id"]] = json.loads(s) if isinstance(s, str) else s
            out[(subset, split)] = d
    return out or None


def population(task, recs, origin_labels=None):
    """List of per-example identity dicts."""
    out = []
    for i, r in enumerate(recs, 1):
        d = decode_row(task, r)
        out.append({"task": task, "idx": i, "id": record_id(d), "source": d.get("source"), "subset": d.get("subset"), "name": d.get("name"),
                    "content": schema_hash(d["schema"]), "structure": structure_hash(d["schema"]),
                    "example": hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest(),
                    "origin": origin_labels.get(i) if origin_labels else None})
    return out


def keys(pop, kind):
    if kind == "source":
        return [(e["subset"], e["name"]) for e in pop if e["source"] == JSB]
    return [e[kind] for e in pop]


def overlap(x, y, kind):
    """Unique-schema and example-weighted overlap of population x with population y under one identity criterion."""
    ky = set(keys(y, kind))
    kx = keys(x, kind)
    ux = set(kx)
    return {"x_examples": len(x), "x_unique": len(ux), "unique_in_y": len(ux & ky), "examples_in_y": sum(1 for k in kx if k in ky)}


def provenance(pop):
    c = collections.Counter(e["source"] for e in pop)
    known = {JSB, "schemas"}
    return {"examples": len(pop), "unique_ids": len({e["id"] for e in pop}), "unique_content": len({e["content"] for e in pop}),
            "examples_jsb": c.get(JSB, 0), "examples_schemas": c.get("schemas", 0),
            "examples_unknown_provenance": sum(n for s, n in c.items() if s not in known),
            "unique_content_jsb": len({e["content"] for e in pop if e["source"] == JSB}),
            "unique_content_schemas": len({e["content"] for e in pop if e["source"] == "schemas"}),
            "jsb_by_subset": dict(collections.Counter(e["subset"] for e in pop if e["source"] == JSB))}


def fingerprint_overlap(P, fp):
    """Overlap of each population with each JSB split, from a fingerprint file. Returns (results, warnings).

    id:      a Benchson JSB-labelled example overlaps split S when its (subset, unique_id) was found in S. The fingerprint says how many of the
             Benchson ids of a subset were found per split; the split is assigned only when that count equals the number of distinct Benchson ids
             of the subset (otherwise the assignment is ambiguous and reported as such).
    content: a schema content overlaps split S when its 12-hex hash equals a hash of a row of S (rows listed in `content_matches`, plus the rows
             found by id, whose content equals the Benchson content: verified when the fingerprint was made).
    """
    warn = []
    names = collections.defaultdict(set)
    for t in TASKS:
        for k in ("train3k", "train7k", "test"):
            for e in P[t][k]:
                if e["source"] == JSB:
                    names[e["subset"]].add(e["name"])
    assigned = {}
    for sub, ns in names.items():
        found = fp["benchson_ids_found"].get(sub, {})
        full = [sp for sp, c in found.items() if c == len(ns)]
        if len(full) == 1:
            assigned[sub] = full[0]
        else:
            assigned[sub] = None
            warn.append(f"{sub}: {len(ns)} Benchson ids, found per split {found}: assignment ambiguous")
    all12 = {e["content"][:12] for t in TASKS for k in ("train3k", "train7k", "test") for e in P[t][k]}
    for row in fp["content_matches"]:
        if row[3] not in all12:
            warn.append(f"content_match hash not in the Benchson set: {row}")
    cm = collections.defaultdict(set)                   # (subset, split) -> hashes
    for sub, sp, uid, h in fp["content_matches"]:
        cm[(sub, sp)].add(h)
    for t in TASKS:
        for k in ("train3k", "train7k", "test"):
            for e in P[t][k]:
                if e["source"] == JSB and assigned.get(e["subset"]):
                    cm[(e["subset"], assigned[e["subset"]])].add(e["content"][:12])
    splits = sorted({sp for (_, sp) in cm} | {sp for v in assigned.values() if v for sp in [v]})
    out = {}
    for t in (*TASKS, "all"):
        out[t] = {}
        for k in ("train3k", "new4k", "train7k", "test"):
            pop = P[t][k]
            jsb = [e for e in pop if e["source"] == JSB]
            d = {}
            for sp in splits:
                idm = [e for e in jsb if assigned.get(e["subset"]) == sp]
                hs = set().union(*[v for (sub, s2), v in cm.items() if s2 == sp])
                cmm = [e for e in pop if e["content"][:12] in hs]
                d[sp] = {"id_examples": len(idm), "id_unique": len({(e["subset"], e["name"]) for e in idm}),
                         "content_examples": len(cmm), "content_unique": len({e["content"] for e in cmm}),
                         "id_by_subset": dict(collections.Counter(e["subset"] for e in idm)),
                         "content_by_subset": {sub: len({e["content"] for e in pop if e["content"][:12] in v}) for (sub, s2), v in sorted(cm.items()) if s2 == sp}}
            d["population"] = {"examples": len(pop), "unique_content": len({e["content"] for e in pop}), "jsb_examples": len(jsb)}
            out[t][k] = d
    return {"assigned_split_per_subset": assigned, "overlap": out, "corpus": fp["corpus"], "jsb_internal": fp.get("jsb_internal"),
            "source": fp["source"]}, warn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="data_published/7962b0947f7d")
    ap.add_argument("--release", default="release/scale-only-7k")
    ap.add_argument("--local-pool", default="data/jsb_schemas/test")
    ap.add_argument("--schemas-pool", default="data/schemas/test")
    ap.add_argument("--jsb-dir", default=None)
    ap.add_argument("--jsb-fingerprints", default=None)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    if os.path.lexists(a.out_dir):
        sys.exit(f"{a.out_dir} already exists; refusing to reuse it")
    os.makedirs(a.out_dir)

    origin = {t: {} for t in TASKS}
    with open(os.path.join(a.release, "row_origin.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["split"] == "train":
                origin[r["task"]][int(r["line"])] = r["origin"]
    P = {}
    for t in TASKS:
        base_tr = rows(os.path.join(a.baseline, "original_files", t, "train.jsonl"))
        base_te = rows(os.path.join(a.baseline, "original_files", t, "test.jsonl"))
        rel_tr = rows(os.path.join(a.release, t, "train.jsonl"))
        rel_te = rows(os.path.join(a.release, t, "test.jsonl"))
        p7 = population(t, rel_tr, origin[t])
        P[t] = {"train3k": population(t, base_tr), "train7k": p7,
                "new4k": [e for e in p7 if e["origin"] == "new"], "orig_in_7k": [e for e in p7 if e["origin"] == "original"],
                "test": population(t, base_te), "test_release": population(t, rel_te)}
    P["all"] = {k: [e for t in TASKS for e in P[t][k]] for k in P["create"]}

    pool = load_pool(a.local_pool)
    spool = load_pool(a.schemas_pool)
    jsb = load_jsb(a.jsb_dir)
    pool_hash = {k: schema_hash(v) for k, v in pool.items()} if pool else {}
    spool_hash = {schema_hash(v) for v in spool.values()} if spool else set()
    R = {"inputs": {}, "provenance": {}, "reuse": {}, "vs_test": {}, "vs_local_pool": {}, "vs_upstream_jsb": {}, "structure_vs_test": {}, "checks": {}}
    for t in TASKS:
        for s in ("train", "test"):
            R["inputs"][f"baseline/{t}/{s}.jsonl"] = sha256_file(os.path.join(a.baseline, "original_files", t, f"{s}.jsonl"))
            R["inputs"][f"release/{t}/{s}.jsonl"] = sha256_file(os.path.join(a.release, t, f"{s}.jsonl"))
    R["inputs"]["release/row_origin.tsv"] = sha256_file(os.path.join(a.release, "row_origin.tsv"))
    R["inputs"]["local_pool_files"] = len(pool) if pool else None
    R["inputs"]["schemas_pool_files"] = len(spool) if spool else None
    R["inputs"]["jsb_dir"] = {f"{k[0]}__{k[1]}": len(v) for k, v in jsb.items()} if jsb else None
    R["checks"]["release_test_equals_baseline_test_rows"] = {t: [e["example"] for e in P[t]["test"]] == [e["example"] for e in P[t]["test_release"]] for t in TASKS}

    for t in (*TASKS, "all"):
        R["provenance"][t] = {k: provenance(P[t][k]) for k in ("train3k", "new4k", "train7k", "test")}
        h3 = {e["content"] for e in P[t]["train3k"]}
        i3 = {e["id"] for e in P[t]["train3k"]}
        new = P[t]["new4k"]
        R["reuse"][t] = {"new_examples": len(new), "new_examples_with_content_in_3k_train": sum(1 for e in new if e["content"] in h3),
                         "new_examples_with_id_in_3k_train": sum(1 for e in new if e["id"] in i3),
                         "new_unique_content": len({e["content"] for e in new}),
                         "new_unique_content_not_in_3k_train": len({e["content"] for e in new} - h3),
                         "new_unique_content_not_in_3k_train_and_not_in_test": len({e["content"] for e in new} - h3 - {e["content"] for e in P[t]["test"]})}
        for pair, (x, y) in {"3k_vs_test": ("train3k", "test"), "7k_vs_test": ("train7k", "test"), "new4k_vs_test": ("new4k", "test"),
                                  "test_vs_3k": ("test", "train3k"), "test_vs_7k": ("test", "train7k")}.items():
            R["vs_test"].setdefault(t, {})[pair] = {kind: overlap(P[t][x], P[t][y], kind) for kind in ("content", "id", "source", "example", "structure")}
        # local pool (the JSB part Benchson imported at the first build, git e7f8b22): is every JSB-sourced row traceable?
        if pool is not None:
            for k in ("train3k", "train7k", "test"):
                jr = [e for e in P[t][k] if e["source"] == JSB]
                in_pool = [e for e in jr if (e["subset"], e["name"]) in pool]
                same = [e for e in in_pool if pool_hash[(e["subset"], e["name"])] == e["content"]]
                R["vs_local_pool"].setdefault(t, {})[k] = {
                    "jsb_labelled_examples": len(jr), "id_found_in_local_pool": len(in_pool), "id_found_and_content_equal": len(same),
                    "content_in_pool_under_other_id": len([e for e in jr if e["content"] in set(pool_hash.values()) and (e["subset"], e["name"]) not in pool]),
                    "not_traceable_to_local_pool": len(jr) - len(in_pool),
                    "unique_ids": len({(e["subset"], e["name"]) for e in jr}), "unique_ids_in_pool": len({(e["subset"], e["name"]) for e in in_pool})}
        if spool is not None:
            for k in ("train3k", "train7k"):
                sr = [e for e in P[t][k] if e["source"] == "schemas"]
                R["vs_local_pool"].setdefault(t, {})[k + "_schemas_source"] = {"examples": len(sr), "content_in_local_schemas_pool": sum(1 for e in sr if e["content"] in spool_hash)}
        # upstream JSB (only if supplied)
        if jsb is None:
            R["vs_upstream_jsb"][t] = ("see vs_jsb_fingerprints (fingerprint input, no full schemas)" if a.jsb_fingerprints
                                       else "NOT ESTABLISHED: no JSB corpus supplied (--jsb-dir or --jsb-fingerprints)")
        else:
            u = {}
            for k in ("train3k", "train7k", "new4k", "test"):
                jr = [e for e in P[t][k] if e["source"] == JSB]
                u[k] = {}
                for (sub, split), d in sorted(jsb.items()):
                    hs = {schema_hash(v) for v in d.values()}
                    rr = [e for e in jr if e["subset"] == sub]
                    u[k][f"{sub}__{split}"] = {"jsb_examples": len(rr), "id_match_examples": sum(1 for e in rr if e["name"] in d),
                                               "id_match_unique": len({e["name"] for e in rr if e["name"] in d}),
                                               "content_match_examples": sum(1 for e in rr if e["content"] in hs),
                                               "content_match_unique": len({e["content"] for e in rr if e["content"] in hs}), "corpus_size": len(d)}
            R["vs_upstream_jsb"][t] = u
    if a.jsb_fingerprints:
        fpd = json.load(open(a.jsb_fingerprints, encoding="utf-8"))
        R["inputs"]["jsb_fingerprints_sha256"] = sha256_file(a.jsb_fingerprints)
        R["vs_jsb_fingerprints"], R["fingerprint_warnings"] = fingerprint_overlap(P, fpd)
    json.dump(R, open(os.path.join(a.out_dir, "overlap_results.json"), "w"), indent=1, sort_keys=True, default=str)
    with open(os.path.join(a.out_dir, "overlap_vs_test.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "comparison", "identity", "x_examples", "x_unique", "unique_in_second", "examples_in_second"])
        for t, d in R["vs_test"].items():
            for pair, kinds in d.items():
                for kind, v in kinds.items():
                    w.writerow([t, pair, kind, v["x_examples"], v["x_unique"], v["unique_in_y"], v["examples_in_y"]])
    json.dump({"command": " ".join(sys.argv), "script_sha256": sha256_file(os.path.abspath(__file__)),
               "output_sha256": {n: sha256_file(os.path.join(a.out_dir, n)) for n in ("overlap_results.json", "overlap_vs_test.csv")}},
              open(os.path.join(a.out_dir, "provenance.json"), "w"), indent=1)
    print(json.dumps({"provenance": R["provenance"]["all"], "reuse": R["reuse"], "vs_test": {t: R["vs_test"][t] for t in R["vs_test"]},
                      "vs_local_pool": R["vs_local_pool"], "checks": R["checks"]}, indent=1, default=str))


if __name__ == "__main__":
    main()
