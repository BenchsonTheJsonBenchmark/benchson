#!/usr/bin/env python3
"""Write a publication copy of a comparison JSON (r2-vs-r1-vs-r0-vs-june/1) without private absolute paths. READ-ONLY on the input; creates a NEW file (exclusive).

Only the `sources` block is rewritten: each absolute path is replaced by its run identifier (the last path component, or a repository-relative path for the June reference file), and the sha256 of the
corresponding predictions / results file is recorded when a local copy is given. Every other key (aggregates, differences, per-task rows, row-level counts, bootstrap and sign-test results) is copied
unchanged and the script verifies, by deep comparison of the parsed documents, that nothing outside `sources` differs.

  python sanitize_comparison_json.py --in raw.json --out sanitized.json --r0-predictions <jsonl> --r1-predictions <jsonl> --r2-predictions <jsonl> --june-results <json>
"""
import argparse
import hashlib
import json
import os
import sys

REL_JUNE = "original_training/reference/results_v2.json"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sanitize(doc, hashes):
    """Return (new_doc, problems). `hashes`: {source key: sha256 or None}."""
    out = json.loads(json.dumps(doc))
    src = doc.get("sources")
    if not isinstance(src, dict):
        return out, ["no `sources` block"]
    new = {}
    for k, v in src.items():
        if not isinstance(v, str):
            new[k] = v
        elif k == "june_results":
            new[k] = {"path": REL_JUNE, "sha256": hashes.get(k)}
        elif v.startswith("/"):
            new[k] = {"run": os.path.basename(v.rstrip("/")), "predictions_sha256": hashes.get(k)}
        else:
            new[k] = v
    out["sources"] = new
    out["sanitization"] = "absolute private paths in `sources` replaced by run identifiers and the sha256 of the local copies of the predictions / reference results used by the analysis; all other content unchanged (verified by deep comparison)"
    probs = []
    a, b = dict(doc), dict(out)
    a.pop("sources"), b.pop("sources"), b.pop("sanitization")
    if a != b:
        probs.append("content outside `sources` differs")
    if "/home/" in json.dumps(out) or "/Users/" in json.dumps(out):
        probs.append("a private absolute path remains")
    return out, probs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for n in ("in", "out", "r0-predictions", "r1-predictions", "r2-predictions", "june-results"):
        ap.add_argument(f"--{n}", required=True)
    a = ap.parse_args(argv)
    doc = json.load(open(a.__dict__["in"], encoding="utf-8"))
    hashes = {"r0_dir": sha(a.r0_predictions), "r1_dir": sha(a.r1_predictions), "r2_dir": sha(a.r2_predictions), "june_results": sha(a.june_results)}
    out, probs = sanitize(doc, hashes)
    if probs:
        print("REFUSED: " + "; ".join(probs), file=sys.stderr)
        return 1
    with open(a.out, "x", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False, sort_keys=True)
        f.write("\n")
    print(json.dumps({"written": a.out, "sources": out["sources"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
