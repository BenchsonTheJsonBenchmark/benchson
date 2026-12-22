"""Frozen evaluation manifests for the JSONSchemaBench (JSB) external generalization evaluation.

Builds ONE per-example manifest of the 1,531 official lm-eval test examples (Github_easy/medium/hard) and three NESTED populations:

  official        all 1,531 official test examples (the full official evaluation, demonstration leak included, see below)
  training_clean  official minus everything the models saw in training/validation, minus the two few-shot demonstration schemas, minus duplicates
  strict_unseen   training_clean minus everything already used in earlier Benchson evaluations (Benchson Test 450, Extended Test V2 2,100)

Decisions (all deterministic, fixed here, and recorded in the output):
  * Examples are grouped by canonical content hash (`data_generation.published.schema_hash`, GLOBAL across the three subsets). A group is
    excluded from a clean population when ANY member (by id) or the shared content/structure trips an exclusion criterion, so a canonical duplicate of an
    excluded schema is excluded too. From a surviving group only the FIRST member (subset order easy, medium, hard; then lm-eval doc_id) is kept.
  * Structure hash (`data_generation.anchor.structure_hash`: annotations stripped) is an additional overlap criterion, never used for deduplication.
  * Training exposure is the R1 superset (all 7,000 train rows of release/scale-only-7k; R0's 3,000 original rows are a subset of it, both are reported).
    The validation rows R1 trained on come from the same JSB schemas; the corpus used here is the train split of the release, which holds them.
  * The official 2-shot demonstration schemas (lm-eval YAML samples 0 and 1) are matched by content. Demonstration 0 IS official test example
    Github_easy/o27037: it stays in `official` (the full official evaluation is preserved) and is excluded from both clean populations.
  * Nothing here removes possible PRETRAINING contamination of the base model; that is unknown.

The builder refuses to overwrite an existing output directory. Inputs are hashed into populations.json.
"""
import argparse
import collections
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))

SUBSETS = ("Github_easy", "Github_medium", "Github_hard")
TASK_OF = {"Github_easy": "easy", "Github_medium": "medium", "Github_hard": "hard"}
JSB_REVISION = "5bd0f4640badc6f3f02df796421d21cb0ca0b141"
JSB_DIR = "outputs/jsb_full_5bd0f46"
JSB_SHA_FILE = "outputs/jsb_full_5bd0f46/SHA256SUMS_jsb_5bd0f46.txt"
UPSTREAM_DIR = os.path.join(os.path.dirname(HERE), "jsb_eval", "upstream_lm_eval_0.4.10")
UPSTREAM_SHA256 = {                                         # lm-eval v0.4.10, verified byte-identical to the PyPI wheel contents
    "jsonschema_bench_easy.yaml": "c0c4edae633758a5a44aa9d84e7106082c1bd37b7fa92c2b033951eabae11b60",
    "jsonschema_bench_medium.yaml": "2e19fa9f0d9fb7215f5bb4269079c20223cce05d24fd926c49b22d96ab0ff49d",
    "jsonschema_bench_hard.yaml": "950778813bd6de61cb86157d0d760138dbbcf19869b541d1e3a3340b0e4b1d90",
    "metrics.py": "7ca20576cbe480a2f30aca1837d6ed22a45eb2609dbfa21137089ea05bc35534",
    "defaults.py": "e77dd772b5a15aa0e6288d8ee2dd580144d15009840fb51338c9bf5841d29d81",
}
TRAIN_TASKS = ("create", "fix", "modify")
POPULATIONS = ("official", "training_clean", "strict_unseen")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hashes(schema):
    from data_generation.anchor import structure_hash
    from data_generation.published import schema_hash
    o = json.loads(schema) if isinstance(schema, str) else schema
    return schema_hash(o), structure_hash(o)


def _rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_upstream(upstream_dir=UPSTREAM_DIR):
    bad = [n for n, want in UPSTREAM_SHA256.items() if sha256_file(os.path.join(upstream_dir, n)) != want]
    if bad:
        raise SystemExit(f"vendored lm-eval files differ from the pinned sha256: {bad}")


def load_demos(upstream_dir=UPSTREAM_DIR):
    """The two few-shot demonstrations lm-eval actually uses (num_fewshot 2, sampler first_n => samples 0 and 1)."""
    import yaml

    class _L(yaml.SafeLoader):
        pass
    _L.add_constructor("!function", lambda loader, node: "function")
    with open(os.path.join(upstream_dir, "jsonschema_bench_easy.yaml"), encoding="utf-8") as f:
        cfg = yaml.load(f, Loader=_L)
    assert cfg["fewshot_config"]["sampler"] == "first_n" and cfg["num_fewshot"] == 2
    return cfg["fewshot_config"]["samples"][:2]


def load_corpora(repo=REPO, origin_filter=True):
    """Training / earlier-evaluation corpora as {ids, contents, structures} sets (ids are (subset, unique_id))."""
    def empty():
        return {"rows": 0, "ids": set(), "contents": set(), "structures": set()}

    def add(c, r):
        ch, sh = hashes(r["schema"])
        c["rows"] += 1
        c["contents"].add(ch)
        c["structures"].add(sh)
        if r.get("source") == "jsonschemabench":
            c["ids"].add((r["subset"], r["name"]))

    base = os.path.join(repo, "release", "scale-only-7k")
    origin = {}
    with open(os.path.join(base, "row_origin.tsv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            t, split, ln, o, _ = line.rstrip("\n").split("\t")[:5]
            if split == "train":
                origin[(t, int(ln))] = o
    r0, r1, btest, ext = empty(), empty(), empty(), empty()
    for t in TRAIN_TASKS:
        for i, r in enumerate(_rows(os.path.join(base, t, "train.jsonl")), 1):
            add(r1, r)
            if origin.get((t, i)) == "original":
                add(r0, r)
        for r in _rows(os.path.join(base, t, "test.jsonl")):
            add(btest, r)
        for r in _rows(os.path.join(repo, "release", "extended-test-v2", "extended_test_v2", t, "test.jsonl")):
            add(ext, r)
    return {"train_r0": r0, "train_r1": r1, "benchson_test": btest, "extended_test_v2": ext}


def load_jsb_test(repo=REPO):
    import pyarrow.parquet as pq
    out = []
    for sub in SUBSETS:
        t = pq.read_table(os.path.join(repo, JSB_DIR, sub, "test-00000-of-00001.parquet")).to_pylist()
        for doc_id, r in enumerate(t):
            ch, sh = hashes(r["json_schema"])
            out.append({"subset": sub, "unique_id": r["unique_id"], "doc_id": doc_id, "content_hash": ch, "structure_hash": sh,
                        "schema_text_sha256": hashlib.sha256(r["json_schema"].encode("utf-8")).hexdigest()})
    return out


def classify(examples, corpora, demo_content, demo_exclusion=True, group_level=True, global_dedup=True):
    """Return (manifest rows, populations). The `demo_exclusion/group_level/global_dedup` switches exist only so the reconciliation can show
    how earlier rough counts differ; the frozen manifest uses the defaults."""
    tr, bt, ex = corpora["train_r1"], corpora["benchson_test"], corpora["extended_test_v2"]
    t0 = corpora["train_r0"]
    rows = []
    for e in examples:
        key = (e["subset"], e["unique_id"])
        r = dict(e)
        r["example_key"] = f"jsb::{e['subset']}::{e['unique_id']}"
        r["flags"] = {
            "train_r1_id": key in tr["ids"], "train_r1_content": e["content_hash"] in tr["contents"], "train_r1_structure": e["structure_hash"] in tr["structures"],
            "train_r0_id": key in t0["ids"], "train_r0_content": e["content_hash"] in t0["contents"], "train_r0_structure": e["structure_hash"] in t0["structures"],
            "demonstration_content": e["content_hash"] in demo_content,
            "prior_eval_id": key in bt["ids"] or key in ex["ids"], "prior_eval_content": e["content_hash"] in bt["contents"] or e["content_hash"] in ex["contents"],
            "prior_eval_structure": e["structure_hash"] in bt["structures"] or e["structure_hash"] in ex["structures"],
        }
        rows.append(r)
    gkey = (lambda r: r["content_hash"]) if global_dedup else (lambda r: (r["subset"], r["content_hash"]))
    groups = collections.OrderedDict()
    for r in rows:
        groups.setdefault(gkey(r), []).append(r)
    train_f = ("train_r1_id", "train_r1_content", "train_r1_structure")
    reuse_f = ("prior_eval_id", "prior_eval_content", "prior_eval_structure")
    for members in groups.values():
        for r in members:
            r["dup_of"] = None if r is members[0] else members[0]["example_key"]
            r["group_size"] = len(members)
        # per-example criteria
        for r in members:
            f = r["flags"]
            r["_train"] = any(f[k] for k in train_f)
            r["_demo"] = demo_exclusion and f["demonstration_content"]
            r["_reuse"] = any(f[k] for k in reuse_f)
        if group_level:
            gt, gd, gr = any(r["_train"] for r in members), any(r["_demo"] for r in members), any(r["_reuse"] for r in members)
        for r in members:
            r["_gtrain"], r["_gdemo"], r["_greuse"] = (gt, gd, gr) if group_level else (r["_train"], r["_demo"], r["_reuse"])
    for r in rows:
        reasons = []
        f = r["flags"]
        for k in train_f:
            if f[k]:
                reasons.append(k)
        if r["_gtrain"] and not r["_train"]:
            reasons.append("train_exposure_of_canonical_duplicate")
        if f["demonstration_content"]:
            reasons.append("demonstration_schema")
        elif r["_gdemo"]:
            reasons.append("canonical_duplicate_of_demonstration")
        if r["dup_of"]:
            reasons.append("duplicate_content_of:" + r["dup_of"])
        clean = not (r["_gtrain"] or r["_gdemo"]) and r["dup_of"] is None
        strict_reasons = [k for k in reuse_f if f[k]] + (["prior_eval_exposure_of_canonical_duplicate"] if r["_greuse"] and not r["_reuse"] else [])
        r["populations"] = {"official": True, "training_clean": clean, "strict_unseen": clean and not r["_greuse"]}
        r["exclusion_reasons"] = {"training_clean": [] if clean else reasons,
                                  "strict_unseen": [] if r["populations"]["strict_unseen"] else (reasons if not clean else strict_reasons)}
        r["demonstration_leak_in_prompt"] = bool(f["demonstration_content"] and r["subset"] == "Github_easy")
        for k in ("_train", "_demo", "_reuse", "_gtrain", "_gdemo", "_greuse"):
            del r[k]
    return rows


def summarize(rows):
    out = {"populations": {}, "by_subset": {}, "waterfall": {}}
    for p in POPULATIONS:
        out["populations"][p] = sum(r["populations"][p] for r in rows)
        out["by_subset"][p] = {s: sum(1 for r in rows if r["subset"] == s and r["populations"][p]) for s in SUBSETS}
    reasons = collections.Counter()
    for r in rows:
        for pop in ("training_clean", "strict_unseen"):
            for x in r["exclusion_reasons"][pop]:
                reasons[(pop, x.split(":")[0])] += 1
    out["reason_counts_overlapping"] = {f"{p}/{k}": v for (p, k), v in sorted(reasons.items())}
    # sequential waterfall (each example counted once, at its first cause)
    wf = collections.OrderedDict((k, 0) for k in ("train_exposure", "demonstration", "duplicate_content", "prior_evaluation_reuse", "strict_unseen_kept"))
    for r in rows:
        rs = r["exclusion_reasons"]["training_clean"]
        if any(x.startswith("train_") for x in rs):
            wf["train_exposure"] += 1
        elif any("demonstration" in x for x in rs):
            wf["demonstration"] += 1
        elif rs:
            wf["duplicate_content"] += 1
        elif not r["populations"]["strict_unseen"]:
            wf["prior_evaluation_reuse"] += 1
        else:
            wf["strict_unseen_kept"] += 1
    out["waterfall"] = wf
    return out


def reconcile(examples, corpora, demo_content):
    """Counts of the strict population under each variant, so the earlier 907/908 figures are explained rather than assumed."""
    res = {}
    for name, kw in (("frozen: demo excluded, group-level, global dedup", {}),
                     ("no demonstration exclusion", {"demo_exclusion": False}),
                     ("per-example (no group-level exclusion)", {"group_level": False}),
                     ("per-subset dedup (not global)", {"global_dedup": False}),
                     ("no demo exclusion, per-example, per-subset dedup (earlier rough script)", {"demo_exclusion": False, "group_level": False, "global_dedup": False})):
        rows = classify(examples, corpora, demo_content, **kw)
        res[name] = {p: sum(r["populations"][p] for r in rows) for p in POPULATIONS[1:]}
    return res


def build(out_dir, repo=REPO):
    if os.path.exists(out_dir):
        raise SystemExit(f"refusing to overwrite {out_dir}")
    check_upstream()
    demos = load_demos()
    demo_content = {hashes(d["json_schema"])[0] for d in demos}
    examples = load_jsb_test(repo)
    corpora = load_corpora(repo)
    rows = classify(examples, corpora, demo_content)
    assert len(rows) == 1531
    summary = summarize(rows)
    inputs = {"jsb_dataset_revision": JSB_REVISION,
              "jsb_test_parquet_sha256": {s: sha256_file(os.path.join(repo, JSB_DIR, s, "test-00000-of-00001.parquet")) for s in SUBSETS},
              "jsb_sha_file_sha256": sha256_file(os.path.join(repo, JSB_SHA_FILE)),
              "lm_eval_upstream_files_sha256": UPSTREAM_SHA256,
              "corpora": {k: {"rows": v["rows"], "ids": len(v["ids"]), "contents": len(v["contents"]), "structures": len(v["structures"])} for k, v in corpora.items()},
              "demonstration_content_hashes": sorted(demo_content)}
    demo_rows = [r["example_key"] for r in rows if r["flags"]["demonstration_content"]]
    os.makedirs(out_dir)
    mpath = os.path.join(out_dir, "manifest.jsonl")
    with open(mpath, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
    pop = {"format": "jsb-populations-v1", "official_count": len(rows), "counts": summary["populations"], "by_subset": summary["by_subset"],
           "waterfall_first_cause": summary["waterfall"], "reason_counts_overlapping": summary["reason_counts_overlapping"],
           "reconciliation": reconcile(examples, corpora, demo_content), "demonstration_test_examples": demo_rows,
           "manifest_sha256": sha256_file(mpath), "inputs": inputs,
           "population_ids": {p: [r["example_key"] for r in rows if r["populations"][p]] for p in POPULATIONS[1:]},
           "caveat": "Pretraining contamination of the base model is unknown and not addressed by these exclusions."}
    with open(os.path.join(out_dir, "populations.json"), "w", encoding="utf-8") as f:
        json.dump(pop, f, indent=1, sort_keys=True)
    with open(os.path.join(out_dir, "SHA256SUMS.txt"), "w") as f:
        for n in ("manifest.jsonl", "populations.json"):
            f.write(f"{sha256_file(os.path.join(out_dir, n))}  {n}\n")
    return pop


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "jsb_eval", "frozen"))
    a = ap.parse_args(argv)
    pop = build(a.out)
    print(json.dumps({k: pop[k] for k in ("counts", "by_subset", "waterfall_first_cause", "reconciliation", "demonstration_test_examples")}, indent=1))


if __name__ == "__main__":
    main()
