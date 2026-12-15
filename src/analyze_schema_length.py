"""Offline schema-length analysis for the Benchson V2 extended test set (no model, no network).

Reports, per tier: the size distribution of the 450 historical test rows, how many retained originals exceed
a byte limit, and how many schemas above the limit survive every contamination exclusion (split by official JSB test
membership). Sizes are canonical compact UTF-8 bytes (`anchor.schema_size_bytes`). Token figures are PROXIES
(bytes / BYTES_PER_TOKEN) because no tokenizer is available offline; the real limit is enforced at run time.

    python3 src/analyze_schema_length.py --source-root <r1 inputs dir>
"""
import argparse
import json
import os
import statistics
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import build_extension_manifests as bem
from data_generation import extension_plan as plan
from data_generation import extension_pool as pool
from data_generation.anchor import schema_size_bytes, structure_hash
from data_generation.published import schema_hash

BUCKETS = (10240, 20480, 40960, 81920)
BYTES_PER_TOKEN = 3.0            # proxy for dense JSON; a conservative upper bound would be 2.0


def bucket(size):
    for i, edge in enumerate(BUCKETS):
        if size <= edge:
            return f"<= {edge // 1024}K" if i else f"<= {edge // 1024}K"
    return f"> {BUCKETS[-1] // 1024}K"


def quantiles(values):
    if not values:
        return {}
    values = sorted(values)
    pick = lambda q: values[min(len(values) - 1, int(q * len(values)))]
    return {"n": len(values), "p50": pick(0.5), "p90": pick(0.9), "max": values[-1]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", default=os.getcwd())
    ap.add_argument("--jsb-dir", default="outputs/jsb_full_5bd0f46")
    ap.add_argument("--release-dir", default="release/scale-only-7k")
    ap.add_argument("--source-root", required=True)
    ap.add_argument("--limit", type=int, default=pool.DEFAULT_MAX_SCHEMA_BYTES)
    ap.add_argument("--out", default="outputs/extended_test_v2/analysis/schema_length_report.json")
    args = ap.parse_args()
    root = os.path.abspath(args.repo_root)
    release = os.path.join(root, args.release_dir)

    excl_h, excl_s, _ = bem.known_exclusions(root, release)
    tv_h, tv_s, _ = bem.r01_train_val(os.path.abspath(args.source_root), root)
    originals = {f: bem.read_jsonl(os.path.join(release, f, "test.jsonl")) for f in plan.FAMILIES}
    split = plan.retained_split(originals, tv_h, tv_s, schema_hash, structure_hash)

    def row_info(row):
        s = bem.as_schema(row["schema"])
        return {"tier": plan.tier_of_row(row), "size": schema_size_bytes(s), "indent2": len(json.dumps(s, indent=2, ensure_ascii=False).encode()),
                "reference_chars": len(row.get("reference_json") or "")}

    report = {"limit_bytes": args.limit, "bytes_per_token_proxy": BYTES_PER_TOKEN}
    orig_by_tier, orig_ret_by_tier = defaultdict(list), defaultdict(list)
    for f in plan.FAMILIES:
        for row in originals[f]:
            orig_by_tier[(f, plan.tier_of_row(row))].append(row_info(row))
        for _, row, _ in split["retained"][f]:
            orig_ret_by_tier[(f, plan.tier_of_row(row))].append(row_info(row))
    over = lambda infos: sum(1 for i in infos if i["size"] > args.limit)
    report["historical_450"] = {"total": sum(len(v) for v in orig_by_tier.values()),
                                "over_limit": sum(over(v) for v in orig_by_tier.values()),
                                "by_family_tier": {f"{f}|{t}": {"n": len(v), "over_limit": over(v), "size": quantiles([i["size"] for i in v])}
                                                   for (f, t), v in sorted(orig_by_tier.items())}}
    report["retained_436"] = {"total": sum(len(v) for v in orig_ret_by_tier.values()),
                              "over_limit": sum(over(v) for v in orig_ret_by_tier.values()),
                              "by_family": {f: sum(over(v) for (ff, _), v in orig_ret_by_tier.items() if ff == f) for f in plan.FAMILIES},
                              "by_tier": {t: sum(over(v) for (_, tt), v in orig_ret_by_tier.items() if tt == t) for t in plan.TIER_ORDER}}
    long_rows = [i for v in orig_by_tier.values() for i in v if i["size"] > args.limit]
    report["historical_long_rows"] = {"compact_bytes": quantiles([i["size"] for i in long_rows]),
                                      "indent2_bytes": quantiles([i["indent2"] for i in long_rows]),
                                      "reference_chars": quantiles([i["reference_chars"] for i in long_rows]),
                                      "all_reference_chars": quantiles([i["reference_chars"] for v in orig_by_tier.values() for i in v])}

    rows = list(bem.jsb_rows(os.path.join(root, args.jsb_dir))) + list(bem.local_rows(root))
    by_class, stats, _ = pool.classify(rows, excl_h, excl_s, max_bytes=10 ** 12)     # no size filter: contamination only
    classes = pool.finalize_classes(by_class)
    elig = defaultdict(lambda: Counter())
    sizes = defaultdict(list)
    for c in classes:
        size = c["representative"]["size_bytes"]
        usable = not c["official_jsb_test"]
        key = "eligible" if usable else "official_test_external"
        elig[c["tier"]][(key, bucket(size))] += 1
        if usable:
            sizes[c["tier"]].append(size)
    report["eligible_classes_after_exclusions"] = {
        t: {"by_bucket": {f"{k}|{b}": n for (k, b), n in sorted(elig[t].items())},
            "eligible_total": sum(n for (k, _), n in elig[t].items() if k == "eligible"),
            "eligible_over_limit": sum(1 for s in sizes[t] if s > args.limit), "eligible_size": quantiles(sizes[t])}
        for t in plan.TIER_ORDER}
    report["prompt_token_proxy"] = {"formula": "indent2_bytes / BYTES_PER_TOKEN + template allowance",
                                    "eligible_max_compact_bytes": max((s for v in sizes.values() for s in v), default=0)}
    os.makedirs(os.path.dirname(os.path.join(root, args.out)), exist_ok=True)
    with open(os.path.join(root, args.out), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, sort_keys=True)
    print(json.dumps({k: report[k] for k in ("historical_450", "retained_436", "historical_long_rows")}, indent=1, sort_keys=True)[:6000])
    print(json.dumps(report["eligible_classes_after_exclusions"], indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
