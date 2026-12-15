"""Offline context-window analysis of the frozen extension candidates (no model, no network).

    python3 src/analyze_extension_context.py --config configs/test_extension_v2_bgu_vllm.json

Writes outputs/extended_test_v2/analysis/context_requirements.json (never overwrites an existing file).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from data_generation.extension_context import build_probe_builder, capture_prompts, prompt_size, summarize
from llm.token_estimate import ConservativeTokenCounter
from run_test_extension import load_inputs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--repo-root", default=os.getcwd())
    ap.add_argument("--windows", type=int, nargs="+", default=[32768, 49152, 65536])
    ap.add_argument("--generator-max-tokens", type=int, nargs="+", default=[8192, 12288, 16384])
    ap.add_argument("--validator-max-tokens", type=int, nargs="+", default=[2048, 4096, 8192])
    ap.add_argument("--repair-allowance-tokens", type=int, default=6000,
                    help="extra prompt tokens for a repair request that carries the previous invalid answer (assumption)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--overwrite", action="store_true", help="rewrite an existing report in place (regenerable analysis output only)")
    args = ap.parse_args(argv)
    root = os.path.abspath(args.repo_root)
    cfg = json.load(open(args.config, encoding="utf-8"))
    _, manifest, schemas, _, _ = load_inputs(cfg, root)
    builder = build_probe_builder(cfg)
    gates = builder.gates_by_split["test"]
    counter = ConservativeTokenCounter(2.0)
    rows = []
    for cand in manifest["candidates"]:
        sink, error = capture_prompts(builder, schemas[cand["candidate_id"]], gates)
        peak = {"generator": 0, "validator": 0}
        for item in sink:
            peak[item["role"]] = max(peak[item["role"]], prompt_size(item["messages"], counter)["tokens_upper_bound"])
        rows.append({"candidate_id": cand["candidate_id"], "tier": cand["tier"], "stratum": cand.get("stratum", "short"),
                     "size_bytes": cand["size_bytes"], "generator_tokens": peak["generator"], "validator_tokens": peak["validator"], "probe_error": error})
    rows.sort(key=lambda r: -max(r["generator_tokens"], r["validator_tokens"]))
    report = {"kind": "context_requirements/1", "token_counts": "upper bound (2 ASCII bytes per token); exact counts need the served tokenizer",
              "candidates": len(rows), "long_candidates": sum(1 for r in rows if r["stratum"] == "long"),
              "repair_allowance_tokens": args.repair_allowance_tokens,
              "probe_errors": sum(1 for r in rows if r["probe_error"]),
              "summary": summarize(rows, args.windows, {"generator": args.generator_max_tokens, "validator": args.validator_max_tokens},
                                   args.repair_allowance_tokens),
              "longest_candidates": rows[:12]}
    out = args.out or os.path.join(root, "outputs/extended_test_v2/analysis/context_requirements.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out) and not args.overwrite:
        raise SystemExit(f"{out} exists; not overwritten")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, sort_keys=True)
    print(json.dumps(report["summary"], indent=1))
    print("longest:", json.dumps(rows[:5]))
    print("written:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
