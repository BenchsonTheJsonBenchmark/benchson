"""Runs (or dry-runs) the generation of the NEW rows of the Benchson V2 extended test set.

DEFAULT IS A DRY RUN: everything is verified (frozen files, checksums, candidate hashes, config, environment variable
NAMES) and the plan is printed, but no provider is created and no model is called. A real run needs `--execute`.

    python3 src/run_test_extension.py --config configs/test_extension_v2.json                       # dry run
    python3 src/run_test_extension.py --config ... --execute --env-file .env --max-llm-calls N --record-calls FILE   # paid run

The context window of each role (generator, validator) comes from the config block "context" and is enforced on every
call; there is no global --context-guard value.

Resume = run the same command again with the same --run-dir: finished candidates are never sent again.
"""
import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from config_utils import expand_env, load_env_file
from data_generation import extension_plan as plan
from data_generation.benchmark_builder import BenchmarkBuilder
from data_generation.extension_run import ExtensionRun, RunError
from data_generation.published import sha256_file
from llm.llm_provider import LLMProvider


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def verify_frozen(frozen):
    sums = os.path.join(frozen, "FROZEN_SHA256SUMS.txt")
    bad = []
    with open(sums, "r", encoding="utf-8") as f:
        for line in f:
            digest, name = line.split(None, 1)
            if sha256_file(os.path.join(frozen, name.strip())) != digest:
                bad.append(name.strip())
    if bad:
        raise SystemExit(f"frozen files differ from FROZEN_SHA256SUMS.txt: {bad}")
    return sha256_file(sums)


def load_inputs(cfg, root):
    frozen = os.path.join(root, cfg["frozen_dir"])
    verify_frozen(frozen)
    manifest = json.load(open(os.path.join(frozen, "generation_candidates.json"), encoding="utf-8"))
    schemas = {r["candidate_id"]: r["schema"] for r in read_jsonl(os.path.join(frozen, manifest["candidate_schemas_file"]["name"]))}
    retained_doc = json.load(open(os.path.join(frozen, "retained_originals.json"), encoding="utf-8"))
    release = os.path.join(root, cfg["release_dir"])
    retained = {}
    for family in plan.FAMILIES:
        rows = read_jsonl(os.path.join(release, family, "test.jsonl"))
        retained[family] = [rows[e["line"]] for e in retained_doc["retained"][family]]
    return frozen, manifest, schemas, retained_doc, retained


def git(root, *args):
    try:
        return subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, timeout=20).stdout.strip() or None
    except Exception:
        return None


def env_names(value, found=None):
    import re
    found = set() if found is None else found
    if isinstance(value, str):
        found.update(m.group(1) for m in re.finditer(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-[^}]*)?\}", value) if ":-" not in m.group(0))
    elif isinstance(value, dict):
        for v in value.values():
            env_names(v, found)
    elif isinstance(value, list):
        for v in value:
            env_names(v, found)
    return found


def unwrap(provider):
    """The provider underneath any recording / guard wrappers."""
    while True:
        inner = getattr(provider, "inner", None) or getattr(provider, "wrapped", None)
        if inner is None or inner is provider:
            return provider
        provider = inner


def build_providers(config, run_dir, args):
    """Builds generator and validator (separate providers, separate context windows), each wrapped as
    provider -> recorder (shared call budget) -> context guard. Returns (llm, validator, {role: bare provider})."""
    from llm.context_guard import ContextGuardProvider
    from llm.recording_provider import CallBudget, RecordingProvider
    from llm.token_estimate import ConservativeTokenCounter
    context = config.get("context") or {}
    roles = {"generator": "llm_provider", "validator": "validator_provider"}
    budget = CallBudget(args.max_llm_calls)
    log = args.record_calls or os.devnull
    bare, wrapped = {}, {}
    for role, key in roles.items():
        if key not in config:
            continue
        spec = dict(config[key])
        params = dict(spec.get("params") or {})
        if spec.get("module", "").endswith(("watsonx_chat_provider", "openai_usage_provider")):
            params.setdefault("usage_log", os.path.join(run_dir, f"usage_{role}.jsonl"))
        spec["params"] = params
        provider = LLMProvider.from_config(spec)
        bare[role] = provider
        provider = RecordingProvider(provider, log, "builder" if role == "generator" else "validator", budget)
        window = context.get(role)
        if window is None:
            raise SystemExit(f"config block context.{role} is required (max_model_len and counter): refusing to run without a guard")
        max_tokens = (params.get("model_params") or {}).get("max_tokens")
        counter = bare[role] if window.get("counter") == "provider" else ConservativeTokenCounter(
            window.get("ascii_bytes_per_token", 2.0))
        wrapped[role] = ContextGuardProvider(provider, counter, int(window["max_model_len"]), max_tokens)
    return wrapped["generator"], wrapped.get("validator"), bare


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--repo-root", default=os.getcwd())
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--execute", action="store_true", help="make real model calls (paid); without it nothing is sent")
    ap.add_argument("--max-llm-calls", type=int, default=None, help="hard cap on model calls (builder + validator)")
    ap.add_argument("--record-calls", default=None, help="JSONL log of every call (prompts and raw answers)")
    ap.add_argument("--stop-after-candidates", type=int, default=None, help="stop after N new candidate attempts (smoke / staged run)")
    ap.add_argument("--retry-interrupted", action="store_true", help="re-send candidates whose attempt was interrupted (default: never)")
    args = ap.parse_args(argv)

    root = os.path.abspath(args.repo_root)
    raw_bytes = open(args.config, "rb").read()
    raw = json.loads(raw_bytes.decode("utf-8"))
    cfg_sha = hashlib.sha256(raw_bytes).hexdigest()
    if args.env_file:
        load_env_file(args.env_file)
    frozen, manifest, schemas, retained_doc, retained = load_inputs(raw, root)
    run_dir = os.path.abspath(args.run_dir or os.path.join(root, raw["run_dir"]))

    needed_env = sorted(env_names({k: raw[k] for k in ("llm_provider", "validator_provider") if k in raw}))
    missing_env = [n for n in needed_env if not os.environ.get(n)]
    table = retained_doc["quota_table"]
    plan_view = {t: {f: table[f][t]["new_needed"] for f in plan.FAMILIES} for t in plan.TIER_ORDER}
    long_view = {t: {f: table[f][t].get("new_long_needed", 0) for f in plan.FAMILIES} for t in plan.TIER_ORDER}
    info = {"mode": "EXECUTE" if args.execute else "DRY RUN (no model is called)", "config_sha256": cfg_sha,
            "frozen_dir": frozen, "run_dir": run_dir, "candidates": manifest["counts_by_tier_role"],
            "new_rows_needed": plan_view, "of_which_long_new_rows": long_view, "context_windows": raw.get("context"),
            "candidates_by_tier_stratum": manifest.get("counts_by_tier_stratum"), "total_new_needed": sum(sum(v.values()) for v in plan_view.values()),
            "environment_variables_required": needed_env, "environment_variables_missing": missing_env,
            "expected_models": raw.get("expected_models"), "existing_run": os.path.isdir(run_dir) and os.path.isfile(os.path.join(run_dir, "ledger.jsonl"))}
    print(json.dumps(info, indent=1, sort_keys=True))
    if not args.execute:
        return 0
    if missing_env:
        raise SystemExit(f"missing environment variables: {missing_env}")

    if args.max_llm_calls is None:
        raise SystemExit("--max-llm-calls is required with --execute: a paid run always has a hard cap on model calls")
    config = expand_env(raw)
    os.makedirs(run_dir, exist_ok=True)
    llm, validator, raw_providers = build_providers(config, run_dir, args)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))   # same graceful stop as Ctrl-C

    builder = BenchmarkBuilder({"sources": [], "seed": config.get("seed", 0), "max_retries": config.get("max_retries", 3),
                                "counts": {"test": {"create": 0, "fix": 0, "modify": 0}},
                                "validation": config["validation"], "generation": config["generation"],
                                "output_root": os.path.join(run_dir, "_builder_unused")})
    gates = builder.gates_by_split["test"]
    meta = {"jsb_dataset": manifest.get("jsb_dataset"), "jsb_revision": manifest.get("jsb_revision"), "config_sha256": cfg_sha,
            "manifest_sha256": sha256_file(os.path.join(frozen, "generation_candidates.json")),
            "code_commit": git(root, "rev-parse", "HEAD")}
    run = ExtensionRun(run_dir, manifest, schemas, retained, builder, llm, gates, validator=validator, provenance=meta,
                       concurrency=config.get("concurrency", 1), seed=config.get("seed", 0),
                       retry_interrupted=args.retry_interrupted,
                       max_fallback_per_family_tier=config.get("max_fallback_per_family_tier", plan.DEFAULT_MAX_FALLBACK_PER_FAMILY_TIER),
                       stop_after_candidates=args.stop_after_candidates,
                       long_target=retained_doc.get("long_target_per_family_tier"),
                       target=retained_doc.get("target_per_family"),
                       total_per_family=retained_doc.get("total_per_family", plan.TOTAL_PER_FAMILY))
    state_path = os.path.join(run_dir, "run_state.json")
    state = {"config_sha256": cfg_sha, "manifest_sha256": meta["manifest_sha256"], "code_commit": meta["code_commit"]}
    if os.path.isfile(state_path):
        old = json.load(open(state_path, encoding="utf-8"))
        if old.get("config_sha256") != cfg_sha or old.get("manifest_sha256") != meta["manifest_sha256"]:
            raise SystemExit("run_state.json belongs to a different config or frozen manifest: refusing to resume")
    else:
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
    try:
        summary = run.run()
    except RunError as e:
        raise SystemExit(str(e))
    with open(os.path.join(run_dir, "provider_stats.json"), "w", encoding="utf-8") as f:
        json.dump({role: getattr(p, "stats", None) for role, p in raw_providers.items()}, f, indent=1, sort_keys=True)
    print(json.dumps({k: summary[k] for k in ("status", "per_family_total", "deviations_from_approved_target", "llm_calls",
                                              "long_coverage")}, indent=1))
    return 0 if summary["status"] == "complete" else 2


if __name__ == "__main__":
    sys.exit(main())
