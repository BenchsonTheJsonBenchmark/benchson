"""Checks, WITHOUT credentials, that the models named in the extension config exist on a watsonx.ai region and that the
configured context windows and output budgets fit the limits that the service itself reports.

The endpoint `GET <region>/ml/v1/foundation_model_specs` is public metadata: no API key is sent and nothing is billed.

    python3 src/check_watsonx_models.py --config configs/test_extension_v2.json
    python3 src/check_watsonx_models.py --list | grep -i -E "gpt-oss|qwen|maverick|mistral"

`--ping` is the ONLY option that sends a credentialed request: one tiny chat call (max_tokens 5) per model through the
real provider, to prove that the key, project and model access work. It is a paid call (a few tokens each), so it is
never part of the default run and needs your approval.
"""
import argparse
import json
import os
import re
import sys
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from config_utils import expand_env, load_env_file

SPECS_PATH = "/ml/v1/foundation_model_specs?version=2024-03-14&limit=200"


def fetch_specs(base_url, timeout=30):
    url = base_url.rstrip("/") + SPECS_PATH
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/json"}), timeout=timeout) as r:
        return {m["model_id"]: m for m in json.loads(r.read().decode("utf-8")).get("resources", [])}


def expand_loose(value, validator_model=None):
    """Like config_utils.expand_env, but a missing variable becomes '<unset:NAME>' (metadata checks need no credentials)."""
    if isinstance(value, str):
        def fill(m):
            name = m.group(1)
            if name == "EXT_VALIDATOR_MODEL_ID" and validator_model:
                return validator_model
            return os.environ.get(name) or (m.group(2) if m.group(2) is not None else f"<unset:{name}>")
        return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}", fill, value)
    if isinstance(value, dict):
        return {k: expand_loose(v, validator_model) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_loose(v, validator_model) for v in value]
    return value


def describe(spec):
    limits = spec.get("model_limits") or {}
    lifecycle = [x.get("id") for x in spec.get("lifecycle", [])]
    return {"model_id": spec["model_id"], "provider": spec.get("provider"), "max_sequence_length": limits.get("max_sequence_length"),
            "max_output_tokens": limits.get("max_output_tokens"), "lifecycle": lifecycle,
            "functions": sorted(f["id"] for f in spec.get("functions", [])),
            "input_tier": spec.get("input_tier"), "output_tier": spec.get("output_tier")}


def check_config(cfg, specs):
    problems, report = [], {}
    roles = {"generator": "llm_provider", "validator": "validator_provider"}
    for role, key in roles.items():
        params = (cfg.get(key) or {}).get("params") or {}
        model = params.get("model")
        window = (cfg.get("context") or {}).get(role) or {}
        entry = {"model": model, "configured_max_model_len": window.get("max_model_len"),
                 "configured_max_tokens": (params.get("model_params") or {}).get("max_tokens")}
        spec = specs.get(model)
        if spec is None:
            problems.append(f"{role}: model {model!r} is not offered by this region")
            entry["listed"] = False
        else:
            d = describe(spec)
            entry.update(listed=True, **{k: d[k] for k in ("max_sequence_length", "max_output_tokens", "lifecycle", "functions")})
            if "withdrawn" in d["lifecycle"] or "constricted" in d["lifecycle"]:
                problems.append(f"{role}: model {model!r} lifecycle {d['lifecycle']}")
            if "text_chat" not in d["functions"]:
                problems.append(f"{role}: model {model!r} does not list the text_chat function")
            if d["max_sequence_length"] and window.get("max_model_len", 0) > d["max_sequence_length"]:
                problems.append(f"{role}: configured max_model_len {window['max_model_len']} exceeds the service limit {d['max_sequence_length']}")
            if d["max_output_tokens"] and entry["configured_max_tokens"] and entry["configured_max_tokens"] > d["max_output_tokens"]:
                problems.append(f"{role}: configured max_tokens {entry['configured_max_tokens']} exceeds the service output limit {d['max_output_tokens']}")
        report[role] = entry
    return report, problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--env-file")
    ap.add_argument("--url", default=None, help="watsonx.ai region URL (default: WATSONX_URL or us-south)")
    ap.add_argument("--list", action="store_true", help="print every chat-capable model id with its limits")
    ap.add_argument("--validator-model", default=None, help="value to use for EXT_VALIDATOR_MODEL_ID in this check")
    ap.add_argument("--ping", action="store_true", help="PAID: one tiny credentialed chat call per configured model")
    args = ap.parse_args(argv)
    if args.env_file:
        load_env_file(args.env_file)
    base = args.url or os.environ.get("WATSONX_URL") or "https://us-south.ml.cloud.ibm.com/"
    specs = fetch_specs(base)
    if args.list:
        for mid in sorted(specs):
            if any(f["id"] == "text_chat" for f in specs[mid].get("functions", [])):
                d = describe(specs[mid])
                print(f"{mid}\tctx={d['max_sequence_length']}\tout={d['max_output_tokens']}\t{','.join(d['lifecycle'])}")
        return 0
    if not args.config:
        ap.error("--config or --list is required")
    with open(args.config, "r", encoding="utf-8") as f:
        raw = json.load(f)
    cfg = expand_env(raw) if args.ping else expand_loose(raw, args.validator_model)
    report, problems = check_config(cfg, specs)
    print(json.dumps({"region_url": base, "models": report, "problems": problems}, indent=1, sort_keys=True))
    if args.ping and not problems:
        from llm.llm_provider import LLMProvider
        for role, key in (("generator", "llm_provider"), ("validator", "validator_provider")):
            spec = dict(cfg[key])
            spec["params"] = {**spec["params"], "model_params": {"max_tokens": 5, "temperature": 0.0}, "max_attempts": 1}
            answer, _ = LLMProvider.from_config(spec).generate([{"role": "user", "content": "Reply with the word ok."}])
            print(f"{role}: credentialed call succeeded ({len(answer)} characters returned)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
