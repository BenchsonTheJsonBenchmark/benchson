"""Technical smoke test of the two local vLLM servers for the extension generation (NOT a dataset build).

Run inside the dual-server Slurm job after both servers answer:

    python src/smoke_extension_servers.py --config configs/test_extension_v2_bgu_vllm.json \\
        --report logs/extv2-smoke-<run>.json --run-dir <separate smoke run dir> [--candidates 6]

Reads EXT_GENERATOR_BASE_URL/MODEL_ID/API_KEY and the validator equivalents from the environment. Checks, in order:
  models        both servers list their served model with the configured max_model_len
  tokenize      both /tokenize endpoints count a chat prompt
  json          each model returns valid JSON for a small request; usage, finish_reason and reasoning are recorded
  no_leak       neither answer contains reasoning/harmony markers in `content` (the validator must not think)
  round_trip    the validator extracts the right fields from a description
  long_fit      the longest REAL frozen-candidate prompts fit window - max_tokens by the servers' own tokenizers,
                and each server accepts the longest one
  runner        the real run_test_extension.py executes a few candidates against both endpoints (separate run dir)
Never uses a network other than the two loopback servers. The exit code is 0 only when every check passed.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

LEAK_MARKERS = ("<|channel|>", "<|start|>", "<|message|>", "<think>", "</think>", "<|end|>")
SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}},
          "required": ["name", "age", "city"], "additionalProperties": False}
DESCRIPTION = "Anna Cohen is 29 years old and lives in Haifa."


class Server:
    def __init__(self, role, base_url, model, key, window, max_tokens, extra_body=None):
        self.role, self.model, self.key, self.window, self.max_tokens = role, model, key, window, max_tokens
        self.extra_body = extra_body or {}
        self.v1 = base_url.rstrip("/")
        self.root = self.v1[:-3] if self.v1.endswith("/v1") else self.v1

    def call(self, path, body=None, timeout=900):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.root + path, data=data, method="POST" if body is not None else "GET",
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # loopback only: never through a proxy
        with opener.open(req, timeout=timeout) as r:
            return json.loads(r.read().decode())

    def chat(self, messages, max_tokens=None, temperature=0.0):
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens or self.max_tokens, "temperature": temperature}
        body.update(self.extra_body)
        started = time.time()
        out = self.call("/v1/chat/completions", body)
        choice = out["choices"][0]
        message = choice["message"]
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        return {"content": message.get("content") or "", "reasoning_chars": len(reasoning), "finish_reason": choice.get("finish_reason"),
                "usage": out.get("usage"), "seconds": round(time.time() - started, 2)}

    def tokenize(self, messages):
        out = self.call("/tokenize", {"model": self.model, "messages": messages, "add_generation_prompt": True}, timeout=120)
        return out["count"], out.get("max_model_len")


class Report:
    def __init__(self):
        self.checks, self.ok = {}, True

    def record(self, name, passed, **detail):
        self.checks[name] = {"passed": bool(passed), **detail}
        self.ok = self.ok and bool(passed)
        print(f"[{'PASS' if passed else 'FAIL'}] {name} {json.dumps(detail, default=str)[:400]}", flush=True)


def check_models(rep, servers):
    for s in servers:
        try:
            data = s.call("/v1/models")["data"]
            entry = next((m for m in data if m["id"] == s.model), None)
            rep.record(f"models:{s.role}", entry is not None and entry.get("max_model_len") == s.window,
                       served=[m["id"] for m in data], max_model_len=entry and entry.get("max_model_len"), expected_window=s.window)
        except Exception as e:
            rep.record(f"models:{s.role}", False, error=f"{type(e).__name__}: {e}")


def check_tokenize(rep, servers):
    for s in servers:
        try:
            count, window = s.tokenize([{"role": "user", "content": "Say hello."}])
            rep.record(f"tokenize:{s.role}", count > 0 and window == s.window, tokens=count, max_model_len=window)
        except Exception as e:
            rep.record(f"tokenize:{s.role}", False, error=f"{type(e).__name__}: {e}")


def parse_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.index("{"):] if "{" in text else text
    return json.loads(text)


def check_json_and_leaks(rep, servers):
    prompt = [{"role": "user", "content": "Return ONLY a JSON object that is valid for this JSON Schema, with realistic values and no "
                                          "other text:\n" + json.dumps(SCHEMA, indent=2)}]
    for s in servers:
        try:
            r = s.chat(prompt, max_tokens=min(s.max_tokens, 2048), temperature=0.0)
            try:
                obj = parse_json(r["content"])
                valid = isinstance(obj, dict) and set(obj) == set(SCHEMA["properties"]) and isinstance(obj["age"], int)
            except Exception:
                obj, valid = None, False
            rep.record(f"json:{s.role}", valid and r["finish_reason"] == "stop", finish_reason=r["finish_reason"], usage=r["usage"],
                       reasoning_chars=r["reasoning_chars"], seconds=r["seconds"], content_head=r["content"][:120])
            leaked = [m for m in LEAK_MARKERS if m in r["content"]]
            thinking_ok = s.role != "validator" or r["reasoning_chars"] == 0
            rep.record(f"no_leak:{s.role}", not leaked and thinking_ok, leaked=leaked, reasoning_chars=r["reasoning_chars"])
        except Exception as e:
            rep.record(f"json:{s.role}", False, error=f"{type(e).__name__}: {e}")


def check_round_trip(rep, validator):
    prompt = [{"role": "user", "content": "Extract the data from the text as a JSON object matching this JSON Schema. Return ONLY the JSON.\n"
                                           f"Schema:\n{json.dumps(SCHEMA, indent=2)}\nText: {DESCRIPTION}"}]
    try:
        r = validator.chat(prompt, max_tokens=min(validator.max_tokens, 1024))
        obj = parse_json(r["content"])
        rep.record("round_trip", obj == {"name": "Anna Cohen", "age": 29, "city": "Haifa"}, got=obj, finish_reason=r["finish_reason"])
    except Exception as e:
        rep.record("round_trip", False, error=f"{type(e).__name__}: {e}")


def longest_real_prompts(config_path, repo_root, top):
    """The largest generator-role and validator-role request of the K biggest frozen candidates (real templates)."""
    from data_generation.extension_context import build_probe_builder, capture_prompts
    from llm.token_estimate import ConservativeTokenCounter
    from run_test_extension import load_inputs
    cfg = json.load(open(config_path, encoding="utf-8"))
    _, manifest, schemas, _, _ = load_inputs(cfg, repo_root)
    builder = build_probe_builder(cfg)
    gates = builder.gates_by_split["test"]
    counter = ConservativeTokenCounter(2.0)
    best = {"generator": None, "validator": None}
    for cand in sorted(manifest["candidates"], key=lambda c: -c["size_bytes"])[:top]:
        sink, _ = capture_prompts(builder, schemas[cand["candidate_id"]], gates)
        for item in sink:
            tokens = counter.count_prompt_tokens(item["messages"])[0]
            if best[item["role"]] is None or tokens > best[item["role"]][0]:
                best[item["role"]] = (tokens, cand["candidate_id"], item["messages"])
    return best


def check_long_fit(rep, servers, config_path, repo_root, top):
    try:
        best = longest_real_prompts(config_path, repo_root, top)
    except Exception as e:
        rep.record("long_fit", False, error=f"{type(e).__name__}: {e}")
        return
    for s in servers:
        entry = best.get(s.role)
        if entry is None:
            rep.record(f"long_fit:{s.role}", s.role == "validator", note="no request of this role was built by the offline probe")
            continue
        bound, cand, messages = entry
        try:
            exact, window = s.tokenize(messages)
            fits = exact + s.max_tokens <= s.window
            detail = {"candidate": cand, "estimate_upper_bound": bound, "exact_tokens": exact, "max_tokens": s.max_tokens,
                      "window": s.window, "headroom": s.window - exact - s.max_tokens}
            if fits:
                r = s.chat(messages, max_tokens=16)   # the server must accept the longest real prompt (prefill only)
                detail["server_accepted"] = True
                detail["finish_reason"] = r["finish_reason"]
            rep.record(f"long_fit:{s.role}", fits, **detail)
        except Exception as e:
            rep.record(f"long_fit:{s.role}", False, candidate=cand, error=f"{type(e).__name__}: {e}")


def gpu_report():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip().splitlines()
    except Exception as e:
        return [f"unavailable: {type(e).__name__}"]


def usage_summary(run_dir):
    out = {}
    for role in ("generator", "validator"):
        path = os.path.join(run_dir, f"usage_{role}.jsonl")
        if not os.path.exists(path):
            continue
        rows = [json.loads(line) for line in open(path) if line.strip()]
        reasons = {}
        for r in rows:
            reasons[str(r.get("finish_reason"))] = reasons.get(str(r.get("finish_reason")), 0) + 1
        out[role] = {"calls": len(rows), "finish_reasons": reasons,
                     "max_completion_tokens": max((r.get("completion_tokens") or 0) for r in rows) if rows else 0,
                     "max_prompt_tokens": max((r.get("prompt_tokens") or 0) for r in rows) if rows else 0}
    return out


def check_runner(rep, config_path, repo_root, run_dir, candidates, max_calls):
    cmd = [sys.executable, os.path.join(HERE, "run_test_extension.py"), "--config", config_path, "--repo-root", repo_root,
           "--run-dir", run_dir, "--execute", "--max-llm-calls", str(max_calls), "--stop-after-candidates", str(candidates),
           "--record-calls", os.path.join(run_dir + "_calls.jsonl")]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    # exit 2 = quota not complete, which is expected after a handful of candidates
    rep.record("runner", proc.returncode in (0, 2), exit_code=proc.returncode, usage=usage_summary(run_dir),
               stderr_tail=proc.stderr[-500:], note="separate smoke run directory; its rows are not part of the benchmark")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--repo-root", default=os.getcwd())
    ap.add_argument("--report", required=True)
    ap.add_argument("--run-dir", required=True, help="a NEW directory for the runner step, never the persistent run directory")
    ap.add_argument("--candidates", type=int, default=6)
    ap.add_argument("--max-llm-calls", type=int, default=400)
    ap.add_argument("--long-top", type=int, default=12, help="how many of the largest frozen candidates to probe")
    ap.add_argument("--skip-runner", action="store_true")
    args = ap.parse_args(argv)
    root = os.path.abspath(args.repo_root)
    cfg = json.load(open(args.config, encoding="utf-8"))
    if os.path.exists(args.run_dir) or os.path.exists(args.report):
        raise SystemExit("run dir or report already exists; smoke output is never overwritten")
    env = os.environ
    servers = []
    for role, prefix, key in (("generator", "EXT_GENERATOR", "llm_provider"), ("validator", "EXT_VALIDATOR", "validator_provider")):
        mp = cfg[key]["params"].get("model_params") or {}
        servers.append(Server(role, env[f"{prefix}_BASE_URL"], env[f"{prefix}_MODEL_ID"], env[f"{prefix}_API_KEY"],
                              cfg["context"][role]["max_model_len"], mp["max_tokens"], mp.get("extra_body")))
    rep = Report()
    check_models(rep, servers)
    if rep.ok:
        check_tokenize(rep, servers)
        check_json_and_leaks(rep, servers)
        check_round_trip(rep, servers[1])
        check_long_fit(rep, servers, args.config, root, args.long_top)
        if not args.skip_runner:
            check_runner(rep, args.config, root, os.path.abspath(args.run_dir), args.candidates, args.max_llm_calls)
    result = {"kind": "extension_smoke/1", "passed": rep.ok, "checks": rep.checks, "gpu_memory": gpu_report()}
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, sort_keys=True)
    print("SMOKE", "PASSED" if rep.ok else "FAILED", "->", args.report)
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
