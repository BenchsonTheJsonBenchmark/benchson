"""Context-window requirements of the extension generation, measured on the REAL prompt templates (offline, no model).

The builder is run on a candidate schema with a capturing stand-in for the generator and for the validator. Every
message list the builder would send is recorded, so the numbers come from the actual templates (system prompts,
embedded `json.dumps(schema, indent=2)`, reference documents) and not from a guess about them.

Token numbers here are conservative UPPER BOUNDS (ASCII text is counted as one token per two bytes, plus per-message
overhead; see llm.token_estimate). Exact counts need the served model's own tokenizer: the BGU smoke job asks the
servers' `/tokenize` endpoints for the longest prompts found here.
"""
import json

from llm.mock.mock_provider import MockProvider
from llm.token_estimate import ConservativeTokenCounter


VALIDATOR_DESCRIPTION_CHARS = 4000   # assumption: generous for a natural-language description of one instance


class CapturingProvider(MockProvider):
    """Answers like the offline mock and records every request (role, messages)."""

    def __init__(self, role, sink):
        super().__init__()
        self.role, self.sink = role, sink

    def _generate(self, messages, parameters=None):
        self.sink.append({"role": self.role, "messages": [dict(m) for m in messages]})
        return super()._generate(messages, parameters)


def capture_prompts(builder, schema, gates, families=("create", "fix", "modify"), seed_label="context-probe"):
    """Runs the builder's per-schema routine against capturing providers and returns the recorded requests.

    The routine may stop early (or raise, which is returned as the second value) on the mock's simple answers (for example a failed round trip); every request that
    was built before that point is still recorded, which is what the window must accommodate."""
    import random
    sink = []
    generator, validator = CapturingProvider("generator", sink), CapturingProvider("validator", sink)
    builder._validator = validator
    error = None
    try:
        builder._process_schema(schema, "jsonschemabench", "probe", "probe", {f: "standard" for f in families}, generator,
                                random.Random(seed_label), gates, "test", seed_label)
    except Exception as e:   # the real run records such a candidate as a worker_error; the requests built so far still count
        error = f"{type(e).__name__}: {e}"
    # The validator's extraction request is only built after a description passes grounding, which the offline stand-in
    # rarely reaches for large schemas. Build it directly with the real template and a deliberately long description.
    try:
        description = ("x" * 80 + " ") * (VALIDATOR_DESCRIPTION_CHARS // 81)
        sink.append({"role": "validator", "messages": builder._prefixed(builder.task._build_extraction_prompt(schema, description),
                                                                         builder.validator_system_prompt_prefix)})
    except Exception as e:
        error = error or f"validator prompt: {type(e).__name__}: {e}"
    return sink, error


def prompt_size(messages, counter):
    tokens, _ = counter.count_prompt_tokens(messages)
    return {"messages": len(messages), "chars": sum(len(m.get("content") or "") for m in messages), "tokens_upper_bound": tokens}


def summarize(rows, windows, max_tokens, repair_allowance_tokens):
    """rows: [{candidate_id, stratum, tier, generator_tokens, validator_tokens}] (upper bounds, largest request of each role).

    For every window, counts the candidates whose largest request, plus the repair allowance, plus the role's output
    budget does not fit (the guard's rule: prompt + max_tokens <= max_model_len)."""
    out = {}
    for role in ("generator", "validator"):
        key = f"{role}_tokens"
        peaks = sorted(r[key] for r in rows)
        out[role] = {"largest_prompt_tokens_upper_bound": peaks[-1] if peaks else 0,
                     "p99": peaks[int(0.99 * (len(peaks) - 1))] if peaks else 0,
                     "p50": peaks[len(peaks) // 2] if peaks else 0, "windows": {}}
        for window in windows:
            for budget in max_tokens[role]:
                over = [r for r in rows if r[key] + repair_allowance_tokens + budget > window]
                out[role]["windows"][f"window={window},max_tokens={budget}"] = {
                    "candidates_over": len(over),
                    "long_candidates_over": sum(1 for r in over if r["stratum"] == "long"),
                    "by_tier": {t: sum(1 for r in over if r["tier"] == t) for t in sorted({r["tier"] for r in over})}}
    return out


def build_probe_builder(cfg):
    """A BenchmarkBuilder configured exactly like the extension run (same gates and generation settings); never writes."""
    from data_generation.benchmark_builder import BenchmarkBuilder
    return BenchmarkBuilder({"sources": [], "seed": 0, "max_retries": cfg.get("max_retries", 3),
                             "counts": {"test": {"create": 0, "fix": 0, "modify": 0}}, "validation": cfg["validation"],
                             "generation": cfg["generation"], "output_root": "/tmp/_unused_context_probe"})
