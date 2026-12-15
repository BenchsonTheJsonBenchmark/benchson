"""Conservative prompt-token upper bound for endpoints that expose no tokenizer API (for example watsonx.ai chat).

`ContextGuardProvider` refuses a request before sending it when prompt_tokens + max_tokens > max_model_len. vLLM answers
exactly through /tokenize; this counter is the fallback for providers without such an endpoint. It deliberately
OVER-estimates, so a request it lets through cannot exceed the window because of the count:

* ASCII text costs at most 1 token per `ascii_bytes_per_token` bytes (JSON in modern BPE vocabularies is 3-4 bytes per
  token; the default 2.0 is a safety factor, not a measurement);
* every non-ASCII UTF-8 byte costs one token (the worst case of a byte-level fallback);
* a fixed allowance per message and per request covers the chat template and any system prompt.

An over-estimate can only refuse a request that would have fitted; the refusal is recorded as `context_overflow`.
"""
import math


class ConservativeTokenCounter:
    def __init__(self, ascii_bytes_per_token=2.0, per_message_tokens=16, per_request_tokens=64):
        if ascii_bytes_per_token <= 0:
            raise ValueError("ascii_bytes_per_token must be positive")
        self.ascii_bytes_per_token = ascii_bytes_per_token
        self.per_message_tokens = per_message_tokens
        self.per_request_tokens = per_request_tokens

    def count_prompt_tokens(self, messages):
        """Returns (upper bound of the prompt tokens, None): None = no server-reported window to compare with."""
        ascii_bytes = other_bytes = 0
        for m in messages:
            text = m.get("content") or ""
            n = len(text.encode("utf-8"))
            ascii_n = sum(1 for ch in text if ord(ch) < 128)
            ascii_bytes += ascii_n
            other_bytes += n - ascii_n
        tokens = math.ceil(ascii_bytes / self.ascii_bytes_per_token) + other_bytes
        return tokens + self.per_message_tokens * len(messages) + self.per_request_tokens, None
