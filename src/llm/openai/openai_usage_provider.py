import json
import os
import threading
from typing import Any, Dict, List

from src.llm.openai.openai_provider import OpenAIProvider


class UsageLoggingOpenAIProvider(OpenAIProvider):
    """OpenAIProvider that also records, per call, what the generation actually consumed.

    The returned text is identical to the base class. The extra record (finish_reason, prompt/completion tokens, size
    of any separate reasoning field, response time) is appended to `usage_log` as one JSON line. It exists because a
    reasoning generator (gpt-oss) spends output tokens on reasoning, and a call that ends with finish_reason "length"
    and empty content must be visible instead of looking like a model failure. Prompts and answers are never logged here.
    """

    def __init__(self, *args, usage_log=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.usage_log = usage_log
        self._usage_lock = threading.Lock()
        self.stats = {"calls": 0, "finish_reasons": {}, "prompt_tokens": 0, "completion_tokens": 0,
                      "max_completion_tokens": 0, "empty_content": 0, "with_reasoning": 0}

    def _generate(self, messages: List[Dict[str, str]], parameters: Dict[str, Any] = None) -> str:
        import time
        params = {**self.model_params, **(parameters or {})}
        if self.drop_empty_assistant_turn:
            messages = [m for m in messages if not (m["role"] == "assistant" and not m.get("content"))]
        started = time.time()
        response = self.client.chat.completions.create(model=self.model, messages=messages, **params)
        choice = response.choices[0]
        content = choice.message.content or ""
        usage = getattr(response, "usage", None)
        reasoning = (getattr(choice.message, "reasoning_content", None) or getattr(choice.message, "reasoning", None)
                     or (getattr(choice.message, "model_extra", None) or {}).get("reasoning_content")
                     or (getattr(choice.message, "model_extra", None) or {}).get("reasoning") or "")
        record = {"t": round(time.time(), 3), "seconds": round(time.time() - started, 2), "model": self.model,
                  "finish_reason": choice.finish_reason,
                  "prompt_tokens": getattr(usage, "prompt_tokens", None),
                  "completion_tokens": getattr(usage, "completion_tokens", None),
                  "max_tokens": params.get("max_tokens"), "content_chars": len(content), "reasoning_chars": len(reasoning)}
        with self._usage_lock:
            s = self.stats
            s["calls"] += 1
            s["finish_reasons"][str(choice.finish_reason)] = s["finish_reasons"].get(str(choice.finish_reason), 0) + 1
            s["prompt_tokens"] += record["prompt_tokens"] or 0
            s["completion_tokens"] += record["completion_tokens"] or 0
            s["max_completion_tokens"] = max(s["max_completion_tokens"], record["completion_tokens"] or 0)
            s["empty_content"] += 0 if content else 1
            s["with_reasoning"] += 1 if reasoning else 0
            if self.usage_log:
                os.makedirs(os.path.dirname(os.path.abspath(self.usage_log)), exist_ok=True)
                with open(self.usage_log, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, sort_keys=True) + "\n")
        return content
