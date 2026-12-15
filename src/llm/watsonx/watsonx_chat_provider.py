"""watsonx.ai chat provider for long, paid, unattended runs.

It reuses the same client library as `IBMWatsonXProvider` (`langchain_ibm.ChatWatsonx`) and the same credentials, and
adds what a long run needs:

* one cached client (the older provider builds a new client, and so a new IAM token request, for every call);
* parameters are validated against the chat API's supported list, so a name that the API would ignore
  (for example `max_new_tokens`, which belongs to the text-generation API) is an error instead of a silent default;
* bounded retries for rate limits (HTTP 429), transient server errors (5xx) and timeouts, with fixed backoff;
* an authentication or permission error (401 / 403) stops the run at once (`ProviderFailing`), never retried;
* the token usage and finish reason of every answer go to an optional JSONL usage log (no prompts, no credentials);
* `count_prompt_tokens` gives a conservative estimate for `ContextGuardProvider` (no tokenizer endpoint is used).

Retries happen INSIDE one logical call, so `CallBudget` counts logical calls: the hard bound on HTTP requests is
max_calls * max_attempts. A request that the server received but whose answer was lost may be billed and then repeated.
"""
import json
import os
import re
import threading
import time
from datetime import datetime, timezone

from ..llm_provider import LLMProvider
from ..recording_provider import ProviderFailing
from ..token_estimate import ConservativeTokenCounter

SUPPORTED_PARAMS = ("frequency_penalty", "logprobs", "top_logprobs", "max_tokens", "max_completion_tokens", "n",
                    "presence_penalty", "response_format", "temperature", "top_p", "time_limit", "logit_bias", "seed",
                    "stop", "chat_template_kwargs", "reasoning_effort", "include_reasoning", "repetition_penalty",
                    "length_penalty")
_AUTH_STATUS, _RETRY_STATUS = {401, 403}, {429, 500, 502, 503, 504}


def error_status(error):
    """HTTP status of a client-library error, from the error object when possible, else from its text."""
    for owner in (error, getattr(error, "response", None)):
        status = getattr(owner, "status_code", None)
        if isinstance(status, int):
            return status
    found = re.search(r"\b(401|403|429|500|502|503|504)\b", str(error))
    return int(found.group(1)) if found else None


def classify_error(error):
    """'auth' (stop now), 'retry' (bounded retry) or 'fail' (record and go on)."""
    status = error_status(error)
    if status in _AUTH_STATUS:
        return "auth"
    if status in _RETRY_STATUS or isinstance(error, (TimeoutError, ConnectionError)):
        return "retry"
    return "fail"


class WatsonxChatProvider(LLMProvider):

    def __init__(self, api_key, project_id, model, model_params=None, api_endpoint="https://us-south.ml.cloud.ibm.com/",
                 max_attempts=4, backoff_seconds=(5.0, 15.0, 45.0), usage_log=None, client_factory=None,
                 sleep=time.sleep, **kwargs):
        super().__init__(**kwargs)
        params = dict(model_params or {})
        unknown = sorted(set(params) - set(SUPPORTED_PARAMS))
        if unknown:
            raise ValueError(f"unsupported watsonx chat parameters {unknown}; supported: {sorted(SUPPORTED_PARAMS)}")
        self.model, self.project_id, self.api_endpoint = model, project_id, api_endpoint
        self.model_params = params
        self._api_key = api_key                 # never logged, never part of an error message or stats
        self.max_attempts, self.backoff = max(1, int(max_attempts)), tuple(backoff_seconds)
        self.usage_log, self._sleep = usage_log, sleep
        self._client_factory, self._chat = client_factory, None
        self._lock = threading.Lock()
        self._counter = ConservativeTokenCounter()
        self.stats = {"logical_calls": 0, "http_attempts": 0, "retries": 0, "rate_limited": 0, "auth_errors": 0,
                      "truncated_answers": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def __repr__(self):
        return f"WatsonxChatProvider(model={self.model!r}, endpoint={self.api_endpoint!r})"

    def _client(self):
        with self._lock:
            if self._chat is None:
                if self._client_factory is not None:
                    self._chat = self._client_factory()
                else:
                    from langchain_ibm import ChatWatsonx
                    from pydantic import SecretStr
                    self._chat = ChatWatsonx(model_id=self.model, url=SecretStr(self.api_endpoint),
                                             project_id=self.project_id, apikey=self._api_key, params=self.model_params)
            return self._chat

    def count_prompt_tokens(self, messages):
        return self._counter.count_prompt_tokens(messages)

    def _log_usage(self, record):
        if not self.usage_log:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.usage_log)), exist_ok=True)
        with self._lock, open(self.usage_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")

    def _generate(self, messages, parameters=None):
        # LangChain chat models accept role/content dicts; an empty assistant turn (a prompt prefix) is dropped as before
        lc_messages = [{"role": m["role"], "content": m["content"]} for m in messages if m.get("content")]
        call_params = {k: v for k, v in (parameters or {}).items() if k in SUPPORTED_PARAMS}
        with self._lock:
            self.stats["logical_calls"] += 1
        last = None
        for attempt in range(1, self.max_attempts + 1):
            with self._lock:
                self.stats["http_attempts"] += 1
            try:
                response = self._client().invoke(lc_messages, **call_params)
            except Exception as e:                       # classified below; the text never contains the API key
                last = e
                kind = classify_error(e)
                if kind == "auth":
                    with self._lock:
                        self.stats["auth_errors"] += 1
                    raise ProviderFailing(f"watsonx authentication/permission error (HTTP {error_status(e)}) for model "
                                          f"{self.model}: stopping, check the API key, project and model access") from None
                if kind == "retry" and attempt < self.max_attempts:
                    with self._lock:
                        self.stats["retries"] += 1
                        self.stats["rate_limited"] += error_status(e) == 429
                    self._sleep(self.backoff[min(attempt - 1, len(self.backoff) - 1)] if self.backoff else 0)
                    continue
                raise
            meta = getattr(response, "response_metadata", None) or {}
            usage = meta.get("token_usage") or {}
            finish = meta.get("finish_reason")
            with self._lock:
                self.stats["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                self.stats["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                self.stats["truncated_answers"] += finish == "length"
            self._log_usage({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": self.model,
                             "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                             "total_tokens": usage.get("total_tokens"), "finish_reason": finish, "attempt": attempt})
            content = response.content
            return content if isinstance(content, str) else str(content)
        raise last
