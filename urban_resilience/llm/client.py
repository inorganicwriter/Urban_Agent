"""LLM client protocols, mock client for offline testing, and environment-configured provider adapter."""

from __future__ import annotations

import ast
from collections import deque
import http.client
import json
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Protocol, runtime_checkable
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 120.0  # per request; long tool-calling conversations can take well over 30 s to answer
DEFAULT_MAX_ATTEMPTS = 5
RETRY_STATUS = (408, 409, 425, 429, 500, 502, 503, 504)
MAX_BACKOFF_S = 60.0


class LLMReplyError(ValueError):
    """The provider answered, but the reply holds no usable JSON object (empty, not JSON, or several decisions).

    This is the model's failure, not a transport error: agent loops record it as a rejected step
    (``unparseable_reply``) and score it like any other invalid answer, instead of retrying or dropping the case.
    ``content`` keeps the raw reply text for the trace.
    """

    def __init__(self, message: str, content: str = ""):
        super().__init__(message)
        self.content = content


def parse_json_object(content: str) -> Dict[str, Any]:
    """Extracts one JSON object while rejecting multiple decisions or non-object output (``LLMReplyError``)."""
    text = content.strip()
    if text.startswith("```"):
        first_newline = text.find("\n")
        if first_newline >= 0:
            text = text[first_newline + 1 :]
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
        text = text.strip()
    for _ in range(2):
        if text.endswith(")") and not text.endswith("}"):
            text = text[:-1].rstrip()
    try:
        result = json.loads(text)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass

    try:
        result = ast.literal_eval(text)
        if isinstance(result, dict):
            return result
    except (SyntaxError, ValueError):
        pass

    start = text.find("{")
    if start >= 0:
        try:
            result, end = json.JSONDecoder().raw_decode(text[start:])
            trailing = text[start + end :].strip()
            if "{" in trailing:
                raise LLMReplyError("Multiple JSON objects in one LLM decision are not allowed", content)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass
    raise LLMReplyError(f"Failed to parse LLM completion content as JSON: {content}", content)


@runtime_checkable
class LLMClient(Protocol):
    """Protocol defining the standard structured LLM completion interface."""

    def complete_json(
        self,
        messages: List[Dict[str, str]],
        schema: Optional[Dict[str, Any]] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Sends chat messages to an LLM provider and returns a structured JSON dictionary."""
        ...


def default_mock_generator(messages: List[Dict[str, str]], schema: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Offline fallback reply in the current agent protocol (``JsonLLMModelAdapter``): a final answer that withholds
    judgement. It needs no tool call and no evidence, so it is valid in both agent loops -- ``mechanism`` is
    ``unidentifiable`` (mechanism diagnosis) and ``decision`` is ``keep`` (H-B hard cases: base prediction kept).
    For offline plumbing only; it never stands in for a model in a scored run."""
    del messages, schema
    return {
        "action": "final",
        "mechanism": "unidentifiable",
        "decision": "keep",
        "confidence": "low",
        "evidence": [],
        "rationale": "offline mock reply: no judgement",
    }


class MockLLMClient:
    """Mock LLM client executing scripted responses for deterministic, offline testing."""

    def __init__(
        self,
        model: str = "mock-model-v1",
        default_latency: float = 0.01,
        tokens_per_call: int = 150,
        auto_fallback: bool = False,
    ):
        self.model = model
        self.default_latency = default_latency
        self.tokens_per_call = tokens_per_call
        self.auto_fallback = auto_fallback
        self._response_queue: deque[Any] = deque()
        self._generator: Optional[Callable[[List[Dict[str, str]], Optional[Dict[str, Any]]], Dict[str, Any]]] = None

        self.call_count: int = 0
        self.history: List[Dict[str, Any]] = []
        self.token_usage: Dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        self.total_latency_seconds: float = 0.0

    def enqueue_response(self, response: Dict[str, Any] | str) -> None:
        """Appends a scripted response to the FIFO response queue."""
        self._response_queue.append(response)

    def set_response_generator(
        self,
        generator: Callable[[List[Dict[str, str]], Optional[Dict[str, Any]]], Dict[str, Any]],
    ) -> None:
        """Sets a dynamic generator callback to produce responses based on input messages."""
        self._generator = generator

    set_generator = set_response_generator

    def reset(self) -> None:
        """Resets queue, history, and usage statistics."""
        self._response_queue.clear()
        self._generator = None
        self.call_count = 0
        self.history.clear()
        self.token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self.total_latency_seconds = 0.0

    def complete_json(
        self,
        messages: List[Dict[str, str]],
        schema: Optional[Dict[str, Any]] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Returns the next scripted or generated response dictionary."""
        start_time = time.perf_counter()
        active_model = model or self.model
        self.call_count += 1

        # Simulate approximate token usage
        prompt_chars = sum(len(m.get("content", "")) for m in messages)
        prompt_tokens = max(10, prompt_chars // 4)
        completion_tokens = self.tokens_per_call
        self.token_usage["prompt_tokens"] += prompt_tokens
        self.token_usage["completion_tokens"] += completion_tokens
        self.token_usage["total_tokens"] += prompt_tokens + completion_tokens

        # Retrieve response
        if self._generator is not None:
            raw = self._generator(messages, schema)
        elif self._response_queue:
            raw = self._response_queue.popleft()
        elif self.auto_fallback:
            raw = default_mock_generator(messages, schema)
        else:
            raise RuntimeError(
                f"MockLLMClient queue is empty! No scripted response available for call #{self.call_count}."
            )

        elapsed = time.perf_counter() - start_time + self.default_latency
        self.total_latency_seconds += elapsed

        # Handle raw string JSON or dictionary
        if isinstance(raw, str):
            try:
                result = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise LLMReplyError(f"MockLLMClient produced invalid JSON string: {exc}", raw) from exc
        elif isinstance(raw, dict):
            result = dict(raw)
        else:
            raise TypeError(f"Mock response must be dict or JSON str, got {type(raw)}")

        self.history.append(
            {
                "call_index": self.call_count,
                "model": active_model,
                "messages": messages,
                "schema": schema,
                "response": result,
                "latency_seconds": elapsed,
            }
        )
        return result


class EnvironmentConfiguredLLMClient:
    """Production provider client reading credentials strictly from environment variables."""

    def __init__(
        self,
        api_key_env_var: str = "URBAN_LLM_API_KEY",
        base_url_env_var: str = "URBAN_LLM_BASE_URL",
        model_env_var: str = "URBAN_LLM_MODEL",
        default_model: str = "gpt-4o-mini",
        timeout: float = DEFAULT_TIMEOUT_S,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ):
        self.api_key_env_var = api_key_env_var
        self.base_url_env_var = base_url_env_var
        self.model_env_var = model_env_var
        self.default_model = default_model
        self.timeout = timeout
        self.max_attempts = max(1, max_attempts)

        self.token_usage: Dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        self.total_latency_seconds: float = 0.0
        # replies per served model version ("<model>|<system_fingerprint>"), as returned by the provider
        self.served_models: Dict[str, int] = {}

    @property
    def api_key(self) -> str:
        key = os.environ.get(self.api_key_env_var, "").strip()
        if not key:
            raise RuntimeError(
                f"LLM API key environment variable '{self.api_key_env_var}' is not configured. "
                f"Real LLM invocation is disabled. For testing, use MockLLMClient."
            )
        return key

    @property
    def base_url(self) -> str:
        return os.environ.get(self.base_url_env_var, "https://api.openai.com/v1").rstrip("/")

    @property
    def default_model_name(self) -> str:
        return os.environ.get(self.model_env_var, self.default_model)

    @property
    def model(self) -> str:
        return self.default_model_name

    def complete_json(
        self,
        messages: List[Dict[str, str]],
        schema: Optional[Dict[str, Any]] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Issues an HTTP POST request to an OpenAI-compatible /chat/completions endpoint.

        Transient failures are retried with exponential backoff (``max_attempts`` in all): HTTP 408/409/425/429/5xx,
        connection errors, resets, read timeouts and truncated responses. Other HTTP errors are raised at once.
        ``timeout`` defaults to the client's ``timeout``. A reply without a usable JSON object raises ``LLMReplyError``
        (the model's failure); every other exception is a transport or provider failure.
        """
        start_time = time.perf_counter()
        timeout = self.timeout if timeout is None else timeout
        target_model = model or self.default_model_name
        url = f"{self.base_url}/chat/completions"

        payload: Dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        if schema and "deepseek.com" not in self.base_url.lower():
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response_schema", "schema": schema},
            }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        last_error: Optional[RuntimeError] = None
        for attempt in range(self.max_attempts):
            wait = min(MAX_BACKOFF_S, 2.0**attempt)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw_body = resp.read().decode("utf-8")
                break
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                if exc.code not in RETRY_STATUS:
                    raise RuntimeError(f"LLM HTTP Error {exc.code}: {err_body}") from exc
                last_error = RuntimeError(f"LLM HTTP Error {exc.code}: {err_body}")
                retry_after = exc.headers.get("Retry-After") if exc.headers is not None else None
                try:
                    if retry_after:
                        wait = min(MAX_BACKOFF_S, max(wait, float(retry_after)))
                except ValueError:  # an HTTP date rather than seconds: keep the backoff
                    pass
            except urllib.error.URLError as exc:
                last_error = RuntimeError(f"LLM Connection Error: {exc.reason}")
            except (TimeoutError, ConnectionError, http.client.HTTPException) as exc:
                # read timeouts, resets and truncated bodies surface outside URLError
                last_error = RuntimeError(f"LLM Connection Error: {type(exc).__name__}: {exc}")
            if attempt < self.max_attempts - 1:
                time.sleep(wait)
        else:
            raise last_error or RuntimeError(f"LLM request failed after {self.max_attempts} attempts")

        elapsed = time.perf_counter() - start_time
        self.total_latency_seconds += elapsed

        data = json.loads(raw_body)
        usage = data.get("usage", {})
        self.token_usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
        self.token_usage["completion_tokens"] += usage.get("completion_tokens", 0)
        self.token_usage["total_tokens"] += usage.get("total_tokens", 0)
        served = str(data.get("model") or target_model)
        if data.get("system_fingerprint"):
            served += f"|{data['system_fingerprint']}"
        self.served_models[served] = self.served_models.get(served, 0) + 1

        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError(f"LLM response contained no choices: {raw_body}")

        content_str = (choices[0].get("message") or {}).get("content")
        if not isinstance(content_str, str) or not content_str.strip():
            raise LLMReplyError(f"LLM reply has no text content (finish_reason={choices[0].get('finish_reason')!r})")
        try:
            return parse_json_object(content_str)
        except ValueError:
            logger.warning("LLM returned content that failed JSON parsing: %s", content_str)
            raise


def get_llm_client(
    mode: str = "mock",
    model: Optional[str] = None,
    api_key_env_var: str = "URBAN_LLM_API_KEY",
    base_url_env_var: str = "URBAN_LLM_BASE_URL",
    model_env_var: str = "URBAN_LLM_MODEL",
    auto_fallback: bool = True,
    **kwargs: Any,
) -> LLMClient:
    """Factory creating an LLMClient instance according to the requested mode."""
    mode_lower = (mode or "mock").lower()
    if mode_lower in ("mock", "test"):
        return MockLLMClient(model=model or "mock-model-v1", auto_fallback=auto_fallback, **kwargs)
    elif mode_lower in ("replay", "playback"):
        from urban_resilience.llm.replay import ReplayLLMClient

        replay_file = kwargs.pop("replay_file", None) or kwargs.pop("cache_file_path", None)
        if not replay_file:
            raise ValueError("Replay mode requires 'replay_file' path parameter.")
        return ReplayLLMClient(replay_file_path=replay_file, model=model or "mock-replay-v1", **kwargs)
    elif mode_lower in ("record", "caching", "cache"):
        from urban_resilience.llm.replay import CachingLLMClient

        underlying = kwargs.pop("underlying_client", None)
        cache_file = kwargs.pop("cache_file_path", None) or kwargs.pop("replay_file", None)
        return CachingLLMClient(underlying_client=underlying, cache_file_path=cache_file, **kwargs)
    elif mode_lower in ("env", "environment", "openai", "deepseek", "anthropic", "remote"):
        return EnvironmentConfiguredLLMClient(
            api_key_env_var=api_key_env_var,
            base_url_env_var=base_url_env_var,
            model_env_var=model_env_var,
            default_model=model or "gpt-4o-mini",
        )
    else:
        raise ValueError(f"Unknown LLM client mode: '{mode}'. Expected 'mock', 'env', 'replay', 'record'.")
