import json
import time
from collections.abc import Callable, Sequence
from typing import Any

from openai import APIConnectionError, APIStatusError, OpenAI
from pydantic import ValidationError

from fonck_agent.models.base import (
    ChatMessage,
    ModelAdapter,
    ModelAuthenticationError,
    ModelProviderError,
    ModelRateLimitError,
    ModelResponse,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)


class DeepSeekAdapter(ModelAdapter):
    def __init__(
        self,
        *,
        api_key: str,
        model: str = "deepseek-flash",
        base_url: str = "https://api.deepseek.com",
        timeout_seconds: float = 60,
        max_retries: int = 2,
        client: Any | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self._model = model
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._sleep = sleeper
        self._client = client or OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=0,
        )

    def generate(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolDefinition] = (),
    ) -> ModelResponse:
        request: dict[str, Any] = {
            "model": self._model,
            "messages": [_serialize_message(message) for message in messages],
            "timeout": self._timeout,
        }
        if tools:
            request["tools"] = [_serialize_tool(tool) for tool in tools]
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.chat.completions.create(**request)
                return _parse_response(response)
            except (APIConnectionError, APIStatusError) as exc:
                if attempt < self._max_retries and _is_retryable(exc):
                    self._sleep(_retry_delay(exc, attempt))
                    continue
                _raise_sanitized_error(exc)
        raise AssertionError("retry loop exited unexpectedly")


def _serialize_message(message: ChatMessage) -> dict[str, Any]:
    payload: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_call_id:
        payload["tool_call_id"] = message.tool_call_id
    if message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments, separators=(",", ":")),
                },
            }
            for call in message.tool_calls
        ]
    return payload


def _serialize_tool(tool: ToolDefinition) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def _parse_response(response: Any) -> ModelResponse:
    if not response.choices:
        raise ModelProviderError("DeepSeek returned no completion choices")
    choice = response.choices[0]
    message = choice.message
    tool_calls = tuple(_parse_tool_call(call) for call in message.tool_calls or [])
    return ModelResponse(
        content=message.content or "",
        tool_calls=tool_calls,
        usage=_parse_usage(response.usage),
        finish_reason=choice.finish_reason,
    )


def _parse_tool_call(call: Any) -> ToolCall:
    try:
        arguments = json.loads(call.function.arguments or "{}")
    except json.JSONDecodeError as exc:
        raise ModelProviderError("DeepSeek returned invalid tool arguments") from exc
    if not isinstance(arguments, dict):
        raise ModelProviderError("DeepSeek tool arguments must be a JSON object")
    try:
        return ToolCall.model_validate(
            {"id": call.id, "name": call.function.name, "arguments": arguments}
        )
    except ValidationError as exc:
        raise ModelProviderError("DeepSeek returned an invalid tool call") from exc


def _parse_usage(usage: Any | None) -> TokenUsage:
    if usage is None:
        return TokenUsage()
    try:
        return TokenUsage.model_validate(
            {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "completion_tokens": getattr(usage, "completion_tokens", 0),
                "total_tokens": getattr(usage, "total_tokens", 0),
                "cache_hit_tokens": getattr(usage, "prompt_cache_hit_tokens", 0),
                "cache_miss_tokens": getattr(usage, "prompt_cache_miss_tokens", 0),
            }
        )
    except ValidationError as exc:
        raise ModelProviderError("DeepSeek returned invalid token usage") from exc


def _is_retryable(error: Exception) -> bool:
    if isinstance(error, APIConnectionError):
        return True
    return isinstance(error, APIStatusError) and (
        error.status_code == 429 or error.status_code >= 500
    )


def _retry_delay(error: Exception, attempt: int) -> float:
    if isinstance(error, APIStatusError):
        retry_after = error.response.headers.get("Retry-After")
        if retry_after:
            try:
                return max(0, float(retry_after))
            except ValueError:
                pass
    return float(2**attempt)


def _raise_sanitized_error(error: Exception) -> None:
    if isinstance(error, APIStatusError):
        if error.status_code in (401, 403):
            raise ModelAuthenticationError("DeepSeek authentication failed") from None
        if error.status_code == 429:
            raise ModelRateLimitError("DeepSeek rate limit exceeded") from None
        raise ModelProviderError(
            f"DeepSeek API request failed with status {error.status_code}"
        ) from None
    raise ModelProviderError("DeepSeek connection failed") from None
