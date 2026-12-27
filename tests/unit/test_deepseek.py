from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from openai import (
    APIConnectionError,
    AuthenticationError,
    InternalServerError,
    RateLimitError,
)

from fonck_agent.models.base import (
    ChatMessage,
    ModelAuthenticationError,
    ModelProviderError,
    ToolCall,
    ToolDefinition,
)
from fonck_agent.models.deepseek import DeepSeekAdapter


class StubCompletions:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = outcomes
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _client(outcomes: list[Any]) -> tuple[SimpleNamespace, StubCompletions]:
    completions = StubCompletions(outcomes)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


def _response(content: str = "done", tool_calls: list[Any] | None = None) -> Any:
    message = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(
            prompt_tokens=20,
            completion_tokens=5,
            total_tokens=25,
            prompt_cache_hit_tokens=12,
            prompt_cache_miss_tokens=8,
        ),
    )


def _request() -> httpx2.Request:
    return httpx2.Request("POST", "https://api.deepseek.com/chat/completions")


def _status_error(kind: str) -> Exception:
    status = 429 if kind == "rate_limit" else 500
    response = httpx2.Response(status, request=_request(), headers={"Retry-After": "0"})
    cls = RateLimitError if kind == "rate_limit" else InternalServerError
    return cls("temporary failure", response=response, body=None)


def test_tool_call_and_cache_usage_translation() -> None:
    raw_call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(name="shell", arguments='{"command":"pwd"}'),
    )
    client, completions = _client([_response(content="", tool_calls=[raw_call])])
    adapter = DeepSeekAdapter(api_key="secret", client=client)
    tool = ToolDefinition(
        name="shell",
        description="Run a shell command",
        parameters={"type": "object", "properties": {}},
    )

    result = adapter.generate([ChatMessage(role="user", content="Run pwd")], [tool])

    assert result.tool_calls == (ToolCall(id="call-1", name="shell", arguments={"command": "pwd"}),)
    assert result.usage.cache_hit_tokens == 12
    assert result.usage.cache_miss_tokens == 8
    assert result.usage.total_tokens == 25
    assert completions.requests[0]["tools"][0]["function"]["name"] == "shell"


def test_assistant_and_tool_messages_are_serialized() -> None:
    client, completions = _client([_response(), _response()])
    adapter = DeepSeekAdapter(api_key="secret", client=client)
    call = ToolCall(id="call-1", name="shell", arguments={"command": "pwd"})

    adapter.generate(
        [
            ChatMessage(role="user", content="Run pwd"),
            ChatMessage(role="assistant", tool_calls=(call,)),
            ChatMessage(role="tool", content="/workspace", tool_call_id="call-1"),
        ]
    )
    adapter.generate([ChatMessage(role="user", content="Hello")])

    messages = completions.requests[0]["messages"]
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == '{"command":"pwd"}'
    assert messages[2]["tool_call_id"] == "call-1"
    assert "tools" not in completions.requests[1]


@pytest.mark.parametrize(
    ("error", "expected_delay"),
    [
        (APIConnectionError(request=_request()), 1.0),
        (_status_error("rate_limit"), 0.0),
        (_status_error("server"), 0.0),
    ],
    ids=["connection", "rate-limit", "server"],
)
def test_transient_errors_are_retried(error: Exception, expected_delay: float) -> None:
    client, completions = _client([error, _response()])
    delays: list[float] = []
    adapter = DeepSeekAdapter(api_key="secret", client=client, sleeper=delays.append)

    result = adapter.generate([ChatMessage(role="user", content="Hello")])

    assert result.content == "done"
    assert len(completions.requests) == 2
    assert delays == [expected_delay]


def test_provider_errors_do_not_leak_credentials() -> None:
    response = httpx2.Response(401, request=_request())
    error = AuthenticationError("secret-key was rejected", response=response, body=None)
    client, _ = _client([error])
    adapter = DeepSeekAdapter(api_key="secret-key", client=client)

    with pytest.raises(ModelAuthenticationError) as caught:
        adapter.generate([ChatMessage(role="user", content="Hello")])

    assert "secret-key" not in str(caught.value)


@pytest.mark.parametrize(
    ("raw_call", "expected"),
    [
        (
            SimpleNamespace(
                id="call-1",
                function=SimpleNamespace(name="shell", arguments="not-json"),
            ),
            "invalid tool arguments",
        ),
        (
            SimpleNamespace(
                id="call-1",
                function=SimpleNamespace(name="shell", arguments="[1, 2]"),
            ),
            "must be a JSON object",
        ),
        (
            SimpleNamespace(
                id=None,
                function=SimpleNamespace(name="shell", arguments="{}"),
            ),
            "invalid tool call",
        ),
    ],
)
def test_invalid_tool_arguments_are_rejected(raw_call: Any, expected: str) -> None:
    client, _ = _client([_response(content="", tool_calls=[raw_call])])
    adapter = DeepSeekAdapter(api_key="secret", client=client)

    with pytest.raises(ModelProviderError, match=expected):
        adapter.generate([ChatMessage(role="user", content="Run something")])


@pytest.mark.parametrize(
    "usage",
    [
        pytest.param(
            SimpleNamespace(
                prompt_tokens=None,
                completion_tokens=5,
                total_tokens=25,
                prompt_cache_hit_tokens=0,
                prompt_cache_miss_tokens=0,
            ),
            id="null-count",
        ),
        pytest.param(
            SimpleNamespace(
                prompt_tokens="twenty",
                completion_tokens=5,
                total_tokens=25,
                prompt_cache_hit_tokens=0,
                prompt_cache_miss_tokens=0,
            ),
            id="non-numeric-count",
        ),
    ],
)
def test_invalid_token_usage_is_rejected(usage: Any) -> None:
    response = _response()
    response.usage = usage
    client, _ = _client([response])
    adapter = DeepSeekAdapter(api_key="secret", client=client)

    with pytest.raises(ModelProviderError, match="invalid token usage"):
        adapter.generate([ChatMessage(role="user", content="Hello")])


def test_response_without_choices_is_rejected() -> None:
    response = SimpleNamespace(choices=[], usage=None)
    client, _ = _client([response])
    adapter = DeepSeekAdapter(api_key="secret", client=client)

    with pytest.raises(ModelProviderError, match="no completion choices"):
        adapter.generate([ChatMessage(role="user", content="Hello")])
