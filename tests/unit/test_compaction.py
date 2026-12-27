from pathlib import Path

import pytest

from fonck_agent.compaction import (
    COMPACTION_PROMPT,
    SUMMARY_PREFIX,
    CompactionError,
    compact,
    estimate_context_tokens,
    needs_compaction,
)
from fonck_agent.models.base import (
    ChatMessage,
    ModelAdapter,
    ModelProviderError,
    ModelResponse,
    TokenUsage,
    ToolCall,
)
from fonck_agent.models.fake import FakeModelAdapter
from fonck_agent.sessions.models import Session, SessionEvent


def _session(
    messages: list[ChatMessage],
    events: list[SessionEvent] | None = None,
) -> Session:
    session = Session(
        id="session-1",
        workspace=Path("/tmp/workspace"),
        created_at="",
        updated_at="",
    )
    session.messages = messages
    if events:
        session.events = events
    return session


def _response_event(prompt: int, completion: int, sequence: int = 1) -> SessionEvent:
    return SessionEvent(
        session_id="session-1",
        kind="model.response",
        payload={
            "content": "",
            "tool_calls": [],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
        },
        created_at="",
        sequence=sequence,
    )


@pytest.mark.parametrize(
    ("events", "messages", "expected"),
    [
        (
            [_response_event(100, 20)],
            [
                ChatMessage(role="system", content="s"),
                ChatMessage(role="user", content="u"),
                ChatMessage(role="assistant", content="a"),
            ],
            120,
        ),
        (
            [_response_event(100, 20)],
            [
                ChatMessage(role="system", content="s"),
                ChatMessage(role="user", content="u"),
                ChatMessage(role="assistant", content="a"),
                ChatMessage(role="tool", content="x" * 40, tool_call_id="call-1"),
                ChatMessage(role="user", content="y" * 80),
            ],
            120 + 10 + 20,
        ),
        (
            [],
            [
                ChatMessage(role="system", content="s"),
                ChatMessage(role="user", content="a" * 40),
            ],
            10,
        ),
        (
            [
                _response_event(1000, 0, sequence=1),
                SessionEvent(
                    session_id="session-1",
                    kind="context.compacted",
                    payload={"after_tokens": 5},
                    created_at="",
                    sequence=2,
                ),
            ],
            [
                ChatMessage(role="system", content="s"),
                ChatMessage(role="user", content="b" * 40),
            ],
            10,
        ),
        (
            [
                SessionEvent(
                    session_id="session-1",
                    kind="model.response",
                    payload={"usage": {"prompt_tokens": "bad", "completion_tokens": 1}},
                    created_at="",
                    sequence=1,
                )
            ],
            [ChatMessage(role="user", content="c" * 12)],
            3,
        ),
    ],
)
def test_estimate_context_tokens(
    events: list[SessionEvent],
    messages: list[ChatMessage],
    expected: int,
) -> None:
    assert estimate_context_tokens(_session(messages, events)) == expected


@pytest.mark.parametrize(
    ("estimate", "threshold", "limit", "expected"),
    [
        (80, 80, 100, True),
        (79, 80, 100, False),
        (50, 50, 100, True),
        (49, 50, 100, False),
        (100, 80, 100, True),
        (0, 80, 100, False),
    ],
)
def test_needs_compaction_threshold(
    estimate: int,
    threshold: int,
    limit: int,
    expected: bool,
) -> None:
    session = _session([ChatMessage(role="user", content="x" * (estimate * 4))])

    assert needs_compaction(session, threshold, limit) is expected


def test_compact_replaces_older_messages_with_summary_and_keeps_recent() -> None:
    system = ChatMessage(role="system", content="system prompt")
    older = [
        ChatMessage(role="user", content="first objective"),
        ChatMessage(role="assistant", content="first answer"),
    ]
    recent = [
        ChatMessage(role="user", content="second objective"),
        ChatMessage(role="assistant", content="second answer"),
    ]
    session = _session([system, *older, *recent])
    adapter = FakeModelAdapter(
        [
            ModelResponse(
                content="Concise summary",
                usage=TokenUsage(prompt_tokens=30, completion_tokens=5, total_tokens=35),
            )
        ]
    )

    result = compact(session, adapter, keep_recent_messages=2)

    assert result.compacted is True
    assert result.replaced_messages == 2
    assert result.summary == "Concise summary"
    assert result.usage.total_tokens == 35
    assert result.before_tokens > 0
    assert result.after_tokens > 0
    assert session.messages[0] == system
    assert session.messages[1].role == "user"
    assert session.messages[1].content == f"{SUMMARY_PREFIX}\nConcise summary"
    assert session.messages[2:] == recent
    prompt_messages, tools = adapter.requests[0]
    assert tools == ()
    assert prompt_messages[0] == ChatMessage(role="system", content=COMPACTION_PROMPT)
    assert list(prompt_messages[1:]) == older


def test_compact_moves_cut_forward_to_preserve_tool_pairing() -> None:
    tool_call = ToolCall(id="call-1", name="shell", arguments={"command": "ls"})
    system = ChatMessage(role="system", content="system prompt")
    user = ChatMessage(role="user", content="run ls")
    assistant_call = ChatMessage(role="assistant", content="", tool_calls=(tool_call,))
    tool_result = ChatMessage(role="tool", content="{}", tool_call_id="call-1")
    final = ChatMessage(role="assistant", content="listed")
    session = _session([system, user, assistant_call, tool_result, final])
    adapter = FakeModelAdapter([ModelResponse(content="Summary")])

    result = compact(session, adapter, keep_recent_messages=2)

    assert result.compacted is True
    assert session.messages[0] == system
    assert (session.messages[1].content or "").startswith(SUMMARY_PREFIX)
    assert session.messages[2:] == [final]
    assert assistant_call in adapter.requests[0][0]
    assert tool_result in adapter.requests[0][0]


def test_compact_moves_cut_forward_past_incomplete_assistant_tool_calls() -> None:
    tool_call = ToolCall(id="call-1", name="shell", arguments={"command": "ls"})
    system = ChatMessage(role="system", content="system prompt")
    user = ChatMessage(role="user", content="run ls")
    pending = ChatMessage(role="assistant", content="", tool_calls=(tool_call,))
    following = ChatMessage(role="user", content="next")
    session = _session([system, user, pending, following])
    adapter = FakeModelAdapter([ModelResponse(content="Summary")])

    result = compact(session, adapter, keep_recent_messages=2)

    assert result.compacted is True
    assert session.messages[2:] == [following]
    assert pending in adapter.requests[0][0]


def test_compact_returns_noop_when_nothing_to_compact() -> None:
    session = _session(
        [
            ChatMessage(role="system", content="system"),
            ChatMessage(role="user", content="hello"),
        ]
    )

    class CountingAdapter(ModelAdapter):
        calls = 0

        def generate(self, messages: object, tools: object = ()) -> ModelResponse:
            self.calls += 1
            return ModelResponse(content="unused")

    adapter = CountingAdapter()
    original_messages = list(session.messages)

    result = compact(session, adapter, keep_recent_messages=4)

    assert result.compacted is False
    assert result.replaced_messages == 0
    assert adapter.calls == 0
    assert session.messages == original_messages


def test_compact_wraps_model_error_and_keeps_messages() -> None:
    class BrokenAdapter(ModelAdapter):
        def generate(self, messages: object, tools: object = ()) -> ModelResponse:
            raise ModelProviderError("Provider unavailable")

    messages = [
        ChatMessage(role="system", content="system"),
        ChatMessage(role="user", content="first"),
        ChatMessage(role="assistant", content="answer"),
        ChatMessage(role="user", content="second"),
    ]
    session = _session(messages)
    before = list(session.messages)

    with pytest.raises(CompactionError, match="Provider unavailable"):
        compact(session, BrokenAdapter(), keep_recent_messages=1)

    assert session.messages == before
