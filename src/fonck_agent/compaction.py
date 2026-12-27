from pydantic import BaseModel, ConfigDict, Field

from fonck_agent.models.base import (
    ChatMessage,
    ModelAdapter,
    ModelError,
    TokenUsage,
)
from fonck_agent.sessions.models import Session

COMPACTION_PROMPT = (
    "Summarize the conversation so far so another assistant can continue the work. "
    "Capture the user's goals, decisions, important facts, file paths, commands, and "
    "unresolved tasks. Respond with the summary only."
)
SUMMARY_PREFIX = "Conversation summary (auto-compacted):"


class CompactionError(RuntimeError):
    pass


class CompactionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    compacted: bool
    replaced_messages: int = 0
    before_tokens: int = 0
    after_tokens: int = 0
    summary: str = ""
    usage: TokenUsage = Field(default_factory=TokenUsage)


def _estimate_messages_tokens(messages: list[ChatMessage]) -> int:
    total = 0
    for message in messages:
        text = message.content or ""
        for call in message.tool_calls:
            text += call.name + str(call.arguments)
        total += len(text) // 4
    return total


def estimate_context_tokens(session: Session) -> int:
    for event in reversed(session.events):
        if event.kind == "model.response":
            return _context_from_response_event(session, event.payload)
        if event.kind == "context.compacted":
            return _estimate_messages_tokens(session.messages)
    return _estimate_messages_tokens(session.messages)


def needs_compaction(
    session: Session,
    threshold_percent: int,
    context_limit_tokens: int,
) -> bool:
    return (
        estimate_context_tokens(session) * 100
        >= threshold_percent * context_limit_tokens
    )


def compact(
    session: Session,
    model: ModelAdapter,
    keep_recent_messages: int = 4,
) -> CompactionResult:
    messages = session.messages
    system_count = _leading_system_count(messages)
    recent_start = max(
        len(messages) - max(keep_recent_messages, 1),
        system_count,
    )
    while recent_start < len(messages) and _unsafe_cut(messages, recent_start):
        recent_start += 1
    older = messages[system_count:recent_start]
    if not older:
        return CompactionResult(compacted=False)
    recent = messages[recent_start:]
    before_tokens = estimate_context_tokens(session)
    prompt = [ChatMessage(role="system", content=COMPACTION_PROMPT), *older]
    try:
        response = model.generate(prompt, tools=())
    except ModelError as exc:
        raise CompactionError(str(exc)) from exc
    summary = response.content.strip()
    summary_message = ChatMessage(
        role="user",
        content=f"{SUMMARY_PREFIX}\n{summary}",
    )
    new_messages = [*messages[:system_count], summary_message, *recent]
    session.messages = new_messages
    return CompactionResult(
        compacted=True,
        replaced_messages=len(older),
        before_tokens=before_tokens,
        after_tokens=_estimate_messages_tokens(new_messages),
        summary=summary,
        usage=response.usage,
    )


def _context_from_response_event(session: Session, payload: dict[str, object]) -> int:
    usage = payload.get("usage", {})
    if not isinstance(usage, dict):
        return _estimate_messages_tokens(session.messages)
    prompt = usage.get("prompt_tokens", 0)
    completion = usage.get("completion_tokens", 0)
    if not isinstance(prompt, int) or not isinstance(completion, int):
        return _estimate_messages_tokens(session.messages)
    last_assistant = max(
        (
            index
            for index, message in enumerate(session.messages)
            if message.role == "assistant"
        ),
        default=-1,
    )
    appended = session.messages[last_assistant + 1 :] if last_assistant >= 0 else session.messages
    return prompt + completion + _estimate_messages_tokens(appended)


def _leading_system_count(messages: list[ChatMessage]) -> int:
    count = 0
    while count < len(messages) and messages[count].role == "system":
        count += 1
    return count


def _unsafe_cut(messages: list[ChatMessage], index: int) -> bool:
    message = messages[index]
    if message.role == "tool":
        return True
    if message.role != "assistant" or not message.tool_calls:
        return False
    answered = {
        tool_message.tool_call_id
        for tool_message in messages[index + 1 :]
        if tool_message.role == "tool"
    }
    return any(call.id not in answered for call in message.tool_calls)
