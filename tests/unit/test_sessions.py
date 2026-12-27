import sqlite3
from pathlib import Path

import pytest

from fonck_agent.models.base import ChatMessage, TokenUsage, ToolCall
from fonck_agent.sessions.models import SessionStatus
from fonck_agent.sessions.repository import (
    SessionNotFoundError,
    SessionStorageError,
    SQLiteSessionRepository,
)


def test_session_round_trip_restores_messages_events_and_usage(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    call = ToolCall(id="call-1", name="shell", arguments={"command": "pwd"})
    session.objectives.append("Inspect the workspace")
    session.messages = [
        ChatMessage(role="user", content="Inspect the workspace"),
        ChatMessage(role="assistant", tool_calls=(call,)),
        ChatMessage(role="tool", content=str(workspace), tool_call_id="call-1"),
        ChatMessage(role="assistant", content="Inspection complete"),
    ]
    session.next_action = "completed"
    session.status = SessionStatus.COMPLETED
    session.usage = TokenUsage(
        prompt_tokens=30,
        completion_tokens=10,
        total_tokens=40,
        cache_hit_tokens=20,
        cache_miss_tokens=10,
    )
    repository.append_event(session, "shell.result", {"exit_code": 0})
    repository.save_session(session)

    restored = SQLiteSessionRepository(data_dir / "sessions.db").get_session(session.id)

    assert restored.id == session.id
    assert restored.workspace == workspace.resolve()
    assert restored.status is SessionStatus.COMPLETED
    assert restored.next_action == "completed"
    assert restored.objectives == ["Inspect the workspace"]
    assert restored.messages[1].tool_calls == (call,)
    assert restored.messages[2].tool_call_id == "call-1"
    assert restored.usage.cache_hit_tokens == 20
    assert restored.events[0].kind == "shell.result"
    assert restored.events[0].sequence is not None
    assert len(repository.list_sessions()) == 1
    assert (data_dir / "sessions.db").stat().st_mode & 0o777 == 0o600


def test_intermediate_tool_state_is_resumable(data_dir: Path, workspace: Path) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    call = ToolCall(id="call-2", name="shell", arguments={"command": "printf ok"})
    session.messages = [ChatMessage(role="assistant", tool_calls=(call,))]
    session.next_action = "tool"
    repository.append_event(session, "shell.request", {"tool_call_id": "call-2"})

    restored = repository.get_session(session.id)

    assert restored.next_action == "tool"
    assert restored.events[-1].payload["tool_call_id"] == "call-2"
    assert restored.messages[0].tool_calls[0].arguments["command"] == "printf ok"


def test_missing_session_is_explicit(data_dir: Path, workspace: Path) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    repository.create_session(workspace)

    with pytest.raises(SessionNotFoundError, match="Session not found"):
        repository.get_session("missing")


@pytest.mark.parametrize("contents", [b"not a sqlite database", b"\x00\x01not-sqlite"])
def test_malformed_database_is_not_replaced(data_dir: Path, contents: bytes) -> None:
    database = data_dir / "sessions.db"
    data_dir.mkdir()
    database.write_bytes(contents)

    with pytest.raises(SessionStorageError):
        SQLiteSessionRepository(database)

    assert database.read_bytes() == contents


def test_unsupported_schema_version_is_rejected(data_dir: Path) -> None:
    database = data_dir / "sessions.db"
    data_dir.mkdir()
    connection = sqlite3.connect(database)
    connection.execute("PRAGMA user_version = 99")
    connection.close()

    with pytest.raises(SessionStorageError, match="Unsupported session schema"):
        SQLiteSessionRepository(database)


def test_unavailable_storage_is_explicit(tmp_path: Path) -> None:
    parent = tmp_path / "not-a-directory"
    parent.write_text("file")

    with pytest.raises(SessionStorageError):
        SQLiteSessionRepository(parent / "sessions.db")


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("status", "unknown"),
        ("usage_json", "not-json"),
        ("messages_json", '[{"role": "wizard"}]'),
    ],
)
def test_corrupt_session_row_is_reported(
    data_dir: Path,
    workspace: Path,
    column: str,
    value: str,
) -> None:
    database = data_dir / "sessions.db"
    session = SQLiteSessionRepository(database).create_session(workspace)
    with sqlite3.connect(database) as connection:
        connection.execute(
            f"UPDATE sessions SET {column} = ? WHERE id = ?", (value, session.id)
        )

    with pytest.raises(SessionStorageError, match="Stored session data is invalid"):
        SQLiteSessionRepository(database).get_session(session.id)
