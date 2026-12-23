import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fonck_agent.models.base import ChatMessage, TokenUsage, ToolCall
from fonck_agent.sessions.models import Session, SessionEvent, SessionStatus, utc_now

SCHEMA_VERSION = 1


class SessionStorageError(RuntimeError):
    pass


class SessionNotFoundError(SessionStorageError):
    pass


class SQLiteSessionRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path.expanduser().resolve()
        self._initialize()

    def create_session(self, workspace: Path) -> Session:
        session = Session.new(workspace)
        with self._connection() as connection:
            self._save(connection, session)
        return session

    def save_session(self, session: Session) -> None:
        with self._connection() as connection:
            self._save(connection, session)

    def append_event(
        self,
        session: Session,
        kind: str,
        payload: dict[str, Any],
    ) -> SessionEvent:
        event = SessionEvent(
            session_id=session.id,
            kind=kind,
            payload=payload,
            created_at=utc_now(),
        )
        with self._connection() as connection:
            self._save(connection, session)
            cursor = connection.execute(
                "INSERT INTO session_events (session_id, kind, payload_json, created_at) "
                "VALUES (?, ?, ?, ?)",
                (session.id, kind, json.dumps(payload, ensure_ascii=False), event.created_at),
            )
            event = SessionEvent(
                session_id=session.id,
                kind=kind,
                payload=payload,
                created_at=event.created_at,
                sequence=cursor.lastrowid,
            )
        session.events.append(event)
        return event

    def get_session(self, session_id: str, *, include_events: bool = True) -> Session:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if row is None:
                raise SessionNotFoundError(f"Session not found: {session_id}")
            session = _session_from_row(row)
            if include_events:
                event_rows = connection.execute(
                    "SELECT * FROM session_events WHERE session_id = ? ORDER BY id",
                    (session_id,),
                ).fetchall()
                session.events = [_event_from_row(event) for event in event_rows]
        return session

    def list_sessions(self) -> list[Session]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC"
            ).fetchall()
        return [_session_from_row(row) for row in rows]

    def _initialize(self) -> None:
        try:
            self.database_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with self._connection() as connection:
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if version > SCHEMA_VERSION:
                    raise SessionStorageError(f"Unsupported session schema version: {version}")
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        id TEXT PRIMARY KEY,
                        workspace TEXT NOT NULL,
                        status TEXT NOT NULL,
                        next_action TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        objectives_json TEXT NOT NULL,
                        messages_json TEXT NOT NULL,
                        usage_json TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS session_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL REFERENCES sessions(id),
                        kind TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS session_events_session_idx
                    ON session_events(session_id, id);
                    """
                )
                connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            os.chmod(self.database_path, 0o600)
        except (OSError, sqlite3.Error) as exc:
            raise SessionStorageError("Cannot initialize SQLite session storage") from exc

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 5000")
            connection.execute("PRAGMA journal_mode = WAL")
            yield connection
            connection.commit()
        except sqlite3.Error as exc:
            connection.rollback()
            raise SessionStorageError("SQLite session operation failed") from exc
        finally:
            connection.close()

    @staticmethod
    def _save(connection: sqlite3.Connection, session: Session) -> None:
        session.updated_at = utc_now()
        connection.execute(
            """
            INSERT INTO sessions (
                id, workspace, status, next_action, created_at, updated_at,
                objectives_json, messages_json, usage_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                workspace = excluded.workspace,
                status = excluded.status,
                next_action = excluded.next_action,
                updated_at = excluded.updated_at,
                objectives_json = excluded.objectives_json,
                messages_json = excluded.messages_json,
                usage_json = excluded.usage_json
            """,
            (
                session.id,
                str(session.workspace),
                session.status.value,
                session.next_action,
                session.created_at,
                session.updated_at,
                json.dumps(session.objectives, ensure_ascii=False),
                json.dumps([_message_to_dict(message) for message in session.messages]),
                json.dumps(asdict(session.usage)),
            ),
        )


def _message_to_dict(message: ChatMessage) -> dict[str, Any]:
    return {
        "role": message.role,
        "content": message.content,
        "tool_call_id": message.tool_call_id,
        "tool_calls": [asdict(call) for call in message.tool_calls],
    }


def _message_from_dict(payload: dict[str, Any]) -> ChatMessage:
    return ChatMessage(
        role=payload["role"],
        content=payload.get("content"),
        tool_call_id=payload.get("tool_call_id"),
        tool_calls=tuple(
            ToolCall(id=call["id"], name=call["name"], arguments=call["arguments"])
            for call in payload.get("tool_calls", [])
        ),
    )


def _session_from_row(row: sqlite3.Row) -> Session:
    try:
        return Session(
            id=row["id"],
            workspace=Path(row["workspace"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            status=SessionStatus(row["status"]),
            next_action=row["next_action"],
            objectives=json.loads(row["objectives_json"]),
            messages=[
                _message_from_dict(message) for message in json.loads(row["messages_json"])
            ],
            usage=TokenUsage(**json.loads(row["usage_json"])),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise SessionStorageError("Stored session data is invalid") from exc


def _event_from_row(row: sqlite3.Row) -> SessionEvent:
    try:
        return SessionEvent(
            session_id=row["session_id"],
            kind=row["kind"],
            payload=json.loads(row["payload_json"]),
            created_at=row["created_at"],
            sequence=row["id"],
        )
    except json.JSONDecodeError as exc:
        raise SessionStorageError("Stored session event data is invalid") from exc
