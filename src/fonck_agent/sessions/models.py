from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import uuid4

from fonck_agent.models.base import ChatMessage, TokenUsage


class SessionStatus(StrEnum):
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(slots=True)
class Session:
    id: str
    workspace: Path
    created_at: str
    updated_at: str
    status: SessionStatus = SessionStatus.ACTIVE
    next_action: str = "model"
    objectives: list[str] = field(default_factory=list)
    messages: list[ChatMessage] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    events: list["SessionEvent"] = field(default_factory=list)

    @classmethod
    def new(cls, workspace: Path) -> "Session":
        now = utc_now()
        return cls(
            id=str(uuid4()),
            workspace=workspace.expanduser().resolve(),
            created_at=now,
            updated_at=now,
        )


@dataclass(frozen=True, slots=True)
class SessionEvent:
    session_id: str
    kind: str
    payload: dict[str, Any]
    created_at: str
    sequence: int | None = None


def utc_now() -> str:
    return datetime.now(UTC).isoformat()
