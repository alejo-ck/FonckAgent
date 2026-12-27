"""The tool SDK contract: what a tool is, what it receives, and what it returns."""

import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from fonck_agent.models.base import ToolCall, ToolDefinition
from fonck_agent.sessions.models import Session


class ApprovalRequest(BaseModel):
    """What a tool asks the developer to approve, rendered as title plus detail lines."""

    model_config = ConfigDict(frozen=True)

    tool: str
    title: str
    details: tuple[tuple[str, str], ...] = ()


ApprovalHandler = Callable[[ApprovalRequest], bool]


class ToolProgress(BaseModel):
    """A tool's progress report, forwarded by the orchestrator's progress handler."""

    model_config = ConfigDict(frozen=True)

    phase: str
    message: str = ""
    output: tuple[str, ...] = ()


ProgressEmitter = Callable[[ToolProgress], None]


class ToolEvent(BaseModel):
    """An audit record a tool wants appended to the session ledger."""

    model_config = ConfigDict(frozen=True)

    kind: str
    payload: dict[str, object]


@dataclass(frozen=True, slots=True)
class ToolContext:
    """Everything a tool may legitimately know about the call it is serving."""

    session: Session
    workspace: Path
    approved: bool | None = None
    emit: ProgressEmitter | None = None

    def report(
        self,
        phase: str,
        *,
        message: str = "",
        output: tuple[str, ...] = (),
    ) -> None:
        if self.emit is not None:
            self.emit(ToolProgress(phase=phase, message=message, output=output))

    def with_approval(self, approved: bool) -> "ToolContext":
        return ToolContext(
            session=self.session,
            workspace=self.workspace,
            approved=approved,
            emit=self.emit,
        )


class ToolOutcome(BaseModel):
    """The result of one tool call: model content, progress text, and audit events."""

    model_config = ConfigDict(frozen=True)

    content: str
    message: str = ""
    output: tuple[str, ...] = ()
    events: tuple[ToolEvent, ...] = ()
    approval: ApprovalRequest | None = None

    @property
    def needs_approval(self) -> bool:
        return self.approval is not None


class Tool(ABC):
    """A callable capability the model can request.

    ``execute`` must have no side effects when it returns an outcome carrying an
    ``approval`` request: the orchestrator calls it once to learn the request and
    again, with ``context.approved`` set, once the developer has decided.
    """

    @property
    @abstractmethod
    def definition(self) -> ToolDefinition: ...

    @abstractmethod
    def execute(self, call: ToolCall, context: ToolContext) -> ToolOutcome: ...


class ToolError(RuntimeError):
    """Base error for the tool SDK."""


class ToolRegistrationError(ToolError):
    pass


def error_content(message: str) -> str:
    """The JSON error object every tool returns as model content on failure."""
    return json.dumps({"error": message}, ensure_ascii=False)
