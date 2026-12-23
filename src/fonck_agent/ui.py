import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, TextIO

from rich.console import Console
from rich.live import Live
from rich.text import Text

from fonck_agent.orchestrator import ProgressEvent

OutputFunction = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class StatusSnapshot:
    session_id: str
    model_label: str
    iteration: int
    max_iterations: int
    objective_tokens: int
    token_budget: int
    context_tokens: int
    context_limit_tokens: int
    session_tokens: int
    phase: str = ""


def usage_percent(used: int, limit: int) -> int:
    if limit <= 0:
        return 0
    rounded = (used * 100 + limit // 2) // limit
    return max(0, min(100, rounded))


def render_status(snapshot: StatusSnapshot) -> str:
    context_percent = usage_percent(snapshot.context_tokens, snapshot.context_limit_tokens)
    objective_percent = usage_percent(snapshot.objective_tokens, snapshot.token_budget)
    model_label = snapshot.model_label or "model"
    return (
        f"session {snapshot.session_id} | {model_label} | "
        f"iter {snapshot.iteration}/{snapshot.max_iterations} | "
        f"ctx {snapshot.context_tokens:,}/{snapshot.context_limit_tokens:,} "
        f"({context_percent}%) | "
        f"objective {snapshot.objective_tokens:,}/{snapshot.token_budget:,} "
        f"({objective_percent}%) | "
        f"session total {snapshot.session_tokens:,}"
    )


def format_progress(event: ProgressEvent, *, model_label: str | None = None) -> str:
    prefix = f"[iter {event.iteration}/{event.max_iterations}]"
    if event.phase == "model.request":
        label = model_label or "model"
        detail = f"requesting {label}…"
    elif event.phase == "compaction.start":
        detail = "compacting context…"
    elif event.phase == "compaction.finish":
        detail = event.message or "context compacted"
    else:
        detail = event.message or event.phase
    return f"{prefix} {detail}"


class ChatPresenter(Protocol):
    def print(self, message: str) -> None: ...

    def update_status(self, snapshot: StatusSnapshot) -> None: ...

    def suspend(self) -> None: ...

    def resume(self) -> None: ...

    def close(self) -> None: ...


class PlainPresenter:
    def __init__(
        self,
        output: OutputFunction,
        status_output: OutputFunction | None = None,
    ) -> None:
        self._output = output
        self._status_output = status_output or output
        self._latest: StatusSnapshot | None = None

    def print(self, message: str) -> None:
        self._output(message)

    def update_status(self, snapshot: StatusSnapshot) -> None:
        self._latest = snapshot
        self._status_output(render_status(snapshot))

    def suspend(self) -> None:
        pass

    def resume(self) -> None:
        pass

    def close(self) -> None:
        pass


class RichPresenter:
    def __init__(self, stream: TextIO) -> None:
        self._console = Console(file=stream)
        self._live: Live | None = None
        self._latest: StatusSnapshot | None = None
        self._suspended = False

    def print(self, message: str) -> None:
        if self._live is not None and not self._suspended:
            self._live.console.print(message)
        else:
            self._console.print(message)

    def update_status(self, snapshot: StatusSnapshot) -> None:
        self._latest = snapshot
        if self._suspended:
            return
        rendered = Text(render_status(snapshot))
        if self._live is None:
            self._live = Live(rendered, console=self._console, transient=False)
            self._live.start()
        else:
            self._live.update(rendered, refresh=True)

    def suspend(self) -> None:
        self._suspended = True
        if self._live is not None:
            self._live.stop()
            self._live = None

    def resume(self) -> None:
        self._suspended = False
        if self._latest is not None:
            self.update_status(self._latest)

    def close(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None


def create_presenter(
    output: OutputFunction,
    status_output: OutputFunction | None = None,
    *,
    stream: TextIO | None = None,
) -> ChatPresenter:
    target = stream if stream is not None else sys.stdout
    if target.isatty():
        return RichPresenter(target)
    return PlainPresenter(output, status_output)
