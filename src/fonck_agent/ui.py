import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol, TextIO

from rich.console import Console
from rich.live import Live
from rich.text import Text

from fonck_agent.models.base import TokenUsage
from fonck_agent.orchestrator import ProgressEvent

OutputFunction = Callable[[str], None]
FINAL_RESPONSE_STYLE = "bright_green"
FINAL_RESPONSE_ANSI = "\x1b[92m"
SKILL_NAME_STYLE = "bold bright_cyan"
SKILL_NAME_ANSI = "\x1b[1;96m"
TOOL_CALL_STYLE = "bright_yellow"
TOOL_CALL_ANSI = "\x1b[93m"
OUTPUT_STYLE = "dim"
OUTPUT_ANSI = "\x1b[2m"
STATUS_STYLE = "bright_white on blue"
STATUS_ANSI = "\x1b[97;44m"
STATUS_SPINNER_STYLE = "bright_cyan"
STATUS_SPINNER_ANSI = "\x1b[96m"
ANSI_RESET = "\x1b[0m"
SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_ANSI_SEQUENCE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_STYLE_BY_KIND = {"tool": TOOL_CALL_STYLE}
_ANSI_BY_KIND = {"tool": TOOL_CALL_ANSI}


@dataclass(frozen=True, slots=True)
class StatusSnapshot:
    session_id: str
    model_label: str
    iteration: int
    max_iterations: int
    context_tokens: int
    context_limit_tokens: int
    session_usage: TokenUsage = field(default_factory=TokenUsage)
    version: str = ""
    phase: str = ""
    step: str = ""


def single_row(text: str) -> str:
    """Flatten ``text`` so it occupies exactly one physical terminal row.

    Progress and status rows carry whatever the agent is doing, and a shell
    command can span dozens of lines. Every pinned row is counted as one row so
    the block can be redrawn where it was written; a line break reaching one of
    them breaks that arithmetic and leaves stale copies of the block behind.
    """
    if "\n" not in text and "\r" not in text and "\t" not in text:
        return text
    return " ".join(text.split())


def fit_text(text: str, width: int) -> str:
    """Cut ``text`` to ``width`` columns, marking the cut with an ellipsis.

    The result is always one row: line breaks become spaces first, so column
    counting and physical rows agree.
    """
    text = single_row(text)
    if width <= 0:
        return ""
    if len(text) <= width:
        return text
    if width == 1:
        return "…"
    return text[: width - 1] + "…"


def visible_width(text: str) -> int:
    """Count display columns, ignoring ANSI sequences."""
    return len(_ANSI_SEQUENCE.sub("", text))


def fit_styled(text: str, width: int) -> str:
    """Truncate possibly-styled text without cutting an escape sequence short.

    Like :func:`fit_text`, the result is always one row.
    """
    text = single_row(text)
    if width <= 0:
        return ""
    if visible_width(text) <= width:
        return text
    if width == 1:
        return "…"
    budget = width - 1
    kept: list[str] = []
    visible = 0
    index = 0
    styled = False
    while index < len(text):
        match = _ANSI_SEQUENCE.match(text, index)
        if match is not None:
            kept.append(match.group())
            styled = True
            index = match.end()
            continue
        if visible >= budget:
            break
        kept.append(text[index])
        visible += 1
        index += 1
    return "".join(kept) + "…" + (ANSI_RESET if styled else "")


def split_styled(text: str, width: int) -> list[str]:
    """Break possibly-styled text into physical rows of ``width`` columns.

    The console writes transcript rows itself, so cutting them at a known width
    keeps one logical line mapped to a countable number of screen rows. That is
    what lets an output box be redrawn exactly where it was written: the rows
    below it can be rewritten only if their count is known.
    """
    if width <= 0 or visible_width(text) <= width:
        return [text]
    rows: list[str] = []
    current: list[str] = []
    visible = 0
    index = 0
    while index < len(text):
        match = _ANSI_SEQUENCE.match(text, index)
        if match is not None:
            current.append(match.group())
            index = match.end()
            continue
        if visible >= width:
            rows.append("".join(current))
            current = []
            visible = 0
        current.append(text[index])
        visible += 1
        index += 1
    rows.append("".join(current))
    return rows


def status_bar(text: str, width: int) -> str:
    """Pad a one-line status so its background spans the whole row."""
    if width <= 0:
        return text
    return fit_text(text, width).ljust(width)


def usage_percent(used: int, limit: int) -> int:
    if limit <= 0:
        return 0
    rounded = (used * 100 + limit // 2) // limit
    return max(0, min(100, rounded))


def _version_field(version: str) -> str:
    return f" | fonck {version}" if version else ""


def format_token_split(usage: TokenUsage) -> str:
    return (
        f"cached {usage.cached_input_tokens:,} | "
        f"uncached {usage.uncached_input_tokens:,} | "
        f"out {usage.output_tokens:,}"
    )


def render_status(snapshot: StatusSnapshot) -> str:
    context_percent = usage_percent(snapshot.context_tokens, snapshot.context_limit_tokens)
    model_label = snapshot.model_label or "model"
    return (
        f"session {snapshot.session_id}{_version_field(snapshot.version)} | {model_label} | "
        f"iter {snapshot.iteration}/{snapshot.max_iterations} | "
        f"ctx {snapshot.context_tokens:,}/{snapshot.context_limit_tokens:,} "
        f"({context_percent}%) | "
        f"tokens {snapshot.session_usage.total_tokens:,} "
        f"({format_token_split(snapshot.session_usage)})"
    )


def spinner_frame(index: int) -> str:
    """Return the spinner glyph for ``index``, wrapping around the cycle."""
    return SPINNER_FRAMES[index % len(SPINNER_FRAMES)]


def progress_detail(event: ProgressEvent, *, model_label: str | None = None) -> str:
    """Describe what the agent is doing right now, without the iteration prefix."""
    if event.phase == "model.request":
        label = model_label or "model"
        return f"requesting {label}…"
    if event.phase == "compaction.start":
        return "compacting context…"
    if event.phase == "compaction.finish":
        return event.message or "context compacted"
    return event.message or event.phase


def format_progress(event: ProgressEvent, *, model_label: str | None = None) -> str:
    """Render one progress row; the whole row always stays on a single line."""
    prefix = f"[iter {event.iteration}/{event.max_iterations}]"
    return single_row(f"{prefix} {progress_detail(event, model_label=model_label)}")


def progress_kind(event: ProgressEvent) -> str:
    """Classify a progress event so presenters can color it."""
    return "tool" if event.phase.startswith("tool.") else ""


def style_message(message: str, kind: str) -> str:
    ansi = _ANSI_BY_KIND.get(kind)
    return f"{ansi}{message}{ANSI_RESET}" if ansi else message


def output_box_title(event: ProgressEvent) -> str:
    count = len(event.output)
    unit = "line" if count == 1 else "lines"
    return f"{event.message} · {count} {unit}"


class ChatPresenter(Protocol):
    def print(self, message: str) -> None: ...

    def print_styled(self, message: str, *, kind: str = "") -> None: ...

    def print_output(self, title: str, lines: Sequence[str]) -> None: ...

    def print_final(self, message: str) -> None: ...

    def print_skill(
        self,
        name: str,
        description: str,
        *,
        prefix: str = "",
    ) -> None: ...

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

    def print_styled(self, message: str, *, kind: str = "") -> None:
        self.print(message)

    def print_output(self, title: str, lines: Sequence[str]) -> None:
        self.print(title)
        for line in lines:
            self.print(f"  {line}")

    def print_final(self, message: str) -> None:
        self.print(message)

    def print_skill(
        self,
        name: str,
        description: str,
        *,
        prefix: str = "",
    ) -> None:
        self.print(f"{prefix}{name} - {description}")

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
        self._print(message)

    def print_styled(self, message: str, *, kind: str = "") -> None:
        style = _STYLE_BY_KIND.get(kind)
        if style:
            self._print(Text(message, style=style))
            return
        self._print(message)

    def print_output(self, title: str, lines: Sequence[str]) -> None:
        self._print(Text(title, style=OUTPUT_STYLE))
        for line in lines:
            self._print(Text(f"  {line}", style=OUTPUT_STYLE))

    def print_final(self, message: str) -> None:
        self._print(Text(message, style=FINAL_RESPONSE_STYLE))

    def print_skill(
        self,
        name: str,
        description: str,
        *,
        prefix: str = "",
    ) -> None:
        self._print(
            Text.assemble(
                prefix,
                (name, SKILL_NAME_STYLE),
                f" - {description}",
            )
        )

    def _print(self, renderable: object) -> None:
        if self._live is not None and not self._suspended:
            self._live.console.print(renderable)
        else:
            self._console.print(renderable)

    def update_status(self, snapshot: StatusSnapshot) -> None:
        self._latest = snapshot
        if self._suspended:
            return
        width = getattr(self._console, "width", 0) or 0
        rendered = Text(
            status_bar(render_status(snapshot), width),
            style=STATUS_STYLE,
        )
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
