import codecs
import os
import queue
import select
import shutil
import sys
import termios
import threading
import time
import tty
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, TextIO

from fonck_agent.commands import Command
from fonck_agent.completion import CommandCompletion
from fonck_agent.tools.base import ApprovalRequest
from fonck_agent.ui import (
    ANSI_RESET,
    FINAL_RESPONSE_ANSI,
    OUTPUT_ANSI,
    SKILL_NAME_ANSI,
    STATUS_ANSI,
    STATUS_SPINNER_ANSI,
    StatusSnapshot,
    fit_styled,
    fit_text,
    render_status,
    spinner_frame,
    split_styled,
    status_bar,
    style_message,
)

ActionKind = Literal["submit", "clear_queue", "exit"]
SelectOption = tuple[str, str]


@dataclass(frozen=True, slots=True)
class ConsoleAction:
    kind: ActionKind
    text: str = ""


@dataclass(frozen=True, slots=True)
class Key:
    kind: str
    text: str = ""


class KeyDecoder:
    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")("ignore")
        self._buffer = ""
        self._pasting = False
        self._paste = ""

    def decode(self, data: bytes) -> list[Key]:
        self._buffer += self._decoder.decode(data)
        keys: list[Key] = []
        while self._buffer:
            consumed, key = self._take()
            if consumed == 0:
                break
            self._buffer = self._buffer[consumed:]
            routed = self._route(key)
            if routed is not None:
                keys.append(routed)
        return keys

    def _take(self) -> tuple[int, Key | None]:
        if self._pasting:
            return self._paste_next(self._buffer)
        return self._next_key(self._buffer)

    def _route(self, key: Key | None) -> Key | None:
        if key is None:
            return None
        if key.kind == "paste_start":
            self._pasting = True
            self._paste = ""
            return None
        if key.kind == "paste_end":
            return None
        return key

    def _paste_next(self, text: str) -> tuple[int, Key | None]:
        if text.startswith(_PASTE_END):
            payload = _normalize_paste(self._paste)
            self._paste = ""
            self._pasting = False
            return len(_PASTE_END), Key("paste", payload)
        end = text.find(_PASTE_END)
        if end > 0:
            self._paste += text[:end]
            return end, None
        take = len(text) - _partial_marker_length(text, _PASTE_END)
        if take <= 0:
            return 0, None
        self._paste += text[:take]
        return take, None

    def _next_key(self, text: str) -> tuple[int, Key | None]:
        char = text[0]
        if char == "\x1b":
            return self._escape_key(text)
        if char == "\r":
            return 1, Key("enter")
        if char == "\n":
            return 1, Key("newline")
        if char in ("\x7f", "\x08"):
            return 1, Key("backspace")
        control = _CONTROL_KEYS.get(char)
        if control is not None:
            return 1, Key(control)
        if ord(char) >= 32:
            return 1, Key("char", char)
        return 1, None

    def _escape_key(self, text: str) -> tuple[int, Key | None]:
        if len(text) == 1:
            return 0, None
        second = text[1]
        if second == "[":
            return self._csi_key(text)
        if second == "O":
            if len(text) < 3:
                return 0, None
            return 3, _SS3_KEYS.get(text[2])
        if second in ("\r", "\n"):
            return 2, Key("newline")
        if second in ("c", "C", "d", "D"):
            return 2, Key("clear_queue")
        return 1, None

    def _csi_key(self, text: str) -> tuple[int, Key | None]:
        for index in range(2, len(text)):
            if "@" <= text[index] <= "~":
                parameters = text[2:index]
                return index + 1, _csi_key(text[index], parameters)
        return 0, None


_CONTROL_KEYS = {
    "\x01": "home",
    "\x03": "ctrl_c",
    "\x04": "ctrl_d",
    "\x05": "end",
    "\x07": "ctrl_g",
    "\x09": "ctrl_i",
    "\x0b": "ctrl_k",
    "\x0f": "ctrl_o",
    "\x10": "ctrl_p",
    "\x11": "ctrl_q",
    "\x15": "ctrl_u",
    "\x17": "ctrl_w",
}
_PASTE_START = "\x1b[200~"
_PASTE_END = "\x1b[201~"
_PASTE_MODE_ON = "\x1b[?2004h"
_PASTE_MODE_OFF = "\x1b[?2004l"
_MAX_OUTPUT_BOXES = 3
_COMPLETION_ROWS = 8
_MAX_OUTPUT_BOX_ROWS = 12
_PROMPT_ANSI = "\x1b[1;95m"
_APPROVAL_PROMPT_ANSI = "\x1b[1;91m"
# bold teal: the header of the box Ctrl+O expands, picked with Ctrl+I/Ctrl+P
_SELECTED_BOX_ANSI = "\x1b[1;38;5;37m"
_SPINNER_INTERVAL_SECONDS = 0.12
_BURST_WINDOW_SECONDS = 0.01
_SS3_KEYS = {
    "A": Key("up"),
    "B": Key("down"),
    "C": Key("right"),
    "D": Key("left"),
    "H": Key("home"),
    "F": Key("end"),
}


def _csi_key(final: str, parameters: str) -> Key | None:
    if final in _SS3_KEYS:
        return _SS3_KEYS[final]
    if final != "~":
        return None
    number = parameters.split(";")[0]
    if number in ("1", "7"):
        return Key("home")
    if number in ("4", "8"):
        return Key("end")
    if number == "3":
        return Key("delete")
    if number == "200":
        return Key("paste_start")
    if number == "201":
        return Key("paste_end")
    return None


class LineEditor:
    def __init__(
        self,
        *,
        history: list[str] | None = None,
        history_limit: int = 200,
    ) -> None:
        self.buffer = ""
        self.cursor = 0
        self._history = history if history is not None else []
        self._history_limit = history_limit
        self._history_index: int | None = None
        self._draft = ""

    @property
    def history(self) -> list[str]:
        return self._history

    def handle(self, key: Key) -> None:
        if key.kind in ("char", "paste"):
            self.insert(_printable(key.text))
        elif key.kind == "newline":
            self.insert("\n")
        elif key.kind == "left":
            self.cursor = max(0, self.cursor - 1)
        elif key.kind == "right":
            self.cursor = min(len(self.buffer), self.cursor + 1)
        elif key.kind == "home":
            self.cursor = 0
        elif key.kind == "end":
            self.cursor = len(self.buffer)
        elif key.kind == "backspace":
            self.backspace()
        elif key.kind == "delete":
            self.delete()
        elif key.kind == "up":
            self.history_previous()
        elif key.kind == "down":
            self.history_next()
        elif key.kind == "ctrl_u":
            self.buffer = self.buffer[self.cursor :]
            self.cursor = 0
        elif key.kind == "ctrl_k":
            self.buffer = self.buffer[: self.cursor]
        elif key.kind == "ctrl_w":
            self.delete_previous_word()

    def insert(self, text: str) -> None:
        self.buffer = self.buffer[: self.cursor] + text + self.buffer[self.cursor :]
        self.cursor += len(text)

    def backspace(self) -> None:
        if self.cursor == 0:
            return
        self.buffer = self.buffer[: self.cursor - 1] + self.buffer[self.cursor :]
        self.cursor -= 1

    def delete(self) -> None:
        if self.cursor >= len(self.buffer):
            return
        self.buffer = self.buffer[: self.cursor] + self.buffer[self.cursor + 1 :]

    def delete_previous_word(self) -> None:
        if self.cursor == 0:
            return
        end = self.cursor
        start = end
        while start > 0 and self.buffer[start - 1].isspace():
            start -= 1
        while start > 0 and not self.buffer[start - 1].isspace():
            start -= 1
        self.buffer = self.buffer[:start] + self.buffer[end:]
        self.cursor = start

    def history_previous(self) -> None:
        if not self._history:
            return
        if self._history_index is None:
            self._draft = self.buffer
            self._history_index = len(self._history) - 1
        elif self._history_index > 0:
            self._history_index -= 1
        self._load_history()

    def history_next(self) -> None:
        if self._history_index is None:
            return
        if self._history_index < len(self._history) - 1:
            self._history_index += 1
            self._load_history()
            return
        self._history_index = None
        self.buffer = self._draft
        self.cursor = len(self.buffer)

    def accept(self) -> str:
        text = self.buffer
        clean = text.strip()
        if clean and (not self._history or self._history[-1] != clean):
            self._history.append(clean)
            if len(self._history) > self._history_limit:
                del self._history[: len(self._history) - self._history_limit]
        self.clear()
        return text

    def clear(self) -> None:
        self.buffer = ""
        self.cursor = 0
        self._history_index = None
        self._draft = ""

    def set_text(self, text: str) -> None:
        self.buffer = text
        self.cursor = len(text)
        self._history_index = None

    def _load_history(self) -> None:
        assert self._history_index is not None
        self.buffer = self._history[self._history_index]
        self.cursor = len(self.buffer)


class Selector:
    def __init__(self, prompt: str, options: list[SelectOption]) -> None:
        if not options:
            raise ValueError("Selector requires at least one option.")
        self.prompt = prompt
        self.options = list(options)
        self.index = 0

    def move(self, delta: int) -> None:
        self.index = (self.index + delta) % len(self.options)

    def choose(self, number: int) -> int | None:
        if 1 <= number <= len(self.options):
            self.index = number - 1
            return self.index
        return None


def _selector_answer(selector: Selector, key: Key) -> tuple[bool, int | None]:
    """Apply ``key`` to ``selector``: whether it answered, and the answer it gave."""
    if key.kind == "up":
        selector.move(-1)
    elif key.kind == "down":
        selector.move(1)
    elif key.kind == "enter":
        return True, selector.index
    elif key.kind == "ctrl_c":
        return True, None
    elif key.kind == "char" and key.text.isdigit():
        number = int(key.text)
        if number == 0:
            return True, None
        chosen = selector.choose(number)
        if chosen is not None:
            return True, chosen
    return False, None


class InteractiveConsole(Protocol):
    def set_commands(self, commands: Sequence[Command]) -> None: ...

    def start(self) -> None: ...

    def poll(self, timeout: float) -> list[ConsoleAction]: ...

    def select(self, prompt: str, options: list[SelectOption]) -> int | None: ...

    def set_busy(self, busy: bool) -> None: ...

    def set_queued(self, count: int) -> None: ...

    def approve(self, request: ApprovalRequest) -> bool: ...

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


@dataclass
class OutputBox:
    """A collapsible block of tool output written into the transcript."""

    title: str
    lines: tuple[str, ...]
    expanded: bool = False


@dataclass
class _TranscriptEntry:
    """Transcript rows, kept while they can still be redrawn on screen."""

    rows: list[str]
    box: OutputBox | None = None
    final: bool = False


@dataclass
class _PendingApproval:
    request: ApprovalRequest
    event: threading.Event
    answer: bool = False

class TerminalConsole:
    _PROMPT = "fonck> "
    _APPROVAL_PROMPT = "Approve? [y/N] "

    def __init__(
        self,
        input_stream: TextIO | None = None,
        output_stream: TextIO | None = None,
    ) -> None:
        self._input = input_stream if input_stream is not None else sys.stdin
        self._output = output_stream if output_stream is not None else sys.stdout
        self._input_fd = self._input.fileno()
        self._history: list[str] = []
        self._editor = LineEditor(history=self._history)
        self._completion = CommandCompletion()
        self._decoder = KeyDecoder()
        self._events: queue.Queue[tuple[str, object]] = queue.Queue()
        self._status: StatusSnapshot | None = None
        self._busy = False
        self._queued = 0
        self._approval: _PendingApproval | None = None
        self._selector: Selector | None = None
        self._saved_editor: LineEditor | None = None
        self._approval_requests: list[_PendingApproval] = []
        self._lock = threading.Lock()
        self._saved_termios: list[object] | None = None
        self._started = False
        self._closed = False
        self._bottom_drawn = False
        self._bottom_cursor_row = 0
        self._needs_redraw = True
        self._outputs: list[OutputBox] = []
        self._entries: list[_TranscriptEntry] = []
        self._target: OutputBox | None = None
        self._spinner_index = 0
        self._spinner_next_at = 0.0

    def set_commands(self, commands: Sequence[Command]) -> None:
        self._completion.commands = tuple(commands)
        self._refresh_completion()

    def start(self) -> None:
        if self._started:
            return
        self._saved_termios = termios.tcgetattr(self._input_fd)
        tty.setraw(self._input_fd)
        self._write(_PASTE_MODE_ON)
        self._started = True
        self._needs_redraw = True

    def print(self, message: str) -> None:
        if self._closed or not self._started:
            self._write_direct(message)
            return
        self._events.put(("print", message))

    def print_styled(self, message: str, *, kind: str = "") -> None:
        self.print(style_message(message, kind))

    def print_output(self, title: str, lines: Sequence[str]) -> None:
        if self._closed or not self._started:
            self._write_direct(title)
            for line in lines:
                self._write_direct(f"  {line}")
            return
        self._events.put(("output", (title, tuple(lines))))

    def print_final(self, message: str) -> None:
        if self._closed or not self._started:
            self._write_direct(message)
            return
        self._events.put(("final", message))

    def print_skill(
        self,
        name: str,
        description: str,
        *,
        prefix: str = "",
    ) -> None:
        self.print(f"{prefix}{SKILL_NAME_ANSI}{name}{ANSI_RESET} - {description}")

    def update_status(self, snapshot: StatusSnapshot) -> None:
        if self._closed:
            return
        self._events.put(("status", snapshot))

    def suspend(self) -> None:
        pass

    def resume(self) -> None:
        pass

    def set_busy(self, busy: bool) -> None:
        if self._busy != busy:
            self._busy = busy
            self._needs_redraw = True
            if busy:
                self._spinner_index = 0

    def set_queued(self, count: int) -> None:
        if self._queued != count:
            self._queued = count
            self._needs_redraw = True

    def approve(self, request: ApprovalRequest) -> bool:
        pending = _PendingApproval(request=request, event=threading.Event())
        with self._lock:
            if self._closed:
                return False
            self._approval_requests.append(pending)
        self._events.put(("approval", pending))
        pending.event.wait()
        return pending.answer

    def select(self, prompt: str, options: list[SelectOption]) -> int | None:
        if self._closed or not self._started or not options:
            return None
        selector = Selector(prompt, options)
        self._selector = selector
        self._completion.clear()
        self._needs_redraw = True
        self._render_if_needed()
        try:
            return self._selector_loop(selector)
        finally:
            self._selector = None
            self._refresh_completion()
            self._needs_redraw = True
            self._render_if_needed()

    def _selector_loop(self, selector: Selector) -> int | None:
        """Read keys until one of them answers the numbered selector."""
        while True:
            data = self._await_selector_input()
            if data is None:
                continue
            if not data:
                return None
            for key in self._decoder.decode(data):
                handled, answer = _selector_answer(selector, key)
                if handled:
                    return answer
                self._needs_redraw = True
            self._render_if_needed()

    def _await_selector_input(self) -> bytes | None:
        """The next chunk typed into the selector, or None while nothing arrived."""
        try:
            ready, _, _ = select.select([self._input_fd], [], [], 0.05)
        except (OSError, ValueError):
            return None
        if not ready:
            return None
        return self._read_input()

    def poll(self, timeout: float) -> list[ConsoleAction]:
        if self._closed:
            return []
        actions: list[ConsoleAction] = []
        self._drain_events()
        self._tick_spinner()
        self._render_if_needed()
        try:
            ready, _, _ = select.select([self._input_fd], [], [], timeout)
        except (OSError, ValueError):
            ready = []
        if not ready:
            return actions
        data = self._read_input()
        if not data:
            return [ConsoleAction("exit")]
        for key in _burst_keys(self._decoder.decode(self._read_burst(data))):
            action = self._handle_key(key)
            if action is not None:
                actions.append(action)
        self._render_if_needed()
        return actions

    def close(self) -> None:
        if self._closed:
            return
        self._deny_approvals()
        if self._started:
            self._drain_for_close()
            self._write(_PASTE_MODE_OFF)
            if self._saved_termios is not None:
                termios.tcsetattr(
                    self._input_fd, termios.TCSANOW, self._saved_termios
                )
            self._started = False
        self._closed = True

    def _read_input(self) -> bytes:
        try:
            return os.read(self._input_fd, 4096)
        except OSError:
            return b""

    def _read_burst(self, first: bytes) -> bytes:
        """Collect the rest of a reception burst.

        Terminals without bracketed paste deliver a pasted block as a fast
        stream of raw keystrokes, so drain whatever is already pending instead
        of decoding the first read alone.
        """
        chunks = [first]
        while True:
            try:
                ready, _, _ = select.select(
                    [self._input_fd], [], [], _BURST_WINDOW_SECONDS
                )
            except (OSError, ValueError):
                break
            if not ready:
                break
            chunk = self._read_input()
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)

    def _write(self, text: str) -> None:
        self._output.write(text)
        self._output.flush()

    def _write_direct(self, message: str) -> None:
        lines = message.splitlines() or [""]
        self._write("".join(f"{line}\n" for line in lines))

    def _write_lines(self, message: str, *, final: bool = False) -> None:
        self._write_transcript(message, final=final)

    def _write_transcript(
        self,
        message: str,
        *,
        final: bool = False,
        box: OutputBox | None = None,
    ) -> None:
        """Write transcript rows, remembering the ones still open to a repaint."""
        width = self._content_width()
        rows = [
            row
            for line in (message.splitlines() or [""])
            for row in split_styled(line, width)
        ]
        entry = _TranscriptEntry(rows=rows, box=box, final=final)
        self._entries.append(entry)
        self._write(self._entry_text(entry))
        self._trim_entries()

    def _entry_text(self, entry: _TranscriptEntry) -> str:
        text = "".join(f"{row}\r\n" for row in entry.rows)
        if entry.final:
            return f"{FINAL_RESPONSE_ANSI}{text}{ANSI_RESET}"
        return text

    def _trim_entries(self) -> None:
        """Forget the rows the terminal has already pushed into its scrollback.

        Those rows can no longer be rewritten, so a box that lost its rows is
        simply no longer offered an in-place redraw.
        """
        capacity = max(1, shutil.get_terminal_size((80, 24)).lines)
        total = sum(len(entry.rows) for entry in self._entries)
        while self._entries and total > capacity:
            first = self._entries[0]
            excess = total - capacity
            if first.box is not None or len(first.rows) <= excess:
                self._entries.pop(0)
                total -= len(first.rows)
                continue
            del first.rows[:excess]
            total -= excess

    def _drain_events(self) -> None:
        while True:
            try:
                kind, payload = self._events.get_nowait()
            except queue.Empty:
                return
            if kind in ("print", "final"):
                self._write_above(str(payload), final=kind == "final")
            elif kind == "output" and isinstance(payload, tuple):
                self._push_output(str(payload[0]), tuple(payload[1]))
            elif kind == "status" and isinstance(payload, StatusSnapshot):
                if self._bottom_drawn:
                    self._clear_bottom()
                self._status = payload
                self._needs_redraw = True
            elif (
                kind == "approval"
                and isinstance(payload, _PendingApproval)
                and not payload.event.is_set()
            ):
                self._begin_approval(payload)

    def _write_above(
        self,
        message: str,
        *,
        final: bool = False,
        box: OutputBox | None = None,
    ) -> None:
        self._clear_bottom()
        self._write_transcript(message, final=final, box=box)
        self._needs_redraw = True

    def _begin_approval(self, pending: _PendingApproval) -> None:
        self._clear_bottom()
        self._saved_editor = self._editor
        self._editor = LineEditor()
        self._completion.clear()
        self._approval = pending
        request = pending.request
        lines = [request.title, *(f"{label}: {value}" for label, value in request.details)]
        self._write_lines("\n".join(lines))
        self._needs_redraw = True

    def _resolve_approval(self, answer: bool) -> None:
        pending = self._approval
        if pending is None:
            return
        with self._lock:
            try:
                self._approval_requests.remove(pending)
            except ValueError:
                pass
        pending.answer = answer
        pending.event.set()
        self._approval = None
        if self._saved_editor is not None:
            self._editor = self._saved_editor
            self._saved_editor = None
        self._refresh_completion()
        self._needs_redraw = True

    def _deny_approvals(self) -> None:
        with self._lock:
            pending = list(self._approval_requests)
            self._approval_requests.clear()
        for item in pending:
            item.answer = False
            item.event.set()

    def _drain_for_close(self) -> None:
        self._clear_bottom()
        while True:
            try:
                kind, payload = self._events.get_nowait()
            except queue.Empty:
                return
            if kind in ("print", "final"):
                self._write_lines(str(payload), final=kind == "final")
            elif kind == "output" and isinstance(payload, tuple):
                title, lines = payload
                box = OutputBox(str(title), tuple(lines))
                self._write_lines(self._box_header(box))
            elif kind == "status" and isinstance(payload, StatusSnapshot):
                self._status = payload
            elif kind == "approval" and isinstance(payload, _PendingApproval):
                payload.answer = False
                payload.event.set()

    def _render_if_needed(self) -> None:
        if self._needs_redraw and not self._closed and self._started:
            self._draw_bottom()
            self._needs_redraw = False

    def _clear_bottom(self) -> None:
        if not self._bottom_drawn:
            return
        rows = self._bottom_cursor_row
        move_up = f"\x1b[{rows}A" if rows else ""
        self._write(f"\r{move_up}\r\x1b[J")
        self._bottom_drawn = False
        self._bottom_cursor_row = 0

    def _draw_bottom(self) -> None:
        limit = self._content_width()
        self._clear_bottom()
        status = None
        if self._status is not None:
            bar = status_bar(render_status(self._status), limit)
            status = f"{STATUS_ANSI}{bar}{ANSI_RESET}"
        rows, cursor_row, cursor_column = self._bottom_block(status, limit)
        parts = ["\r\n".join(rows)]
        below = len(rows) - 1 - cursor_row
        if below:
            parts.append(f"\x1b[{below}A")
        parts.append("\r")
        if cursor_column:
            parts.append(f"\x1b[{cursor_column}C")
        self._write("".join(parts))
        self._bottom_drawn = True
        self._bottom_cursor_row = cursor_row

    def _bottom_block(
        self,
        status: str | None,
        limit: int,
    ) -> tuple[list[str], int, int]:
        rows: list[str] = [status] if status is not None else []
        if self._selector is not None:
            cursor_row = len(rows)
            rows.extend(self._selector_display(limit))
            return rows, cursor_row, 0
        approval = self._approval is not None
        label = self._APPROVAL_PROMPT if approval else self._PROMPT
        prompt_rows, cursor_row, cursor_column = _prompt_layout(
            label,
            self._editor.buffer,
            self._editor.cursor,
            max(1, limit - len(label)),
            label_ansi=_APPROVAL_PROMPT_ANSI if approval else _PROMPT_ANSI,
        )
        offset = len(rows)
        rows.extend(prompt_rows)
        hint = fit_styled(self._hint_text(), limit)
        if hint:
            rows.append(hint)
        if self._completion.active:
            rows.extend(self._completion_display(limit, len(rows)))
        return rows, offset + cursor_row, cursor_column

    def _completion_display(self, limit: int, used_rows: int) -> list[str]:
        """The drop-down rows: a scrolling window of the matching commands."""
        completion = self._completion
        total = len(completion.options)
        budget = self._completion_budget(used_rows)
        if not total or budget <= 0:
            return []
        size = total if total <= budget else max(1, budget - 2)
        view = completion.window(size)
        if view is None:
            return []
        name_width = max(len(command.name) for command in completion.options)
        rows: list[str] = []
        if view.start > 0:
            rows.append(_dim(_fit(f"  … {view.start} above", limit)))
        for offset, command in enumerate(view.options):
            marker = ">" if view.start + offset == view.index else " "
            rows.append(
                self._completion_option_line(f"{marker} ", command, limit, name_width)
            )
        hidden = total - view.end
        if hidden > 0:
            rows.append(_dim(_fit(f"  … {hidden} more", limit)))
        return rows[:budget]

    def _completion_budget(self, used_rows: int) -> int:
        """Rows the drop-down may take, keeping the prompt and status on screen."""
        size = shutil.get_terminal_size((80, 24))
        return min(_COMPLETION_ROWS, max(1, size.lines - used_rows - 1))

    def _completion_option_line(
        self,
        prefix: str,
        command: Command,
        width: int,
        name_width: int,
    ) -> str:
        room = max(0, width - len(prefix))
        name = _fit(command.name.ljust(name_width), room)
        styled = f"{prefix}{SKILL_NAME_ANSI}{name}{ANSI_RESET}"
        available = room - len(name) - 2
        if available <= 0 or len(command.name) > room:
            return styled
        return f"{styled}  {_fit(command.description, available)}"

    def _content_width(self) -> int:
        """Columns a transcript row may use, leaving the last cell free."""
        size = shutil.get_terminal_size((80, 24))
        return max(1, max(20, size.columns) - 1)

    def _box_budget(self) -> int:
        """Rows an expanded box body may take, so the prompt stays visible."""
        size = shutil.get_terminal_size((80, 24))
        return max(1, min(size.lines - 4, _MAX_OUTPUT_BOX_ROWS))

    def _box_header(self, box: OutputBox) -> str:
        """The one-line header: chevron plus the title, dimmed to fit.

        The box the selector sits on is drawn in teal instead, so Ctrl+I and
        Ctrl+P show where Ctrl+O would act.
        """
        marker = "▾" if box.expanded else "▸"
        text = _fit(f"{marker} {box.title}", self._content_width())
        if box is self._target:
            return f"{_SELECTED_BOX_ANSI}{text}{ANSI_RESET}"
        return _dim(text)

    def _box_rows(self, box: OutputBox) -> list[str]:
        """Rows for one box: a header always, plus its body when expanded."""
        width = self._content_width()
        rows = [self._box_header(box)]
        if not box.expanded:
            return rows
        capacity = self._box_budget() - 1
        hidden = len(box.lines) - capacity
        visible = max(0, capacity - 1) if hidden > 0 else capacity
        for line in box.lines[:visible]:
            rows.append(_dim(_fit(f"  {line}", width)))
        if hidden > 0:
            rows.append(_dim(_fit(f"  … {hidden} more lines", width)))
        return rows

    def _print_box(self, box: OutputBox) -> None:
        """Write a box into the transcript, in order with the other chat output."""
        self._write_above("\n".join(self._box_rows(box)), box=box)

    def _bottom_rows(self) -> int:
        """Rows the pinned block takes, so an in-place box fits above it."""
        status = " " if self._status is not None else None
        rows, _, _ = self._bottom_block(status, self._content_width())
        return len(rows)

    def _transcript_view_rows(self) -> int:
        """Transcript rows visible on screen above the pinned block."""
        size = shutil.get_terminal_size((80, 24))
        return max(1, size.lines - self._bottom_rows())

    def _repaint_box(self, box: OutputBox) -> bool:
        """Redraw a box where it was written, in place.

        Rows the terminal already pushed into its scrollback cannot be touched,
        so this works only while the box is still on the live screen. Returning
        False means the caller has to append the box below instead.
        """
        index = next(
            (index for index, entry in enumerate(self._entries) if entry.box is box),
            None,
        )
        if index is None:
            return False
        entry = self._entries[index]
        tail = self._entries[index + 1 :]
        up = len(entry.rows) + sum(len(later.rows) for later in tail)
        if up > self._transcript_view_rows():
            # the header is above the live screen: stop tracking it
            entry.box = None
            return False
        entry.rows = self._box_rows(box)
        for later in tail:
            if later.box is not None:
                later.rows = self._box_rows(later.box)
        self._clear_bottom()
        parts = [f"\r\x1b[{up}A\r\x1b[J{ANSI_RESET}", self._entry_text(entry)]
        parts.extend(self._entry_text(later) for later in tail)
        self._write("".join(parts))
        self._trim_entries()
        self._needs_redraw = True
        return True

    def _selector_display(self, width: int) -> list[str]:
        assert self._selector is not None
        selector = self._selector
        lines = [_fit(selector.prompt, width)]
        for index, (label, description) in enumerate(selector.options):
            marker = ">" if index == selector.index else " "
            prefix = f"{marker} {index + 1}. "
            lines.append(self._selector_option_line(prefix, label, description, width))
        lines.append(
            _fit("↑/↓ select · Enter load · 1-9 quick select · Ctrl+C cancel", width)
        )
        return lines

    def _selector_option_line(
        self,
        prefix: str,
        label: str,
        description: str,
        width: int,
    ) -> str:
        remaining = max(0, width - len(prefix))
        label_text = _fit(label, remaining)
        styled = f"{prefix}{SKILL_NAME_ANSI}{label_text}{ANSI_RESET}"
        if len(label) > remaining or not description:
            return styled
        separator = " - "
        available = remaining - len(label_text) - len(separator)
        if available <= 0:
            return styled
        return f"{styled}{separator}{_fit(description, available)}"

    def _hint_text(self) -> str:
        if self._approval is not None:
            suffix = f" | {self._queued} queued" if self._queued else ""
            return f"Type y/yes or n/no, then Enter (Ctrl+C denies){suffix}"
        if self._busy:
            return f"{self._thinking_text()}{self._busy_suffix()}"
        if self._completion.active:
            return "↑/↓ select · Tab complete · Enter accept and run"
        if self._outputs:
            return "Ctrl+O toggles the selected block · Ctrl+I/Ctrl+P picks another"
        return ""

    def _thinking_text(self) -> str:
        """Spinner plus the step the agent is on, so work in flight is visible."""
        frame = spinner_frame(self._spinner_index)
        step = self._status.step if self._status is not None else ""
        return f"{STATUS_SPINNER_ANSI}{frame}{ANSI_RESET} {step or 'Working…'}"

    def _busy_suffix(self) -> str:
        if self._queued:
            return f" | {self._queued} queued | Ctrl+G or Ctrl+Q clears queue"
        return " | type a prompt and press Enter to queue it"

    def _tick_spinner(self) -> None:
        """Advance the thinking animation while an objective is running."""
        now = time.monotonic()
        if not self._busy:
            self._spinner_next_at = now + _SPINNER_INTERVAL_SECONDS
            return
        if now < self._spinner_next_at:
            return
        self._spinner_index += 1
        self._spinner_next_at = now + _SPINNER_INTERVAL_SECONDS
        self._needs_redraw = True

    def _handle_key(self, key: Key) -> ConsoleAction | None:
        if self._completion.active and key.kind in _COMPLETION_KEYS:
            return self._handle_completion_key(key)
        if key.kind == "ctrl_i":
            # Ctrl+I/Ctrl+P move the selector, so no chord has to be held
            # down and the arrows keep belonging to the prompt
            self._select_box(-1)
            return None
        if key.kind == "ctrl_p":
            self._select_box(1)
            return None
        if key.kind == "ctrl_o":
            self._toggle_target()
            return None
        if key.kind in _EDIT_KEYS:
            self._editor.handle(key)
            self._refresh_completion()
            self._needs_redraw = True
            return None
        if key.kind == "enter":
            return self._handle_enter()
        if key.kind == "ctrl_c":
            return self._handle_ctrl_c()
        if key.kind == "ctrl_d":
            return self._handle_ctrl_d()
        if key.kind in ("ctrl_g", "ctrl_q", "clear_queue"):
            return self._handle_clear_queue()
        return None

    def _handle_completion_key(self, key: Key) -> ConsoleAction | None:
        """Keys the drop-down owns while it is open.

        Tab completes into the prompt, Enter completes and submits, and the
        arrows move the highlight instead of browsing history.
        """
        if key.kind == "enter":
            self._accept_completion()
            return self._handle_enter()
        if key.kind == "ctrl_i":
            self._accept_completion()
            return None
        self._completion.move(-1 if key.kind == "up" else 1)
        self._needs_redraw = True
        return None

    def _accept_completion(self) -> None:
        """Put the highlighted command in the prompt, without submitting it."""
        text = self._completion.accept()
        if not text:
            return
        self._editor.set_text(text)
        self._refresh_completion()
        self._needs_redraw = True

    def _refresh_completion(self) -> None:
        self._completion.refresh(self._editor.buffer)

    def _handle_enter(self) -> ConsoleAction | None:
        text = self._editor.accept()
        self._refresh_completion()
        if self._approval is not None:
            self._resolve_approval(text.strip().lower() in {"y", "yes"})
            return None
        self._needs_redraw = True
        clean = text.strip()
        if not clean:
            return None
        self._clear_outputs()
        return ConsoleAction("submit", clean)

    def _handle_ctrl_c(self) -> ConsoleAction | None:
        if self._approval is not None:
            self._resolve_approval(False)
            return None
        if self._busy:
            return ConsoleAction("clear_queue")
        if self._editor.buffer:
            self._editor.clear()
            self._refresh_completion()
            self._needs_redraw = True
            return None
        return ConsoleAction("exit")

    def _handle_ctrl_d(self) -> ConsoleAction | None:
        if self._approval is not None:
            return None
        if self._busy:
            return ConsoleAction("clear_queue")
        if self._editor.buffer:
            self._editor.delete()
            self._refresh_completion()
            self._needs_redraw = True
            return None
        if self._queued:
            return ConsoleAction("clear_queue")
        return ConsoleAction("exit")

    def _handle_clear_queue(self) -> ConsoleAction | None:
        if self._approval is not None:
            return None
        if self._busy or self._queued:
            return ConsoleAction("clear_queue")
        return None

    def _push_output(self, title: str, lines: tuple[str, ...]) -> None:
        box = OutputBox(title=title, lines=lines)
        self._outputs.append(box)
        del self._outputs[:-_MAX_OUTPUT_BOXES]
        # a fresh box is where the selector and Ctrl+O point again, so the
        # highlight has to leave the box that held it
        previous = self._target
        self._target = box
        self._print_box(box)
        if previous is not None and previous is not box:
            self._repaint_selection(previous, box)

    def _clear_outputs(self) -> None:
        if not self._outputs:
            return
        self._outputs.clear()
        self._target = None
        self._needs_redraw = True

    def _toggle_target(self) -> None:
        """Expand or collapse the box the selector currently points at."""
        if self._target is not None:
            self._set_expanded(self._target, not self._target.expanded)

    def _select_box(self, step: int) -> None:
        """Move the teal highlight to the neighbouring box, leaving it closed."""
        box = self._target
        if box is None or box not in self._outputs:
            return
        index = self._outputs.index(box)
        moved = max(0, min(len(self._outputs) - 1, index + step))
        if moved == index:
            return
        self._target = self._outputs[moved]
        self._repaint_selection(box, self._target)

    def _repaint_selection(self, previous: OutputBox, current: OutputBox) -> None:
        """Swap the highlight: the earlier box comes first, the rest follow.

        Repainting one box also rewrites every box still tracked below it, so
        the earliest of the two is enough. A box that already scrolled into the
        scrollback cannot be touched: it simply keeps the colour it was drawn
        with instead of being appended a second time.
        """
        self._needs_redraw = True
        tracked: list[tuple[int, OutputBox]] = []
        for index, entry in enumerate(self._entries):
            box = entry.box
            if box is None or (box is not previous and box is not current):
                continue
            tracked.append((index, box))
        for _index, box in sorted(tracked, key=lambda item: item[0]):
            if self._repaint_box(box):
                return

    def _set_expanded(self, box: OutputBox, expanded: bool) -> None:
        if box.expanded == expanded:
            return
        box.expanded = expanded
        if not self._repaint_box(box):
            # the box scrolled out of reach: fall back to appending it below
            self._print_box(box)


_COMPLETION_KEYS = frozenset({"up", "down", "ctrl_i", "enter"})

_EDIT_KEYS = frozenset(
    {
        "char",
        "paste",
        "newline",
        "left",
        "right",
        "home",
        "end",
        "backspace",
        "delete",
        "up",
        "down",
        "ctrl_u",
        "ctrl_k",
        "ctrl_w",
    }
)


def _dim(text: str) -> str:
    return f"{OUTPUT_ANSI}{text}{ANSI_RESET}"


def _fit(text: str, width: int) -> str:
    return fit_text(text, width)


def _normalize_paste(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _burst_keys(keys: list[Key]) -> list[Key]:
    """Treat a multi-key burst as pasted text: every enter in it is a newline.

    Without bracketed paste a pasted block arrives as raw keystrokes, so every
    line break in it is a plain ``\r`` glued to the neighbouring characters. A
    burst holding more than one key is therefore a paste, and none of its
    enters submit — including a trailing one, so a clipboard that ends with a
    line break does not submit by itself. Only an enter that arrives on its own,
    after the paste, submits the prompt. A ``\r\n`` pair is one line break.
    """
    if len(keys) < 2:
        return keys
    result: list[Key] = []
    for index, key in enumerate(keys):
        if key.kind != "enter":
            result.append(key)
        elif index + 1 < len(keys) and keys[index + 1].kind == "newline":
            continue
        else:
            result.append(Key("newline"))
    return result


def _printable(text: str) -> str:
    kept: list[str] = []
    for char in text:
        if char == "\n":
            kept.append(char)
        elif char == "\t":
            kept.append(" ")
        elif char.isprintable():
            kept.append(char)
    return "".join(kept)


def _partial_marker_length(text: str, marker: str) -> int:
    for size in range(min(len(text), len(marker) - 1), 0, -1):
        if text.endswith(marker[:size]):
            return size
    return 0


def _wrap_line(line: str, per_row: int) -> list[str]:
    width = max(1, per_row)
    return [line[start : start + width] for start in range(0, len(line), width)] or [""]


def _prompt_layout(
    label: str,
    buffer: str,
    cursor: int,
    per_row: int,
    *,
    label_ansi: str = "",
) -> tuple[list[str], int, int]:
    indent = " " * len(label)
    styled_label = f"{label_ansi}{label}{ANSI_RESET}" if label_ansi else label
    rows: list[str] = []
    cursor_row = 0
    cursor_column = len(label)
    start = 0
    pending = True
    for index, line in enumerate(buffer.split("\n")):
        segments = _wrap_line(line, per_row)
        first_row = len(rows)
        for position, segment in enumerate(segments):
            prefix = styled_label if index == 0 and position == 0 else indent
            rows.append(f"{prefix}{segment}")
        if pending and cursor <= start + len(line):
            offset = cursor - start
            position = min(offset // max(1, per_row), len(segments) - 1)
            cursor_row = first_row + position
            cursor_column = len(label) + offset - position * max(1, per_row)
            pending = False
        start += len(line) + 1
    return rows, cursor_row, cursor_column
