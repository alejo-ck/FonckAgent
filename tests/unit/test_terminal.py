import os
import termios
import threading
import tty

import pytest

from fonck_agent.commands import COMMANDS
from fonck_agent.completion import CommandCompletion
from fonck_agent.models.base import TokenUsage
from fonck_agent.terminal import (
    _PROMPT_ANSI,
    _SELECTED_BOX_ANSI,
    ConsoleAction,
    Key,
    KeyDecoder,
    LineEditor,
    OutputBox,
    Selector,
    TerminalConsole,
    _burst_keys,
    _PendingApproval,
)
from fonck_agent.tools.base import ApprovalRequest
from fonck_agent.ui import (
    ANSI_RESET,
    FINAL_RESPONSE_ANSI,
    OUTPUT_ANSI,
    SKILL_NAME_ANSI,
    SPINNER_FRAMES,
    STATUS_ANSI,
    STATUS_SPINNER_ANSI,
    TOOL_CALL_ANSI,
    StatusSnapshot,
    render_status,
)


class _NoopInput:
    def fileno(self) -> int:
        return 0


class _CaptureOutput:
    def __init__(self) -> None:
        self.data = ""

    def write(self, text: str) -> None:
        self.data += text

    def flush(self) -> None:
        pass


class _Screen:
    """Small ANSI screen model covering the sequences used by TerminalConsole."""

    def __init__(self, rows: int, columns: int) -> None:
        self.rows = [[" "] * columns for _ in range(rows)]
        # the SGR parameters each cell was written with, for colour assertions
        self.styles = [[""] * columns for _ in range(rows)]
        self.columns = columns
        self.row = rows - 1
        self.column = 0
        self.saved = (self.row, self.column)
        self.style = ""

    def feed(self, data: str) -> None:
        index = 0
        while index < len(data):
            char = data[index]
            if char == "\x1b":
                index = self._consume_escape(data, index)
                continue
            if char == "\r":
                self.column = 0
            elif char == "\n":
                self._line_feed()
            else:
                self.rows[self.row][self.column] = char
                self.styles[self.row][self.column] = self.style
                self.column += 1
            index += 1

    def lines(self) -> list[str]:
        return ["".join(row).rstrip() for row in self.rows]

    def style_of(self, row: int, column: int) -> str:
        return self.styles[row][column]

    def _consume_escape(self, data: str, index: int) -> int:
        next_char = data[index + 1]
        if next_char == "7":
            self.saved = (self.row, self.column)
            return index + 2
        if next_char == "8":
            self.row, self.column = self.saved
            return index + 2
        assert next_char == "["
        end = index + 2
        while not ("@" <= data[end] <= "~"):
            end += 1
        final = data[end]
        parameters = data[index + 2 : end]
        if final == "m":
            self.style = "" if parameters in ("", "0") else parameters
            return end + 1
        if parameters.startswith("?"):
            return end + 1
        amount = int(parameters) if parameters else 1
        if final == "A":
            self.row = max(0, self.row - amount)
        elif final == "C":
            self.column = min(self.columns - 1, self.column + amount)
        elif final == "D":
            self.column = max(0, self.column - amount)
        elif final == "J":
            self._clear_to_end()
        return end + 1

    def _line_feed(self) -> None:
        self.row += 1
        if self.row >= len(self.rows):
            self.rows.pop(0)
            self.rows.append([" "] * self.columns)
            self.styles.pop(0)
            self.styles.append([""] * self.columns)
            self.row = len(self.rows) - 1

    def _clear_to_end(self) -> None:
        for row in range(self.row, len(self.rows)):
            start = self.column if row == self.row else 0
            for column in range(start, self.columns):
                self.rows[row][column] = " "
                self.styles[row][column] = ""


def _keys(data: bytes) -> list[str]:
    return [key.kind for key in KeyDecoder().decode(data)]


def _type(editor: LineEditor, data: bytes) -> None:
    for key in KeyDecoder().decode(data):
        editor.handle(key)


def _submit(editor: LineEditor, text: str) -> str:
    editor.set_text(text)
    return editor.accept()


def test_left_and_right_arrows_move_cursor_and_insert_at_position() -> None:
    editor = LineEditor()
    _type(editor, b"abc")
    _type(editor, b"\x1b[D\x1b[D")

    assert editor.cursor == 1

    _type(editor, b"X")
    assert editor.buffer == "aXbc"
    assert editor.cursor == 2

    _type(editor, b"\x1b[C")
    _type(editor, b"Y")
    assert editor.buffer == "aXbYc"
    assert editor.cursor == 4


def test_ss3_arrows_home_end_and_delete_keys_edit_buffer() -> None:
    editor = LineEditor()
    editor.set_text("abcd")

    _type(editor, b"\x1bOD")  # left arrow (SS3)
    _type(editor, b"\x1b[3~")  # delete
    assert editor.buffer == "abc"

    _type(editor, b"\x1bOH")  # home (SS3)
    _type(editor, b"_")
    assert editor.buffer == "_abc"

    _type(editor, b"\x1bOF")  # end (SS3)
    _type(editor, b"Z")
    assert editor.buffer == "_abcZ"
    assert editor.cursor == len(editor.buffer)


def test_up_and_down_arrows_browse_history_and_restore_draft() -> None:
    editor = LineEditor()
    assert _submit(editor, "first") == "first"
    assert _submit(editor, "second") == "second"
    editor.set_text("draft")

    _type(editor, b"\x1b[A")
    assert editor.buffer == "second"
    assert editor.cursor == len("second")

    _type(editor, b"\x1b[A")
    assert editor.buffer == "first"

    _type(editor, b"\x1b[B")
    assert editor.buffer == "second"

    _type(editor, b"\x1b[B")
    assert editor.buffer == "draft"
    assert editor.cursor == len("draft")


def test_recalled_history_can_be_cursor_edited_and_duplicates_are_not_stored() -> None:
    editor = LineEditor()
    _submit(editor, "first")
    _submit(editor, "second")

    _type(editor, b"\x1b[A")
    _type(editor, b"\x1b[D")
    _type(editor, b"X")
    assert editor.buffer == "seconXd"
    assert editor.accept() == "seconXd"

    _submit(editor, "seconXd")
    assert editor.history == ["first", "second", "seconXd"]


def test_control_editing_keys_and_backspace_boundaries() -> None:
    editor = LineEditor()
    editor.set_text("alpha beta")
    _type(editor, b"\x17")
    assert editor.buffer == "alpha "
    assert editor.cursor == len("alpha ")

    _type(editor, b"\x15")
    assert editor.buffer == ""
    assert editor.cursor == 0

    _type(editor, b"\x7f")
    assert editor.buffer == ""

    editor.set_text("one two")
    _type(editor, b"\x01\x0b")
    assert editor.buffer == ""
    assert editor.cursor == 0


def test_ctrl_cursor_keys_map_to_home_end_and_queue_cancel_keys_decode() -> None:
    assert _keys(b"\x01\x05\x07\x11\x03\x04") == [
        "home",
        "end",
        "ctrl_g",
        "ctrl_q",
        "ctrl_c",
        "ctrl_d",
    ]
    assert _keys(b"\x1bc\x1bD") == ["clear_queue", "clear_queue"]


def test_decoder_handles_partial_utf8_and_partial_escape_sequences() -> None:
    utf8_decoder = KeyDecoder()
    assert utf8_decoder.decode(b"\xc3") == []
    keys = utf8_decoder.decode(b"\xa9")
    assert [(key.kind, key.text) for key in keys] == [("char", "é")]

    arrow_decoder = KeyDecoder()
    assert arrow_decoder.decode(b"\x1b[") == []
    keys = arrow_decoder.decode(b"D")
    assert [key.kind for key in keys] == ["left"]


def test_final_message_is_colorized_above_prompt() -> None:
    output = _CaptureOutput()
    console = TerminalConsole(_NoopInput(), output)
    console._started = True

    console.print_final("Task done\nSecond line")
    console._drain_events()

    assert output.data == (
        f"{FINAL_RESPONSE_ANSI}Task done\r\nSecond line\r\n{ANSI_RESET}"
    )
    screen = _Screen(rows=6, columns=80)
    screen.feed(output.data)
    lines = screen.lines()
    assert "Task done" in lines
    assert "Second line" in lines


def test_idle_prompt_at_bottom_keeps_cursor_on_prompt(monkeypatch) -> None:
    monkeypatch.setattr(
        "fonck_agent.terminal.shutil.get_terminal_size",
        lambda *_: os.terminal_size((80, 8)),
    )
    output = _CaptureOutput()
    console = TerminalConsole(_NoopInput(), output)
    screen = _Screen(rows=4, columns=80)

    console._draw_bottom()
    screen.feed(output.data)

    lines = screen.lines()
    assert lines[-1].startswith("fonck>")
    assert screen.row == len(screen.rows) - 1


def test_selector_wraps_and_resolves_numbered_choices() -> None:
    selector = Selector("Pick one:", [("first", ""), ("second", "")])

    selector.move(-1)
    assert selector.index == 1

    assert selector.choose(1) == 0
    assert selector.index == 0
    assert selector.choose(3) is None


def test_terminal_selector_handles_arrows_numbers_and_cancel(monkeypatch) -> None:
    monkeypatch.setattr(
        "fonck_agent.terminal.shutil.get_terminal_size",
        lambda *_: os.terminal_size((80, 8)),
    )
    read_fd, write_fd = os.pipe()
    input_stream = os.fdopen(read_fd, "rb", buffering=0)
    output = _CaptureOutput()
    console = TerminalConsole(input_stream, output)
    console._started = True
    options = [("alpha", "Demo skill"), ("demo", "Demo skill")]

    try:
        os.write(write_fd, b"\x1b[B\r")
        assert console.select("Select a skill to load:", options) == 1

        os.write(write_fd, b"2")
        assert console.select("Select a skill to load:", options) == 1

        os.write(write_fd, b"0")
        assert console.select("Select a skill to load:", options) is None

        os.write(write_fd, b"\x03")
        assert console.select("Select a skill to load:", options) is None
    finally:
        os.close(write_fd)
        input_stream.close()

    assert "Select a skill to load:" in output.data
    assert (
        f"> 1. {SKILL_NAME_ANSI}alpha{ANSI_RESET} - Demo skill" in output.data
    )
    assert "Enter load" in output.data


def test_terminal_print_skill_highlights_name() -> None:
    output = _CaptureOutput()
    console = TerminalConsole(_NoopInput(), output)
    console._started = True

    console.print_skill("alpha", "Demo skill", prefix="1. ")
    console._drain_events()

    assert output.data == (
        f"1. {SKILL_NAME_ANSI}alpha{ANSI_RESET} - Demo skill\r\n"
    )


def test_arrow_redraw_at_bottom_keeps_cursor_on_prompt_without_duplicate_status(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "fonck_agent.terminal.shutil.get_terminal_size",
        lambda *_: os.terminal_size((80, 8)),
    )
    output = _CaptureOutput()
    console = TerminalConsole(_NoopInput(), output)
    console._status = _status_snapshot()
    console._busy = True
    console._editor.set_text("hello")
    console._editor.cursor = 2
    screen = _Screen(rows=6, columns=80)

    console._draw_bottom()
    screen.feed(output.data)
    output.data = ""

    lines = screen.lines()
    assert sum(line.startswith("session s1") for line in lines) == 1
    status_line = next(line for line in lines if line.startswith("session s1"))
    assert "fonck 0.1.0" in status_line
    assert any("Working" in line for line in lines)
    prompt_row = next(
        index for index, line in enumerate(lines) if line.startswith("fonck> hello")
    )
    assert screen.row == prompt_row
    assert screen.column == len("fonck> ") + 2

    console._editor.cursor = 1
    console._draw_bottom()
    screen.feed(output.data)

    lines = screen.lines()
    assert sum(line.startswith("session s1") for line in lines) == 1
    assert any("Working" in line for line in lines)
    prompt_row = next(
        index for index, line in enumerate(lines) if line.startswith("fonck> hello")
    )
    assert screen.row == prompt_row
    assert screen.column == len("fonck> ") + 1


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (b"\x1b[200~a\r\nb\x1b[201~", [("paste", "a\nb")]),
        (b"\x1b[200~a\rb\x1b[201~", [("paste", "a\nb")]),
        (b"\x1b[200~a\nb\n\x1b[201~", [("paste", "a\nb\n")]),
        (b"\x1b[200~\x1b[201~", [("paste", "")]),
        (b"\x1b[200~one\x1b[31mtwo\x1b[201~", [("paste", "one\x1b[31mtwo")]),
        (b"\x1b[200~a\x1b[201~x", [("paste", "a"), ("char", "x")]),
    ],
)
def test_bracketed_paste_decodes_into_one_verbatim_key(
    data: bytes,
    expected: list[tuple[str, str]],
) -> None:
    keys = KeyDecoder().decode(data)

    assert [(key.kind, key.text) for key in keys] == expected


def test_paste_split_across_chunks_still_yields_one_key() -> None:
    decoder = KeyDecoder()

    assert decoder.decode(b"\x1b[20") == []
    assert decoder.decode(b"0~first\r") == []
    assert decoder.decode(b"\nsecond\x1b[20") == []
    keys = decoder.decode(b"1~")

    assert [(key.kind, key.text) for key in keys] == [("paste", "first\nsecond")]


def test_start_enables_and_close_disables_bracketed_paste(monkeypatch) -> None:
    monkeypatch.setattr(termios, "tcgetattr", lambda _fd: ["saved"])
    monkeypatch.setattr(termios, "tcsetattr", lambda *_args: None)
    monkeypatch.setattr(tty, "setraw", lambda _fd: None)
    output = _CaptureOutput()
    console = TerminalConsole(_NoopInput(), output)

    console.start()
    console.close()

    assert output.data == "\x1b[?2004h\x1b[?2004l"


def test_editor_paste_inserts_multiline_text_at_cursor() -> None:
    editor = LineEditor()
    editor.set_text("ab")
    editor.cursor = 1
    (key,) = KeyDecoder().decode(b"\x1b[200~two\r\nlines\x1b[201~")

    editor.handle(key)

    assert editor.buffer == "atwo\nlinesb"
    assert editor.cursor == len("atwo\nlines")


def test_editor_paste_drops_control_characters() -> None:
    editor = LineEditor()
    (key,) = KeyDecoder().decode(b"\x1b[200~a\x1b[31m\x07b\x1b[201~")

    editor.handle(key)

    assert editor.buffer == "a[31mb"


def test_console_paste_fills_prompt_and_requests_redraw() -> None:
    console = TerminalConsole(_NoopInput(), _CaptureOutput())

    for key in KeyDecoder().decode(b"\x1b[200~hello\r\nworld\x1b[201~"):
        console._handle_key(key)

    assert console._editor.buffer == "hello\nworld"
    assert console._needs_redraw


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (b"a\r", ["char", "enter"]),
        (b"a\n", ["char", "newline"]),
        (b"a\x1b\r", ["char", "newline"]),
        (b"a\x1b\n", ["char", "newline"]),
    ],
)
def test_newline_keys_decode_while_enter_still_submits(
    data: bytes,
    expected: list[str],
) -> None:
    assert _keys(data) == expected


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (b"a\nb", "a\nb"),
        (b"a\x1b\rb", "a\nb"),
        (b"a\x1b\nb", "a\nb"),
        (b"\x1b[200~a\tb\x1b[201~", "a b"),
        (b"x\x1b[200~one\r\ntwo\x1b[201~", "xone\ntwo"),
    ],
)
def test_editor_builds_multiline_buffers(data: bytes, expected: str) -> None:
    editor = LineEditor()

    _type(editor, data)

    assert editor.buffer == expected


def test_editor_edits_across_a_newline() -> None:
    editor = LineEditor()
    _type(editor, b"ab\ncd")

    _type(editor, b"\x1b[D\x1b[D\x1b[D")
    assert editor.cursor == 2

    _type(editor, b"\x7f")
    assert editor.buffer == "a\ncd"

    _type(editor, b"\x1b[C\x1b[C")
    assert editor.cursor == 3

    _type(editor, b"\x0b")
    assert editor.buffer == "a\nc"

    editor.set_text("ab\ncd")
    editor.cursor = 3
    _type(editor, b"\x7f")
    assert editor.buffer == "abcd"


def _status_snapshot(*, step: str = "") -> StatusSnapshot:
    return StatusSnapshot(
        session_id="s1",
        model_label="model",
        iteration=1,
        max_iterations=2,
        context_tokens=20,
        context_limit_tokens=200,
        session_usage=TokenUsage(
            prompt_tokens=30,
            completion_tokens=4,
            total_tokens=34,
            cache_hit_tokens=10,
            cache_miss_tokens=20,
        ),
        version="0.1.0",
        step=step,
    )


def test_multiline_prompt_renders_indented_rows_and_keeps_cursor_on_its_row(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "fonck_agent.terminal.shutil.get_terminal_size",
        lambda *_: os.terminal_size((80, 8)),
    )
    output = _CaptureOutput()
    console = TerminalConsole(_NoopInput(), output)
    console._status = _status_snapshot()
    console._busy = True
    console._editor.set_text("one\ntwo")
    screen = _Screen(rows=6, columns=80)

    console._draw_bottom()
    screen.feed(output.data)
    output.data = ""

    lines = screen.lines()
    assert sum(line.startswith("session s1") for line in lines) == 1
    assert any("Working" in line for line in lines)
    first_row = next(
        index for index, line in enumerate(lines) if line.startswith("fonck> one")
    )
    second_row = next(
        index for index, line in enumerate(lines) if line == " " * len("fonck> ") + "two"
    )
    assert second_row == first_row + 1
    assert (screen.row, screen.column) == (second_row, len("fonck> ") + 3)

    console._editor.cursor = 1
    console._draw_bottom()
    screen.feed(output.data)

    lines = screen.lines()
    assert sum(line.startswith("session s1") for line in lines) == 1
    assert any("Working" in line for line in lines)
    first_row = next(
        index for index, line in enumerate(lines) if line.startswith("fonck> one")
    )
    assert (screen.row, screen.column) == (first_row, len("fonck> ") + 1)


@pytest.mark.parametrize(
    ("buffer", "expected"),
    [
        ("x" * 80, ["fonck> " + "x" * 72, " " * len("fonck> ") + "x" * 8]),
        ("one\ntwo", ["fonck> one", " " * len("fonck> ") + "two"]),
    ],
)
def test_prompt_rows_wrap_within_the_terminal_width(
    monkeypatch,
    buffer: str,
    expected: list[str],
) -> None:
    monkeypatch.setattr(
        "fonck_agent.terminal.shutil.get_terminal_size",
        lambda *_: os.terminal_size((80, 8)),
    )
    output = _CaptureOutput()
    console = TerminalConsole(_NoopInput(), output)
    console._editor.set_text(buffer)
    screen = _Screen(rows=6, columns=80)

    console._draw_bottom()
    screen.feed(output.data)

    rendered = [line for line in screen.lines() if line]
    assert rendered == expected
    assert max(len(line) for line in rendered) <= 79


def test_print_erases_every_row_of_a_multiline_prompt(monkeypatch) -> None:
    monkeypatch.setattr(
        "fonck_agent.terminal.shutil.get_terminal_size",
        lambda *_: os.terminal_size((80, 8)),
    )
    output = _CaptureOutput()
    console = TerminalConsole(_NoopInput(), output)
    console._started = True
    console._editor.set_text("one\ntwo\nthree")
    screen = _Screen(rows=6, columns=80)

    console._draw_bottom()
    screen.feed(output.data)
    output.data = ""

    console._write_above("next")
    screen.feed(output.data)

    lines = screen.lines()
    assert "next" in lines
    assert not any("fonck>" in line for line in lines)
    assert not any(
        word in line for line in lines for word in ("one", "two", "three")
    )


def test_console_submits_a_pasted_block_as_one_prompt(monkeypatch) -> None:
    monkeypatch.setattr(
        "fonck_agent.terminal.shutil.get_terminal_size",
        lambda *_: os.terminal_size((80, 8)),
    )
    read_fd, write_fd = os.pipe()
    input_stream = os.fdopen(read_fd, "rb", buffering=0)
    console = TerminalConsole(input_stream, _CaptureOutput())
    console._started = True

    try:
        os.write(write_fd, b"\x1b[200~one\r\ntwo\x1b[201~")
        assert console.poll(1.0) == []
        assert console._editor.buffer == "one\ntwo"

        os.write(write_fd, b"\r")
        actions = console.poll(1.0)
    finally:
        os.close(write_fd)
        input_stream.close()

    assert actions == [ConsoleAction("submit", "one\ntwo")]


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        # a lone enter is the submit the user pressed after the paste
        ([Key("enter")], ["enter"]),
        ([Key("char", "a")], ["char"]),
        # any burst holding other keys is paste content: its enters are newlines
        ([Key("char", "a"), Key("enter")], ["char", "newline"]),
        (
            [Key("char", "a"), Key("enter"), Key("char", "b")],
            ["char", "newline", "char"],
        ),
        # a trailing newline in the clipboard does not submit either
        (
            [Key("char", "a"), Key("enter"), Key("char", "b"), Key("enter")],
            ["char", "newline", "char", "newline"],
        ),
        # CRLF collapses to a single line break, not enter + newline
        (
            [Key("char", "a"), Key("enter"), Key("newline"), Key("char", "b")],
            ["char", "newline", "char"],
        ),
        # a bracketed paste is one key and is left alone
        ([Key("paste", "one\ntwo")], ["paste"]),
        ([Key("paste", "one\ntwo"), Key("enter")], ["paste", "newline"]),
    ],
)
def test_burst_enters_become_newlines_and_only_a_lone_enter_submits(
    keys: list[Key],
    expected: list[str],
) -> None:
    assert [key.kind for key in _burst_keys(keys)] == expected


def test_raw_paste_without_bracketed_paste_builds_one_prompt(monkeypatch) -> None:
    monkeypatch.setattr(
        "fonck_agent.terminal.shutil.get_terminal_size",
        lambda *_: os.terminal_size((80, 8)),
    )
    read_fd, write_fd = os.pipe()
    input_stream = os.fdopen(read_fd, "rb", buffering=0)
    console = TerminalConsole(input_stream, _CaptureOutput())
    console._started = True

    try:
        # no \x1b[200~ .. \x1b[201~ wrapper: line breaks arrive as plain \r
        os.write(write_fd, b"one\rtwo")
        actions = console.poll(1.0)
        assert actions == []
        assert console._editor.buffer == "one\ntwo"

        os.write(write_fd, b"\r")
        submitted = console.poll(1.0)
    finally:
        os.close(write_fd)
        input_stream.close()

    assert submitted == [ConsoleAction("submit", "one\ntwo")]


def test_raw_paste_ending_in_a_newline_waits_for_a_separate_submit(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "fonck_agent.terminal.shutil.get_terminal_size",
        lambda *_: os.terminal_size((80, 8)),
    )
    read_fd, write_fd = os.pipe()
    input_stream = os.fdopen(read_fd, "rb", buffering=0)
    console = TerminalConsole(input_stream, _CaptureOutput())
    console._started = True

    try:
        # the clipboard's trailing line break is paste content, not a submit
        os.write(write_fd, b"one\rtwo\r")
        assert console.poll(1.0) == []
        assert console._editor.buffer == "one\ntwo\n"

        os.write(write_fd, b"\r")
        actions = console.poll(1.0)
    finally:
        os.close(write_fd)
        input_stream.close()

    assert actions == [ConsoleAction("submit", "one\ntwo")]


def test_raw_crlf_paste_does_not_double_the_line_breaks(monkeypatch) -> None:
    monkeypatch.setattr(
        "fonck_agent.terminal.shutil.get_terminal_size",
        lambda *_: os.terminal_size((80, 8)),
    )
    read_fd, write_fd = os.pipe()
    input_stream = os.fdopen(read_fd, "rb", buffering=0)
    console = TerminalConsole(input_stream, _CaptureOutput())
    console._started = True

    try:
        os.write(write_fd, b"one\r\ntwo")
        assert console.poll(1.0) == []
        buffer = console._editor.buffer
    finally:
        os.close(write_fd)
        input_stream.close()

    assert buffer == "one\ntwo"


def _box_console(
    monkeypatch: pytest.MonkeyPatch,
    *,
    rows: int = 8,
    columns: int = 80,
) -> tuple[TerminalConsole, _CaptureOutput, _Screen]:
    monkeypatch.setattr(
        "fonck_agent.terminal.shutil.get_terminal_size",
        lambda *_: os.terminal_size((columns, rows)),
    )
    output = _CaptureOutput()
    console = TerminalConsole(_NoopInput(), output)
    console._started = True
    console._status = _status_snapshot()
    return console, output, _Screen(rows=rows, columns=columns)


def _row_of(lines: list[str], needle: str) -> int:
    return next(index for index, line in enumerate(lines) if needle in line)


_box_row = _row_of


def _rendered_text(lines: list[str]) -> list[str]:
    return [line.strip() for line in lines]


def _row_style(screen: _Screen, needle: str) -> str:
    """The SGR parameters the first cell of the row holding ``needle`` used."""
    lines = screen.lines()
    row = _row_of(lines, needle)
    return screen.style_of(row, lines[row].index(needle))


def test_decoder_maps_ctrl_i_and_ctrl_p_to_the_box_selector() -> None:
    assert _keys(b"\x09") == ["ctrl_i"]
    assert _keys(b"\x10") == ["ctrl_p"]
    assert _keys(b"\x0f") == ["ctrl_o"]


def test_decoder_ignores_mouse_reports_and_cursor_position_replies() -> None:
    # boxes are written into the transcript, so the console never asks the
    # terminal for mouse reporting or for its cursor position
    assert KeyDecoder().decode(b"\x1b[<0;12;34M\x1b[<0;12;34m\x1b[12;5R") == []


def test_output_box_is_written_into_the_transcript_in_order(monkeypatch) -> None:
    console, output, screen = _box_console(monkeypatch)

    console.print_styled("running shell: pytest -q", kind="tool")
    console._drain_events()
    console.print_output("shell finished (exit 1, 0.10s) · 34 lines", ["one", "two"])
    console._drain_events()
    console.print("after the box")
    console._drain_events()
    console._render_if_needed()
    screen.feed(output.data)

    lines = screen.lines()
    rendered = _rendered_text(lines)
    assert "▸ shell finished (exit 1, 0.10s) · 34 lines" in rendered
    header = _box_row(lines, "shell finished")
    assert _box_row(lines, "running shell: pytest -q") < header
    assert header < _box_row(lines, "after the box")
    # the box stays above the pinned status bar, not below it
    assert _box_row(lines, "after the box") < _box_row(lines, "session s1")
    assert "one" not in " ".join(rendered)


def test_ctrl_o_writes_the_expanded_box_body_into_the_transcript(monkeypatch) -> None:
    console, output, screen = _box_console(monkeypatch)
    console.print_output("shell finished (exit 0, 0.10s) · 2 lines", ["one", "two"])
    console._drain_events()
    output.data = ""

    console._handle_key(Key("ctrl_o"))
    console._render_if_needed()
    screen.feed(output.data)

    lines = screen.lines()
    rendered = _rendered_text(lines)
    assert "two" in rendered
    assert any(line.startswith("▾ shell finished") for line in rendered)
    assert _box_row(lines, "one") > _box_row(lines, "shell finished")
    assert _box_row(lines, "shell finished") < _box_row(lines, "session s1")

    output.data = ""
    console._handle_key(Key("ctrl_o"))
    assert console._outputs[0].expanded is False
    assert "▸ shell finished" in output.data
    assert "two" not in output.data


def test_ctrl_o_without_any_box_does_nothing(monkeypatch) -> None:
    console, output, _screen = _box_console(monkeypatch)
    output.data = ""

    assert console._handle_key(Key("ctrl_o")) is None

    assert output.data == ""
    assert console._needs_redraw is True


def test_idle_hint_advertises_the_box_toggle(monkeypatch) -> None:
    console, output, screen = _box_console(monkeypatch)
    console.print_output("shell finished (exit 0, 0.10s) · 1 line", ["one"])
    console._drain_events()
    output.data = ""
    console._render_if_needed()
    screen.feed(output.data)

    assert any(
        "Ctrl+O toggles the selected block · Ctrl+I/Ctrl+P picks another" in line
        for line in _rendered_text(screen.lines())
    )


def test_ctrl_o_expands_the_box_where_it_sits_not_at_the_bottom(monkeypatch) -> None:
    console, output, screen = _box_console(monkeypatch)
    console.print_styled("running shell: pytest -q", kind="tool")
    console._drain_events()
    console.print_output("shell finished (exit 0, 0.10s) · 2 lines", ["one", "two"])
    console._drain_events()
    console.print("after the box")
    console._drain_events()
    console._render_if_needed()

    console._handle_key(Key("ctrl_o"))
    console._render_if_needed()
    screen.feed(output.data)

    lines = screen.lines()
    assert _box_row(lines, "one") > _box_row(lines, "shell finished")
    assert _box_row(lines, "two") < _box_row(lines, "after the box")
    # the rows below the box keep their place, above the pinned status bar
    assert _box_row(lines, "after the box") < _box_row(lines, "session s1")


def test_collapsing_the_box_removes_the_body_it_wrote_in_place(monkeypatch) -> None:
    console, output, screen = _box_console(monkeypatch)
    console.print_output("shell finished (exit 0, 0.10s) · 2 lines", ["one", "two"])
    console._drain_events()
    console.print("after the box")
    console._drain_events()
    console._render_if_needed()

    console._handle_key(Key("ctrl_o"))
    console._render_if_needed()
    console._handle_key(Key("ctrl_o"))
    console._render_if_needed()
    screen.feed(output.data)

    lines = screen.lines()
    rendered = _rendered_text(lines)
    assert any(line.startswith("▸ shell finished") for line in rendered)
    assert "one" not in " ".join(rendered)
    assert "two" not in " ".join(rendered)
    assert "after the box" in rendered
    # the header is back above the row that followed it, not below it
    assert _box_row(lines, "shell finished") < _box_row(lines, "after the box")


def test_ctrl_i_picks_the_previous_box_and_ctrl_o_opens_it_where_it_sits(
    monkeypatch,
) -> None:
    console, output, screen = _box_console(monkeypatch, rows=10)
    console.print_output("first box", ["alpha"])
    console._drain_events()
    console.print("between the boxes")
    console._drain_events()
    console.print_output("second box", ["beta"])
    console._drain_events()
    console._render_if_needed()

    console._handle_key(Key("ctrl_i"))
    # picking a box only moves the highlight: nothing opens until Ctrl+O
    assert [box.expanded for box in console._outputs] == [False, False]
    console._handle_key(Key("ctrl_o"))
    console._render_if_needed()
    screen.feed(output.data)

    lines = screen.lines()
    assert console._target is console._outputs[0]
    assert [box.expanded for box in console._outputs] == [True, False]
    assert _box_row(lines, "alpha") > _box_row(lines, "first box")
    assert _box_row(lines, "alpha") < _box_row(lines, "between the boxes")
    assert "beta" not in " ".join(_rendered_text(lines))


def test_ctrl_p_picks_the_next_box_and_ctrl_o_opens_it(monkeypatch) -> None:
    console, output, screen = _box_console(monkeypatch, rows=10)
    console.print_output("first box", ["alpha"])
    console._drain_events()
    console.print_output("second box", ["beta"])
    console._drain_events()
    console._render_if_needed()

    console._handle_key(Key("ctrl_i"))
    console._handle_key(Key("ctrl_o"))
    console._handle_key(Key("ctrl_p"))
    assert console._target is console._outputs[1]
    console._handle_key(Key("ctrl_o"))
    console._render_if_needed()
    screen.feed(output.data)

    lines = screen.lines()
    assert [box.expanded for box in console._outputs] == [True, True]
    assert _box_row(lines, "beta") > _box_row(lines, "second box")


def test_ctrl_i_and_ctrl_p_stop_at_the_ends_of_the_box_list(monkeypatch) -> None:
    console, _output, _screen = _box_console(monkeypatch, rows=10)
    console.print_output("first box", ["alpha"])
    console._drain_events()
    console.print_output("second box", ["beta"])
    console._drain_events()

    console._handle_key(Key("ctrl_p"))
    assert console._target is console._outputs[1]
    console._handle_key(Key("ctrl_i"))
    console._handle_key(Key("ctrl_i"))
    assert console._target is console._outputs[0]


def test_the_box_keys_leave_the_prompt_and_its_history_alone(monkeypatch) -> None:
    console, _output, _screen = _box_console(monkeypatch)
    console.print_output("first box", ["alpha"])
    console._drain_events()
    console.print_output("second box", ["beta"])
    console._drain_events()
    console._history[:] = ["an earlier prompt"]

    console._handle_key(Key("ctrl_i"))
    console._handle_key(Key("ctrl_p"))
    console._handle_key(Key("ctrl_o"))

    assert console._editor.buffer == ""
    # the arrows keep belonging to the prompt, chord or no chord
    console._handle_key(Key("up"))
    assert console._editor.buffer == "an earlier prompt"


def test_the_selected_box_header_is_teal_and_the_others_are_dim(monkeypatch) -> None:
    console, output, _screen = _box_console(monkeypatch)
    console.print_output("first box", ["alpha"])
    console._drain_events()
    console.print_output("second box", ["beta"])
    console._drain_events()
    output.data = ""

    console._handle_key(Key("ctrl_i"))
    (first, second) = console._outputs
    assert _SELECTED_BOX_ANSI in console._box_header(first)
    assert _SELECTED_BOX_ANSI not in console._box_header(second)
    assert OUTPUT_ANSI in console._box_header(second)
    # the swap is written to the transcript right away, once per box row
    assert output.data.count(_SELECTED_BOX_ANSI) == 1


def test_picking_a_box_repaints_the_highlight_where_the_boxes_sit(
    monkeypatch,
) -> None:
    console, output, screen = _box_console(monkeypatch, rows=10)
    console.print_output("first box", ["alpha"])
    console._drain_events()
    console.print("between the boxes")
    console._drain_events()
    console.print_output("second box", ["beta"])
    console._drain_events()
    console._render_if_needed()

    console._handle_key(Key("ctrl_i"))
    console._render_if_needed()
    screen.feed(output.data)

    lines = screen.lines()
    first = _box_row(lines, "first box")
    second = _box_row(lines, "second box")
    # the highlight moved up without moving the rows themselves
    assert _row_style(screen, "first box").startswith("1;38;5;37")
    assert "38;5;37" not in _row_style(screen, "second box")
    assert first < _box_row(lines, "between the boxes") < second


def test_a_box_that_scrolled_off_screen_appends_its_body_instead(monkeypatch) -> None:
    console, output, _screen = _box_console(monkeypatch, rows=8)
    console.print_output("old box", ["old body"])
    console._drain_events()
    for index in range(10):
        console.print(f"filler {index}")
    console._drain_events()
    console._render_if_needed()
    output.data = ""

    console._handle_key(Key("ctrl_o"))

    # the header is already in the scrollback, so the body is appended below it
    assert "old body" in output.data
    assert "▾ old box" in output.data


def test_a_box_still_on_screen_is_not_duplicated_when_it_scrolls_out(
    monkeypatch,
) -> None:
    console, output, _screen = _box_console(monkeypatch, rows=8)
    console.print_output("old box", ["old body"])
    console._drain_events()
    for index in range(5):
        console.print(f"filler {index}")
    console._drain_events()
    console._render_if_needed()
    output.data = ""

    console._handle_key(Key("ctrl_o"))
    assert console._entries[-1].rows
    assert all(entry.box is None for entry in console._entries[:-1])
    assert output.data.count("▾ old box") == 1


def test_selecting_another_box_leaves_the_expansion_as_it_was(monkeypatch) -> None:
    console, output, _screen = _box_console(monkeypatch)
    first = OutputBox("first", ("a",))
    second = OutputBox("second", ("b",))
    console._outputs = [first, second]
    console._target = first

    console._set_expanded(first, True)
    assert [box.expanded for box in console._outputs] == [True, False]
    assert "a" in output.data
    output.data = ""

    console._select_box(1)
    assert console._target is second
    assert [box.expanded for box in console._outputs] == [True, False]
    assert "b" not in output.data


def test_expanded_box_truncates_its_body_to_the_screen_budget(monkeypatch) -> None:
    console, output, screen = _box_console(monkeypatch, rows=8)
    lines = tuple(f"line {index}" for index in range(10))
    box = OutputBox("shell output", lines)
    console._outputs = [box]

    console._set_expanded(box, True)
    console._render_if_needed()
    screen.feed(output.data)

    rendered = _rendered_text(screen.lines())
    assert "line 0" in rendered
    assert "line 1" in rendered
    assert "line 2" not in rendered
    assert any("7 more lines" in line for line in rendered)
    assert _row_of(screen.lines(), "fonck>") == len(screen.rows) - 2


def test_a_new_box_leaves_the_expanded_body_of_the_previous_one_alone(
    monkeypatch,
) -> None:
    console, output, screen = _box_console(monkeypatch)
    console.print_output("older output", ["old body"])
    console._drain_events()
    console._handle_key(Key("ctrl_o"))
    output.data = ""

    console.print_output("newer output", ["new body"])
    console._drain_events()
    console._render_if_needed()
    screen.feed(output.data)

    # the older body stays where it was written; the new box opens collapsed
    assert [box.expanded for box in console._outputs] == [True, False]
    rendered = _rendered_text(screen.lines())
    assert sum("old body" in line for line in rendered) == 1
    assert "new body" not in " ".join(rendered)
    # the teal highlight moved with the selector to the newer box
    assert _row_style(screen, "newer output").startswith("1;38;5;37")
    assert "38;5;37" not in _row_style(screen, "older output")
    assert _box_row(screen.lines(), "older output") < _box_row(
        screen.lines(), "newer output"
    )
    assert console._target is console._outputs[-1]


def test_only_the_newest_boxes_are_kept(monkeypatch) -> None:
    console, _output, _screen = _box_console(monkeypatch)

    for index in range(5):
        console.print_output(f"box {index}", [str(index)])
        console._drain_events()

    assert [box.title for box in console._outputs] == ["box 2", "box 3", "box 4"]


def test_submitting_clears_boxes_so_ctrl_o_stops_toggling_them(monkeypatch) -> None:
    console, output, _screen = _box_console(monkeypatch)
    console.print_output("shell finished (exit 0, 0.10s) · 1 line", ["one"])
    console._drain_events()

    console._handle_key(Key("char", "h"))
    console._handle_key(Key("enter"))

    assert console._outputs == []
    assert console._needs_redraw is True
    output.data = ""
    console._handle_key(Key("ctrl_o"))
    assert output.data == ""


def test_close_writes_queued_output_as_a_collapsed_box_header() -> None:
    output = _CaptureOutput()
    console = TerminalConsole(_NoopInput(), output)
    console._started = True

    console.print_output("shell finished (exit 0, 0.10s) · 2 lines", ["one", "two"])
    console.close()

    assert "▸ shell finished (exit 0, 0.10s) · 2 lines" in output.data
    assert "one" not in output.data
    assert output.data.index("shell finished") < output.data.index("\x1b[?2004l")


def test_prompt_and_status_are_colorized_without_changing_their_text(monkeypatch) -> None:
    output = _CaptureOutput()
    monkeypatch.setattr(
        "fonck_agent.terminal.shutil.get_terminal_size",
        lambda *_: os.terminal_size((80, 8)),
    )
    console = TerminalConsole(_NoopInput(), output)
    console._status = _status_snapshot()
    screen = _Screen(rows=4, columns=80)

    console._draw_bottom()
    screen.feed(output.data)

    assert f"{_PROMPT_ANSI}fonck> {ANSI_RESET}" in output.data
    assert f"{STATUS_ANSI}session s1" in output.data
    lines = screen.lines()
    assert lines[-1].startswith("fonck>")
    assert any(line.startswith("session s1") for line in lines)


def test_status_bar_spans_the_terminal_width_as_one_colored_row(monkeypatch) -> None:
    output = _CaptureOutput()
    monkeypatch.setattr(
        "fonck_agent.terminal.shutil.get_terminal_size",
        lambda *_: os.terminal_size((140, 8)),
    )
    console = TerminalConsole(_NoopInput(), output)
    console._status = _status_snapshot()

    console._draw_bottom()

    rendered = render_status(_status_snapshot())
    colored = output.data[output.data.index(STATUS_ANSI) : output.data.index(ANSI_RESET)]
    body = colored[len(STATUS_ANSI) :]
    assert body.startswith(rendered)
    assert len(body) == 139
    assert set(body[len(rendered) :]) == {" "}
    screen = _Screen(rows=4, columns=140)
    screen.feed(output.data)
    lines = screen.lines()
    assert sum(line.startswith("session s1") for line in lines) == 1
    assert _row_of(lines, "fonck>") == _row_of(lines, "session s1") + 1


def test_narrow_status_bar_truncates_instead_of_wrapping(monkeypatch) -> None:
    output = _CaptureOutput()
    monkeypatch.setattr(
        "fonck_agent.terminal.shutil.get_terminal_size",
        lambda *_: os.terminal_size((40, 8)),
    )
    console = TerminalConsole(_NoopInput(), output)
    console._status = _status_snapshot()

    console._draw_bottom()

    screen = _Screen(rows=4, columns=40)
    screen.feed(output.data)
    lines = screen.lines()
    status_line = next(line for line in lines if line.startswith("session s1"))
    assert len(status_line) == 39
    assert status_line.endswith("…")
    assert _row_of(lines, "fonck>") == _row_of(lines, "session s1") + 1
    assert _row_of(lines, "fonck>") == len(screen.rows) - 1


def test_tool_call_progress_is_colorized_above_the_prompt() -> None:
    output = _CaptureOutput()
    console = TerminalConsole(_NoopInput(), output)
    console._started = True

    console.print_styled("[iter 1/8] running shell: ls", kind="tool")
    console._drain_events()

    assert output.data == (
        f"{TOOL_CALL_ANSI}[iter 1/8] running shell: ls{ANSI_RESET}\r\n"
    )


def test_plain_progress_keeps_the_terminal_text_unstyled() -> None:
    output = _CaptureOutput()
    console = TerminalConsole(_NoopInput(), output)
    console._started = True

    console.print_styled("[iter 1/8] requesting model…", kind="")
    console._drain_events()

    assert output.data == "[iter 1/8] requesting model…\r\n"


def _busy_console(
    monkeypatch: pytest.MonkeyPatch,
    *,
    step: str = "",
    columns: int = 90,
    rows: int = 24,
) -> tuple[TerminalConsole, _CaptureOutput]:
    monkeypatch.setattr(
        "fonck_agent.terminal.shutil.get_terminal_size",
        lambda *_: os.terminal_size((columns, rows)),
    )
    output = _CaptureOutput()
    console = TerminalConsole(_NoopInput(), output)
    console._started = True
    console._status = _status_snapshot(step=step)
    console.set_busy(True)
    return console, output


def _last_line(
    console: TerminalConsole,
    output: _CaptureOutput,
    columns: int = 90,
) -> str:
    screen = _Screen(rows=24, columns=columns)
    screen.feed(output.data)
    return [line for line in screen.lines() if line][-1]


def test_busy_hint_shows_a_spinner_and_the_current_step(monkeypatch) -> None:
    console, output = _busy_console(monkeypatch, step="running shell: pytest -q")

    console._draw_bottom()

    line = _last_line(console, output)
    assert line == (
        f"{SPINNER_FRAMES[0]} running shell: pytest -q | "
        "type a prompt and press Enter to queue it"
    )
    assert f"{STATUS_SPINNER_ANSI}{SPINNER_FRAMES[0]}{ANSI_RESET} " in output.data


def test_busy_hint_falls_back_to_working_when_no_step_is_known(monkeypatch) -> None:
    console, output = _busy_console(monkeypatch, step="")

    console._draw_bottom()

    line = _last_line(console, output)
    assert line.startswith(f"{SPINNER_FRAMES[0]} Working… | type a prompt")


def test_queued_count_stays_in_the_thinking_line(monkeypatch) -> None:
    console, output = _busy_console(monkeypatch, step="requesting model…")
    console.set_queued(2)

    console._draw_bottom()

    line = _last_line(console, output)
    assert line.endswith("| 2 queued | Ctrl+G or Ctrl+Q clears queue")
    assert "requesting model…" in line


def test_thinking_spinner_advances_on_each_poll_interval(monkeypatch) -> None:
    console, output = _busy_console(monkeypatch, step="compacting context…")
    clock = iter([0.0, 0.05, 0.13, 0.20, 0.30])
    monkeypatch.setattr("fonck_agent.terminal.time.monotonic", lambda: next(clock))

    frames: list[str] = []
    for _ in range(5):
        console._tick_spinner()
        frames.append(SPINNER_FRAMES[console._spinner_index % len(SPINNER_FRAMES)])
        if console._needs_redraw:
            output.data = ""
            console._draw_bottom()
            console._needs_redraw = False

    assert frames == [
        SPINNER_FRAMES[1],
        SPINNER_FRAMES[1],
        SPINNER_FRAMES[2],
        SPINNER_FRAMES[2],
        SPINNER_FRAMES[3],
    ]
    assert SPINNER_FRAMES[3] in _last_line(console, output)


def test_spinner_cycles_back_to_the_first_frame(monkeypatch) -> None:
    console, _output = _busy_console(monkeypatch)
    monkeypatch.setattr(
        "fonck_agent.terminal.time.monotonic",
        iter([float(index) for index in range(40)]).__next__,
    )

    for _ in range(len(SPINNER_FRAMES) * 2):
        console._tick_spinner()

    assert console._spinner_index % len(SPINNER_FRAMES) == 0


def test_idle_console_does_not_animate(monkeypatch) -> None:
    console, output = _busy_console(monkeypatch, step="running shell: pytest")
    console.set_busy(False)
    console._needs_redraw = False
    monkeypatch.setattr(
        "fonck_agent.terminal.time.monotonic",
        iter([float(index) for index in range(20)]).__next__,
    )

    for _ in range(10):
        console._tick_spinner()

    assert console._spinner_index == 0
    assert console._needs_redraw is False
    output.data = ""
    console._render_if_needed()
    assert output.data == ""


def test_busy_restart_resets_the_spinner_to_its_first_frame(monkeypatch) -> None:
    console, _output = _busy_console(monkeypatch)
    console._spinner_index = 5

    console.set_busy(False)
    console.set_busy(True)

    assert console._spinner_index == 0


def test_a_multiline_step_stays_on_the_hint_row(monkeypatch) -> None:
    console, _output = _busy_console(
        monkeypatch,
        step="running shell: cat > a.py <<'EOF'\nprint('a')\nEOF\npytest -q a.py",
        columns=200,
    )

    rows, cursor_row, _column = console._bottom_block("status", 200)

    # the status bar, the prompt, the hint: three rows, and no row smuggles in a
    # line break that would make the terminal use more rows than were counted
    assert len(rows) == 3
    assert cursor_row == 1
    assert all("\n" not in row for row in rows)


def test_a_multiline_step_does_not_duplicate_the_pinned_block(monkeypatch) -> None:
    console, output = _busy_console(
        monkeypatch,
        step="running shell: cat > a.py <<'EOF'\nprint('a')\nEOF\npytest -q a.py",
        columns=200,
    )

    console._draw_bottom()
    console._spinner_index += 1
    console._draw_bottom()

    screen = _Screen(rows=24, columns=200)
    screen.feed(output.data)
    lines = screen.lines()
    assert sum("session s1" in line for line in lines) == 1
    assert sum(line.startswith("fonck>") for line in lines) == 1
    assert sum("running shell: cat > a.py" in line for line in lines) == 1


def test_a_command_box_keeps_a_heredoc_behind_its_header(monkeypatch) -> None:
    console, output, screen = _box_console(monkeypatch, rows=12, columns=80)
    console.print_styled(
        "[iter 3/10] running shell: cat > a.py <<'EOF' …", kind="tool"
    )
    console._drain_events()
    console.print_output(
        "running shell: cat > a.py <<'EOF' … · 3 lines",
        ["cat > a.py <<'EOF'", "print('a')", "EOF"],
    )
    console._drain_events()
    console._render_if_needed()
    screen.feed(output.data)

    rendered = _rendered_text(screen.lines())
    assert any(line.startswith("▸ running shell: cat > a.py") for line in rendered)
    assert not any(line.startswith("print('a')") for line in rendered)
    # the header is a single row above the pinned block
    assert _box_row(screen.lines(), "▸ running shell") < _box_row(screen.lines(), "session s1")

    output.data = ""
    console._handle_key(Key("ctrl_o"))
    console._render_if_needed()
    screen.feed(output.data)
    rendered = _rendered_text(screen.lines())
    assert any(line.startswith("▾ running shell: cat > a.py") for line in rendered)
    assert any(line == "print('a')" for line in rendered)


def test_long_step_is_truncated_without_leaking_the_spinner_color(monkeypatch) -> None:
    console, output = _busy_console(
        monkeypatch,
        step="running shell: " + "x" * 200,
        columns=40,
    )

    console._draw_bottom()

    screen = _Screen(rows=24, columns=40)
    screen.feed(output.data)
    line = [line for line in screen.lines() if line][-1]
    assert len(line) == 39
    assert line.endswith("…")
    hint_row = output.data.split("\r\n")[-1]
    # the spinner color is opened once and closed, even though the row was cut
    assert hint_row.count(STATUS_SPINNER_ANSI) == 1
    assert hint_row.count(ANSI_RESET) == 2
    # the color is closed right after the ellipsis, before the cursor moves
    assert f"…{ANSI_RESET}" in hint_row


def test_status_step_updates_the_thinking_line(monkeypatch) -> None:
    console, output = _busy_console(monkeypatch, step="requesting model…")

    console.update_status(_status_snapshot(step="running shell: pytest -q"))
    console._drain_events()
    console._draw_bottom()

    assert "running shell: pytest -q" in _last_line(console, output)
    assert "requesting model…" not in output.data


def test_polling_paints_a_new_spinner_frame_each_interval(monkeypatch) -> None:
    monkeypatch.setattr(
        "fonck_agent.terminal.shutil.get_terminal_size",
        lambda *_: os.terminal_size((90, 12)),
    )
    clock = {"now": 0.0}
    monkeypatch.setattr("fonck_agent.terminal.time.monotonic", lambda: clock["now"])
    read_fd, write_fd = os.pipe()
    input_stream = os.fdopen(read_fd, "rb", buffering=0)
    output = _CaptureOutput()
    console = TerminalConsole(input_stream, output)
    console._started = True
    console._status = _status_snapshot(step="running shell: pytest -q")

    try:
        console.set_busy(True)
        console.poll(0.01)
        for _ in range(3):
            clock["now"] += 0.2
            console.poll(0.01)
    finally:
        os.close(write_fd)
        input_stream.close()

    painted = output.data
    # one repaint per interval, each one a different frame of the same step
    for frame in SPINNER_FRAMES[1:5]:
        line = f"{STATUS_SPINNER_ANSI}{frame}{ANSI_RESET} running shell: pytest -q"
        assert line in painted


def test_polling_does_not_repaint_while_the_agent_is_idle(monkeypatch) -> None:
    monkeypatch.setattr(
        "fonck_agent.terminal.shutil.get_terminal_size",
        lambda *_: os.terminal_size((90, 12)),
    )
    clock = {"now": 0.0}
    monkeypatch.setattr("fonck_agent.terminal.time.monotonic", lambda: clock["now"])
    read_fd, write_fd = os.pipe()
    input_stream = os.fdopen(read_fd, "rb", buffering=0)
    output = _CaptureOutput()
    console = TerminalConsole(input_stream, output)
    console._started = True
    console._status = _status_snapshot(step="running shell: pytest -q")

    try:
        console.poll(0.01)
        output.data = ""
        for _ in range(3):
            clock["now"] += 0.5
            console.poll(0.01)
    finally:
        os.close(write_fd)
        input_stream.close()

    assert SPINNER_FRAMES[0] not in output.data
    assert output.data == ""


@pytest.mark.parametrize(
    ("buffer", "expected"),
    [
        ("", ()),
        (
            "/",
            (
                "/sessions",
                "/resume",
                "/models",
                "/skills",
                "/load-skill",
                "/unload-skill",
                "/tools",
                "/compact",
                "/clear",
                "/help",
                "/exit",
            ),
        ),
        ("/mo", ("/models",)),
        ("/MODELS", ("/models",)),
        ("/l", ("/load-skill",)),
        ("/zz", ()),
        ("/help", ()),
        ("/resume abc", ()),
        ("hello", ()),
        ("/compact\n/help", ()),
    ],
)
def test_completion_matches_prefixes_and_closes_on_exact_or_argumented_input(
    buffer: str,
    expected: tuple[str, ...],
) -> None:
    completion = CommandCompletion(COMMANDS)
    completion.refresh(buffer)
    assert tuple(option.name for option in completion.options) == expected
    assert completion.active is bool(expected)


@pytest.mark.parametrize(
    ("buffer", "steps", "expected_index"),
    [
        ("/", [1], 1),
        ("/", [-1], 10),
        ("/", [1, 1, -1], 1),
        ("/mo", [1], 0),
        ("/zz", [1], 0),
    ],
)
def test_completion_selection_wraps_and_reports_the_current_command(
    buffer: str,
    steps: list[int],
    expected_index: int,
) -> None:
    completion = CommandCompletion(COMMANDS)
    completion.refresh(buffer)
    for step in steps:
        completion.move(step)
    assert completion.index == expected_index
    current = completion.current()
    if completion.active:
        assert current is completion.options[expected_index]
        assert completion.accept() == current.completion
    else:
        assert current is None
        assert completion.accept() == ""


@pytest.mark.parametrize(
    ("buffer", "expected"),
    [
        ("/resum", "/resume "),
        ("/mod", "/models "),
        ("/load", "/load-skill "),
        ("/hel", "/help"),
        ("/exi", "/exit"),
    ],
)
def test_accept_adds_a_trailing_space_only_for_commands_taking_arguments(
    buffer: str,
    expected: str,
) -> None:
    completion = CommandCompletion(COMMANDS)
    completion.refresh(buffer)
    assert completion.accept() == expected


def test_narrowing_the_matches_resets_the_selection() -> None:
    completion = CommandCompletion(COMMANDS)
    completion.refresh("/")
    completion.move(4)
    assert completion.index == 4
    completion.refresh("/c")
    assert [option.name for option in completion.options] == ["/compact", "/clear"]
    assert completion.index == 0


def _command_console(monkeypatch: pytest.MonkeyPatch) -> TerminalConsole:
    console = TerminalConsole(_NoopInput(), _CaptureOutput())
    console._started = True
    console.set_commands(COMMANDS)
    return console


def _type_keys(console: TerminalConsole, data: bytes) -> list[ConsoleAction]:
    actions: list[ConsoleAction] = []
    for key in KeyDecoder().decode(data):
        action = console._handle_key(key)
        if action is not None:
            actions.append(action)
    return actions


def test_typing_slash_opens_the_list_and_more_letters_narrow_it(monkeypatch) -> None:
    console = _command_console(monkeypatch)

    _type_keys(console, b"/")
    assert [option.name for option in console._completion.options] == [
        option.name for option in COMMANDS
    ]
    assert console._hint_text() == "↑/↓ select · Tab complete · Enter accept and run"

    _type_keys(console, b"mo")
    assert [option.name for option in console._completion.options] == ["/models"]

    _type_keys(console, b"zz")
    assert console._completion.active is False


def test_arrows_move_the_highlight_without_touching_history(monkeypatch) -> None:
    console = _command_console(monkeypatch)
    console._editor.set_text("previous prompt")
    console._editor.accept()
    _type_keys(console, b"/")

    _type_keys(console, b"\x1b[B")
    assert console._completion.current().name == "/resume"
    _type_keys(console, b"\x1b[A")
    assert console._completion.current().name == "/sessions"
    assert console._editor.buffer == "/"


def test_tab_completes_into_the_prompt_without_submitting(monkeypatch) -> None:
    console = _command_console(monkeypatch)

    _type_keys(console, b"/mo")
    actions = _type_keys(console, b"\t")

    assert actions == []
    assert console._editor.buffer == "/models "
    assert console._completion.active is False


def test_enter_while_the_list_is_open_completes_and_submits(monkeypatch) -> None:
    console = _command_console(monkeypatch)

    _type_keys(console, b"/he")
    actions = _type_keys(console, b"\r")

    assert actions == [ConsoleAction("submit", "/help")]
    assert console._editor.buffer == ""
    assert console._completion.active is False


def test_arrow_keys_move_the_drop_down_but_history_still_works_when_it_closes(
    monkeypatch,
) -> None:
    console = _command_console(monkeypatch)
    console._editor.set_text("/help")
    console._editor.accept()
    _type_keys(console, b"/")

    _type_keys(console, b"\x1b[B\x1b[B")
    assert console._completion.current().name == "/models"

    _type_keys(console, b"\x7f")  # backspace: "" closes the drop-down
    assert console._completion.active is False
    _type_keys(console, b"\x1b[A")
    assert console._editor.buffer == "/help"


def test_exact_match_closes_the_list_so_enter_submits_the_typed_text(
    monkeypatch,
) -> None:
    console = _command_console(monkeypatch)

    _type_keys(console, b"/help")
    assert console._completion.active is False
    actions = _type_keys(console, b"\r")

    assert actions == [ConsoleAction("submit", "/help")]


def test_ctrl_i_still_selects_boxes_when_no_completion_is_open(monkeypatch) -> None:
    console = _command_console(monkeypatch)
    first = OutputBox(title="first", lines=("a",))
    second = OutputBox(title="second", lines=("b",))
    console._outputs = [first, second]
    console._target = second

    _type_keys(console, b"\x09")

    assert console._target is first


def _completion_screen(
    monkeypatch: pytest.MonkeyPatch,
    *,
    rows: int = 16,
    columns: int = 80,
) -> tuple[TerminalConsole, _CaptureOutput, _Screen]:
    monkeypatch.setattr(
        "fonck_agent.terminal.shutil.get_terminal_size",
        lambda *_: os.terminal_size((columns, rows)),
    )
    output = _CaptureOutput()
    console = TerminalConsole(_NoopInput(), output)
    console._started = True
    console._status = _status_snapshot()
    console.set_commands(COMMANDS)
    return console, output, _Screen(rows=rows, columns=columns)


def _render(console: TerminalConsole, output: _CaptureOutput, screen: _Screen) -> list[str]:
    output.data = ""
    console._needs_redraw = True
    console._render_if_needed()
    screen.feed(output.data)
    return screen.lines()


def test_drop_down_lists_matching_commands_under_the_prompt(monkeypatch) -> None:
    console, output, screen = _completion_screen(monkeypatch)

    _type_keys(console, b"/mo")
    lines = _render(console, output, screen)

    rows = _rendered_text(lines)
    prompt_row = _row_of(lines, "fonck> /mo")
    option_row = _row_of(lines, "/models")
    assert option_row > prompt_row
    assert any(row.startswith("> /models") for row in rows)
    assert "/sessions" not in " ".join(rows)
    assert not any("more" in row for row in rows)


def test_drop_down_keeps_the_cursor_on_the_prompt_row(monkeypatch) -> None:
    console, output, screen = _completion_screen(monkeypatch)

    _type_keys(console, b"/mo")
    lines = _render(console, output, screen)

    assert "fonck> /mo" in lines[screen.row]
    assert screen.column == len("fonck> /mo")


def test_drop_down_scrolls_when_more_matches_than_visible_rows(monkeypatch) -> None:
    console, output, screen = _completion_screen(monkeypatch, rows=8)

    _type_keys(console, b"/")
    lines = _render(console, output, screen)
    assert any("more" in line for line in lines)

    for _ in range(6):
        _type_keys(console, b"\x1b[B")
    lines = _render(console, output, screen)

    assert any("above" in line for line in lines)
    assert any(line.strip().startswith(">") for line in lines)


def test_drop_down_rows_are_clipped_to_the_terminal_width(monkeypatch) -> None:
    console, output, screen = _completion_screen(monkeypatch, columns=32)

    _type_keys(console, b"/load-skill")
    _type_keys(console, b"\x7f\x7f\x7f\x7f\x7f")
    lines = _render(console, output, screen)

    assert all(len(line) <= 31 for line in lines)
    option_row = _row_of(lines, "/load-skill")
    assert lines[option_row].endswith("…")


def test_clearing_the_prompt_erases_the_drop_down_rows(monkeypatch) -> None:
    console, output, screen = _completion_screen(monkeypatch)

    _type_keys(console, b"/mo")
    _render(console, output, screen)
    _type_keys(console, b"\x03")
    lines = _render(console, output, screen)

    assert "/models" not in "\n".join(lines)
    assert any("fonck>" in line for line in lines)


def test_pending_approval_prints_the_title_and_detail_lines() -> None:
    output = _CaptureOutput()
    console = TerminalConsole(_NoopInput(), output)
    console._started = True
    pending = _PendingApproval(
        request=ApprovalRequest(
            tool="shell",
            title="Shell command approval",
            details=(("Command", "rm -rf build"), ("Working directory", "/tmp/out")),
        ),
        event=threading.Event(),
    )

    console._begin_approval(pending)

    screen = _Screen(rows=6, columns=80)
    screen.feed(output.data)
    lines = [line.rstrip() for line in screen.lines()]
    assert "Shell command approval" in lines
    assert "Command: rm -rf build" in lines
    assert "Working directory: /tmp/out" in lines

