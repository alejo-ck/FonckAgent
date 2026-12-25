import os
import termios
import tty

import pytest

from fonck_agent.terminal import (
    ConsoleAction,
    Key,
    KeyDecoder,
    LineEditor,
    Selector,
    TerminalConsole,
    _burst_keys,
)
from fonck_agent.ui import (
    ANSI_RESET,
    FINAL_RESPONSE_ANSI,
    SKILL_NAME_ANSI,
    StatusSnapshot,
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
        self.columns = columns
        self.row = rows - 1
        self.column = 0
        self.saved = (self.row, self.column)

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
                self.column += 1
            index += 1

    def lines(self) -> list[str]:
        return ["".join(row).rstrip() for row in self.rows]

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
            self.row = len(self.rows) - 1

    def _clear_to_end(self) -> None:
        for row in range(self.row, len(self.rows)):
            start = self.column if row == self.row else 0
            for column in range(start, self.columns):
                self.rows[row][column] = " "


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
    console._status = StatusSnapshot(
        session_id="s1",
        model_label="model",
        iteration=1,
        max_iterations=2,
        objective_tokens=10,
        token_budget=100,
        context_tokens=20,
        context_limit_tokens=200,
        session_tokens=30,
        version="0.1.0",
    )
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


def _status_snapshot() -> StatusSnapshot:
    return StatusSnapshot(
        session_id="s1",
        model_label="model",
        iteration=1,
        max_iterations=2,
        objective_tokens=10,
        token_budget=100,
        context_tokens=20,
        context_limit_tokens=200,
        session_tokens=30,
        version="0.1.0",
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
