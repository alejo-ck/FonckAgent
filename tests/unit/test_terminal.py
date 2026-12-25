import os

from fonck_agent.terminal import KeyDecoder, LineEditor, Selector, TerminalConsole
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
