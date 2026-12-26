import io
from dataclasses import replace

import pytest

from fonck_agent.models.base import TokenUsage
from fonck_agent.orchestrator import ProgressEvent
from fonck_agent.ui import (
    ANSI_RESET,
    FINAL_RESPONSE_STYLE,
    OUTPUT_STYLE,
    SKILL_NAME_ANSI,
    SKILL_NAME_STYLE,
    SPINNER_FRAMES,
    STATUS_STYLE,
    TOOL_CALL_STYLE,
    PlainPresenter,
    RichPresenter,
    StatusSnapshot,
    create_presenter,
    fit_styled,
    fit_text,
    format_progress,
    format_token_split,
    output_box_title,
    progress_kind,
    render_status,
    single_row,
    spinner_frame,
    split_styled,
    status_bar,
    usage_percent,
    visible_width,
)


@pytest.mark.parametrize(
    ("used", "limit", "expected"),
    [
        (0, 100, 0),
        (50, 100, 50),
        (12_340, 64_000, 19),
        (18_900, 100_000, 19),
        (150, 100, 100),
        (-5, 100, 0),
        (50, 0, 0),
        (50, -10, 0),
    ],
)
def test_usage_percent(used: int, limit: int, expected: int) -> None:
    assert usage_percent(used, limit) == expected


def _session_usage() -> TokenUsage:
    return TokenUsage(
        prompt_tokens=20_000,
        completion_tokens=900,
        total_tokens=20_900,
        cache_hit_tokens=18_900,
        cache_miss_tokens=1_100,
    )


def _snapshot() -> StatusSnapshot:
    return StatusSnapshot(
        session_id="session-123",
        model_label="deepseek-api/deepseek-flash",
        iteration=2,
        max_iterations=8,
        context_tokens=12_340,
        context_limit_tokens=64_000,
        session_usage=_session_usage(),
        version="0.1.0",
    )


def test_render_status_includes_session_model_tokens_and_percentages() -> None:
    rendered = render_status(_snapshot())

    assert rendered.startswith(
        "session session-123 | fonck 0.1.0 | deepseek-api/deepseek-flash | "
    )
    assert "iter 2/8" in rendered
    assert "ctx 12,340/64,000 (19%)" in rendered
    assert "tokens 20,900 (cached 18,900 | uncached 1,100 | out 900)" in rendered
    assert "\n" not in rendered


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (
            TokenUsage(prompt_tokens=1_000, cache_hit_tokens=600, cache_miss_tokens=400),
            "cached 600 | uncached 400 | out 0",
        ),
        (TokenUsage(prompt_tokens=800, completion_tokens=40), "cached 0 | uncached 800 | out 40"),
        (TokenUsage(prompt_tokens=100, cache_hit_tokens=500, completion_tokens=7), "cached 500 | uncached 0 | out 7"),
        (TokenUsage(), "cached 0 | uncached 0 | out 0"),
    ],
)
def test_format_token_split_separates_cached_input_uncached_input_and_output(
    usage: TokenUsage,
    expected: str,
) -> None:
    assert format_token_split(usage) == expected


@pytest.mark.parametrize(
    ("version", "expected_prefix"),
    [
        ("0.1.0", "session session-123 | fonck 0.1.0 | deepseek-api/deepseek-flash | "),
        ("", "session session-123 | deepseek-api/deepseek-flash | "),
    ],
)
def test_render_status_shows_version_only_when_known(version: str, expected_prefix: str) -> None:
    snapshot = replace(_snapshot(), version=version)

    rendered = render_status(snapshot)

    assert rendered.startswith(expected_prefix)
    assert ("fonck " in rendered) is bool(version)


@pytest.mark.parametrize(
    ("phase", "message", "model_label", "expected"),
    [
        ("model.request", "requesting model response", "deepseek-flash", "requesting deepseek-flash…"),
        ("model.request", "requesting model response", None, "requesting model…"),
        ("model.response", "model response received (10 tokens)", "deepseek-flash", "model response received (10 tokens)"),
        ("tool.start", "running shell: printf bounded", None, "running shell: printf bounded"),
        ("tool.finish", "shell finished (exit 0, 0.01s)", None, "shell finished (exit 0, 0.01s)"),
        ("compaction.start", "", None, "compacting context…"),
        ("compaction.finish", "context compacted (3 messages summarized)", None, "context compacted (3 messages summarized)"),
    ],
)
def test_format_progress(
    phase: str,
    message: str,
    model_label: str | None,
    expected: str,
) -> None:
    event = ProgressEvent(
        phase=phase,
        iteration=1,
        max_iterations=8,
        message=message,
    )

    assert format_progress(event, model_label=model_label) == f"[iter 1/8] {expected}"


def test_plain_presenter_routes_messages_and_status() -> None:
    messages: list[str] = []
    statuses: list[str] = []
    presenter = PlainPresenter(messages.append, statuses.append)

    presenter.print("hello")
    presenter.update_status(_snapshot())

    assert messages == ["hello"]
    assert len(statuses) == 1
    assert statuses[0] == render_status(_snapshot())


def test_plain_presenter_prints_final_response_without_ansi() -> None:
    messages: list[str] = []
    presenter = PlainPresenter(messages.append)

    presenter.print_final("Task done")

    assert messages == ["Task done"]


def test_rich_presenter_styles_final_response() -> None:
    class FakeConsole:
        def __init__(self) -> None:
            self.printed: list[object] = []

        def print(self, renderable: object) -> None:
            self.printed.append(renderable)

    presenter = RichPresenter(io.StringIO())
    fake_console = FakeConsole()
    presenter._console = fake_console

    presenter.print_final("Task done")

    assert len(fake_console.printed) == 1
    rendered = fake_console.printed[0]
    assert rendered.plain == "Task done"
    assert rendered.style == FINAL_RESPONSE_STYLE


def test_plain_presenter_prefers_plain_skill_listing() -> None:
    messages: list[str] = []
    presenter = PlainPresenter(messages.append)

    presenter.print_skill("alpha", "Demo skill", prefix="1. ")

    assert messages == ["1. alpha - Demo skill"]


def test_rich_presenter_highlights_skill_names() -> None:
    class FakeConsole:
        def __init__(self) -> None:
            self.printed: list[object] = []

        def print(self, renderable: object) -> None:
            self.printed.append(renderable)

    presenter = RichPresenter(io.StringIO())
    fake_console = FakeConsole()
    presenter._console = fake_console

    presenter.print_skill("alpha", "Demo skill", prefix="1. ")

    rendered = fake_console.printed[0]
    assert rendered.plain == "1. alpha - Demo skill"
    styles = [span.style for span in rendered.spans]
    assert SKILL_NAME_STYLE in styles


def test_create_presenter_falls_back_to_plain_when_not_a_tty() -> None:
    messages: list[str] = []
    presenter = create_presenter(messages.append, stream=io.StringIO())

    assert isinstance(presenter, PlainPresenter)
    presenter.print("plain")
    assert messages == ["plain"]


def test_rich_presenter_suspends_live_and_resumes_only_on_next_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fonck_agent import ui

    lives: list[object] = []

    class FakeLive:
        def __init__(self, renderable: object, *, console: object, transient: bool) -> None:
            self.console = console
            self.renderable = renderable
            self.started = False
            self.stopped = False
            self.updates: list[object] = []
            lives.append(self)

        def start(self) -> None:
            self.started = True

        def update(self, renderable: object, refresh: bool = False) -> None:
            self.renderable = renderable
            self.updates.append(renderable)

        def stop(self) -> None:
            self.stopped = True

    monkeypatch.setattr(ui, "Live", FakeLive)
    later = StatusSnapshot(
        session_id="session-123",
        model_label="deepseek-api/deepseek-flash",
        iteration=3,
        max_iterations=8,
        context_tokens=13_000,
        context_limit_tokens=64_000,
        session_usage=_session_usage(),
    )
    presenter = RichPresenter(io.StringIO())

    presenter.update_status(_snapshot())
    assert len(lives) == 1
    first = lives[0]
    assert first.started is True
    assert first.renderable.plain == status_bar(render_status(_snapshot()), 80)

    presenter.suspend()
    assert first.stopped is True
    presenter.update_status(later)
    assert len(lives) == 1

    presenter.resume()
    assert len(lives) == 1

    presenter.update_status(later)
    assert len(lives) == 2
    second = lives[1]
    assert second.started is True
    assert second.renderable.plain == status_bar(render_status(later), 80)


class _RecordingConsole:
    def __init__(self) -> None:
        self.printed: list[object] = []

    def print(self, renderable: object) -> None:
        self.printed.append(renderable)


def _rich_presenter() -> tuple[RichPresenter, _RecordingConsole]:
    presenter = RichPresenter(io.StringIO())
    console = _RecordingConsole()
    presenter._console = console
    return presenter, console


@pytest.mark.parametrize(
    ("phase", "expected"),
    [
        ("tool.start", "tool"),
        ("tool.finish", "tool"),
        ("model.request", ""),
        ("compaction.start", ""),
        ("compaction.finish", ""),
    ],
)
def test_progress_kind_marks_tool_activity(phase: str, expected: str) -> None:
    event = ProgressEvent(phase=phase, iteration=1, max_iterations=8, message="detail")

    assert progress_kind(event) == expected


@pytest.mark.parametrize(
    ("count", "expected"),
    [(1, "shell finished (exit 0) · 1 line"), (3, "shell finished (exit 0) · 3 lines")],
)
def test_output_box_title_counts_the_output_lines(
    count: int,
    expected: str,
) -> None:
    event = ProgressEvent(
        phase="tool.finish",
        iteration=1,
        max_iterations=8,
        message="shell finished (exit 0)",
        output=tuple(str(index) for index in range(count)),
    )

    assert output_box_title(event) == expected


def test_rich_presenter_highlights_tool_calls_only() -> None:
    presenter, console = _rich_presenter()

    presenter.print_styled("[iter 1/8] running shell: ls", kind="tool")
    presenter.print_styled("[iter 1/8] requesting model…", kind="")

    tool_line, plain_line = console.printed
    assert tool_line.plain == "[iter 1/8] running shell: ls"
    assert tool_line.style == TOOL_CALL_STYLE
    assert plain_line == "[iter 1/8] requesting model…"


def test_rich_presenter_dims_output_box_lines() -> None:
    presenter, console = _rich_presenter()

    presenter.print_output("shell finished (exit 0) · 2 lines", ["one", "two"])

    assert [(item.plain, item.style) for item in console.printed] == [
        ("shell finished (exit 0) · 2 lines", OUTPUT_STYLE),
        ("  one", OUTPUT_STYLE),
        ("  two", OUTPUT_STYLE),
    ]


def test_plain_presenter_prints_output_without_ansi() -> None:
    messages: list[str] = []
    presenter = PlainPresenter(messages.append)

    presenter.print_styled("[iter 1/8] running shell: ls", kind="tool")
    presenter.print_output("shell finished (exit 0) · 2 lines", ["one", "two"])

    assert messages == [
        "[iter 1/8] running shell: ls",
        "shell finished (exit 0) · 2 lines",
        "  one",
        "  two",
    ]


def test_rich_presenter_highlights_the_status_bar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fonck_agent import ui

    lives: list[object] = []

    class FakeLive:
        def __init__(self, renderable: object, *, console: object, transient: bool) -> None:
            self.renderable = renderable
            lives.append(self)

        def start(self) -> None:
            pass

        def update(self, renderable: object, refresh: bool = False) -> None:
            self.renderable = renderable

        def stop(self) -> None:
            pass

    monkeypatch.setattr(ui, "Live", FakeLive)
    presenter = RichPresenter(io.StringIO())
    presenter.update_status(_snapshot())

    rendered = lives[0].renderable
    assert rendered.plain == status_bar(render_status(_snapshot()), 80)
    assert len(rendered.plain) == 80
    assert rendered.style == STATUS_STYLE


def test_rich_presenter_fills_the_whole_row_with_the_status_bar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fonck_agent import ui

    lives: list[object] = []

    class FakeLive:
        def __init__(self, renderable: object, *, console: object, transient: bool) -> None:
            self.renderable = renderable
            lives.append(self)

        def start(self) -> None:
            pass

        def update(self, renderable: object, refresh: bool = False) -> None:
            self.renderable = renderable

        def stop(self) -> None:
            pass

    monkeypatch.setattr(ui, "Live", FakeLive)
    presenter = RichPresenter(io.StringIO())
    presenter._console.width = 60
    presenter.update_status(_snapshot())

    rendered = lives[0].renderable
    assert len(rendered.plain) == 60
    assert rendered.plain.startswith("session session-123 | fonck 0.1.0")
    assert rendered.plain.endswith("…")
    assert rendered.style == STATUS_STYLE


@pytest.mark.parametrize(
    ("text", "width", "expected"),
    [
        ("abc", 5, "abc"),
        ("abcdef", 5, "abcd…"),
        ("abcdef", 6, "abcdef"),
        ("abcdef", 1, "…"),
        ("abc", 0, ""),
        ("abc", -3, ""),
    ],
)
def test_fit_text_truncates_and_marks_the_cut(
    text: str,
    width: int,
    expected: str,
) -> None:
    assert fit_text(text, width) == expected


def test_single_row_flattens_line_breaks_into_spaces() -> None:
    assert single_row("running shell: cat > a.py <<'EOF'\nprint('a')\nEOF") == (
        "running shell: cat > a.py <<'EOF' print('a') EOF"
    )
    assert single_row("already one row") == "already one row"


def test_fit_text_never_returns_more_than_one_row() -> None:
    fitted = fit_text("cat > a.py <<'EOF'\nprint('a')\nEOF", 200)

    assert "\n" not in fitted
    assert fitted == "cat > a.py <<'EOF' print('a') EOF"


def test_fit_styled_never_returns_more_than_one_row() -> None:
    styled = f"{SKILL_NAME_ANSI}cat > a.py <<'EOF'\nprint('a'){ANSI_RESET}"

    fitted = fit_styled(styled, 200)

    assert "\n" not in fitted
    assert visible_width(fitted) == len("cat > a.py <<'EOF' print('a')")


def test_status_bar_stays_on_one_row_when_the_status_has_a_line_break() -> None:
    padded = status_bar("session s1\nfonck> ", 40)

    assert "\n" not in padded
    assert len(padded) == 40


def test_format_progress_flattens_a_multiline_command() -> None:
    event = ProgressEvent(
        phase="tool.start",
        iteration=3,
        max_iterations=10,
        message="running shell: cat > a.py <<'EOF'\nprint('a')\nEOF",
    )

    assert format_progress(event) == (
        "[iter 3/10] running shell: cat > a.py <<'EOF' print('a') EOF"
    )


def test_status_bar_pads_to_the_terminal_width() -> None:
    rendered = render_status(_snapshot())

    padded = status_bar(rendered, 200)

    assert padded == rendered.ljust(200)
    assert len(padded) == 200
    assert status_bar("hi", 0) == "hi"


def test_visible_width_ignores_escape_sequences() -> None:
    styled = f"{SKILL_NAME_ANSI}plan{ANSI_RESET} - {SKILL_NAME_ANSI}x{ANSI_RESET}"

    assert visible_width(styled) == 8
    assert visible_width("plain") == 5


@pytest.mark.parametrize("width", [9, 5, 3, 2])
def test_fit_styled_truncates_without_cutting_an_escape_sequence(width: int) -> None:
    styled = f"{SKILL_NAME_ANSI}abcdefghij{ANSI_RESET}"

    fitted = fit_styled(styled, width)

    assert visible_width(fitted) == width
    assert fitted.startswith(SKILL_NAME_ANSI)
    # the cut is marked and the color is closed after the ellipsis
    assert fitted.endswith(f"…{ANSI_RESET}")
    # no escape sequence was cut in half, so the plain text is exactly the cut
    plain = fitted.replace(SKILL_NAME_ANSI, "").replace(ANSI_RESET, "")
    assert plain == "abcdefghij"[: width - 1] + "…"


def test_fit_styled_collapses_a_one_column_budget_to_the_ellipsis() -> None:
    assert fit_styled(f"{SKILL_NAME_ANSI}abc{ANSI_RESET}", 1) == "…"
    assert fit_styled(f"{SKILL_NAME_ANSI}abc{ANSI_RESET}", 0) == ""


def test_fit_styled_leaves_short_styled_text_alone() -> None:
    styled = f"{SKILL_NAME_ANSI}short{ANSI_RESET}"

    assert fit_styled(styled, 20) == styled


def test_fit_styled_only_resets_when_it_cut_styled_text() -> None:
    assert fit_styled("abcdefgh", 4) == "abc…"


def test_split_styled_breaks_text_into_rows_of_the_requested_width() -> None:
    assert split_styled("abcdefg", 3) == ["abc", "def", "g"]


def test_split_styled_leaves_text_that_fits_alone() -> None:
    assert split_styled("abc", 3) == ["abc"]
    assert split_styled("", 10) == [""]


def test_split_styled_keeps_escape_sequences_without_counting_them() -> None:
    styled = f"{SKILL_NAME_ANSI}abcdef{ANSI_RESET}"

    rows = split_styled(styled, 3)

    assert [visible_width(row) for row in rows] == [3, 3]
    assert "".join(rows) == styled
    assert rows[0].startswith(SKILL_NAME_ANSI)


def test_spinner_frame_cycles_through_the_frames() -> None:
    frames = [spinner_frame(index) for index in range(len(SPINNER_FRAMES) + 2)]

    assert "".join(frames[: len(SPINNER_FRAMES)]) == SPINNER_FRAMES
    assert frames[-2:] == list(SPINNER_FRAMES[:2])


def test_spinner_frame_handles_large_and_negative_indices() -> None:
    assert spinner_frame(1000) == SPINNER_FRAMES[1000 % len(SPINNER_FRAMES)]
    assert spinner_frame(-1) == SPINNER_FRAMES[-1]
