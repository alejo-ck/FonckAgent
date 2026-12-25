import io
from dataclasses import replace

import pytest

from fonck_agent.orchestrator import ProgressEvent
from fonck_agent.ui import (
    FINAL_RESPONSE_STYLE,
    SKILL_NAME_STYLE,
    PlainPresenter,
    RichPresenter,
    StatusSnapshot,
    create_presenter,
    format_progress,
    render_status,
    usage_percent,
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


def _snapshot() -> StatusSnapshot:
    return StatusSnapshot(
        session_id="session-123",
        model_label="deepseek-api/deepseek-flash",
        iteration=2,
        max_iterations=8,
        objective_tokens=18_900,
        token_budget=100_000,
        context_tokens=12_340,
        context_limit_tokens=64_000,
        session_tokens=45_600,
        version="0.1.0",
    )


def test_render_status_includes_session_model_tokens_and_percentages() -> None:
    rendered = render_status(_snapshot())

    assert rendered.startswith(
        "session session-123 | fonck 0.1.0 | deepseek-api/deepseek-flash | "
    )
    assert "iter 2/8" in rendered
    assert "ctx 12,340/64,000 (19%)" in rendered
    assert "objective 18,900/100,000 (19%)" in rendered
    assert "session total 45,600" in rendered
    assert "\n" not in rendered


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
        objective_tokens=10,
        token_budget=100_000,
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
        objective_tokens=20_000,
        token_budget=100_000,
        context_tokens=13_000,
        context_limit_tokens=64_000,
        session_tokens=46_000,
    )
    presenter = RichPresenter(io.StringIO())

    presenter.update_status(_snapshot())
    assert len(lives) == 1
    first = lives[0]
    assert first.started is True
    assert first.renderable.plain == render_status(_snapshot())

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
    assert second.renderable.plain == render_status(later)
