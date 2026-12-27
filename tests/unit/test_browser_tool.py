import builtins
import json
import sys
import types
from pathlib import Path

import pytest
from support import (
    FakeBrowserBackend,
    FakePage,
    fake_browser_factory,
    make_settings,
    tool_context,
)

from fonck_agent.models.base import ToolCall
from fonck_agent.tools.browser import (
    BrowserNavigationError,
    BrowserToolAdapter,
    PlaywrightBackend,
    _normalize_host,
    bounded_text,
    collapse_text,
)
from fonck_agent.tools.robots import (
    BrowserUnavailableError,
    RobotsPolicy,
    RobotsResponse,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", ""),
        ("  spaced   out  ", "spaced out"),
        ("a\n\n\n\nb\n\n", "a\n\nb"),
        ("\n\n  lead and trail  \n", "lead and trail"),
        ("one\ttab", "one tab"),
    ],
)
def test_collapse_text_normalizes_whitespace(raw: str, expected: str) -> None:
    assert collapse_text(raw) == expected


@pytest.mark.parametrize(
    ("text", "limit", "expected", "truncated"),
    [
        ("short", 5, "short", False),
        ("exactly", 7, "exactly", False),
        ("over the limit", 4, "over\n...[truncated]", True),
        ("", 0, "", False),
    ],
)
def test_bounded_text_caps_content(
    text: str,
    limit: int,
    expected: str,
    truncated: bool,
) -> None:
    bounded, was_truncated = bounded_text(text, limit)

    assert bounded == expected
    assert was_truncated is truncated


@pytest.mark.parametrize(
    ("url", "host"),
    [
        ("https://example.com/a", "example.com"),
        ("https://Example.COM:8443/a", "example.com"),
        ("http://sub.example.com", "sub.example.com"),
    ],
)
def test_normalize_host_lowercases_the_host(url: str, host: str) -> None:
    assert _normalize_host(url) == host


@pytest.mark.parametrize("url", ["/relative", "example.com", "https://"])
def test_normalize_host_rejects_urls_without_a_host(url: str) -> None:
    with pytest.raises(ValueError, match="host"):
        _normalize_host(url)


def test_playwright_backend_reports_a_missing_playwright(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name.startswith("playwright"):
            raise ImportError("No module named 'playwright'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    backend = PlaywrightBackend()

    with pytest.raises(BrowserUnavailableError, match="extra browser"):
        backend.open("https://example.com", timeout_seconds=5)


def test_playwright_backend_translates_a_navigation_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Page:
        def set_default_timeout(self, _milliseconds: float) -> None:
            return None

        def goto(self, url: str, **_kwargs: object) -> None:
            raise RuntimeError(f"net::ERR_NAME_NOT_RESOLVED at {url}")

    class _Context:
        def new_page(self) -> _Page:
            return _Page()

        def close(self) -> None:
            return None

    class _Browser:
        def new_context(self, **_kwargs: object) -> _Context:
            return _Context()

        def close(self) -> None:
            return None

    class _Chromium:
        def launch(self, **_kwargs: object) -> _Browser:
            return _Browser()

    class _Playwright:
        chromium = _Chromium()

        def start(self) -> "_Playwright":
            return self

        def stop(self) -> None:
            return None

    module = types.ModuleType("playwright.sync_api")
    module.sync_playwright = lambda: _Playwright()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "playwright", types.ModuleType("playwright"))
    monkeypatch.setitem(sys.modules, "playwright.sync_api", module)
    backend = PlaywrightBackend()

    with pytest.raises(BrowserNavigationError, match="Cannot open https://example.com"):
        backend.open("https://example.com", timeout_seconds=5)


def test_playwright_backend_close_is_idempotent() -> None:
    backend = PlaywrightBackend()

    backend.close()
    backend.close()

    assert backend.status() is None
    assert backend.current_url() == ""
    assert backend.title() == ""
    assert backend.links() == ()
    assert backend.has_password_field() is False
    assert backend.extract() == ""


def test_playwright_backend_relaunch_headed_reports_a_missing_display(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_display(_self: PlaywrightBackend, _timeout_seconds: float) -> object:
        raise BrowserUnavailableError("chromium could not be started")

    backend = PlaywrightBackend()
    monkeypatch.setattr(PlaywrightBackend, "_ensure_page", no_display)

    with pytest.raises(BrowserUnavailableError, match="visible browser window"):
        backend.relaunch_headed(timeout_seconds=5)

    # The relaunch marked the browser headed, so the second call is a no-op
    # instead of another failing launch.
    backend.relaunch_headed(timeout_seconds=5)


_PAGE_URL = "https://example.com/page"


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def _robots(text: str = "User-agent: *\n", *, status: int = 200) -> RobotsPolicy:
    return RobotsPolicy(lambda url: RobotsResponse(status=status, text=text))


def _adapter(
    workspace: Path,
    backend: FakeBrowserBackend,
    *,
    robots: RobotsPolicy | None = None,
    clock: _Clock | None = None,
    **settings: object,
) -> tuple[BrowserToolAdapter, list[FakeBrowserBackend]]:
    factory = fake_browser_factory(backend)
    timer = clock if clock is not None else _Clock()
    adapter = BrowserToolAdapter(
        make_settings(workspace, **settings),
        backend_factory=factory,
        robots=robots if robots is not None else _robots(),
        clock=timer,
        sleeper=timer.sleep,
    )
    return adapter, factory.created


def _call(arguments: dict[str, object], call_id: str = "call-1") -> ToolCall:
    return ToolCall(id=call_id, name="browser", arguments=arguments)


@pytest.fixture
def fake_page() -> FakeBrowserBackend:
    return FakeBrowserBackend(
        pages={
            _PAGE_URL: FakePage(
                title="Example page",
                body="Hello   world\n\n\n\nMore text\n",
                links=("https://example.com/next",),
            )
        }
    )


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"action": "dance"}, "action must be one of"),
        ({"action": "open"}, "requires 'url'"),
        ({"action": "click"}, "requires 'selector'"),
        ({"action": "type", "selector": "#q"}, "requires 'text'"),
        ({"action": "open", "url": 5}, "url must be a string"),
        ({"action": "open", "url": _PAGE_URL, "timeout_seconds": 0}, "positive number"),
    ],
)
def test_invalid_requests_become_error_content(
    arguments: dict[str, object],
    message: str,
    workspace: Path,
    fake_page: FakeBrowserBackend,
) -> None:
    adapter, _factory = _adapter(workspace, fake_page)

    outcome = adapter.execute(_call(arguments), tool_context(workspace)[0])

    assert message in json.loads(outcome.content)["error"]
    assert fake_page.opened == []


@pytest.mark.parametrize(
    ("url", "trusted", "approved", "expected"),
    [
        (_PAGE_URL, ("example.com",), None, "completed"),
        (_PAGE_URL, ("example.com",), False, "completed"),
        (_PAGE_URL, (), True, "completed"),
        (_PAGE_URL, (), False, "denied"),
        (_PAGE_URL, (), None, "approval_required"),
    ],
)
def test_open_approval_paths(
    url: str,
    trusted: tuple[str, ...],
    approved: bool | None,
    expected: str,
    workspace: Path,
    fake_page: FakeBrowserBackend,
) -> None:
    adapter, _factory = _adapter(workspace, fake_page, browser_trusted_hosts=trusted)

    outcome = adapter.execute(
        _call({"action": "open", "url": url}),
        tool_context(workspace, approved=approved)[0],
    )

    if expected == "approval_required":
        assert outcome.approval is not None
        assert outcome.approval.details == (("Action", "open"), ("URL", url))
        assert outcome.events == ()
        assert fake_page.opened == []
        return
    assert outcome.approval is None
    assert outcome.events[0].payload["status_label"] == expected
    assert fake_page.opened == ([url] if expected == "completed" else [])
    if expected == "denied":
        assert outcome.events[0].payload["approval"] == "denied"
        assert "was denied" in json.loads(outcome.content)["error"]


def test_trusted_host_is_auto_approved_in_the_audit_event(
    workspace: Path,
    fake_page: FakeBrowserBackend,
) -> None:
    adapter, _factory = _adapter(workspace, fake_page, browser_trusted_hosts=("example.com",))

    outcome = adapter.execute(
        _call({"action": "open", "url": _PAGE_URL}),
        tool_context(workspace)[0],
    )

    event = outcome.events[0]
    assert event.kind == "browser.result"
    assert event.payload["approval"] == "auto"
    assert event.payload["robots"] == "allowed"
    assert event.payload["content_chars"] > 0
    assert "Hello   world" not in json.dumps(event.payload)


def test_page_body_is_never_written_to_the_audit_event(
    workspace: Path,
    fake_page: FakeBrowserBackend,
) -> None:
    adapter, _factory = _adapter(workspace, fake_page, browser_trusted_hosts=("example.com",))

    outcome = adapter.execute(
        _call({"action": "open", "url": _PAGE_URL}),
        tool_context(workspace)[0],
    )

    assert "More text" in outcome.content
    assert "More text" not in json.dumps(outcome.events[0].payload)


def test_open_returns_readable_content_and_reuses_the_page(
    workspace: Path,
    fake_page: FakeBrowserBackend,
) -> None:
    adapter, _factory = _adapter(workspace, fake_page, browser_trusted_hosts=("example.com",))

    outcome = adapter.execute(
        _call({"action": "open", "url": _PAGE_URL}),
        tool_context(workspace)[0],
    )
    result = json.loads(outcome.content)

    assert result["title"] == "Example page"
    assert result["content"] == "Hello world\n\nMore text"
    assert result["final_url"] == _PAGE_URL
    assert result["links"] == ["https://example.com/next"]
    assert outcome.output == ("Hello world", "", "More text")

    adapter.execute(_call({"action": "extract"}, call_id="call-2"), tool_context(workspace)[0])
    assert fake_page.opened == [_PAGE_URL]


def test_actions_require_an_open_page(
    workspace: Path,
    fake_page: FakeBrowserBackend,
) -> None:
    adapter, _factory = _adapter(workspace, fake_page)

    outcome = adapter.execute(
        _call({"action": "extract"}),
        tool_context(workspace)[0],
    )

    assert "No page is open" in json.loads(outcome.content)["error"]


def test_click_and_type_act_on_the_current_page(
    workspace: Path,
    fake_page: FakeBrowserBackend,
) -> None:
    adapter, _factory = _adapter(workspace, fake_page, browser_trusted_hosts=("example.com",))
    adapter.execute(_call({"action": "open", "url": _PAGE_URL}), tool_context(workspace)[0])

    clicked = adapter.execute(
        _call({"action": "click", "selector": "https://example.com/next"}, "call-2"),
        tool_context(workspace)[0],
    )
    typed = adapter.execute(
        _call({"action": "type", "selector": "#q", "text": "hello"}, "call-3"),
        tool_context(workspace)[0],
    )

    assert fake_page.clicks == ["https://example.com/next"]
    assert fake_page.typed == [("#q", "hello")]
    assert json.loads(clicked.content)["final_url"] == "https://example.com/next"
    assert json.loads(typed.content)["status_label"] == "completed"


def test_close_shuts_the_browser_down(
    workspace: Path,
    fake_page: FakeBrowserBackend,
) -> None:
    adapter, _factory = _adapter(workspace, fake_page, browser_trusted_hosts=("example.com",))
    adapter.execute(_call({"action": "open", "url": _PAGE_URL}), tool_context(workspace)[0])

    outcome = adapter.execute(_call({"action": "close"}, "call-2"), tool_context(workspace)[0])
    adapter.close()
    adapter.close()

    assert fake_page.closed == 1
    assert json.loads(outcome.content)["action"] == "close"


def test_progress_messages_name_the_action(
    workspace: Path,
    fake_page: FakeBrowserBackend,
) -> None:
    adapter, _factory = _adapter(workspace, fake_page, browser_trusted_hosts=("example.com",))
    context, reports = tool_context(workspace)

    adapter.execute(_call({"action": "open", "url": _PAGE_URL}), context)
    adapter.execute(_call({"action": "click", "selector": "#go"}, "call-2"), context)
    adapter.execute(_call({"action": "type", "selector": "#q", "text": "hi"}, "call-3"), context)
    adapter.execute(_call({"action": "links"}, "call-4"), context)
    adapter.execute(_call({"action": "close"}, "call-5"), context)

    assert [report.message for report in reports] == [
        f"browsing {_PAGE_URL}",
        "clicking #go",
        "typing into #q",
        "listing links of the current page",
        "closing the browser",
    ]


def test_unavailable_playwright_becomes_error_content(workspace: Path) -> None:
    def failing_factory() -> FakeBrowserBackend:
        raise BrowserUnavailableError("Playwright is not installed")

    adapter = BrowserToolAdapter(
        make_settings(workspace, browser_trusted_hosts=("example.com",)),
        backend_factory=failing_factory,
        robots=_robots(),
    )

    outcome = adapter.execute(
        _call({"action": "open", "url": _PAGE_URL}),
        tool_context(workspace)[0],
    )
    adapter.close()

    assert "Playwright is not installed" in json.loads(outcome.content)["error"]
    assert outcome.events[0].payload["status_label"] == "no_display"


def test_robots_disallowed_navigation_is_refused(workspace: Path, fake_page: FakeBrowserBackend) -> None:
    adapter, _factory = _adapter(
        workspace,
        fake_page,
        robots=_robots("User-agent: *\nDisallow: /page\n"),
        browser_trusted_hosts=("example.com",),
    )

    outcome = adapter.execute(
        _call({"action": "open", "url": _PAGE_URL}),
        tool_context(workspace)[0],
    )

    assert "disallowed by" in json.loads(outcome.content)["error"]
    assert "robots.txt" in json.loads(outcome.content)["error"]
    assert fake_page.opened == []


def test_respect_robots_can_be_switched_off(workspace: Path, fake_page: FakeBrowserBackend) -> None:
    adapter, _factory = _adapter(
        workspace,
        fake_page,
        robots=_robots("User-agent: *\nDisallow: /\n"),
        browser_trusted_hosts=("example.com",),
        browser_respect_robots=False,
    )

    outcome = adapter.execute(
        _call({"action": "open", "url": _PAGE_URL}),
        tool_context(workspace)[0],
    )

    assert json.loads(outcome.content)["status_label"] == "completed"
    assert fake_page.opened == [_PAGE_URL]


@pytest.mark.parametrize(
    ("page", "relaunches"),
    [
        (FakePage(password_field=True), 1),
        (FakePage(status=401), 1),
        (FakePage(status=200), 0),
    ],
)
def test_login_wall_opens_a_headed_window_and_completes(
    page: FakePage,
    relaunches: int,
    workspace: Path,
) -> None:
    backend = FakeBrowserBackend(
        pages={_PAGE_URL: page},
        login_clears_after_polls=1,
    )
    adapter, _factory = _adapter(workspace, backend, browser_trusted_hosts=("example.com",))
    context, reports = tool_context(workspace)

    outcome = adapter.execute(_call({"action": "open", "url": _PAGE_URL}), context)

    assert backend.headed_relaunches == relaunches
    assert json.loads(outcome.content)["status_label"] == "completed"
    assert json.loads(outcome.content)["headed"] is (relaunches == 1)
    if relaunches:
        assert any("sign-in" in report.message for report in reports)


def test_login_wall_that_never_clears_times_out(workspace: Path) -> None:
    backend = FakeBrowserBackend(
        pages={_PAGE_URL: FakePage(password_field=True)},
        login_clears_after_polls=None,
    )
    clock = _Clock()
    adapter, _factory = _adapter(
        workspace,
        backend,
        clock=clock,
        browser_trusted_hosts=("example.com",),
        browser_login_timeout_seconds=5,
    )

    outcome = adapter.execute(
        _call({"action": "open", "url": _PAGE_URL}),
        tool_context(workspace)[0],
    )

    assert "sign-in did not complete" in json.loads(outcome.content)["error"]
    assert clock.now >= 5
