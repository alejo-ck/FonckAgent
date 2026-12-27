import json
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
from fonck_agent.tools.browser import CrawlToolAdapter
from fonck_agent.tools.robots import (
    BrowserUnavailableError,
    RobotsPolicy,
    RobotsResponse,
)

_SITE = "https://example.com"
_OTHER = "https://other.test/x"


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def _robots(
    clock: _Clock,
    text: str = "User-agent: *\n",
    *,
    delay: float = 0.0,
) -> RobotsPolicy:
    return RobotsPolicy(
        lambda url: RobotsResponse(status=200, text=text),
        default_delay=delay,
        clock=clock,
        sleeper=clock.sleep,
    )


def _site(
    *,
    home_links: tuple[str, ...] = (f"{_SITE}/a", f"{_SITE}/b"),
    extra: dict[str, FakePage] | None = None,
) -> FakeBrowserBackend:
    pages = {
        f"{_SITE}/": FakePage(title="Home", body="Home page", links=home_links),
        f"{_SITE}/a": FakePage(title="A", body="Page A", links=(f"{_SITE}/c",)),
        f"{_SITE}/b": FakePage(title="B", body="Page B"),
        f"{_SITE}/c": FakePage(title="C", body="Page C"),
        _OTHER: FakePage(title="Other", body="Other page"),
    }
    pages.update(extra or {})
    return FakeBrowserBackend(pages=pages)


def _adapter(
    workspace: Path,
    backend: FakeBrowserBackend,
    *,
    robots: RobotsPolicy,
    **settings: object,
) -> tuple[CrawlToolAdapter, list[FakeBrowserBackend]]:
    factory = fake_browser_factory(backend)
    adapter = CrawlToolAdapter(
        make_settings(workspace, **settings),
        backend_factory=factory,
        robots=robots,
        clock=_Clock(),
        sleeper=lambda seconds: None,
    )
    return adapter, factory.created


def _call(arguments: dict[str, object], call_id: str = "call-1") -> ToolCall:
    return ToolCall(id=call_id, name="crawl", arguments=arguments)


def _crawl(
    workspace: Path,
    backend: FakeBrowserBackend,
    *,
    trusted: tuple[str, ...] = ("example.com",),
    robots_text: str = "User-agent: *\n",
    delay: float = 0.0,
    approved: bool | None = True,
    arguments: dict[str, object] | None = None,
    **settings: object,
) -> tuple[dict[str, object], dict[str, object]]:
    """Run one crawl and return (result payload, audit event payload)."""
    clock = _Clock()
    adapter, _factory = _adapter(
        workspace,
        backend,
        robots=_robots(clock, robots_text, delay=delay),
        browser_trusted_hosts=trusted,
        **settings,
    )
    payload = {"url": f"{_SITE}/", **(arguments or {})}
    outcome = adapter.execute(_call(payload), tool_context(workspace, approved=approved)[0])
    event = outcome.events[0].payload if outcome.events else {}
    return json.loads(outcome.content), event


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"url": None}, "requires 'url'"),
        ({"url": "ftp://example.com/x"}, "must be an http or https url"),
        ({"url": f"{_SITE}/", "max_pages": 0}, "max_pages must be an integer >= 1"),
        ({"url": f"{_SITE}/", "max_depth": -1}, "max_depth must be an integer >= 0"),
        ({"url": f"{_SITE}/", "same_host": "yes"}, "same_host must be a boolean"),
    ],
)
def test_invalid_requests_become_error_content(
    arguments: dict[str, object],
    message: str,
    workspace: Path,
) -> None:
    backend = _site()
    result, event = _crawl(workspace, backend, arguments=arguments)

    assert message in result["error"]
    assert event["status_label"] == "error"
    assert backend.opened == []


def test_default_walk_reads_the_start_host_breadth_first(workspace: Path) -> None:
    backend = _site(home_links=(f"{_SITE}/a", f"{_SITE}/b", f"{_SITE}/a", "mailto:x@y.z", _OTHER))

    result, event = _crawl(workspace, backend)

    assert [page["url"] for page in result["pages"]] == [
        f"{_SITE}/",
        f"{_SITE}/a",
        f"{_SITE}/b",
        f"{_SITE}/c",
    ]
    assert [page["depth"] for page in result["pages"]] == [0, 1, 1, 2]
    assert result["pages"][0]["content"] == "Home page"
    assert result["skip_counts"] == {"duplicate": 1, "needs_approval": 1}
    assert result["status_label"] == "completed"
    assert result["approval"] == "auto"
    assert event["status_label"] == "completed"
    assert event["pages_visited"] == [page["url"] for page in result["pages"]]


def test_links_are_dropped_from_pages_when_not_requested(workspace: Path) -> None:
    backend = _site()

    result, _event = _crawl(workspace, backend, arguments={"include_links": False})

    assert len(result["pages"]) == 1
    assert result["pages"][0]["links"] == []


def test_max_pages_stops_the_walk(workspace: Path) -> None:
    backend = _site()

    result, _event = _crawl(workspace, backend, arguments={"max_pages": 2})

    assert len(result["pages"]) == 2
    assert result["skip_counts"]["max_pages"] == 2


def test_settings_cap_bounds_the_requested_max_pages(workspace: Path) -> None:
    backend = _site()

    result, _event = _crawl(workspace, backend, arguments={"max_pages": 99}, browser_crawl_max_pages=2)

    assert len(result["pages"]) == 2


def test_max_depth_stops_the_walk(workspace: Path) -> None:
    backend = _site()

    result, _event = _crawl(workspace, backend, arguments={"max_depth": 0})

    assert [page["url"] for page in result["pages"]] == [f"{_SITE}/"]
    assert result["skip_counts"]["max_depth"] == 2


def test_robots_disallowed_links_are_skipped(workspace: Path) -> None:
    backend = _site()

    result, _event = _crawl(workspace, backend, robots_text="User-agent: *\nDisallow: /a\n")

    assert [page["url"] for page in result["pages"]] == [f"{_SITE}/", f"{_SITE}/b"]
    assert result["skip_counts"] == {"robots": 1}
    assert f"{_SITE}/a" not in backend.opened


def test_robots_can_be_switched_off(workspace: Path) -> None:
    backend = _site()

    result, _event = _crawl(
        workspace,
        backend,
        robots_text="User-agent: *\nDisallow: /\n",
        browser_respect_robots=False,
    )

    assert len(result["pages"]) == 4


def test_cross_host_links_are_crawled_when_the_host_is_trusted(workspace: Path) -> None:
    backend = _site(home_links=(_OTHER,))

    result, _event = _crawl(workspace, backend, trusted=("example.com", "other.test"))

    assert [page["url"] for page in result["pages"]] == [f"{_SITE}/", _OTHER]
    assert result["skip_counts"] == {}


def test_duplicate_links_are_counted_and_opened_once(workspace: Path) -> None:
    backend = _site(home_links=(f"{_SITE}/a", f"{_SITE}/a", f"{_SITE}/a#frag"))

    result, _event = _crawl(workspace, backend)

    assert result["skip_counts"] == {"duplicate": 2}
    assert backend.opened.count(f"{_SITE}/a") == 1


def test_a_page_that_fails_to_open_is_skipped(workspace: Path) -> None:
    backend = _site(extra={f"{_SITE}/a": FakePage(title="A", error="net::ERR_TIMED_OUT")})

    result, _event = _crawl(workspace, backend)

    assert [page["url"] for page in result["pages"]] == [f"{_SITE}/", f"{_SITE}/b"]
    assert result["skip_counts"]["error"] == 1
    assert result["skipped"][0]["detail"] == "Cannot open https://example.com/a: net::ERR_TIMED_OUT"


def test_a_rate_limited_origin_is_dropped_from_the_walk(workspace: Path) -> None:
    limited = FakePage(title="Slow down", status=429, retry_after="30")
    backend = _site(home_links=(f"{_SITE}/a", f"{_SITE}/b"), extra={f"{_SITE}/a": limited})

    result, _event = _crawl(workspace, backend)

    assert [page["url"] for page in result["pages"]] == [f"{_SITE}/"]
    assert result["skip_counts"]["rate_limited"] == 2
    assert "429" in result["skipped"][0]["detail"]
    assert "Retry-After: 30" in result["skipped"][0]["detail"]
    assert backend.opened == [f"{_SITE}/", f"{_SITE}/a"]


def test_the_polite_delay_comes_from_the_robots_policy(workspace: Path) -> None:
    backend = _site()
    clock = _Clock()
    adapter, _factory = _adapter(
        workspace,
        backend,
        robots=_robots(clock, "User-agent: *\nCrawl-delay: 2\n", delay=0.5),
        browser_trusted_hosts=("example.com",),
    )

    outcome = adapter.execute(
        _call({"url": f"{_SITE}/", "max_pages": 3}),
        tool_context(workspace, approved=True)[0],
    )

    assert json.loads(outcome.content)["skip_counts"]["max_pages"] == 1
    assert clock.slept == [2.0, 2.0]


@pytest.mark.parametrize(
    ("trusted", "approved", "expected"),
    [
        (("example.com",), None, "completed"),
        (("example.com",), False, "completed"),
        ((), True, "completed"),
        ((), False, "denied"),
        ((), None, "approval_required"),
    ],
)
def test_approval_paths_match_the_browser_tool(
    trusted: tuple[str, ...],
    approved: bool | None,
    expected: str,
    workspace: Path,
) -> None:
    backend = _site()
    clock = _Clock()
    adapter, _factory = _adapter(
        workspace,
        backend,
        robots=_robots(clock),
        browser_trusted_hosts=trusted,
    )

    outcome = adapter.execute(
        _call({"url": f"{_SITE}/"}),
        tool_context(workspace, approved=approved)[0],
    )

    if expected == "approval_required":
        assert outcome.approval is not None
        assert outcome.approval.tool == "crawl"
        assert outcome.approval.details == (
            ("Action", "crawl"),
            ("URL", f"{_SITE}/"),
            ("Max pages", "5"),
        )
        assert backend.opened == []
        return
    assert outcome.approval is None
    assert outcome.events[0].payload["status_label"] == expected
    assert backend.opened[:1] == ([f"{_SITE}/"] if expected == "completed" else [])


def test_the_audit_event_carries_no_page_bodies(workspace: Path) -> None:
    backend = _site()
    clock = _Clock()
    adapter, _factory = _adapter(
        workspace,
        backend,
        robots=_robots(clock),
        browser_trusted_hosts=("example.com",),
    )

    outcome = adapter.execute(_call({"url": f"{_SITE}/"}), tool_context(workspace)[0])

    assert "Page C" in outcome.content
    assert "Page C" not in json.dumps(outcome.events[0].payload)
    assert outcome.events[0].kind == "crawl.result"


def test_progress_message_and_output_rows(workspace: Path) -> None:
    backend = _site()
    clock = _Clock()
    adapter, _factory = _adapter(
        workspace,
        backend,
        robots=_robots(clock),
        browser_trusted_hosts=("example.com",),
    )
    context, reports = tool_context(workspace)

    outcome = adapter.execute(_call({"url": f"{_SITE}/", "max_pages": 2}), context)

    assert [report.message for report in reports] == [f"crawling {_SITE}/ (up to 2 pages)"]
    assert outcome.output[:2] == (
        "[1] Home — 200 — 9 chars",
        "[2] A — 200 — 6 chars",
    )
    assert outcome.output[-1] == "skipped: max_pages 2"
    assert outcome.message == "crawled 2 pages (2 skipped)"


def test_missing_playwright_becomes_error_content(workspace: Path) -> None:
    def failing_factory() -> FakeBrowserBackend:
        raise BrowserUnavailableError("Playwright is not installed")

    adapter = CrawlToolAdapter(
        make_settings(workspace, browser_trusted_hosts=("example.com",)),
        backend_factory=failing_factory,
        robots=_robots(_Clock()),
    )

    outcome = adapter.execute(_call({"url": f"{_SITE}/"}), tool_context(workspace)[0])

    assert "Playwright is not installed" in json.loads(outcome.content)["error"]
    assert outcome.events[0].payload["status_label"] == "error"
    assert outcome.message == "crawl error"
