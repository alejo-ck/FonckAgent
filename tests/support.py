"""Helpers shared by the unit and integration suites."""

from dataclasses import dataclass, field
from pathlib import Path

from fonck_agent.config import Settings
from fonck_agent.policy import TrustedRootPolicy
from fonck_agent.sessions.models import Session
from fonck_agent.skills import SkillRegistry
from fonck_agent.tools.base import ToolContext
from fonck_agent.tools.browser import (
    BrowserBackend,
    BrowserBackendFactory,
    BrowserNavigationError,
    BrowserToolAdapter,
    CrawlToolAdapter,
)
from fonck_agent.tools.registry import ToolRegistry
from fonck_agent.tools.robots import RobotsFetcher, RobotsPolicy, RobotsResponse
from fonck_agent.tools.shell import ShellTool, ShellToolAdapter
from fonck_agent.tools.skills import SkillToolAdapter


def shell_tools(trusted_root: Path, *, skills: SkillRegistry | None = None) -> ToolRegistry:
    """The built-in tools for a test, registered the way the CLI registers them."""
    registry = ToolRegistry()
    registry.register(ShellToolAdapter(ShellTool(TrustedRootPolicy((trusted_root,)))))
    if skills is not None:
        registry.register(SkillToolAdapter(skills))
    return registry


@dataclass
class FakePage:
    """One in-memory page the fake browser serves."""

    title: str = "Example"
    status: int = 200
    retry_after: str | None = None
    body: str = "Example body text"
    links: tuple[str, ...] = ()
    password_field: bool = False
    error: str | None = None


@dataclass
class FakeBrowserBackend(BrowserBackend):
    """An in-memory browser: a page table plus the calls it received."""

    pages: dict[str, FakePage] = field(default_factory=dict)
    typed: list[tuple[str, str]] = field(default_factory=list)
    clicks: list[str] = field(default_factory=list)
    opened: list[str] = field(default_factory=list)
    headed_relaunches: int = 0
    closed: int = 0
    login_clears_after_polls: int | None = None
    _url: str = ""
    _polls: int = 0

    def open(self, url: str, *, timeout_seconds: float) -> None:
        self.opened.append(url)
        self._url = url
        page = self.pages.get(url)
        if page is not None and page.error is not None:
            raise BrowserNavigationError(f"Cannot open {url}: {page.error}")

    def click(self, selector: str, *, timeout_seconds: float) -> None:
        self.clicks.append(selector)
        page = self.pages.get(self._url)
        if page is not None and selector in page.links:
            self._url = selector

    def type(self, selector: str, text: str, *, timeout_seconds: float) -> None:
        self.typed.append((selector, text))

    def extract(self) -> str:
        return self._page().body

    def links(self) -> tuple[str, ...]:
        return self._page().links

    def current_url(self) -> str:
        return self._url

    def title(self) -> str:
        return self._page().title

    def retry_after(self) -> str | None:
        return self._page().retry_after

    def status(self) -> int | None:
        page = self._page()
        if page.status in (401, 403) and self._login_cleared():
            return 200
        return page.status

    def has_password_field(self) -> bool:
        if not self._page().password_field:
            return False
        return not self._login_cleared()

    def relaunch_headed(self, *, timeout_seconds: float) -> None:
        self.headed_relaunches += 1

    def close(self) -> None:
        self.closed += 1

    def _page(self) -> FakePage:
        return self.pages.get(self._url, FakePage())

    def _login_cleared(self) -> bool:
        """True once the fake user has finished the sign-in poll number N."""
        clears = self.login_clears_after_polls
        if clears is None:
            return False
        self._polls += 1
        return self._polls > clears


def fake_browser_factory(backend: FakeBrowserBackend | None = None) -> BrowserBackendFactory:
    """A factory that hands out one fake backend and counts how often it was asked."""
    created: list[FakeBrowserBackend] = []

    def factory() -> FakeBrowserBackend:
        backend_to_use = backend if backend is not None else FakeBrowserBackend()
        created.append(backend_to_use)
        return backend_to_use

    factory.created = created  # type: ignore[attr-defined]
    return factory


def tool_context(
    workspace: Path,
    *,
    approved: bool | None = None,
    session: Session | None = None,
) -> tuple[ToolContext, list[object]]:
    """A tool context plus the list its progress reports land in."""
    reports: list[object] = []
    active = session if session is not None else Session.new(workspace)
    context = ToolContext(
        session=active,
        workspace=workspace,
        approved=approved,
        emit=reports.append,
    )
    return context, reports


def make_settings(workspace: Path, **overrides: object) -> Settings:
    """A Settings object with the production defaults, overridable per test."""
    values: dict[str, object] = {
        "api_key": None,
        "model": "test-model",
        "base_url": "https://example.invalid",
        "provider": "test-provider",
        "workspace": workspace,
        "data_dir": workspace,
        "llm_keys_file": workspace / "llm_keys.json",
        "trusted_roots": (workspace,),
        "request_timeout_seconds": 60.0,
        "max_retries": 0,
        "max_iterations": 10,
        "loop_repetition_limit": 3,
        "shell_timeout_seconds": 60.0,
        "shell_output_limit_bytes": 65_536,
        "context_limit_tokens": 1_000,
        "auto_compaction": False,
        "compaction_threshold_percent": 80,
        "compaction_keep_recent_messages": 4,
        "browser_headless": True,
        "browser_timeout_seconds": 30.0,
        "browser_output_limit_chars": 20_000,
        "browser_trusted_hosts": (),
        "browser_crawl_max_pages": 5,
        "browser_crawl_delay_seconds": 1.0,
        "browser_respect_robots": True,
        "browser_login_timeout_seconds": 120.0,
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


PERMISSIVE_ROBOTS = "User-agent: *\nAllow: /\n"


def stub_robots_fetcher(text: str = PERMISSIVE_ROBOTS) -> RobotsFetcher:
    """A robots.txt fetcher that serves one canned file for every origin."""

    def fetch(url: str) -> RobotsResponse:
        return RobotsResponse(status=200, text=text)

    return fetch


def browser_tools(
    workspace: Path,
    *,
    settings: Settings | None = None,
    backend: FakeBrowserBackend | None = None,
    robots_text: str = PERMISSIVE_ROBOTS,
    robots: RobotsPolicy | None = None,
) -> ToolRegistry:
    """The shell tool plus `browser` and `crawl` wired to a fake backend.

    Nothing here downloads Playwright or touches the network: the robots policy
    reads ``robots_text`` and the browser talks to ``backend``.
    """
    active = settings if settings is not None else make_settings(workspace)
    registry = shell_tools(workspace)
    policy = (
        robots
        if robots is not None
        else RobotsPolicy(
            stub_robots_fetcher(robots_text),
            default_delay=0.0,
            sleeper=lambda _seconds: None,
        )
    )
    factory = fake_browser_factory(backend)
    registry.register(
        BrowserToolAdapter(active, backend_factory=factory, robots=policy)
    )
    registry.register(CrawlToolAdapter(active, backend_factory=factory, robots=policy))
    return registry
