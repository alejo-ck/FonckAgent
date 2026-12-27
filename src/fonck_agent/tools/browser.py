"""Browser automation: a Playwright backend behind a small contract, plus its tools."""

import contextlib
import re
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from enum import Enum
from urllib.parse import urlparse, urlunparse

from pydantic import BaseModel, ConfigDict

from fonck_agent.config import Settings
from fonck_agent.models.base import ToolCall, ToolDefinition
from fonck_agent.tools.base import (
    ApprovalRequest,
    Tool,
    ToolContext,
    ToolError,
    ToolEvent,
    ToolOutcome,
    error_content,
)
from fonck_agent.tools.robots import (
    BrowserUnavailableError,
    RobotsPolicy,
    origin_for,
    rate_limit_message,
    user_agent,
)

_TRUNCATION_MARKER = "\n...[truncated]"
_SPACE_RUN = re.compile(r"[ \t]+")
_STARTUP_TIMEOUT_SECONDS = 60.0
_PASSWORD_FIELD = "input[type=password]"
_LINKS_SCRIPT = "() => Array.from(document.querySelectorAll('a[href]')).map(a => a.href)"
_BODY_TEXT = "body"
_BROWSER_ACTIONS = ("open", "click", "type", "extract", "links", "close")
_LOGIN_POLL_SECONDS = 1.0
_DEFAULT_CRAWL_MAX_DEPTH = 2
_MAX_CRAWL_SKIPS = 50
_LOGIN_STATUSES = (401, 403)
BROWSER_TOOL_DEFINITION = ToolDefinition(
    name="browser",
    description=(
        "Control one browser page: 'open' navigates to a url and returns its readable "
        "content, 'click' and 'type' act on the current page and return the refreshed "
        "content, 'extract' re-reads it, 'links' lists its outgoing links, and 'close' "
        "shuts the browser down. Respects robots.txt and asks for approval before "
        "visiting an untrusted host. Use 'crawl' to read several pages of a site."
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": list(_BROWSER_ACTIONS),
                "description": "The browser action to perform",
            },
            "url": {"type": "string", "description": "Page url; required for 'open'"},
            "selector": {
                "type": "string",
                "description": "CSS selector to click or type into",
            },
            "text": {"type": "string", "description": "Text to type into the selector"},
            "timeout_seconds": {
                "type": "number",
                "description": "Optional action timeout; defaults to the configured one",
            },
        },
        "required": ["action"],
        "additionalProperties": False,
    },
)


class BrowserNavigationError(ToolError):
    """A navigation, click, or type action failed or timed out."""


class BrowserBackend(ABC):
    """Every browser side effect the tools need, with no Playwright in the signature."""

    @abstractmethod
    def open(self, url: str, *, timeout_seconds: float) -> None: ...

    @abstractmethod
    def click(self, selector: str, *, timeout_seconds: float) -> None: ...

    @abstractmethod
    def type(self, selector: str, text: str, *, timeout_seconds: float) -> None: ...

    @abstractmethod
    def extract(self) -> str: ...

    @abstractmethod
    def links(self) -> tuple[str, ...]: ...

    @abstractmethod
    def current_url(self) -> str: ...

    @abstractmethod
    def title(self) -> str: ...

    @abstractmethod
    def status(self) -> int | None: ...

    @abstractmethod
    def retry_after(self) -> str | None: ...

    @abstractmethod
    def has_password_field(self) -> bool: ...

    @abstractmethod
    def relaunch_headed(self, *, timeout_seconds: float) -> None: ...

    @abstractmethod
    def close(self) -> None: ...


BrowserBackendFactory = Callable[[], BrowserBackend]


def collapse_text(text: str) -> str:
    """Normalize page text into readable lines: single spaces, single blank lines."""
    lines = [_SPACE_RUN.sub(" ", line).strip() for line in text.splitlines()]
    kept: list[str] = []
    for line in lines:
        if line or (kept and kept[-1]):
            kept.append(line)
    while kept and not kept[-1]:
        kept.pop()
    return "\n".join(kept)


def bounded_text(text: str, limit: int) -> tuple[str, bool]:
    """Cap text at ``limit`` characters, reporting whether it was truncated."""
    if len(text) <= limit:
        return text, False
    return text[:limit].rstrip() + _TRUNCATION_MARKER, True


def _normalize_host(url: str) -> str:
    host = urlparse(url).hostname
    if not host:
        raise ValueError(f"URL must include a host: {url}")
    return host.lower()


class PlaywrightBackend(BrowserBackend):
    """Chromium through Playwright, started on first use and kept for the process."""

    def __init__(self, *, headless: bool = True) -> None:
        self._headless = headless
        self._headed = not headless
        self._playwright: object | None = None
        self._browser: object | None = None
        self._context: object | None = None
        self._page: object | None = None
        self._status: int | None = None
        self._retry_after: str | None = None

    def open(self, url: str, *, timeout_seconds: float) -> None:
        page = self._ensure_page(timeout_seconds)
        self._status = None
        self._retry_after = None
        try:
            response = page.goto(url, wait_until="load", timeout=timeout_seconds * 1000)
        except BrowserUnavailableError:
            raise
        except Exception as exc:
            raise BrowserNavigationError(f"Cannot open {url}: {_detail(exc)}") from exc
        self._status = getattr(response, "status", None)
        self._retry_after = _header(response, "retry-after")

    def click(self, selector: str, *, timeout_seconds: float) -> None:
        page = self._ensure_page(timeout_seconds)
        try:
            page.click(selector, timeout=timeout_seconds * 1000)
        except Exception as exc:
            raise BrowserNavigationError(f"Cannot click {selector!r}: {_detail(exc)}") from exc

    def type(self, selector: str, text: str, *, timeout_seconds: float) -> None:
        page = self._ensure_page(timeout_seconds)
        try:
            page.fill(selector, text, timeout=timeout_seconds * 1000)
        except Exception as exc:
            raise BrowserNavigationError(f"Cannot type into {selector!r}: {_detail(exc)}") from exc

    def extract(self) -> str:
        if self._page is None:
            return ""
        return self._page.inner_text(_BODY_TEXT)

    def links(self) -> tuple[str, ...]:
        if self._page is None:
            return ()
        return tuple(self._page.evaluate(_LINKS_SCRIPT))

    def current_url(self) -> str:
        return self._page.url if self._page is not None else ""

    def title(self) -> str:
        return self._page.title() if self._page is not None else ""

    def status(self) -> int | None:
        return self._status

    def retry_after(self) -> str | None:
        return self._retry_after

    def has_password_field(self) -> bool:
        if self._page is None:
            return False
        return bool(self._page.query_selector(_PASSWORD_FIELD))

    def relaunch_headed(self, *, timeout_seconds: float) -> None:
        """Restart the browser with a visible window, keeping cookies and the current page."""
        if self._headed:
            return
        cookies = self._context.cookies() if self._context is not None else []
        url = self.current_url()
        self._close_browser()
        self._headless = False
        self._headed = True
        try:
            self._ensure_page(timeout_seconds)
        except BrowserUnavailableError as exc:
            raise BrowserUnavailableError(
                "A visible browser window could not be opened; no display available?"
            ) from exc
        if cookies:
            self._context.add_cookies(cookies)
        if url:
            self.open(url, timeout_seconds=timeout_seconds)

    def close(self) -> None:
        self._close_browser()

    def _ensure_page(self, timeout_seconds: float) -> object:
        if self._page is not None:
            return self._page
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise BrowserUnavailableError(
                "Playwright is not installed. Run 'uv sync --extra browser' in a checkout, "
                "or 'scripts/install.sh --with-browser' for the installed CLI."
            ) from exc
        try:
            self._playwright = sync_playwright().start()
            self._browser = self._playwright.chromium.launch(
                headless=self._headless, timeout=_STARTUP_TIMEOUT_SECONDS * 1000
            )
            self._context = self._browser.new_context(user_agent=user_agent())
            self._page = self._context.new_page()
            self._page.set_default_timeout(timeout_seconds * 1000)
        except Exception as exc:
            self._close_browser()
            raise BrowserUnavailableError(
                f"Chromium could not be started: {_detail(exc)}. "
                "Run 'uv run playwright install chromium' to download it."
            ) from exc
        return self._page

    def _close_browser(self) -> None:
        for closer in (
            lambda: self._page and self._page.close(),
            lambda: self._context and self._context.close(),
            lambda: self._browser and self._browser.close(),
            lambda: self._playwright and self._playwright.stop(),
        ):
            with contextlib.suppress(Exception):
                closer()
        self._page = None
        self._context = None
        self._browser = None
        self._playwright = None


def _detail(exc: BaseException) -> str:
    return str(exc).splitlines()[0] if str(exc) else type(exc).__name__


def _header(response: object, name: str) -> str | None:
    headers = getattr(response, "headers", None)
    if not isinstance(headers, dict):
        return None
    for key, value in headers.items():
        if str(key).lower() == name:
            return str(value)
    return None


class _RequestError(ValueError):
    pass


class BrowserRequest(BaseModel):
    """One validated `browser` call."""

    model_config = ConfigDict(frozen=True)

    action: str
    url: str | None = None
    selector: str | None = None
    text: str | None = None
    timeout_seconds: float | None = None

    @classmethod
    def parse(cls, call: ToolCall, settings: Settings) -> "BrowserRequest":
        arguments = call.arguments
        action = arguments.get("action")
        if action not in _BROWSER_ACTIONS:
            raise _RequestError(
                f"action must be one of {', '.join(_BROWSER_ACTIONS)}"
            )
        request = cls(
            action=str(action),
            url=_string_argument(arguments, "url"),
            selector=_string_argument(arguments, "selector"),
            text=_string_argument(arguments, "text"),
            timeout_seconds=_timeout_argument(arguments),
        )
        request._check_required_fields()
        return request

    def timeout(self, settings: Settings) -> float:
        return self.timeout_seconds or settings.browser_timeout_seconds

    def _check_required_fields(self) -> None:
        required = {
            "open": ("url", self.url),
            "click": ("selector", self.selector),
            "type": ("selector", self.selector),
        }.get(self.action)
        if required is not None and not required[1]:
            raise _RequestError(f"action {self.action!r} requires {required[0]!r}")
        if self.action == "type" and self.text is None:
            raise _RequestError("action 'type' requires 'text'")


class BrowserResult(BaseModel):
    """The result of one `browser` call, handed to the model as JSON."""

    model_config = ConfigDict(frozen=True)

    action: str
    url: str = ""
    final_url: str = ""
    title: str = ""
    status: int | None = None
    content: str = ""
    content_truncated: bool = False
    links: tuple[str, ...] = ()
    robots: str = ""
    headed: bool = False
    status_label: str = "completed"
    approval: str = "auto"
    error: str | None = None

    def model_content(self) -> str:
        return self.model_dump_json()


class _HostVerdict(str, Enum):
    """What the approval rules say about navigating to one url."""

    ALLOWED = "allowed"
    PENDING = "pending"
    DENIED = "denied"


def _host_verdict(url: str, settings: Settings, context: ToolContext) -> _HostVerdict:
    host = _normalize_host(url)
    if host in settings.browser_trusted_hosts or context.approved is True:
        return _HostVerdict.ALLOWED
    if context.approved is None:
        return _HostVerdict.PENDING
    if context.approved is False:
        return _HostVerdict.DENIED
    return _HostVerdict.ALLOWED


class _BrowserToolBase(Tool):
    """What `browser` and `crawl` share: one lazy backend, one robots policy."""

    def __init__(
        self,
        settings: Settings,
        *,
        backend_factory: BrowserBackendFactory,
        robots: RobotsPolicy,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self._backend_factory = backend_factory
        self._robots = robots
        self._clock = clock
        self._sleep = sleeper
        self._backend: BrowserBackend | None = None
        self._headed = not settings.browser_headless

    @property
    def robots(self) -> RobotsPolicy:
        return self._robots

    def close(self) -> None:
        """Shut the browser down if it was ever started."""
        if self._backend is not None:
            self._backend.close()
            self._backend = None

    def started_backend(self) -> BrowserBackend:
        if self._backend is None:
            self._backend = self._backend_factory()
        return self._backend


class BrowserToolAdapter(_BrowserToolBase):
    """The `browser` tool: one page at a time, behind robots.txt and host approval."""

    @property
    def definition(self) -> ToolDefinition:
        return BROWSER_TOOL_DEFINITION

    def execute(self, call: ToolCall, context: ToolContext) -> ToolOutcome:
        try:
            request = BrowserRequest.parse(call, self.settings)
        except _RequestError as exc:
            return _error_outcome("open", str(exc), status_label="error")
        if request.action == "open":
            blocked = self._robots_block(request)
            if blocked is not None:
                return blocked
            pending = self._approval_outcome(request, context)
            if pending is not None:
                return pending
        return self._perform(request, context)

    def _robots_block(self, request: BrowserRequest) -> ToolOutcome | None:
        if not self.settings.browser_respect_robots or request.url is None:
            return None
        try:
            decision = self._robots.allowed(request.url)
        except ValueError as exc:
            return _error_outcome(request.action, str(exc), status_label="error")
        except BrowserUnavailableError as exc:
            return _error_outcome(request.action, str(exc), status_label="error")
        if decision.allowed:
            return None
        return ToolOutcome(
            content=error_content(
                f"{request.url} is disallowed by {decision.robots_url}. "
                "Set browser_respect_robots = false in config.toml to ignore robots.txt "
                "for a site you are allowed to crawl."
            ),
            message="browser refused by robots.txt",
            events=(_result_event(
                BrowserResult(
                    action=request.action,
                    url=request.url or "",
                    robots=decision.reason,
                    status_label="error",
                    error="disallowed by robots.txt",
                )
            ),),
        )

    def _approval_outcome(
        self,
        request: BrowserRequest,
        context: ToolContext,
    ) -> ToolOutcome | None:
        url = request.url or ""
        try:
            verdict = _host_verdict(url, self.settings, context)
        except ValueError as exc:
            return _error_outcome(request.action, str(exc), status_label="error")
        if verdict is _HostVerdict.ALLOWED:
            return None
        if verdict is _HostVerdict.PENDING:
            return ToolOutcome(
                content="",
                approval=ApprovalRequest(
                    tool=BROWSER_TOOL_DEFINITION.name,
                    title="Browser navigation approval",
                    details=(("Action", request.action), ("URL", url)),
                ),
            )
        return _error_outcome(
            request.action,
            f"Navigation to {url} was denied",
            status_label="denied",
            approval="denied",
            url=url,
            robots="skipped",
        )

    def _perform(self, request: BrowserRequest, context: ToolContext) -> ToolOutcome:
        timeout = request.timeout(self.settings)
        context.report("tool.start", message=self._progress_message(request))
        try:
            backend = self.started_backend()
            self._run_action(backend, request, context, timeout)
        except BrowserUnavailableError as exc:
            return _error_outcome(
                request.action, str(exc), status_label=_unavailable_label(request.action)
            )
        except BrowserNavigationError as exc:
            return _error_outcome(request.action, str(exc), status_label="error")
        return self._success_outcome(backend, request, context)

    def _run_action(
        self,
        backend: BrowserBackend,
        request: BrowserRequest,
        context: ToolContext,
        timeout: float,
    ) -> None:
        if request.action == "open":
            backend.open(request.url or "", timeout_seconds=timeout)
            self._settle_login_wall(backend, context, timeout)
            return
        if request.action == "close":
            backend.close()
            self._backend = None
            return
        if not backend.current_url():
            raise BrowserNavigationError("No page is open; use action 'open' first")
        if request.action == "click":
            backend.click(request.selector or "", timeout_seconds=timeout)
            self._settle_login_wall(backend, context, timeout)
        elif request.action == "type":
            backend.type(request.selector or "", request.text or "", timeout_seconds=timeout)

    def _settle_login_wall(
        self,
        backend: BrowserBackend,
        context: ToolContext,
        timeout: float,
    ) -> None:
        """Open a visible window when a site demands a sign-in, then wait for it."""
        if not self._login_required(backend):
            return
        if self.settings.browser_headless and not self._headed:
            backend.relaunch_headed(timeout_seconds=timeout)
            self._headed = True
        context.report(
            "tool.start",
            message="login required — a browser window opened; complete the sign-in",
        )
        deadline = self._clock() + self.settings.browser_login_timeout_seconds
        while self._login_required(backend) and self._clock() < deadline:
            self._sleep(_LOGIN_POLL_SECONDS)
        if self._login_required(backend):
            raise BrowserNavigationError(
                "The sign-in did not complete within "
                f"{self.settings.browser_login_timeout_seconds:.0f}s"
            )

    @staticmethod
    def _login_required(backend: BrowserBackend) -> bool:
        return backend.status() in _LOGIN_STATUSES or backend.has_password_field()

    def _success_outcome(
        self,
        backend: BrowserBackend,
        request: BrowserRequest,
        context: ToolContext,
    ) -> ToolOutcome:
        content = "" if request.action == "close" else collapse_text(backend.extract())
        bounded, truncated = bounded_text(content, self.settings.browser_output_limit_chars)
        links = backend.links() if request.action in ("open", "click", "links") else ()
        result = BrowserResult(
            action=request.action,
            url=request.url or "",
            final_url=backend.current_url(),
            title=backend.title(),
            status=backend.status(),
            content=bounded,
            content_truncated=truncated,
            links=links,
            robots="allowed" if request.action == "open" else "skipped",
            headed=self._headed,
            approval="auto" if self._auto_approved(request) else "required",
        )
        return ToolOutcome(
            content=result.model_content(),
            message=_summary(result),
            output=tuple(bounded.splitlines()) or ("(no content)",),
            events=(_result_event(result),),
        )

    def _auto_approved(self, request: BrowserRequest) -> bool:
        if request.action != "open" or request.url is None:
            return True
        try:
            return _normalize_host(request.url) in self.settings.browser_trusted_hosts
        except ValueError:
            return True

    def _progress_message(self, request: BrowserRequest) -> str:
        if request.action == "open":
            return f"browsing {request.url}"
        if request.action == "click":
            return f"clicking {request.selector}"
        if request.action == "type":
            return f"typing into {request.selector}"
        if request.action == "links":
            return "listing links of the current page"
        if request.action == "close":
            return "closing the browser"
        return "reading the current page"


def _string_argument(arguments: dict[str, object], name: str) -> str | None:
    value = arguments.get(name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise _RequestError(f"{name} must be a string")
    return value or None


def _timeout_argument(arguments: dict[str, object]) -> float | None:
    value = arguments.get("timeout_seconds")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise _RequestError("timeout_seconds must be a positive number")
    return float(value)


def _unavailable_label(action: str) -> str:
    return "no_display" if action == "open" else "error"


def _summary(result: BrowserResult) -> str:
    if result.status_label != "completed":
        return f"browser {result.action} {result.status_label}"
    size = "no content" if not result.content else _size_label(len(result.content))
    status = f", {result.status}" if result.status is not None else ""
    return f"browser {result.action} finished{status} ({size})"


def _size_label(chars: int) -> str:
    return f"{chars:,} chars" if chars < 1000 else f"{chars / 1000:.1f}k chars"


def _result_event(result: BrowserResult) -> ToolEvent:
    return ToolEvent(
        kind="browser.result",
        payload={
            "action": result.action,
            "status_label": result.status_label,
            "url": result.url,
            "final_url": result.final_url,
            "status": result.status,
            "title": result.title,
            "content_chars": len(result.content),
            "content_truncated": result.content_truncated,
            "robots": result.robots,
            "headed": result.headed,
            "approval": result.approval,
        },
    )


def _error_outcome(
    action: str,
    message: str,
    *,
    status_label: str,
    approval: str = "auto",
    url: str = "",
    robots: str = "allowed",
) -> ToolOutcome:
    result = BrowserResult(
        action=action,
        url=url,
        robots=robots,
        approval=approval,
        status_label=status_label,
        error=message,
    )
    return ToolOutcome(
        content=error_content(message),
        message=f"browser {action} {status_label}",
        events=(_result_event(result),),
    )


CRAWL_TOOL_DEFINITION = ToolDefinition(
    name="crawl",
    description=(
        "Read several pages of one site breadth-first. Every candidate url is checked "
        "against robots.txt, the polite delay between requests is honoured, and the walk "
        "stops at max_pages (at most the configured browser_crawl_max_pages) and "
        "max_depth. Returns each page's readable content plus the urls skipped and why: "
        "robots, max_pages, max_depth, needs_approval, duplicate, rate_limited or error."
    ),
    parameters={
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "Start url of the crawl"},
            "max_pages": {
                "type": "integer",
                "description": "Page cap; cannot exceed browser_crawl_max_pages",
            },
            "max_depth": {
                "type": "integer",
                "description": f"Link hops from the start url (default {_DEFAULT_CRAWL_MAX_DEPTH})",
            },
            "same_host": {
                "type": "boolean",
                "description": "Stay on the start host unless the other host is trusted",
            },
            "include_links": {
                "type": "boolean",
                "description": "Return each page's outgoing links",
            },
        },
        "required": ["url"],
        "additionalProperties": False,
    },
)


class CrawlRequest(BaseModel):
    """One validated `crawl` call."""

    model_config = ConfigDict(frozen=True)

    url: str
    max_pages: int | None = None
    max_depth: int = _DEFAULT_CRAWL_MAX_DEPTH
    same_host: bool = True
    include_links: bool = True

    @classmethod
    def parse(cls, call: ToolCall) -> "CrawlRequest":
        arguments = call.arguments
        url = _string_argument(arguments, "url")
        if url is None:
            raise _RequestError("action 'crawl' requires 'url'")
        normalized = _normalize_url(url)
        if normalized is None:
            raise _RequestError(f"url must be an http or https url: {url}")
        return cls(
            url=normalized,
            max_pages=_integer_argument(arguments, "max_pages", None, minimum=1),
            max_depth=_integer_argument(
                arguments, "max_depth", _DEFAULT_CRAWL_MAX_DEPTH, minimum=0
            ),
            same_host=_flag_argument(arguments, "same_host", True),
            include_links=_flag_argument(arguments, "include_links", True),
        )


class CrawlPage(BaseModel):
    """One page the crawl read."""

    model_config = ConfigDict(frozen=True)

    url: str
    depth: int
    status: int | None = None
    title: str = ""
    content: str = ""
    content_truncated: bool = False
    links: tuple[str, ...] = ()


class CrawlSkip(BaseModel):
    """One url the crawl did not read, and why."""

    model_config = ConfigDict(frozen=True)

    url: str
    reason: str
    detail: str = ""


class CrawlResult(BaseModel):
    """The whole crawl, handed to the model as JSON."""

    model_config = ConfigDict(frozen=True)

    start_url: str = ""
    pages: tuple[CrawlPage, ...] = ()
    skipped: tuple[CrawlSkip, ...] = ()
    skip_counts: dict[str, int] = {}
    status_label: str = "completed"
    approval: str = "auto"
    error: str | None = None

    def model_content(self) -> str:
        return self.model_dump_json()


class _CrawlRun:
    """One bounded breadth-first walk, recording every page and every skip."""

    def __init__(self, adapter: "CrawlToolAdapter", request: CrawlRequest, cap: int) -> None:
        self._adapter = adapter
        self._settings = adapter.settings
        self._request = request
        self._cap = cap
        self._start_host = _normalize_host(request.url)
        self._queue: deque[tuple[str, int]] = deque([(request.url, 0)])
        self._seen = {request.url}
        self._pages: list[CrawlPage] = []
        self._skips: list[CrawlSkip] = []
        self._counts: dict[str, int] = {}
        self._limited_origins: set[str] = set()
        self._requested_origins: set[str] = set()

    def run(self) -> CrawlResult:
        backend = self._adapter.started_backend()
        while self._queue and len(self._pages) < self._cap:
            url, depth = self._queue.popleft()
            self._visit(backend, url, depth)
        while self._queue:
            self._skip(self._queue.popleft()[0], "max_pages")
        return CrawlResult(
            start_url=self._request.url,
            pages=tuple(self._pages),
            skipped=tuple(self._skips),
            skip_counts=dict(self._counts),
        )

    def _visit(self, backend: BrowserBackend, url: str, depth: int) -> None:
        refusal = self._refusal(url)
        if refusal is not None:
            self._skip(url, refusal)
            return
        page = self._read(backend, url, depth)
        if page is None:
            return
        self._pages.append(page)
        self._enqueue(page.links, depth + 1)

    def _refusal(self, url: str) -> str | None:
        if origin_for(url) in self._limited_origins:
            return "rate_limited"
        if not self._settings.browser_respect_robots:
            return None
        try:
            allowed = self._adapter.robots.allowed(url).allowed
        except ValueError:
            return "error"
        return None if allowed else "robots"

    def _read(self, backend: BrowserBackend, url: str, depth: int) -> CrawlPage | None:
        origin = origin_for(url)
        if origin in self._requested_origins:
            self._adapter.robots.wait(origin)
        self._requested_origins.add(origin)
        try:
            backend.open(url, timeout_seconds=self._settings.browser_timeout_seconds)
        except BrowserNavigationError as exc:
            self._skip(url, "error", str(exc))
            return None
        finally:
            self._adapter.robots.note_request(origin)
        status = backend.status()
        limited = rate_limit_message(status, backend.retry_after())
        if limited is not None:
            self._limited_origins.add(origin)
            self._skip(url, "rate_limited", limited)
            return None
        content, truncated = bounded_text(
            collapse_text(backend.extract()),
            self._settings.browser_output_limit_chars,
        )
        return CrawlPage(
            url=backend.current_url() or url,
            depth=depth,
            status=status,
            title=backend.title(),
            content=content,
            content_truncated=truncated,
            links=backend.links() if self._request.include_links else (),
        )

    def _enqueue(self, links: tuple[str, ...], depth: int) -> None:
        for link in links:
            url = _normalize_url(link)
            if url is None:
                continue
            if url in self._seen:
                self._skip(url, "duplicate")
                continue
            self._seen.add(url)
            refusal = self._link_refusal(url, depth)
            if refusal is not None:
                self._skip(url, refusal)
                continue
            self._queue.append((url, depth))

    def _link_refusal(self, url: str, depth: int) -> str | None:
        if depth > self._request.max_depth:
            return "max_depth"
        host = _normalize_host(url)
        if self._request.same_host and host != self._start_host and not self._trusted(host):
            return "needs_approval"
        return None

    def _trusted(self, host: str) -> bool:
        return host in self._settings.browser_trusted_hosts

    def _skip(self, url: str, reason: str, detail: str = "") -> None:
        self._counts[reason] = self._counts.get(reason, 0) + 1
        if len(self._skips) < _MAX_CRAWL_SKIPS:
            self._skips.append(CrawlSkip(url=url, reason=reason, detail=detail))


class CrawlToolAdapter(_BrowserToolBase):
    """The `crawl` tool: one approval for the start host, then a polite bounded walk."""

    @property
    def definition(self) -> ToolDefinition:
        return CRAWL_TOOL_DEFINITION

    def execute(self, call: ToolCall, context: ToolContext) -> ToolOutcome:
        try:
            request = CrawlRequest.parse(call)
        except _RequestError as exc:
            return _crawl_error_outcome("", str(exc), status_label="error")
        pending = self._approval_outcome(request, context)
        if pending is not None:
            return pending
        cap = self._page_cap(request)
        context.report("tool.start", message=f"crawling {request.url} (up to {cap} pages)")
        try:
            result = _CrawlRun(self, request, cap).run()
        except BrowserUnavailableError as exc:
            return _crawl_error_outcome(
                request.url,
                str(exc),
                status_label="error",
                approval=self._approval_label(request),
            )
        return _crawl_outcome(result)

    def _page_cap(self, request: CrawlRequest) -> int:
        limit = self.settings.browser_crawl_max_pages
        return min(request.max_pages or limit, limit)

    def _approval_label(self, request: CrawlRequest) -> str:
        trusted = _normalize_host(request.url) in self.settings.browser_trusted_hosts
        return "auto" if trusted else "required"

    def _approval_outcome(
        self,
        request: CrawlRequest,
        context: ToolContext,
    ) -> ToolOutcome | None:
        verdict = _host_verdict(request.url, self.settings, context)
        if verdict is _HostVerdict.ALLOWED:
            return None
        if verdict is _HostVerdict.PENDING:
            return ToolOutcome(
                content="",
                approval=ApprovalRequest(
                    tool=CRAWL_TOOL_DEFINITION.name,
                    title="Crawl approval",
                    details=(
                        ("Action", "crawl"),
                        ("URL", request.url),
                        ("Max pages", str(self._page_cap(request))),
                    ),
                ),
            )
        return _crawl_error_outcome(
            request.url,
            f"Crawling {request.url} was denied",
            status_label="denied",
            approval="denied",
        )


def _normalize_url(url: str) -> str | None:
    """The canonical form of an http(s) url without its fragment, or None."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    return urlunparse(parsed._replace(netloc=parsed.netloc.lower(), fragment=""))


def _integer_argument(
    arguments: dict[str, object],
    name: str,
    default: int | None,
    *,
    minimum: int,
) -> int | None:
    value = arguments.get(name)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise _RequestError(f"{name} must be an integer >= {minimum}")
    return value


def _flag_argument(arguments: dict[str, object], name: str, default: bool) -> bool:
    value = arguments.get(name)
    if value is None:
        return default
    if not isinstance(value, bool):
        raise _RequestError(f"{name} must be a boolean")
    return value


def _crawl_outcome(result: CrawlResult) -> ToolOutcome:
    return ToolOutcome(
        content=result.model_content(),
        message=_crawl_summary(result),
        output=_crawl_rows(result) or ("(no pages read)",),
        events=(_crawl_event(result),),
    )


def _crawl_summary(result: CrawlResult) -> str:
    if result.status_label != "completed":
        return f"crawl {result.status_label}"
    skipped = sum(result.skip_counts.values())
    return f"crawled {len(result.pages)} pages ({skipped} skipped)"


def _crawl_rows(result: CrawlResult) -> tuple[str, ...]:
    rows = [
        f"[{index}] {page.title or page.url} — {page.status or 'no status'} — "
        f"{_size_label(len(page.content))}"
        for index, page in enumerate(result.pages, start=1)
    ]
    if result.skip_counts:
        summary = ", ".join(f"{reason} {count}" for reason, count in result.skip_counts.items())
        rows.append(f"skipped: {summary}")
    return tuple(rows)


def _crawl_event(result: CrawlResult) -> ToolEvent:
    return ToolEvent(
        kind="crawl.result",
        payload={
            "status_label": result.status_label,
            "start_url": result.start_url,
            "pages_visited": [page.url for page in result.pages],
            "skipped": dict(result.skip_counts),
            "approval": result.approval,
        },
    )


def _crawl_error_outcome(
    start_url: str,
    message: str,
    *,
    status_label: str,
    approval: str = "auto",
) -> ToolOutcome:
    result = CrawlResult(
        start_url=start_url,
        status_label=status_label,
        approval=approval,
        error=message,
    )
    return ToolOutcome(
        content=error_content(message),
        message=f"crawl {status_label}",
        events=(_crawl_event(result),),
    )
