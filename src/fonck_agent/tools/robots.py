"""Polite crawling: robots.txt compliance, honest identification, and rate limits."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict

from fonck_agent import __version__
from fonck_agent.tools.base import ToolError

AGENT_TOKEN = "FonckAgent"
_CONTACT_URL = "https://github.com/alejo-ck/FonckAgent"
CACHE_TTL_SECONDS = 86_400
FAILURE_TTL_SECONDS = 300
MAX_ROBOTS_CHARS = 512_000
_DISALLOW_ALL = "User-agent: *\nDisallow: /"
_DEFAULT_FETCH_TIMEOUT_SECONDS = 10.0
_INSTALL_HINT = (
    "Install the browser extra: 'uv sync --extra browser' in a checkout, or "
    "'uv tool install --force --with playwright --with protego --with httpx <source>'."
)


class BrowserUnavailableError(ToolError):
    """Playwright (or the robots dependencies) are not installed."""


def user_agent() -> str:
    """The User-Agent every browser and robots.txt request sends."""
    return f"{AGENT_TOKEN}/{__version__} (+{_CONTACT_URL})"


class RobotsResponse(BaseModel):
    """What a robots.txt fetch returned, normalized away from any HTTP client."""

    model_config = ConfigDict(frozen=True)

    status: int | None = None
    text: str = ""
    retry_after: str | None = None
    error: str | None = None


RobotsFetcher = Callable[[str], RobotsResponse]


class RobotsDecision(BaseModel):
    """Whether a URL may be fetched, and why."""

    model_config = ConfigDict(frozen=True)

    allowed: bool
    reason: str
    robots_url: str
    crawl_delay: float | None = None


def origin_for(url: str) -> str:
    parsed = urlparse(url)
    if not parsed.scheme or not parsed.netloc:
        raise ValueError(f"URL must include a scheme and host: {url}")
    return f"{parsed.scheme}://{parsed.netloc}"


def rate_limit_message(status: int | None, retry_after: str | None) -> str | None:
    """The message for a 429/503 response, or None when the server is fine."""
    if status not in (429, 503):
        return None
    return f"server returned {status} (Retry-After: {retry_after or 'unknown'})"


def httpx_fetcher(
    *,
    timeout_seconds: float = _DEFAULT_FETCH_TIMEOUT_SECONDS,
) -> RobotsFetcher:
    """A fetcher backed by httpx with the honest User-Agent."""
    try:
        import httpx
    except ImportError as exc:
        raise BrowserUnavailableError(f"httpx is required for robots.txt. {_INSTALL_HINT}") from exc

    def fetch(url: str) -> RobotsResponse:
        try:
            response = httpx.get(
                url,
                headers={"User-Agent": user_agent()},
                timeout=timeout_seconds,
                follow_redirects=True,
            )
        except Exception as exc:  # noqa: BLE001 - any transport failure fails closed
            return RobotsResponse(error=f"{type(exc).__name__}: {exc}")
        return RobotsResponse(
            status=response.status_code,
            text=response.text[:MAX_ROBOTS_CHARS],
            retry_after=response.headers.get("Retry-After"),
        )

    return fetch


def deferred_httpx_fetcher() -> RobotsFetcher:
    """An httpx fetcher that imports httpx on the first request, not at start-up.

    Nothing is installed for robots.txt until a page is actually navigated to, so a
    plain install can still start, list its tools, and run the shell tool.
    """
    fetcher: RobotsFetcher | None = None

    def fetch(url: str) -> RobotsResponse:
        nonlocal fetcher
        if fetcher is None:
            fetcher = httpx_fetcher()
        return fetcher(url)

    return fetch


class _RobotsRules(Protocol):
    def can_fetch(self, url: str, user_agent: str) -> bool: ...

    def crawl_delay(self, user_agent: str) -> float | None: ...


@dataclass(frozen=True, slots=True)
class _CachedRules:
    """Parsed rules for one origin; ``parser`` is None when nothing is disallowed."""

    parser: _RobotsRules | None
    expires_at: float


class RobotsPolicy:
    """RFC 9309 rules per origin, cached, with fail-closed and rate-limit handling."""

    def __init__(
        self,
        fetch: RobotsFetcher,
        *,
        default_delay: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self._fetch = fetch
        self._default_delay = default_delay
        self._clock = clock
        self._sleep = sleeper
        self._cache: dict[str, _CachedRules] = {}
        self._last_request: dict[str, float] = {}

    def allowed(self, url: str, *, agent: str = AGENT_TOKEN) -> RobotsDecision:
        origin = origin_for(url)
        robots_url = f"{origin}/robots.txt"
        parser = self._rules(origin, robots_url).parser
        if parser is None:
            return RobotsDecision(allowed=True, reason="robots_absent", robots_url=robots_url)
        if not parser.can_fetch(url, agent):
            return RobotsDecision(allowed=False, reason="robots_disallowed", robots_url=robots_url)
        return RobotsDecision(
            allowed=True,
            reason="robots_allowed",
            robots_url=robots_url,
            crawl_delay=parser.crawl_delay(agent),
        )

    def delay_for(self, origin: str, *, agent: str = AGENT_TOKEN) -> float:
        parser = self._rules(origin, f"{origin}/robots.txt").parser
        crawl_delay = parser.crawl_delay(agent) if parser is not None else None
        return max(float(crawl_delay or 0), self._default_delay)

    def wait(self, origin: str) -> None:
        """Sleep out the polite delay since the last request to ``origin``."""
        delay = self.delay_for(origin)
        elapsed = self._clock() - self._last_request.get(origin, float("-inf"))
        if elapsed < delay:
            self._sleep(delay - elapsed)

    def note_request(self, origin: str) -> None:
        self._last_request[origin] = self._clock()

    def _rules(self, origin: str, robots_url: str) -> _CachedRules:
        now = self._clock()
        cached = self._cache.get(origin)
        if cached is not None and cached.expires_at > now:
            return cached
        parser, ttl = self._parse(robots_url)
        rules = _CachedRules(parser=parser, expires_at=now + ttl)
        self._cache[origin] = rules
        return rules

    def _parse(self, robots_url: str) -> tuple[_RobotsRules | None, int]:
        response = self._fetch(robots_url)
        if response.error is None and response.status is not None:
            if 200 <= response.status < 300:
                return _parser(response.text[:MAX_ROBOTS_CHARS]), CACHE_TTL_SECONDS
            if 400 <= response.status < 500:
                return None, CACHE_TTL_SECONDS
        # A 5xx, a transport error, or a timeout fails closed for a short while.
        return _parser(_DISALLOW_ALL), FAILURE_TTL_SECONDS


def _parser(text: str) -> _RobotsRules:
    try:
        from protego import Protego
    except ImportError as exc:
        raise BrowserUnavailableError(
            f"protego is required for robots.txt. {_INSTALL_HINT}"
        ) from exc
    return Protego.parse(text)
