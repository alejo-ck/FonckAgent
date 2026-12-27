import pytest

from fonck_agent.tools.robots import (
    AGENT_TOKEN,
    CACHE_TTL_SECONDS,
    FAILURE_TTL_SECONDS,
    RobotsPolicy,
    RobotsResponse,
    origin_for,
    rate_limit_message,
    user_agent,
)

_RULES = "User-agent: *\nDisallow: /private\n"


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def _policy(response: RobotsResponse, *, default_delay: float = 1.0) -> tuple[RobotsPolicy, _Clock, list[str]]:
    requested: list[str] = []

    def fetch(url: str) -> RobotsResponse:
        requested.append(url)
        return response

    clock = _Clock()
    return RobotsPolicy(fetch, default_delay=default_delay, clock=clock, sleeper=clock.sleep), clock, requested


def test_user_agent_identifies_the_agent_honestly() -> None:
    agent = user_agent()

    assert agent.startswith(f"{AGENT_TOKEN}/")
    assert "github.com/alejo-ck/FonckAgent" in agent


@pytest.mark.parametrize(
    ("response", "url", "allowed", "reason"),
    [
        (RobotsResponse(status=200, text=_RULES), "https://example.com/private/x", False, "robots_disallowed"),
        (RobotsResponse(status=200, text=_RULES), "https://example.com/public", True, "robots_allowed"),
        (RobotsResponse(status=404), "https://example.com/private/x", True, "robots_absent"),
        (RobotsResponse(status=500), "https://example.com/public", False, "robots_disallowed"),
        (RobotsResponse(error="ConnectError: boom"), "https://example.com/public", False, "robots_disallowed"),
        (RobotsResponse(status=None), "https://example.com/public", False, "robots_disallowed"),
    ],
)
def test_robots_outcomes_decide_access(
    response: RobotsResponse,
    url: str,
    allowed: bool,
    reason: str,
) -> None:
    policy, _clock, _requested = _policy(response)

    decision = policy.allowed(url)

    assert decision.allowed is allowed
    assert decision.reason == reason
    assert decision.robots_url == "https://example.com/robots.txt"


@pytest.mark.parametrize(
    ("response", "ttl"),
    [
        (RobotsResponse(status=200, text=_RULES), CACHE_TTL_SECONDS),
        (RobotsResponse(status=404), CACHE_TTL_SECONDS),
        (RobotsResponse(status=503), FAILURE_TTL_SECONDS),
        (RobotsResponse(error="ReadTimeout"), FAILURE_TTL_SECONDS),
    ],
)
def test_robots_cache_ttl_matches_the_outcome(response: RobotsResponse, ttl: int) -> None:
    policy, clock, requested = _policy(response)

    policy.allowed("https://example.com/public")
    assert len(requested) == 1
    policy.allowed("https://example.com/other")
    assert len(requested) == 1

    clock.now += ttl - 1
    policy.allowed("https://example.com/public")
    assert len(requested) == 1

    clock.now += 2
    policy.allowed("https://example.com/public")
    assert len(requested) == 2


def test_robots_is_cached_per_origin() -> None:
    responses = {
        "https://a.example/robots.txt": RobotsResponse(status=200, text=_RULES),
        "https://b.example/robots.txt": RobotsResponse(status=404),
    }
    requested: list[str] = []

    def fetch(url: str) -> RobotsResponse:
        requested.append(url)
        return responses.get(url, RobotsResponse(status=200, text=_RULES))

    clock = _Clock()
    policy = RobotsPolicy(fetch, clock=clock, sleeper=clock.sleep)

    assert policy.allowed("https://a.example/private/x").allowed is False
    assert policy.allowed("https://b.example/private/x").allowed is True
    assert policy.allowed("http://a.example/private/x").allowed is False
    assert requested == [
        "https://a.example/robots.txt",
        "https://b.example/robots.txt",
        "http://a.example/robots.txt",
    ]


def test_agent_specific_rules_win_over_the_wildcard() -> None:
    rules = f"User-agent: *\nDisallow: /\n\nUser-agent: {AGENT_TOKEN}\nAllow: /\n"
    policy, _clock, _requested = _policy(RobotsResponse(status=200, text=rules))

    decision = policy.allowed("https://example.com/anything")

    assert decision.allowed is True


@pytest.mark.parametrize(
    ("path", "allowed"),
    [
        ("/docs/start", True),
        ("/docs/private/page", False),
        ("/docs/private-ish", False),
        ("/docs/private.html", False),
        ("/docs/private-", True),
    ],
)
def test_parser_handles_wildcards_and_end_anchors(path: str, allowed: bool) -> None:
    rules = "User-agent: *\nDisallow: /docs/private\nAllow: /docs/private-$\n"
    policy, _clock, _requested = _policy(RobotsResponse(status=200, text=rules))

    assert policy.allowed(f"https://example.com{path}").allowed is allowed


def test_oversized_robots_file_is_truncated_before_parsing() -> None:
    padding = "#" * 600_000 + "\n"
    rules = "User-agent: *\nDisallow: /\n" + padding
    policy, _clock, _requested = _policy(RobotsResponse(status=200, text=rules))

    decision = policy.allowed("https://example.com/anything")

    assert decision.allowed is False


@pytest.mark.parametrize(
    ("rules", "expected_delay"),
    [
        ("User-agent: *\nCrawl-delay: 5\n", 5.0),
        ("User-agent: *\nCrawl-delay: 0.2\n", 1.0),
        ("User-agent: *\nDisallow: /private\n", 1.0),
    ],
)
def test_delay_takes_the_larger_of_crawl_delay_and_the_floor(
    rules: str,
    expected_delay: float,
) -> None:
    policy, _clock, _requested = _policy(RobotsResponse(status=200, text=rules), default_delay=1.0)

    assert policy.delay_for("https://example.com") == expected_delay


def test_wait_sleeps_out_the_remaining_delay_per_origin() -> None:
    policy, clock, _requested = _policy(RobotsResponse(status=200, text="User-agent: *\n"))

    policy.wait("https://example.com")
    assert clock.slept == []

    policy.note_request("https://example.com")
    clock.now += 0.4
    policy.wait("https://example.com")

    assert clock.slept == [pytest.approx(0.6)]

    clock.now += 5
    policy.wait("https://example.com")
    assert len(clock.slept) == 1


@pytest.mark.parametrize(
    ("status", "retry_after", "expected"),
    [
        (429, "120", "429"),
        (503, None, "503"),
        (200, None, None),
        (404, None, None),
        (None, None, None),
    ],
)
def test_rate_limit_message_covers_only_throttling_responses(
    status: int | None,
    retry_after: str | None,
    expected: str | None,
) -> None:
    message = rate_limit_message(status, retry_after)

    if expected is None:
        assert message is None
    else:
        assert expected in message
        assert retry_after or "unknown" in message


@pytest.mark.parametrize(
    ("url", "origin"),
    [
        ("https://example.com/a/b", "https://example.com"),
        ("https://example.com:8443/a", "https://example.com:8443"),
        ("http://EXAMPLE.com", "http://EXAMPLE.com"),
    ],
)
def test_origin_for_keeps_scheme_host_and_port(url: str, origin: str) -> None:
    assert origin_for(url) == origin


@pytest.mark.parametrize("url", ["/relative/path", "example.com/no-scheme", "https://"])
def test_origin_for_rejects_urls_without_a_host(url: str) -> None:
    with pytest.raises(ValueError, match="scheme and host"):
        origin_for(url)



def test_the_deferred_fetcher_imports_httpx_only_when_a_page_needs_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fonck_agent.tools import robots as robots_module

    imports: list[str] = []

    def build() -> robots_module.RobotsFetcher:
        imports.append("httpx")

        def fetch(url: str) -> robots_module.RobotsResponse:
            return robots_module.RobotsResponse(status=200, text="User-agent: *\n")

        return fetch

    monkeypatch.setattr(robots_module, "httpx_fetcher", build)
    fetch = robots_module.deferred_httpx_fetcher()

    assert imports == []
    assert fetch("https://example.com/robots.txt").status == 200
    assert fetch("https://example.com/robots.txt").status == 200
    assert imports == ["httpx"]
