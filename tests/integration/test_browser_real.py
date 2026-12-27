"""Opt-in tests that drive a real Chromium through the browser tools.

Skipped unless ``--run-browser`` is passed; they need ``uv sync --extra browser``
and ``uv run playwright install chromium``. Everything is served from a loopback
HTTP server, so no external network is touched.
"""

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from support import make_settings, tool_context

from fonck_agent.cli import build_tools
from fonck_agent.models.base import ToolCall

pytestmark = pytest.mark.browser

_INDEX = """<!doctype html>
<html>
  <head><title>Fonck Fixture</title></head>
  <body>
    <h1>Fonck Fixture</h1>
    <p>Loopback page for the browser tool.</p>
    <a href="second.html">Second page</a>
  </body>
</html>
"""

_SECOND = """<!doctype html>
<html>
  <head><title>Second Page</title></head>
  <body>
    <p>Second page body.</p>
  </body>
</html>
"""

_ROBOTS = "User-agent: *\nAllow: /\n"


class _QuietHandler(SimpleHTTPRequestHandler):
    """A directory server that keeps the test output free of request lines."""

    def log_message(self, format: str, *args: object) -> None:
        return


@contextmanager
def _fixture_site(directory: Path) -> Iterator[str]:
    handler = partial(_QuietHandler, directory=str(directory))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def site(tmp_path: Path) -> Iterator[str]:
    directory = tmp_path / "site"
    directory.mkdir()
    (directory / "index.html").write_text(_INDEX, encoding="utf-8")
    (directory / "second.html").write_text(_SECOND, encoding="utf-8")
    (directory / "robots.txt").write_text(_ROBOTS, encoding="utf-8")
    with _fixture_site(directory) as base_url:
        yield base_url


def _registry(workspace: Path) -> object:
    settings = make_settings(
        workspace,
        browser_trusted_hosts=("127.0.0.1",),
        browser_crawl_delay_seconds=0.0,
    )
    return build_tools(settings)


def test_browser_tool_opens_a_real_page(site: str, workspace: Path) -> None:
    registry = _registry(workspace)
    try:
        tool = registry.get("browser")
        assert tool is not None
        context, _ = tool_context(workspace)
        outcome = tool.execute(
            ToolCall(
                id="call-1",
                name="browser",
                arguments={"action": "open", "url": f"{site}/index.html"},
            ),
            context,
        )
    finally:
        registry.close()

    result = json.loads(outcome.content)
    assert result["status_label"] == "completed"
    assert result["title"] == "Fonck Fixture"
    assert result["status"] == 200
    assert "Loopback page for the browser tool." in result["content"]
    assert f"{site}/second.html" in result["links"]


def test_crawl_walks_a_real_site(site: str, workspace: Path) -> None:
    registry = _registry(workspace)
    try:
        tool = registry.get("crawl")
        assert tool is not None
        context, _ = tool_context(workspace)
        outcome = tool.execute(
            ToolCall(
                id="call-1",
                name="crawl",
                arguments={"url": f"{site}/index.html", "max_pages": 2},
            ),
            context,
        )
    finally:
        registry.close()

    result = json.loads(outcome.content)
    assert result["status_label"] == "completed"
    visited = [page["url"] for page in result["pages"]]
    assert visited == [f"{site}/index.html", f"{site}/second.html"]
    titles = [page["title"] for page in result["pages"]]
    assert titles == ["Fonck Fixture", "Second Page"]
