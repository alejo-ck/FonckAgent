import subprocess
from pathlib import Path

import pytest

from fonck_agent import selfupdate


@pytest.fixture
def auto_update_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FONCK_NO_AUTO_UPDATE", raising=False)


def _checkout_layout(tmp_path: Path) -> Path:
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    package = tmp_path / "src" / "fonck_agent"
    package.mkdir(parents=True)
    return package


def _installed_layout(tmp_path: Path) -> Path:
    package = tmp_path / "site-packages" / "fonck_agent"
    package.mkdir(parents=True)
    return package


def _tool_dir(tmp_path: Path, version: str) -> Path:
    site_packages = tmp_path / "tools" / "fonck-agent" / "lib" / "python3.12" / "site-packages"
    (site_packages / f"fonck_agent-{version}.dist-info").mkdir(parents=True)
    return tmp_path / "tools"


class FakeRunner:
    def __init__(self, *, stdout: str = "", stderr: str = "", returncode: int = 0) -> None:
        self.calls: list[list[str]] = []
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode

    def __call__(self, args, **kwargs):
        self.calls.append(list(args))
        return subprocess.CompletedProcess(
            args=list(args),
            returncode=self.returncode,
            stdout=self.stdout,
            stderr=self.stderr,
        )


def _emitted(messages: list[str]):
    return messages.append


@pytest.mark.parametrize(
    ("layout", "expect_update"),
    [("checkout", False), ("installed", True)],
)
def test_update_runs_only_for_installed_copies(
    auto_update_enabled: None,
    tmp_path: Path,
    layout: str,
    expect_update: bool,
) -> None:
    package = _checkout_layout(tmp_path) if layout == "checkout" else _installed_layout(tmp_path)
    runner = FakeRunner(stdout="Updated ssh://git@github.com/alejo-ck/FonckAgent (abc123)\n")
    messages: list[str] = []

    selfupdate.maybe_update(
        runner=runner,
        package_dir=package,
        tool_dir=_tool_dir(tmp_path, "0.1.0"),
        emit=_emitted(messages),
    )

    if expect_update:
        assert runner.calls == [["uv", "tool", "upgrade", "fonck-agent"]]
    else:
        assert runner.calls == []


def test_update_is_skipped_when_disabled_by_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = FakeRunner()
    monkeypatch.setenv("FONCK_NO_AUTO_UPDATE", "1")

    selfupdate.maybe_update(
        runner=runner,
        package_dir=_installed_layout(tmp_path),
        tool_dir=_tool_dir(tmp_path, "0.1.0"),
        emit=_emitted([]),
    )

    assert runner.calls == []


def test_update_is_skipped_when_disabled_by_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FONCK_NO_AUTO_UPDATE", raising=False)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "config.toml").write_text("auto_update = false\n", encoding="utf-8")
    monkeypatch.setattr(selfupdate, "default_data_dir", lambda: data_dir)
    runner = FakeRunner()

    selfupdate.maybe_update(
        runner=runner,
        package_dir=_installed_layout(tmp_path),
        tool_dir=_tool_dir(tmp_path, "0.1.0"),
        emit=_emitted([]),
    )

    assert runner.calls == []


@pytest.mark.parametrize(
    ("failure", "expected_fragment"),
    [
        ("missing_uv", "uv not found"),
        ("timeout", "timed out"),
        ("exit_code", "update failed"),
    ],
)
def test_update_failures_warn_once_and_do_not_raise(
    auto_update_enabled: None,
    tmp_path: Path,
    failure: str,
    expected_fragment: str,
) -> None:
    messages: list[str] = []

    def failing_runner(args, **kwargs):
        if failure == "missing_uv":
            raise FileNotFoundError(args[0])
        if failure == "timeout":
            raise subprocess.TimeoutExpired(args, 30)
        return subprocess.CompletedProcess(
            args=list(args), returncode=1, stdout="", stderr="fatal: could not read Username\n"
        )

    selfupdate.maybe_update(
        runner=failing_runner,
        package_dir=_installed_layout(tmp_path),
        tool_dir=_tool_dir(tmp_path, "0.1.0"),
        emit=_emitted(messages),
    )

    assert len(messages) == 1
    assert expected_fragment in messages[0]


def test_update_reports_silence_when_already_current(auto_update_enabled: None, tmp_path: Path) -> None:
    messages: list[str] = []

    selfupdate.maybe_update(
        runner=FakeRunner(stdout="   Updating ... (HEAD)\nNothing to upgrade\n"),
        package_dir=_installed_layout(tmp_path),
        tool_dir=_tool_dir(tmp_path, "0.1.0"),
        emit=_emitted(messages),
    )

    assert messages == []


def test_update_announces_the_new_version(auto_update_enabled: None, tmp_path: Path) -> None:
    tool_dir = _tool_dir(tmp_path, "0.1.0")
    messages: list[str] = []

    def upgrading_runner(args, **kwargs):
        staging = tool_dir / "fonck-agent" / "lib" / "python3.12" / "site-packages"
        (staging / "fonck_agent-0.2.0.dist-info").mkdir(parents=True)
        for old in staging.glob("fonck_agent-0.1.0.dist-info"):
            old.rmdir()
        return subprocess.CompletedProcess(
            args=list(args), returncode=0, stdout="Updated ... (abc123)\n", stderr=""
        )

    selfupdate.maybe_update(
        runner=upgrading_runner,
        package_dir=_installed_layout(tmp_path),
        tool_dir=tool_dir,
        emit=_emitted(messages),
    )

    assert messages == ["fonck: updated to 0.2.0 (applies on next start)"]
