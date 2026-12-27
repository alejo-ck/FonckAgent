import subprocess
import sys
from pathlib import Path

import pytest

from fonck_agent.tools import discovery
from fonck_agent.tools.discovery import discover_tools
from fonck_agent.tools.registry import ToolRegistry

VALID_TOOL = '''
from fonck_agent.models.base import ToolDefinition
from fonck_agent.tools.base import Tool, ToolContext, ToolOutcome


class EchoTool(Tool):
    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="echo",
            description="Echo a message.",
            parameters={"type": "object", "properties": {"message": {"type": "string"}}},
        )

    def execute(self, call, context: ToolContext) -> ToolOutcome:
        return ToolOutcome(content=str(call.arguments.get("message", "")))


def register(registry) -> None:
    registry.register(EchoTool())
'''


def _tools_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "tools"
    directory.mkdir()
    return directory


def test_a_user_tool_module_is_registered_with_its_source(tmp_path: Path) -> None:
    directory = _tools_dir(tmp_path)
    (directory / "echo.py").write_text(VALID_TOOL, encoding="utf-8")
    registry = ToolRegistry()

    warnings = discover_tools(directory, registry)

    assert warnings == ()
    assert registry.names() == ("echo",)
    assert registry.sources() == {"echo": "user:echo.py"}


def test_broken_modules_are_skipped_with_a_warning(tmp_path: Path) -> None:
    directory = _tools_dir(tmp_path)
    (directory / "broken.py").write_text("raise RuntimeError('bad tool')\n", encoding="utf-8")
    (directory / "no_register.py").write_text("VALUE = 1\n", encoding="utf-8")
    (directory / "echo.py").write_text(VALID_TOOL, encoding="utf-8")
    registry = ToolRegistry()

    warnings = discover_tools(directory, registry)

    assert registry.names() == ("echo",)
    assert len(warnings) == 2
    assert "broken.py" in warnings[0] and "bad tool" in warnings[0]
    assert "no_register.py" in warnings[1]
    assert "register(registry)" in warnings[1]


def test_a_user_tool_cannot_replace_a_built_in(tmp_path: Path) -> None:
    directory = _tools_dir(tmp_path)
    (directory / "echo.py").write_text(VALID_TOOL, encoding="utf-8")
    registry = ToolRegistry()
    discover_tools(directory, registry)

    warnings = discover_tools(directory, registry)

    assert registry.names() == ("echo",)
    assert len(warnings) == 1
    assert "Tool already registered: echo" in warnings[0]


def test_private_modules_and_missing_directories_are_ignored(tmp_path: Path) -> None:
    directory = _tools_dir(tmp_path)
    (directory / "__init__.py").write_text("raise RuntimeError('never loaded')\n", encoding="utf-8")
    (directory / "_helper.py").write_text("raise RuntimeError('never loaded')\n", encoding="utf-8")
    registry = ToolRegistry()

    assert discover_tools(directory, registry) == ()
    assert discover_tools(tmp_path / "missing", registry) == ()
    assert registry.names() == ()


def _recorder(failure: str | None = None) -> tuple[list[tuple[str, ...]], object]:
    calls: list[tuple[str, ...]] = []

    def install(requirements: tuple[str, ...]) -> str | None:
        calls.append(requirements)
        return failure

    return calls, install


def _with_dependencies(line: str) -> str:
    return f"{line}\n\n{VALID_TOOL}"


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("", None),
        ("DEPENDENCIES = []", None),
        ('DEPENDENCIES = ("not_a_real_module_fonck",)', ("not_a_real_module_fonck",)),
        (
            'DEPENDENCIES = ["json", "not_a_real_module_fonck>=1.0"]',
            ("not_a_real_module_fonck>=1.0",),
        ),
    ],
)
def test_declared_dependencies_are_installed_before_the_module_is_imported(
    line: str,
    expected: tuple[str, ...] | None,
    tmp_path: Path,
) -> None:
    directory = _tools_dir(tmp_path)
    (directory / "echo.py").write_text(_with_dependencies(line), encoding="utf-8")
    registry = ToolRegistry()
    calls, install = _recorder()

    warnings = discover_tools(directory, registry, installer=install)

    assert warnings == ()
    assert registry.names() == ("echo",)
    assert calls == ([] if expected is None else [expected])


@pytest.mark.parametrize(
    "line",
    [
        'DEPENDENCIES = "not_a_real_module_fonck"',
        "DEPENDENCIES = ['not_a_real_module_fonck', 1]",
        "DEPENDENCIES = ['']",
        "DEPENDENCIES = ['not_a_real_module_fonck'] + OTHER",
        "def DEPENDENCIES(): pass",
    ],
)
def test_a_malformed_dependencies_declaration_skips_the_module(line: str, tmp_path: Path) -> None:
    directory = _tools_dir(tmp_path)
    (directory / "echo.py").write_text(_with_dependencies(line), encoding="utf-8")
    registry = ToolRegistry()
    calls, install = _recorder()

    warnings = discover_tools(directory, registry, installer=install)

    assert registry.names() == ()
    assert calls == []
    assert len(warnings) == 1
    assert "DEPENDENCIES" in warnings[0]


def test_a_module_whose_dependencies_fail_to_install_is_skipped(tmp_path: Path) -> None:
    directory = _tools_dir(tmp_path)
    (directory / "echo.py").write_text(
        _with_dependencies('DEPENDENCIES = ["not_a_real_module_fonck"]'),
        encoding="utf-8",
    )
    (directory / "other.py").write_text(VALID_TOOL.replace("echo", "other"), encoding="utf-8")
    registry = ToolRegistry()
    calls, install = _recorder(failure="dependencies could not be installed: no such package")

    warnings = discover_tools(directory, registry, installer=install)

    assert registry.names() == ("other",)
    assert len(warnings) == 1
    assert "echo.py" in warnings[0]
    assert "no such package" in warnings[0]
    assert calls == [("not_a_real_module_fonck",)]


def test_the_default_installer_runs_uv_pip_install_into_this_interpreter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    directory = _tools_dir(tmp_path)
    (directory / "echo.py").write_text(
        _with_dependencies('DEPENDENCIES = ["not_a_real_module_fonck"]'),
        encoding="utf-8",
    )
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(discovery.subprocess, "run", run)
    registry = ToolRegistry()

    warnings = discover_tools(directory, registry)

    assert warnings == ()
    assert registry.names() == ("echo",)
    assert commands == [
        ["uv", "pip", "install", "--python", sys.executable, "not_a_real_module_fonck"]
    ]
    assert "not_a_real_module_fonck" in capsys.readouterr().err


def test_the_default_installer_reports_a_failed_install(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    directory = _tools_dir(tmp_path)
    (directory / "echo.py").write_text(
        _with_dependencies('DEPENDENCIES = ["not_a_real_module_fonck"]'),
        encoding="utf-8",
    )

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 2, stdout="", stderr="error: no solution")

    monkeypatch.setattr(discovery.subprocess, "run", run)
    capsys.readouterr()
    registry = ToolRegistry()

    warnings = discover_tools(directory, registry)

    assert registry.names() == ()
    assert len(warnings) == 1
    assert "error: no solution" in warnings[0]


def test_modules_without_the_name_never_reach_an_installer(tmp_path: Path) -> None:
    directory = _tools_dir(tmp_path)
    (directory / "echo.py").write_text(VALID_TOOL, encoding="utf-8")
    registry = ToolRegistry()
    calls, install = _recorder()

    discover_tools(directory, registry, installer=install)

    assert calls == []
