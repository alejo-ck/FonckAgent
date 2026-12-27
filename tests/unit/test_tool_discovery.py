from pathlib import Path

from fonck_agent.tools.discovery import discover_tools
from fonck_agent.tools.registry import ToolRegistry

VALID_TOOL = '''
from dataclasses import dataclass

from fonck_agent.models.base import ToolDefinition
from fonck_agent.tools.base import ToolContext, ToolOutcome


@dataclass(frozen=True)
class EchoTool:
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
