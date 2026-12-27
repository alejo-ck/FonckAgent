"""Helpers shared by the unit and integration suites."""

from pathlib import Path

from fonck_agent.policy import TrustedRootPolicy
from fonck_agent.skills import SkillRegistry
from fonck_agent.tools.registry import ToolRegistry
from fonck_agent.tools.shell import ShellTool, ShellToolAdapter
from fonck_agent.tools.skills import SkillToolAdapter


def shell_tools(trusted_root: Path, *, skills: SkillRegistry | None = None) -> ToolRegistry:
    """The built-in tools for a test, registered the way the CLI registers them."""
    registry = ToolRegistry()
    registry.register(ShellToolAdapter(ShellTool(TrustedRootPolicy((trusted_root,)))))
    if skills is not None:
        registry.register(SkillToolAdapter(skills))
    return registry
