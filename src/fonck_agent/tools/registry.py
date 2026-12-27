"""The tool registry: the single list of tools the model may call."""

import re
from dataclasses import dataclass, field

from fonck_agent.models.base import ToolDefinition
from fonck_agent.tools.base import Tool, ToolRegistrationError
from fonck_agent.tools.schema import validate_definition

_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(slots=True)
class _Entry:
    tool: Tool
    source: str


@dataclass(slots=True)
class ToolRegistry:
    """Tools by name, in registration order."""

    _entries: dict[str, _Entry] = field(default_factory=dict)

    def register(self, tool: Tool, *, source: str = "built-in") -> None:
        if not isinstance(tool, Tool):
            raise ToolRegistrationError(
                f"{type(tool).__name__} must subclass Tool"
            )
        definition = _validated_definition(tool)
        name = definition.name
        if name in self._entries:
            raise ToolRegistrationError(f"Tool already registered: {name}")
        self._entries[name] = _Entry(tool=tool, source=source)

    def get(self, name: str) -> Tool | None:
        entry = self._entries.get(name)
        return entry.tool if entry is not None else None

    def close(self) -> None:
        """Shut down every tool that holds a resource (a browser process), once each."""
        for entry in self._entries.values():
            closer = getattr(entry.tool, "close", None)
            if callable(closer):
                closer()

    def definitions(self) -> tuple[ToolDefinition, ...]:
        return tuple(entry.tool.definition for entry in self._entries.values())

    def names(self) -> tuple[str, ...]:
        return tuple(self._entries)

    def sources(self) -> dict[str, str]:
        return {name: entry.source for name, entry in self._entries.items()}

    def as_rows(self) -> list[tuple[str, str, str]]:
        """(name, source, description) per registered tool."""
        return [
            (name, entry.source, entry.tool.definition.description)
            for name, entry in self._entries.items()
        ]

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, name: object) -> bool:
        return name in self._entries


def _validated_definition(tool: Tool) -> ToolDefinition:
    definition = tool.definition
    if not definition.name or not _NAME_PATTERN.match(definition.name):
        raise ToolRegistrationError(f"Invalid tool name: {definition.name!r}")
    if not definition.description.strip():
        raise ToolRegistrationError(f"Tool {definition.name!r} needs a description")
    validate_definition(definition.parameters)
    return definition


def format_tools(registry: ToolRegistry) -> list[str]:
    """One aligned line per tool, shared by `fonck tools` and the `/tools` command."""
    rows = registry.as_rows()
    if not rows:
        return ["No tools registered."]
    width = max(len(name) for name, _, _ in rows) + 2
    source_width = max(len(source) for _, source, _ in rows) + 2
    return [
        f"{name.ljust(width)}{source.ljust(source_width)}{description}"
        for name, source, description in rows
    ]
