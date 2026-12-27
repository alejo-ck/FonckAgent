import json
from typing import Any

from fonck_agent.models.base import ToolCall, ToolDefinition
from fonck_agent.skills import Skill, SkillError, SkillRegistry
from fonck_agent.tools.base import (
    Tool,
    ToolContext,
    ToolEvent,
    ToolOutcome,
    error_content,
)

_BINDING_INSTRUCTIONS = (
    "This skill is now the active skill of this session. Its instructions are binding: "
    "follow them for every objective, starting with the current one."
)

_SKILL_TOOL_DEFINITION = ToolDefinition(
    name="load_skill",
    description="Load the full instructions for an available skill by name.",
    parameters={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Name of the skill from the available skills list.",
            }
        },
        "required": ["name"],
        "additionalProperties": False,
    },
)


class _SkillTool:
    def __init__(self, registry: SkillRegistry) -> None:
        self.registry = registry

    def handle(self, arguments: dict[str, Any]) -> tuple[str, Skill | None]:
        raw_name = arguments.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            return error_content("load_skill requires a non-empty skill name"), None
        try:
            skill = self.registry.get(raw_name.strip())
        except SkillError as exc:
            return error_content(str(exc)), None
        payload = {
            "name": skill.name,
            "directory": str(skill.directory),
            "body": skill.body,
            "instructions": _BINDING_INSTRUCTIONS,
        }
        return json.dumps(payload, ensure_ascii=False), skill


class SkillToolAdapter(Tool):
    """The skill tool as the SDK sees it."""

    def __init__(self, registry: SkillRegistry) -> None:
        self.tool = _SkillTool(registry)

    @property
    def definition(self) -> ToolDefinition:
        return _SKILL_TOOL_DEFINITION

    def execute(self, call: ToolCall, context: ToolContext) -> ToolOutcome:
        skill_name = str(call.arguments.get("name", "")).strip()
        context.report("tool.start", message=f"loading skill: {skill_name}")
        content, skill = self.tool.handle(call.arguments)
        if skill is None:
            return ToolOutcome(content=content, message="skill load failed")
        return ToolOutcome(
            content=content,
            message=f"skill loaded: {skill.name}",
            events=(
                ToolEvent(
                    kind="skill.loaded",
                    payload={
                        "name": skill.name,
                        "path": str(skill.path),
                        "tool_call_id": call.id,
                    },
                ),
            ),
        )
