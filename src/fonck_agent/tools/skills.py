import json
from typing import Any

from fonck_agent.models.base import ToolDefinition
from fonck_agent.skills import Skill, SkillError, SkillRegistry

BINDING_INSTRUCTIONS = (
    "This skill is now the active skill of this session. Its instructions are binding: "
    "follow them for every objective, starting with the current one."
)

SKILL_TOOL_DEFINITION = ToolDefinition(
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


class SkillTool:
    def __init__(self, registry: SkillRegistry) -> None:
        self.registry = registry

    def handle(self, arguments: dict[str, Any]) -> tuple[str, Skill | None]:
        raw_name = arguments.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            return _error_content("load_skill requires a non-empty skill name"), None
        try:
            skill = self.registry.get(raw_name.strip())
        except SkillError as exc:
            return _error_content(str(exc)), None
        payload = {
            "name": skill.name,
            "directory": str(skill.directory),
            "body": skill.body,
            "instructions": BINDING_INSTRUCTIONS,
        }
        return json.dumps(payload, ensure_ascii=False), skill


def _error_content(message: str) -> str:
    return json.dumps({"error": message}, ensure_ascii=False)
