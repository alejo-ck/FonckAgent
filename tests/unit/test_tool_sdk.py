import json
from pathlib import Path
from typing import Any

import pytest

from fonck_agent.models.base import ToolCall, ToolDefinition
from fonck_agent.sessions.models import Session
from fonck_agent.tools.base import (
    Tool,
    ToolContext,
    ToolOutcome,
    ToolRegistrationError,
    error_content,
)
from fonck_agent.tools.registry import ToolRegistry, format_tools
from fonck_agent.tools.schema import validate_arguments, validate_definition

PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
    "additionalProperties": False,
}


class _Tool(Tool):
    def __init__(self, name: str, parameters: dict[str, Any] | None = None) -> None:
        self._definition = ToolDefinition(
            name=name,
            description=f"The {name} tool",
            parameters=parameters if parameters is not None else PARAMETERS,
        )
        self.calls: list[ToolCall] = []

    @property
    def definition(self) -> ToolDefinition:
        return self._definition

    def execute(self, call: ToolCall, context: ToolContext) -> ToolOutcome:
        self.calls.append(call)
        return ToolOutcome(content=json.dumps({"ok": True}))


@pytest.mark.parametrize(
    ("schema", "arguments", "expected"),
    [
        (PARAMETERS, {"name": "demo"}, None),
        (PARAMETERS, {}, "Missing required argument: name"),
        (PARAMETERS, {"name": "demo", "extra": 1}, "Unknown argument: extra"),
        (PARAMETERS, {"name": 3}, "name must be of type string"),
        (
            {"type": "object", "properties": {"mode": {"enum": ["fast", "slow"]}}},
            {"mode": "wrong"},
            "mode must be one of: fast, slow",
        ),
        (
            {"type": "object", "properties": {"count": {"type": "integer"}}},
            {"count": True},
            "count must be of type integer",
        ),
        (
            {"type": "object", "properties": {"ratio": {"type": "number"}}},
            {"ratio": 1.5},
            None,
        ),
        (
            {"type": "object", "properties": {"flag": {"type": "boolean"}}},
            {"flag": "yes"},
            "flag must be of type boolean",
        ),
        (
            {
                "type": "object",
                "properties": {"tags": {"type": "array", "items": {"type": "string"}}},
            },
            {"tags": ["a", 2]},
            "tags[1] must be of type string",
        ),
        (
            {"type": "object", "properties": {"name": {"type": "string", "minLength": 2}}},
            {"name": "a"},
            "name must be at least 2 characters long",
        ),
        (
            {
                "type": "object",
                "properties": {"nested": {"type": "object", "required": ["id"]}},
            },
            {"nested": {}},
            "Missing required argument: nested.id",
        ),
    ],
)
def test_validate_arguments_reports_the_first_problem(
    schema: dict[str, Any],
    arguments: dict[str, Any],
    expected: str | None,
) -> None:
    assert validate_arguments(schema, arguments) == expected


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ("not-a-schema", "Tool parameters must be a JSON schema object"),
        ({"type": "string"}, "Tool parameters must declare type 'object'"),
        (
            {"type": "object", "properties": {"x": {"type": "decimal"}}},
            "Unsupported schema type 'decimal' at parameters.x",
        ),
        (
            {"type": "object", "properties": {"x": {"type": "string", "enum": "no"}}},
            "Schema 'enum' at parameters.x must be a list",
        ),
        (
            {"type": "object", "required": "x"},
            "Schema 'required' at parameters must be a list",
        ),
    ],
)
def test_validate_definition_rejects_unusable_schemas(
    parameters: Any,
    message: str,
) -> None:
    with pytest.raises(ToolRegistrationError) as error:
        validate_definition(parameters)

    assert str(error.value) == message


def test_registry_keeps_registration_order_and_looks_up_by_name() -> None:
    registry = ToolRegistry()
    alpha, beta = _Tool("alpha"), _Tool("beta")

    registry.register(alpha)
    registry.register(beta, source="user:beta.py")

    assert registry.names() == ("alpha", "beta")
    assert [definition.name for definition in registry.definitions()] == ["alpha", "beta"]
    assert registry.get("beta") is beta
    assert registry.get("missing") is None
    assert registry.sources() == {"alpha": "built-in", "beta": "user:beta.py"}
    assert "alpha" in registry and len(registry) == 2


def test_registry_rejects_duplicate_and_invalid_names() -> None:
    registry = ToolRegistry()
    registry.register(_Tool("alpha"))

    with pytest.raises(ToolRegistrationError, match="Tool already registered: alpha"):
        registry.register(_Tool("alpha"))

    for name in ("", "has space", "has/slash"):
        with pytest.raises(ToolRegistrationError, match="Invalid tool name"):
            registry.register(_Tool(name))


def test_registry_rejects_a_tool_without_a_description() -> None:
    class _Nameless(_Tool):
        @property
        def definition(self) -> ToolDefinition:
            return ToolDefinition(name="silent", description="  ", parameters=PARAMETERS)

    with pytest.raises(ToolRegistrationError, match="needs a description"):
        ToolRegistry().register(_Nameless("silent"))


@pytest.mark.parametrize("omitted", ["definition", "execute"])
def test_a_tool_missing_an_abstract_member_cannot_be_instantiated(
    omitted: str,
) -> None:
    members: dict[str, Any] = {
        "definition": property(
            lambda self: ToolDefinition(
                name="partial", description="Partial tool", parameters=PARAMETERS
            )
        ),
        "execute": lambda self, call, context: ToolOutcome(content=""),
    }
    del members[omitted]

    partial = type("_Partial", (Tool,), members)

    with pytest.raises(TypeError, match=omitted):
        partial()


def test_a_duck_typed_tool_is_rejected_at_registration() -> None:
    class _NotATool:
        definition = ToolDefinition(
            name="impostor", description="Looks like a tool", parameters=PARAMETERS
        )

        def execute(self, call: object, context: object) -> ToolOutcome:
            return ToolOutcome(content="")

    with pytest.raises(ToolRegistrationError, match="_NotATool must subclass Tool"):
        ToolRegistry().register(_NotATool())  # type: ignore[arg-type]


def test_every_registered_tool_is_listed_with_its_source() -> None:
    registry = ToolRegistry()

    registry.register(_Tool("shell"), source="built-in")
    registry.register(_Tool("other"), source="user:other.py")

    assert registry.as_rows() == [
        ("shell", "built-in", "The shell tool"),
        ("other", "user:other.py", "The other tool"),
    ]


def test_context_emits_progress_and_keeps_the_approval_decision(
    data_dir: Path,
    workspace: Path,
) -> None:
    emitted: list[Any] = []
    session = Session.new(workspace)
    context = ToolContext(session=session, workspace=workspace, emit=emitted.append)

    context.report("tool.start", message="working", output=("row",))
    approved = context.with_approval(True)

    assert [(event.phase, event.message, event.output) for event in emitted] == [
        ("tool.start", "working", ("row",))
    ]
    assert approved.approved is True
    assert approved.session is session
    approved.report("tool.finish", message="done")
    assert emitted[-1].phase == "tool.finish"
    ToolContext(session=session, workspace=workspace).report("tool.finish")


def test_error_content_is_the_shared_json_error_object() -> None:
    assert json.loads(error_content("boom")) == {"error": "boom"}


def test_format_tools_aligns_every_column_for_both_surfaces() -> None:
    registry = ToolRegistry()
    registry.register(_Tool("shell"), source="built-in")
    registry.register(_Tool("alpha"), source="user:alpha.py")

    lines = format_tools(registry)

    assert lines == [
        "shell  built-in       The shell tool",
        "alpha  user:alpha.py  The alpha tool",
    ]
    assert format_tools(ToolRegistry()) == ["No tools registered."]
