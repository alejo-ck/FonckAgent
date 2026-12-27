"""Argument validation against the JSON-schema subset tool definitions declare."""

from typing import Any

from fonck_agent.tools.base import ToolRegistrationError

_TYPE_CHECKS: dict[str, tuple[type, ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "boolean": (bool,),
    "integer": (int,),
    "number": (int, float),
}


def validate_definition(schema: Any) -> None:
    """Raise ``ToolRegistrationError`` when a tool's parameter schema is unusable."""
    if not isinstance(schema, dict):
        raise ToolRegistrationError("Tool parameters must be a JSON schema object")
    if schema.get("type") != "object":
        raise ToolRegistrationError("Tool parameters must declare type 'object'")
    _validate_node(schema, "parameters")


def validate_arguments(
    schema: dict[str, Any],
    arguments: dict[str, Any],
) -> str | None:
    """Return a one-line message for the first problem found, or ``None``."""
    return _validate_value(schema, arguments, "")


def _validate_node(schema: Any, path: str) -> None:
    if not isinstance(schema, dict):
        raise ToolRegistrationError(f"Schema at {path or 'parameters'} must be an object")
    declared = schema.get("type")
    if declared is not None and declared not in _TYPE_CHECKS:
        raise ToolRegistrationError(f"Unsupported schema type {declared!r} at {path}")
    properties = schema.get("properties")
    if properties is not None:
        if not isinstance(properties, dict):
            raise ToolRegistrationError(f"Schema 'properties' at {path} must be an object")
        for name, child in properties.items():
            _validate_node(child, f"{path}.{name}")
    items = schema.get("items")
    if items is not None:
        _validate_node(items, f"{path}[]")
    enum = schema.get("enum")
    if enum is not None and not isinstance(enum, list):
        raise ToolRegistrationError(f"Schema 'enum' at {path} must be a list")
    required = schema.get("required")
    if required is not None and not isinstance(required, list):
        raise ToolRegistrationError(f"Schema 'required' at {path} must be a list")


def _validate_value(schema: Any, value: Any, path: str) -> str | None:
    if not isinstance(schema, dict):
        return None
    declared = schema.get("type")
    if isinstance(declared, str) and not _matches_type(declared, value):
        return f"{_label(path)} must be of type {declared}"
    enum = schema.get("enum")
    if isinstance(enum, list) and value not in enum:
        options = ", ".join(str(option) for option in enum)
        return f"{_label(path)} must be one of: {options}"
    if isinstance(value, str):
        minimum = schema.get("minLength")
        if isinstance(minimum, int) and len(value) < minimum:
            return f"{_label(path)} must be at least {minimum} characters long"
    if isinstance(value, dict):
        return _validate_object(schema, value, path)
    if isinstance(value, list):
        return _validate_items(schema, value, path)
    return None


def _validate_object(schema: dict[str, Any], value: dict[str, Any], path: str) -> str | None:
    properties = schema.get("properties")
    known = properties if isinstance(properties, dict) else {}
    required = schema.get("required")
    for name in required if isinstance(required, list) else []:
        if name not in value:
            return f"Missing required argument: {_join(path, str(name))}"
    if schema.get("additionalProperties") is False:
        extra = sorted(name for name in value if name not in known)
        if extra:
            return f"Unknown argument: {_join(path, extra[0])}"
    for name, child in known.items():
        if name in value:
            problem = _validate_value(child, value[name], _join(path, name))
            if problem is not None:
                return problem
    return None


def _validate_items(schema: dict[str, Any], value: list[Any], path: str) -> str | None:
    items = schema.get("items")
    for index, entry in enumerate(value):
        problem = _validate_value(items, entry, f"{path}[{index}]")
        if problem is not None:
            return problem
    return None


def _matches_type(declared: str, value: Any) -> bool:
    if declared == "boolean":
        return isinstance(value, bool)
    if declared in {"integer", "number"} and isinstance(value, bool):
        return False
    if declared == "integer":
        return isinstance(value, int)
    return isinstance(value, _TYPE_CHECKS[declared])


def _join(path: str, name: str) -> str:
    return f"{path}.{name}" if path else name


def _label(path: str) -> str:
    return path or "arguments"
