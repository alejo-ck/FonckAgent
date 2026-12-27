"""Load user tools from <data_dir>/tools: one module per file, each calling register(registry)."""

import importlib.util
import sys
import traceback
from pathlib import Path

from fonck_agent.tools.base import Tool, ToolRegistrationError
from fonck_agent.tools.registry import ToolRegistry

_MODULE_PREFIX = "_fonck_user_tool_"


def discover_tools(directory: Path, registry: ToolRegistry) -> tuple[str, ...]:
    """Register every tool module in ``directory``; return one warning per skipped module."""
    if not directory.is_dir():
        return ()
    warnings: list[str] = []
    for path in sorted(directory.glob("*.py")):
        if path.name.startswith("_"):
            continue
        warning = _load_module(path, registry)
        if warning is not None:
            warnings.append(warning)
    return tuple(warnings)


def _load_module(path: Path, registry: ToolRegistry) -> str | None:
    module_name = f"{_MODULE_PREFIX}{path.stem}"
    target = _SourceRegistry(registry, source=f"user:{path.name}")
    try:
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            return _warning(path, "cannot be loaded as a Python module")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        register = getattr(module, "register", None)
        if not callable(register):
            return _warning(path, "does not define a register(registry) function")
        register(target)
    except ToolRegistrationError as exc:
        return _warning(path, str(exc))
    except Exception as exc:  # noqa: BLE001 - a broken tool must never stop the CLI from starting
        sys.modules.pop(module_name, None)
        detail = traceback.format_exception_only(type(exc), exc)[-1].strip()
        return _warning(path, detail)
    return None


def _warning(path: Path, reason: str) -> str:
    return f"Skipping user tool {path}: {reason}"


class _SourceRegistry:
    """The registry proxy a user module sees, so its tools carry their source file."""

    def __init__(self, registry: ToolRegistry, *, source: str) -> None:
        self._registry = registry
        self._source = source

    def register(self, tool: Tool, *, source: str | None = None) -> None:
        self._registry.register(tool, source=source or self._source)

    def names(self) -> tuple[str, ...]:
        return self._registry.names()
