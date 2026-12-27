"""Load user tools from <data_dir>/tools: one module per file, each calling register(registry)."""

import ast
import importlib.util
import re
import subprocess
import sys
import traceback
from collections.abc import Callable
from pathlib import Path

from fonck_agent.tools.base import Tool, ToolRegistrationError
from fonck_agent.tools.registry import ToolRegistry

_MODULE_PREFIX = "_fonck_user_tool_"
_DEPENDENCIES_NAME = "DEPENDENCIES"
_REQUIREMENT_NAME = re.compile(r"[<>=!~;\[\s@]")
_DEPENDENCIES_HELP = (
    f"{_DEPENDENCIES_NAME} must be a list or tuple of requirement strings, "
    "for example DEPENDENCIES = [\"httpx>=0.27\"]"
)


RequirementInstaller = Callable[[tuple[str, ...]], str | None]


def discover_tools(
    directory: Path,
    registry: ToolRegistry,
    *,
    installer: RequirementInstaller | None = None,
) -> tuple[str, ...]:
    """Register every tool module in ``directory``; return one warning per skipped module."""
    if not directory.is_dir():
        return ()
    install = installer if installer is not None else pip_installer()
    warnings: list[str] = []
    for path in sorted(directory.glob("*.py")):
        if path.name.startswith("_"):
            continue
        warning = _load_module(path, registry, install)
        if warning is not None:
            warnings.append(warning)
    return tuple(warnings)


def pip_installer() -> RequirementInstaller:
    """Install requirements into this interpreter with ``uv pip install``."""

    def install(requirements: tuple[str, ...]) -> str | None:
        print(
            f"Installing user tool dependencies: {' '.join(requirements)}",
            file=sys.stderr,
        )
        command = ["uv", "pip", "install", "--python", sys.executable, *requirements]
        try:
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
        except OSError as exc:
            return f"dependencies could not be installed: {exc}"
        if completed.returncode != 0:
            lines = completed.stderr.strip().splitlines()
            return f"dependencies could not be installed: {lines[-1] if lines else 'uv failed'}"
        return None

    return install


def _load_module(path: Path, registry: ToolRegistry, install: RequirementInstaller) -> str | None:
    module_name = f"{_MODULE_PREFIX}{path.stem}"
    target = _SourceRegistry(registry, source=f"user:{path.name}")
    problem = _install_dependencies(path, install)
    if problem is not None:
        return _warning(path, problem)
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


def _install_dependencies(path: Path, install: RequirementInstaller) -> str | None:
    """Install what the module declares in DEPENDENCIES, or say why it cannot be loaded."""
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        return f"cannot be read: {exc}"
    dependencies, problem = declared_dependencies(source)
    if problem is not None:
        return problem
    missing = missing_requirements(dependencies)
    if not missing:
        return None
    return install(missing)


def declared_dependencies(source: str) -> tuple[tuple[str, ...], str | None]:
    """The module's top-level DEPENDENCIES literal, or why it cannot be used."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return (), None
    for node in tree.body:
        if not _binds_dependencies(node):
            continue
        if isinstance(node, ast.Assign):
            return _dependency_literals(node.value)
        if isinstance(node, ast.AnnAssign) and node.value is not None:
            return _dependency_literals(node.value)
        return (), _DEPENDENCIES_HELP
    return (), None


def _binds_dependencies(node: ast.stmt) -> bool:
    if isinstance(node, ast.Assign):
        return any(
            isinstance(target, ast.Name) and target.id == _DEPENDENCIES_NAME
            for target in node.targets
        )
    if isinstance(node, ast.AnnAssign):
        return isinstance(node.target, ast.Name) and node.target.id == _DEPENDENCIES_NAME
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name == _DEPENDENCIES_NAME
    return False


def _dependency_literals(value: ast.expr) -> tuple[tuple[str, ...], str | None]:
    if not isinstance(value, (ast.List, ast.Tuple)):
        return (), _DEPENDENCIES_HELP
    requirements: list[str] = []
    for element in value.elts:
        if not isinstance(element, ast.Constant) or not isinstance(element.value, str):
            return (), _DEPENDENCIES_HELP
        requirement = element.value.strip()
        if not requirement:
            return (), _DEPENDENCIES_HELP
        requirements.append(requirement)
    return tuple(requirements), None


def missing_requirements(requirements: tuple[str, ...]) -> tuple[str, ...]:
    """The requirements whose module is not importable; unknown names always count."""
    missing: list[str] = []
    for requirement in requirements:
        module = _requirement_module(requirement)
        if module is None or _find_spec(module) is None:
            missing.append(requirement)
    return tuple(missing)


def _requirement_module(requirement: str) -> str | None:
    """The import name a distribution name implies, as far as it can be derived."""
    name = _REQUIREMENT_NAME.split(requirement, maxsplit=1)[0].strip()
    if not name:
        return None
    return name.replace("-", "_").lower()


def _find_spec(module: str) -> object | None:
    try:
        return importlib.util.find_spec(module)
    except (ImportError, ValueError):
        return None


class _SourceRegistry:
    """The registry proxy a user module sees, so its tools carry their source file."""

    def __init__(self, registry: ToolRegistry, *, source: str) -> None:
        self._registry = registry
        self._source = source

    def register(self, tool: Tool, *, source: str | None = None) -> None:
        self._registry.register(tool, source=source or self._source)

    def names(self) -> tuple[str, ...]:
        return self._registry.names()
