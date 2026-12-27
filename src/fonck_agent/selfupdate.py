import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import fonck_agent
from fonck_agent.config import DEFAULT_SELF_UPDATE_TIMEOUT_SECONDS, default_data_dir

_PACKAGE_NAME = "fonck-agent"
_UPGRADE_COMMAND = ("uv", "tool", "upgrade", _PACKAGE_NAME)
_NOTHING_TO_UPGRADE = "Nothing to upgrade"
_AUTO_UPDATE_ENV_VAR = "FONCK_NO_AUTO_UPDATE"


CommandRunner = Callable[..., subprocess.CompletedProcess[str]]


def _package_dir() -> Path:
    return Path(fonck_agent.__file__ or __file__).resolve().parent


def _is_installed_copy(package_dir: Path | None = None) -> bool:
    """True when the running package is not inside a source checkout."""
    resolved = (package_dir or _package_dir()).resolve()
    return not any((parent / "pyproject.toml").exists() for parent in resolved.parents)


def _site_packages(tool_dir: Path) -> list[Path]:
    return sorted(tool_dir.glob(f"{_PACKAGE_NAME}/lib/python*/site-packages"))


def _installed_version(tool_dir: Path) -> str | None:
    for site_packages in _site_packages(tool_dir):
        for dist_info in site_packages.glob("fonck_agent-*.dist-info"):
            return dist_info.name.removeprefix("fonck_agent-").removesuffix(".dist-info")
    return None


def _tool_dir() -> Path:
    override = os.environ.get("UV_TOOL_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".local" / "share" / "uv" / "tools"


def _auto_update_enabled() -> bool:
    if os.environ.get(_AUTO_UPDATE_ENV_VAR):
        return False
    config_file = default_data_dir() / "config.toml"
    if not config_file.is_file():
        return True
    import tomllib

    try:
        with config_file.open("rb") as stream:
            data = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError):
        return True
    return data.get("auto_update", True) is not False


def maybe_update(
    *,
    runner: CommandRunner = subprocess.run,
    env: dict[str, str] | None = None,
    timeout_seconds: float = DEFAULT_SELF_UPDATE_TIMEOUT_SECONDS,
    package_dir: Path | None = None,
    tool_dir: Path | None = None,
    emit: Any = print,
) -> None:
    """Refresh an installed CLI from its recorded source; never raises."""
    if not _is_installed_copy(package_dir) or not _auto_update_enabled():
        return
    resolved_tool_dir = tool_dir or _tool_dir()
    before = _installed_version(resolved_tool_dir)
    try:
        completed = runner(
            list(_UPGRADE_COMMAND),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=env,
            check=False,
        )
    except FileNotFoundError:
        emit("fonck: update skipped (uv not found on PATH)")
        return
    except subprocess.TimeoutExpired:
        emit(f"fonck: update timed out after {timeout_seconds:g}s; continuing")
        return
    except OSError as exc:
        emit(f"fonck: update skipped ({type(exc).__name__})")
        return
    if completed.returncode != 0:
        detail = _last_line(completed.stderr) or _last_line(completed.stdout) or "unknown error"
        emit(f"fonck: update failed ({detail}); continuing")
        return
    output = f"{completed.stdout or ''}\n{completed.stderr or ''}"
    if _NOTHING_TO_UPGRADE in output:
        return
    after = _installed_version(resolved_tool_dir)
    if after and after != before:
        emit(f"fonck: updated to {after} (applies on next start)")
    else:
        emit("fonck: update applied (applies on next start)")


def _last_line(text: str | None) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1] if lines else ""
