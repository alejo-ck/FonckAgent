import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from fonck_agent.models.base import ToolCall
from fonck_agent.policy import TrustedRootPolicy
from fonck_agent.sessions.repository import SQLiteSessionRepository
from fonck_agent.tools.shell import (
    ShellRequest,
    ShellTool,
    record_shell_audit,
)


def _tool(workspace: Path, **kwargs: float) -> ShellTool:
    return ShellTool(TrustedRootPolicy((workspace,)), **kwargs)


def test_trusted_command_runs_without_individual_approval(workspace: Path) -> None:
    result = _tool(workspace).execute(ShellRequest("printf hello", workspace))

    assert result.status == "completed"
    assert result.approval == "auto"
    assert result.exit_code == 0
    assert result.stdout == "hello"


def test_nonzero_exit_and_stderr_are_structured(workspace: Path) -> None:
    result = _tool(workspace).execute(
        ShellRequest("printf failure >&2; exit 7", workspace)
    )

    assert result.status == "completed"
    assert result.exit_code == 7
    assert result.stderr == "failure"


@pytest.mark.parametrize(
    ("approved", "expected_status"),
    [(None, "approval_required"), (False, "denied")],
)
def test_untrusted_pending_or_denied_command_never_starts(
    approved: bool | None,
    expected_status: str,
    workspace: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()

    def fail_if_started(*args: object, **kwargs: object) -> None:
        raise AssertionError("process must not start")

    monkeypatch.setattr(subprocess, "Popen", fail_if_started)
    result = _tool(workspace).execute(
        ShellRequest("printf forbidden", outside), approved=approved
    )

    assert result.status == expected_status


def test_untrusted_command_can_be_explicitly_approved(
    workspace: Path,
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()

    result = _tool(workspace).execute(
        ShellRequest("printf approved", outside), approved=True
    )

    assert result.status == "completed"
    assert result.approval == "required"
    assert result.stdout == "approved"


def test_timeout_terminates_command(workspace: Path) -> None:
    result = _tool(workspace, timeout_seconds=0.05).execute(
        ShellRequest("sleep 2", workspace)
    )

    assert result.status == "timeout"
    assert result.timed_out is True
    assert result.duration_seconds < 1


def test_output_is_truncated_and_marked(workspace: Path) -> None:
    code = "print('x' * 100)"
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"

    result = _tool(workspace, output_limit_bytes=16).execute(
        ShellRequest(command, workspace)
    )

    assert result.stdout_truncated is True
    assert result.stdout.startswith("x" * 16)
    assert result.stdout.endswith("[truncated]")


def test_invalid_working_directory_returns_error(workspace: Path) -> None:
    missing = workspace / "missing"

    result = _tool(workspace).execute(ShellRequest("pwd", missing))

    assert result.status == "error"
    assert result.exit_code is None
    assert result.error == "Working directory is not a directory"


def test_shell_request_supports_relative_workspace(workspace: Path) -> None:
    call = ToolCall(
        id="call-1",
        name="shell",
        arguments={"command": "pwd", "working_directory": "src"},
    )

    request = _tool(workspace).create_request(call, workspace)

    assert request.working_directory == (workspace / "src").resolve()


def test_results_are_recorded_in_session_audit(data_dir: Path, workspace: Path) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    tool = _tool(workspace)
    request = ShellRequest("printf audited", workspace)

    result = tool.execute(request)
    record_shell_audit(repository, session, request, result)

    restored = repository.get_session(session.id)
    assert restored.events[-1].kind == "shell.result"
    assert restored.events[-1].payload["result"]["stdout"] == "audited"
    assert restored.events[-1].payload["result"]["approval"] == "auto"
