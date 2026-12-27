import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from fonck_agent.models.base import ToolCall
from fonck_agent.policy import TrustedRootPolicy
from fonck_agent.sessions.models import Session
from fonck_agent.sessions.repository import SQLiteSessionRepository
from fonck_agent.tools.base import ToolContext
from fonck_agent.tools.shell import (
    ShellRequest,
    ShellTool,
    ShellToolAdapter,
)


def _tool(workspace: Path, **kwargs: float) -> ShellTool:
    return ShellTool(TrustedRootPolicy((workspace,)), **kwargs)


def test_trusted_command_runs_without_individual_approval(workspace: Path) -> None:
    result = _tool(workspace).execute(ShellRequest(command="printf hello", working_directory=workspace))

    assert result.status == "completed"
    assert result.approval == "auto"
    assert result.exit_code == 0
    assert result.stdout == "hello"


def test_nonzero_exit_and_stderr_are_structured(workspace: Path) -> None:
    result = _tool(workspace).execute(
        ShellRequest(command="printf failure >&2; exit 7", working_directory=workspace)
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
        ShellRequest(command="printf forbidden", working_directory=outside), approved=approved
    )

    assert result.status == expected_status


def test_untrusted_command_can_be_explicitly_approved(
    workspace: Path,
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()

    result = _tool(workspace).execute(
        ShellRequest(command="printf approved", working_directory=outside), approved=True
    )

    assert result.status == "completed"
    assert result.approval == "required"
    assert result.stdout == "approved"


def test_timeout_terminates_command(workspace: Path) -> None:
    result = _tool(workspace, timeout_seconds=0.05).execute(
        ShellRequest(command="sleep 2", working_directory=workspace)
    )

    assert result.status == "timeout"
    assert result.timed_out is True
    assert result.duration_seconds < 1


def test_output_is_truncated_and_marked(workspace: Path) -> None:
    code = "print('x' * 100)"
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"

    result = _tool(workspace, output_limit_bytes=16).execute(
        ShellRequest(command=command, working_directory=workspace)
    )

    assert result.stdout_truncated is True
    assert result.stdout.startswith("x" * 16)
    assert result.stdout.endswith("[truncated]")


def test_invalid_working_directory_returns_error(workspace: Path) -> None:
    missing = workspace / "missing"

    result = _tool(workspace).execute(ShellRequest(command="pwd", working_directory=missing))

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


def _context(
    session: Session,
    workspace: Path,
    *,
    approved: bool | None = None,
) -> ToolContext:
    return ToolContext(session=session, workspace=workspace, approved=approved)


def test_adapter_runs_a_trusted_command_without_approval(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    adapter = ShellToolAdapter(_tool(workspace))
    call = ToolCall(id="call-1", name="shell", arguments={"command": "printf ok"})

    outcome = adapter.execute(call, _context(session, workspace))

    payload = json.loads(outcome.content)
    assert payload["status"] == "completed"
    assert payload["stdout"] == "ok"
    assert payload["approval"] == "auto"
    assert outcome.message.startswith("shell finished (exit 0")
    assert outcome.approval is None
    assert [event.kind for event in outcome.events] == ["shell.request", "shell.result"]


def test_adapter_asks_for_approval_before_touching_an_untrusted_directory(
    data_dir: Path,
    workspace: Path,
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    adapter = ShellToolAdapter(_tool(workspace))
    call = ToolCall(
        id="call-1",
        name="shell",
        arguments={"command": "printf no; touch marker", "working_directory": str(outside)},
    )

    outcome = adapter.execute(call, _context(session, workspace))

    assert outcome.needs_approval is True
    assert outcome.approval is not None
    assert outcome.approval.title == "Shell command approval"
    assert outcome.approval.details == (
        ("Command", "printf no; touch marker"),
        ("Working directory", str(outside)),
    )
    assert [event.kind for event in outcome.events] == ["shell.request"]
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize(
    ("approved", "expected_status"),
    [(True, "completed"), (False, "denied")],
)
def test_adapter_honours_the_approval_decision(
    data_dir: Path,
    workspace: Path,
    tmp_path: Path,
    approved: bool,
    expected_status: str,
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    adapter = ShellToolAdapter(_tool(workspace))
    call = ToolCall(
        id="call-1",
        name="shell",
        arguments={"command": "printf decided", "working_directory": str(outside)},
    )

    outcome = adapter.execute(call, _context(session, workspace, approved=approved))

    payload = json.loads(outcome.content)
    assert payload["status"] == expected_status
    assert payload["approval"] == ("required" if approved else "denied")
    assert payload["stdout"] == ("decided" if approved else "")


def test_adapter_rejects_a_malformed_call_as_model_content(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    adapter = ShellToolAdapter(_tool(workspace))
    call = ToolCall(id="call-1", name="shell", arguments={"command": "   "})

    outcome = adapter.execute(call, _context(session, workspace))

    assert json.loads(outcome.content) == {
        "error": "Shell command must be a non-empty string"
    }
    assert outcome.events == ()
    assert outcome.approval is None


def test_adapter_reports_a_missing_working_directory(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    adapter = ShellToolAdapter(_tool(workspace))
    call = ToolCall(
        id="call-1",
        name="shell",
        arguments={"command": "pwd", "working_directory": "missing"},
    )

    outcome = adapter.execute(call, _context(session, workspace))

    assert json.loads(outcome.content)["error"] == "Working directory is not a directory"
    assert outcome.output == ("error: Working directory is not a directory",)
    assert outcome.message == "shell finished (error, 0.00s)"


def test_adapter_reports_a_command_that_prints_nothing(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    adapter = ShellToolAdapter(_tool(workspace))
    call = ToolCall(id="call-1", name="shell", arguments={"command": "true"})

    outcome = adapter.execute(call, _context(session, workspace))

    assert outcome.output == ("(no output)",)


def test_adapter_reports_truncation_and_stderr_in_its_output_rows(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    adapter = ShellToolAdapter(_tool(workspace, output_limit_bytes=32))
    code = "import sys; print('out'); print('warning', file=sys.stderr); print('x' * 200)"
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"
    call = ToolCall(id="call-1", name="shell", arguments={"command": command})

    outcome = adapter.execute(call, _context(session, workspace))

    assert outcome.output[0] == "out"
    assert "… output truncated" in outcome.output
    assert "! warning" in outcome.output


def test_adapter_reports_a_timed_out_command(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    adapter = ShellToolAdapter(_tool(workspace, timeout_seconds=0.05))
    call = ToolCall(id="call-1", name="shell", arguments={"command": "sleep 2"})

    outcome = adapter.execute(call, _context(session, workspace))

    assert outcome.output[0].startswith("timed out after ")
    assert outcome.output[1] == "error: Command timed out"
    assert outcome.message.startswith("shell finished (exit -9, ")


def test_adapter_emits_progress_and_records_the_request_only_once(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    adapter = ShellToolAdapter(_tool(workspace))
    call = ToolCall(id="call-1", name="shell", arguments={"command": "printf first"})
    emitted: list[str] = []

    context = ToolContext(
        session=session,
        workspace=workspace,
        emit=lambda event: emitted.append(event.phase),
    )
    outcome = adapter.execute(call, context)
    for event in outcome.events:
        repository.append_event(session, event.kind, event.payload)
    second = adapter.execute(call, _context(session, workspace))

    assert [event.kind for event in second.events] == ["shell.result"]
    assert emitted == ["tool.start"]
