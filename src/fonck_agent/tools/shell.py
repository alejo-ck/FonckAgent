import json
import os
import signal
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from fonck_agent.models.base import ToolCall, ToolDefinition
from fonck_agent.policy import TrustedRootPolicy
from fonck_agent.sessions.models import Session
from fonck_agent.sessions.repository import SQLiteSessionRepository

SHELL_TOOL_DEFINITION = ToolDefinition(
    name="shell",
    description=(
        "Run any shell command available to the user, including installed command-line "
        "tools such as git, package managers, compilers, and test runners, to create "
        "files, compile code, run tests, or execute scripts. "
        "Commands beneath configured trusted roots are automatically approved."
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The shell command to execute"},
            "working_directory": {
                "type": "string",
                "description": "Optional working directory; defaults to the session workspace",
            },
        },
        "required": ["command"],
        "additionalProperties": False,
    },
)


class ShellRequestError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ShellRequest:
    command: str
    working_directory: Path


@dataclass(frozen=True, slots=True)
class ShellResult:
    command: str
    working_directory: Path
    status: str
    approval: str
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    timed_out: bool = False
    duration_seconds: float = 0
    error: str | None = None

    def as_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["working_directory"] = str(self.working_directory)
        return payload

    def model_content(self) -> str:
        return json.dumps(self.as_payload(), ensure_ascii=False)


class ShellTool:
    def __init__(
        self,
        policy: TrustedRootPolicy,
        *,
        timeout_seconds: float = 60,
        output_limit_bytes: int = 65_536,
    ) -> None:
        self.policy = policy
        self.timeout_seconds = timeout_seconds
        self.output_limit_bytes = output_limit_bytes

    def create_request(self, call: ToolCall, default_workspace: Path) -> ShellRequest:
        if call.name != SHELL_TOOL_DEFINITION.name:
            raise ShellRequestError(f"Unsupported tool: {call.name}")
        command = call.arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ShellRequestError("Shell command must be a non-empty string")
        raw_directory = call.arguments.get("working_directory")
        if raw_directory is not None and not isinstance(raw_directory, str):
            raise ShellRequestError("working_directory must be a string")
        directory = Path(raw_directory) if raw_directory else default_workspace
        if not directory.is_absolute():
            directory = default_workspace / directory
        return ShellRequest(command=command, working_directory=directory.resolve())

    def execute(self, request: ShellRequest, *, approved: bool | None = None) -> ShellResult:
        decision = self.policy.evaluate(request.working_directory)
        approval = "auto" if decision.auto_approved else "required"
        if not decision.auto_approved and approved is None:
            return _decision_result(request, "approval_required", approval)
        if not decision.auto_approved and approved is False:
            return _decision_result(request, "denied", "denied")
        if not decision.workspace.is_dir():
            return _decision_result(request, "error", approval, error="Working directory is not a directory")
        return self._run(request, approval)

    def _run(self, request: ShellRequest, approval: str) -> ShellResult:
        started = time.monotonic()
        try:
            process = subprocess.Popen(
                request.command,
                shell=True,
                cwd=request.working_directory,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            return _decision_result(request, "error", approval, error=type(exc).__name__)
        timed_out = False
        try:
            stdout, stderr = process.communicate(timeout=self.timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate_process_group(process)
            stdout, stderr = process.communicate()
        stdout_text, stdout_truncated = _bounded_output(stdout, self.output_limit_bytes)
        stderr_text, stderr_truncated = _bounded_output(stderr, self.output_limit_bytes)
        return ShellResult(
            command=request.command,
            working_directory=request.working_directory,
            status="timeout" if timed_out else "completed",
            approval=approval,
            exit_code=process.returncode,
            stdout=stdout_text,
            stderr=stderr_text,
            stdout_truncated=stdout_truncated,
            stderr_truncated=stderr_truncated,
            timed_out=timed_out,
            duration_seconds=time.monotonic() - started,
            error="Command timed out" if timed_out else None,
        )

def _decision_result(
    request: ShellRequest,
    status: str,
    approval: str,
    *,
    error: str | None = None,
) -> ShellResult:
    return ShellResult(
        command=request.command,
        working_directory=request.working_directory,
        status=status,
        approval=approval,
        error=error,
    )


def _bounded_output(output: bytes, limit: int) -> tuple[str, bool]:
    truncated = len(output) > limit
    text = output[:limit].decode("utf-8", errors="replace")
    if truncated:
        text += "\n...[truncated]"
    return text, truncated


def _terminate_process_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()


def record_shell_audit(
    repository: SQLiteSessionRepository,
    session: Session,
    request: ShellRequest,
    result: ShellResult,
) -> None:
    repository.append_event(
        session,
        "shell.result",
        {
            "request": {
                "command": request.command,
                "working_directory": str(request.working_directory),
            },
            "result": result.as_payload(),
        },
    )
