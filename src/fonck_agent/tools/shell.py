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
from fonck_agent.tools.base import (
    ApprovalRequest,
    ToolContext,
    ToolEvent,
    ToolOutcome,
    error_content,
)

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
            return self._decision_result(request, "approval_required", approval)
        if not decision.auto_approved and approved is False:
            return self._decision_result(request, "denied", "denied")
        if not decision.workspace.is_dir():
            return self._decision_result(
                request, "error", approval, error="Working directory is not a directory"
            )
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
            return self._decision_result(request, "error", approval, error=type(exc).__name__)
        timed_out = False
        try:
            stdout, stderr = process.communicate(timeout=self.timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            self._terminate_process_group(process)
            stdout, stderr = process.communicate()
        stdout_text, stdout_truncated = self._bounded_output(stdout, self.output_limit_bytes)
        stderr_text, stderr_truncated = self._bounded_output(stderr, self.output_limit_bytes)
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

    @staticmethod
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

    @staticmethod
    def _bounded_output(output: bytes, limit: int) -> tuple[str, bool]:
        truncated = len(output) > limit
        text = output[:limit].decode("utf-8", errors="replace")
        if truncated:
            text += "\n...[truncated]"
        return text, truncated

    @staticmethod
    def _terminate_process_group(process: subprocess.Popen[bytes]) -> None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            process.kill()


class ShellToolAdapter:
    """The shell tool as the SDK sees it: definition plus an executable contract."""

    def __init__(self, shell: ShellTool) -> None:
        self.shell = shell

    @property
    def definition(self) -> ToolDefinition:
        return SHELL_TOOL_DEFINITION

    def execute(self, call: ToolCall, context: ToolContext) -> ToolOutcome:
        try:
            request = self.shell.create_request(call, context.workspace)
        except ShellRequestError as exc:
            return ToolOutcome(
                content=error_content(str(exc)),
                message="shell rejected the request",
            )
        decision = self.shell.policy.evaluate(request.working_directory)
        if not decision.auto_approved and context.approved is None:
            return ToolOutcome(
                content="",
                approval=ApprovalRequest(
                    tool=SHELL_TOOL_DEFINITION.name,
                    title="Shell command approval",
                    details=(
                        ("Command", request.command),
                        ("Working directory", str(request.working_directory)),
                    ),
                ),
                events=self._request_events(call, request, decision.auto_approved, None, context),
            )
        approved = True if decision.auto_approved else context.approved
        events = list(self._request_events(call, request, decision.auto_approved, approved, context))
        context.report(
            "tool.start",
            message=f"running shell: {self._command_preview(request.command)}",
            output=self._command_block(request.command),
        )
        result = self.shell.execute(request, approved=approved)
        events.append(self._result_event(request, result))
        return ToolOutcome(
            content=result.model_content(),
            message=f"shell finished ({self._outcome(result)})",
            output=self._output_lines(result),
            events=tuple(events),
        )

    @staticmethod
    def _outcome(result: ShellResult) -> str:
        status = f"exit {result.exit_code}" if result.exit_code is not None else result.status
        return f"{status}, {result.duration_seconds:.2f}s"

    @staticmethod
    def _command_preview(command: str) -> str:
        """One-line opener for a command, so a heredoc cannot flood the transcript."""
        lines = command.splitlines()
        head = next((line.strip() for line in lines if line.strip()), "")
        if len(lines) < 2:
            return head
        return f"{head} …"

    @staticmethod
    def _command_block(command: str) -> tuple[str, ...]:
        """Rows of the command's collapsible block, empty for a one-line command."""
        lines = command.splitlines()
        if len(lines) < 2:
            return ()
        return tuple(lines)

    @staticmethod
    def _output_lines(result: ShellResult) -> tuple[str, ...]:
        """Collect the console-friendly output lines of a finished shell command."""
        lines: list[str] = []
        if result.timed_out:
            lines.append(f"timed out after {result.duration_seconds:.2f}s")
        if result.error:
            lines.append(f"error: {result.error}")
        lines.extend(ShellToolAdapter._stream_lines(result.stdout, result.stdout_truncated))
        lines.extend(
            ShellToolAdapter._stream_lines(
                result.stderr, result.stderr_truncated, prefix="! "
            )
        )
        if not lines:
            lines.append("(no output)")
        return tuple(lines)

    @staticmethod
    def _stream_lines(
        text: str,
        truncated: bool,
        *,
        prefix: str = "",
    ) -> list[str]:
        lines = [f"{prefix}{line}" if line else line for line in text.splitlines()]
        if not lines:
            return []
        if truncated:
            lines.append(f"{prefix}… output truncated")
        return lines

    @staticmethod
    def _result_event(request: ShellRequest, result: ShellResult) -> ToolEvent:
        """The ``shell.result`` audit record for a finished command."""
        return ToolEvent(
            kind="shell.result",
            payload={
                "request": {
                    "command": request.command,
                    "working_directory": str(request.working_directory),
                },
                "result": result.as_payload(),
            },
        )

    @staticmethod
    def _request_events(
        call: ToolCall,
        request: ShellRequest,
        trusted: bool,
        approved: bool | None,
        context: ToolContext,
    ) -> tuple[ToolEvent, ...]:
        """The ``shell.request`` audit record, written once per tool call."""
        if any(
            event.kind == "shell.request" and event.payload.get("tool_call_id") == call.id
            for event in context.session.events
        ):
            return ()
        return (
            ToolEvent(
                kind="shell.request",
                payload={
                    "tool_call_id": call.id,
                    "command": request.command,
                    "working_directory": str(request.working_directory),
                    "trusted": trusted,
                    "approved": approved,
                },
            ),
        )
