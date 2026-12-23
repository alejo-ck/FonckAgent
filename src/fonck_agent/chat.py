from collections.abc import Callable, Iterator

import typer

from fonck_agent.orchestrator import AgentOrchestrator, OrchestrationError
from fonck_agent.sessions.models import Session, SessionStatus
from fonck_agent.sessions.repository import (
    SessionNotFoundError,
    SessionStorageError,
    SQLiteSessionRepository,
)
from fonck_agent.tools.shell import ShellRequest

InputFunction = Callable[[str], str]
OutputFunction = Callable[[str], None]

HELP_TEXT = """Commands:
  /sessions             List saved sessions
  /resume SESSION_ID    Resume a saved session
  /models select PROVIDER MODEL  Select the active LLM provider and model
  /help                 Show this help
  /exit                 Save and exit
Any other input starts a new objective in the current session."""


class ChatInterface:
    def __init__(
        self,
        *,
        repository: SQLiteSessionRepository,
        orchestrator: AgentOrchestrator,
        input_fn: InputFunction = input,
        output: OutputFunction = typer.echo,
    ) -> None:
        self.repository = repository
        self.orchestrator = orchestrator
        self.input_fn = input_fn
        self.output = output
        self.session: Session | None = None

    def run(self, session: Session) -> None:
        self._activate(session)
        while self.session is not None:
            try:
                text = self.input_fn("fonck> ").strip()
            except (EOFError, KeyboardInterrupt):
                self.output("")
                break
            if not text:
                continue
            if text.startswith("/"):
                if self._handle_command(text):
                    break
            else:
                self._run_objective(text)
        if self.session is not None:
            self.repository.save_session(self.session)

    def _activate(self, session: Session) -> None:
        self.session = session
        self.output(f"Session: {session.id}")
        self.output(f"Workspace: {session.workspace}")
        if session.objectives and session.status is SessionStatus.ACTIVE:
            self._resume_active()

    def _handle_command(self, text: str) -> bool:
        command, _, argument = text.partition(" ")
        if command == "/exit":
            return True
        if command == "/help":
            self.output(HELP_TEXT)
        elif command == "/sessions":
            self.output(format_sessions(self.repository.list_sessions()))
        elif command == "/resume" and argument.strip():
            self._resume(argument.strip())
        elif command == "/models" and argument.strip().startswith("select "):
            _, _, model_arg = argument.partition(" ")
            parts = model_arg.strip().split(None, 1)
            if len(parts) != 2:
                self.output("Usage: /models select <provider> <model>")
            else:
                provider, model_name = parts
                self._select_model(provider, model_name)
        else:
            self.output("Unknown command. Use /help for available commands.")
        return False

    def _resume(self, session_id: str) -> None:
        try:
            session = self.repository.get_session(session_id)
        except SessionNotFoundError:
            self.output(f"Session not found: {session_id}")
            return
        self._activate(session)

    def _resume_active(self) -> None:
        assert self.session is not None
        try:
            self.orchestrator.run(self.session, approval_handler=self._approve)
        except (OrchestrationError, SessionStorageError) as exc:
            self.output(f"Error: {exc}")
            return
        self._show_final_response()

    def _run_objective(self, objective: str) -> None:
        assert self.session is not None
        try:
            self.orchestrator.run(
                self.session,
                objective,
                approval_handler=self._approve,
            )
        except (OrchestrationError, SessionStorageError) as exc:
            self.output(f"Error: {exc}")
            return
        self._show_final_response()

    def _show_final_response(self) -> None:
        assert self.session is not None
        if self.session.status is SessionStatus.ACTIVE:
            self.output("Execution paused pending shell approval.")
            return
        if self.session.status is SessionStatus.COMPLETED:
            response = next(
                (
                    message.content
                    for message in reversed(self.session.messages)
                    if message.role == "assistant" and message.content
                ),
                "",
            )
            self.output(response)
            usage = self.session.usage
            self.output(
                f"Tokens: {usage.total_tokens}; cache hits: {usage.cache_hit_tokens}; "
                f"cache misses: {usage.cache_miss_tokens}"
            )

    def _approve(self, request: ShellRequest) -> bool:
        self.output(f"Command: {request.command}")
        self.output(f"Working directory: {request.working_directory}")
        try:
            answer = self.input_fn("Approve? [y/N] ")
        except (EOFError, KeyboardInterrupt):
            return False
        return answer.strip().lower() in {"y", "yes"}

    def _select_model(self, provider: str, model_name: str) -> None:
        from fonck_agent.config import ConfigurationError

        try:
            from fonck_agent.cli import select_model

            select_model(provider, model_name)
            self.output(f"Active model set to {provider}/{model_name}")
        except ConfigurationError as exc:
            self.output(f"Error: {exc}")


def format_sessions(sessions: list[Session]) -> str:
    if not sessions:
        return "No saved sessions."
    return "\n".join(
        f"{session.id}  {session.status.value}  {session.updated_at}  {session.workspace}"
        for session in sessions
    )


def scripted_input(values: Iterator[str]) -> InputFunction:
    def read(prompt: str) -> str:
        try:
            return next(values)
        except StopIteration as exc:
            raise EOFError from exc

    return read
