from collections.abc import Callable, Iterator

import typer

from fonck_agent.models.base import ChatMessage
from fonck_agent.orchestrator import (
    AgentOrchestrator,
    OrchestrationError,
    ProgressEvent,
)
from fonck_agent.sessions.models import Session, SessionStatus
from fonck_agent.sessions.repository import (
    SessionNotFoundError,
    SessionStorageError,
    SQLiteSessionRepository,
)
from fonck_agent.skills import SkillError, SkillRegistry
from fonck_agent.tools.shell import ShellRequest
from fonck_agent.ui import (
    ChatPresenter,
    PlainPresenter,
    StatusSnapshot,
    format_progress,
)

InputFunction = Callable[[str], str]
OutputFunction = Callable[[str], None]

HELP_TEXT = """Commands:
  /sessions             List saved sessions
  /resume SESSION_ID    Resume a saved session
  /models select PROVIDER MODEL  Select the active LLM provider and model
  /skills               List available skills
  /skills load NAME     Load a skill into the conversation
  /compact              Compact conversation context now
  /clear                Start a new session (old session stays resumable)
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
        presenter: ChatPresenter | None = None,
        model_label: str | None = None,
        skills: SkillRegistry | None = None,
    ) -> None:
        self.repository = repository
        self.orchestrator = orchestrator
        self.input_fn = input_fn
        self.output = output
        self.presenter = presenter or PlainPresenter(lambda message: self.output(message))
        self.model_label = model_label
        self.skills = skills
        self.session: Session | None = None

    def run(self, session: Session) -> None:
        self._activate(session)
        try:
            while self.session is not None:
                self.presenter.suspend()
                try:
                    text = self.input_fn("fonck> ").strip()
                except (EOFError, KeyboardInterrupt):
                    self.presenter.print("")
                    break
                self.presenter.resume()
                if not text:
                    continue
                if text.startswith("/"):
                    if self._handle_command(text):
                        break
                else:
                    self._run_objective(text)
        finally:
            self._shutdown()

    def _shutdown(self) -> None:
        try:
            if self.session is not None:
                self.repository.save_session(self.session)
        finally:
            self.presenter.close()
            if self.session is not None:
                self.presenter.print(f"Session: {self.session.id}")
                self.presenter.print(f"Resume with: fonck resume {self.session.id}")

    def _activate(self, session: Session) -> None:
        self.session = session
        self.presenter.print(f"Session: {session.id}")
        self.presenter.print(f"Workspace: {session.workspace}")
        if session.objectives and session.status is SessionStatus.ACTIVE:
            self._resume_active()
            return
        self._update_status()

    def _clear(self) -> None:
        assert self.session is not None
        try:
            self.repository.save_session(self.session)
            new_session = self.repository.create_session(self.session.workspace)
        except SessionStorageError as exc:
            self.presenter.print(f"Error: {exc}")
            return
        self._activate(new_session)

    def _compact(self) -> None:
        assert self.session is not None
        try:
            result = self.orchestrator.compact_session(self.session)
        except (OrchestrationError, SessionStorageError) as exc:
            self.presenter.print(f"Error: {exc}")
            return
        if not result.compacted:
            self.presenter.print("Nothing to compact.")
            return
        self.presenter.print(
            f"Context compacted: {result.before_tokens} -> {result.after_tokens} tokens "
            f"({result.replaced_messages} messages summarized)"
        )
        self._update_status()

    def _handle_skills(self, argument: str) -> None:
        if self.skills is None:
            self.presenter.print("Error: Skills are not configured.")
            return
        if not argument:
            self._list_skills()
            return
        action, _, name = argument.partition(" ")
        if action != "load" or not name.strip():
            self.presenter.print("Error: Usage: /skills [load NAME]")
            return
        self._load_skill(name.strip())

    def _list_skills(self) -> None:
        assert self.skills is not None
        skills = self.skills.list_skills()
        if not skills:
            self.presenter.print("No skills found.")
            roots = ", ".join(str(root) for root in self.skills.roots)
            self.presenter.print(f"Searched: {roots}")
            return
        for skill in skills:
            self.presenter.print(f"{skill.name} - {skill.description}")

    def _load_skill(self, name: str) -> None:
        assert self.skills is not None and self.session is not None
        try:
            skill = self.skills.get(name)
        except SkillError as exc:
            self.presenter.print(f"Error: {exc}")
            return
        content = (
            f'Skill "{skill.name}" loaded. Skill directory: {skill.directory}\n'
            f"Follow these instructions:\n\n{skill.body}"
        )
        self.session.messages.append(ChatMessage(role="user", content=content))
        try:
            self.repository.append_event(
                self.session,
                "skill.loaded",
                {"name": skill.name, "path": str(skill.path)},
            )
        except SessionStorageError as exc:
            self.session.messages.pop()
            self.presenter.print(f"Error: {exc}")
            return
        self.presenter.print(f'Skill "{skill.name}" loaded from {skill.directory}')
        self._update_status()

    def _handle_command(self, text: str) -> bool:
        command, _, argument = text.partition(" ")
        if command == "/exit":
            return True
        if command == "/help":
            self.presenter.print(HELP_TEXT)
        elif command == "/sessions":
            self.presenter.print(format_sessions(self.repository.list_sessions()))
        elif command == "/resume" and argument.strip():
            self._resume(argument.strip())
        elif command == "/skills":
            self._handle_skills(argument.strip())
        elif command == "/compact":
            self._handle_compact(argument.strip())
        elif command == "/clear":
            self._handle_clear(argument.strip())
        elif command == "/models":
            self._handle_models(argument.strip())
        else:
            self.presenter.print("Unknown command. Use /help for available commands.")
        return False

    def _handle_compact(self, argument: str) -> None:
        if argument:
            self.presenter.print("Usage: /compact")
            return
        self._compact()

    def _handle_clear(self, argument: str) -> None:
        if argument:
            self.presenter.print("Usage: /clear")
            return
        self._clear()

    def _handle_models(self, argument: str) -> None:
        if not argument.startswith("select "):
            self.presenter.print("Usage: /models select <provider> <model>")
            return
        _, _, model_arg = argument.partition(" ")
        parts = model_arg.strip().split(None, 1)
        if len(parts) != 2:
            self.presenter.print("Usage: /models select <provider> <model>")
            return
        provider, model_name = parts
        self._select_model(provider, model_name)

    def _resume(self, session_id: str) -> None:
        try:
            session = self.repository.get_session(session_id)
        except SessionNotFoundError:
            self.presenter.print(f"Session not found: {session_id}")
            return
        self._activate(session)

    def _resume_active(self) -> None:
        assert self.session is not None
        try:
            self.orchestrator.run(
                self.session,
                approval_handler=self._approve,
                progress_handler=self._on_progress,
            )
        except (OrchestrationError, SessionStorageError) as exc:
            self.presenter.print(f"Error: {exc}")
            return
        self._show_final_response()

    def _run_objective(self, objective: str) -> None:
        assert self.session is not None
        try:
            self.orchestrator.run(
                self.session,
                objective,
                approval_handler=self._approve,
                progress_handler=self._on_progress,
            )
        except (OrchestrationError, SessionStorageError) as exc:
            self.presenter.print(f"Error: {exc}")
            return
        self._show_final_response()

    def _on_progress(self, event: ProgressEvent) -> None:
        self.presenter.print(format_progress(event, model_label=self.model_label))
        self._update_status(iteration=event.iteration, phase=event.phase)

    def _update_status(self, *, iteration: int | None = None, phase: str = "") -> None:
        if self.session is None:
            return
        progress = self.orchestrator.objective_progress(self.session)
        current_iteration = progress.iterations if iteration is None else iteration
        self.presenter.update_status(
            StatusSnapshot(
                session_id=self.session.id,
                model_label=self.model_label or "model",
                iteration=current_iteration,
                max_iterations=self.orchestrator.max_iterations,
                objective_tokens=progress.objective_tokens,
                token_budget=progress.token_budget,
                context_tokens=progress.context_tokens,
                context_limit_tokens=progress.context_limit_tokens,
                session_tokens=self.session.usage.total_tokens,
                phase=phase,
            )
        )

    def _show_final_response(self) -> None:
        assert self.session is not None
        self._update_status()
        if self.session.status is SessionStatus.ACTIVE:
            self.presenter.print("Execution paused pending shell approval.")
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
            self.presenter.print(response)
            usage = self.session.usage
            self.presenter.print(
                f"Tokens: {usage.total_tokens}; cache hits: {usage.cache_hit_tokens}; "
                f"cache misses: {usage.cache_miss_tokens}"
            )

    def _approve(self, request: ShellRequest) -> bool:
        self.presenter.suspend()
        try:
            self.presenter.print(f"Command: {request.command}")
            self.presenter.print(f"Working directory: {request.working_directory}")
            try:
                answer = self.input_fn("Approve? [y/N] ")
            except (EOFError, KeyboardInterrupt):
                return False
            return answer.strip().lower() in {"y", "yes"}
        finally:
            self.presenter.resume()

    def _select_model(self, provider: str, model_name: str) -> None:
        from fonck_agent.config import ConfigurationError

        try:
            from fonck_agent.cli import select_model

            select_model(provider, model_name)
            self.model_label = f"{provider}/{model_name}"
            self.presenter.print(f"Active model set to {provider}/{model_name}")
        except ConfigurationError as exc:
            self.presenter.print(f"Error: {exc}")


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
