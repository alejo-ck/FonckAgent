import sys
import threading
from collections import deque
from collections.abc import Callable, Iterator

import typer

from fonck_agent import __version__
from fonck_agent.commands import COMMANDS, help_command_lines
from fonck_agent.models.base import ChatMessage
from fonck_agent.orchestrator import (
    ACTIVE_SKILL_HEADER,
    SKILL_UNLOADED_EVENT,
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
from fonck_agent.skills import Skill, SkillError, SkillRegistry
from fonck_agent.terminal import ConsoleAction, InteractiveConsole, TerminalConsole
from fonck_agent.tools.base import ApprovalRequest
from fonck_agent.tools.registry import format_tools
from fonck_agent.ui import (
    ChatPresenter,
    OutputFunction,
    PlainPresenter,
    StatusSnapshot,
    format_progress,
    format_token_split,
    output_box_title,
    progress_detail,
    progress_kind,
)

InputFunction = Callable[[str], str]

SKILL_EXECUTION_PROMPT = (
    'The skill "{name}" is loaded and binding. Begin applying it now: start with whatever '
    "it instructs you to do first, without waiting for further input from the developer. "
    "If the skill needs information from the developer, ask for it as part of carrying out "
    "the skill. Do not restate the skill's instructions back to the developer."
)

_HELP_FOOTER = """Any other input starts a new objective in the current session.

Input keys:
  Up / Down             Browse previous prompts
  Left / Right          Move the cursor
  Tab                   Complete the highlighted command
  Enter                 Complete and run the highlighted command
  Ctrl+I / Ctrl+P       Move the shell block selector up / down
  Ctrl+O                Expand or collapse the selected shell output block
  Ctrl+G or Ctrl+Q      Clear queued prompts while an objective is running
  Ctrl+C / Ctrl+D       Clear the queue while working; exit when idle on an empty prompt
While an objective runs, keep typing and press Enter to queue prompts."""

HELP_TEXT = "\n".join(["Commands:", *help_command_lines(), _HELP_FOOTER])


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
        interactive_console: InteractiveConsole | None = None,
    ) -> None:
        self.repository = repository
        self.orchestrator = orchestrator
        self.input_fn = input_fn
        self.output = output
        self.presenter = presenter or PlainPresenter(lambda message: self.output(message))
        self.model_label = model_label
        self.skills = skills
        self._interactive_console_override = interactive_console
        self._console: InteractiveConsole | None = None
        self._queue: deque[str] = deque()
        self._worker: threading.Thread | None = None
        self._worker_errors: list[str] = []
        self._interactive_exit = False
        self.session: Session | None = None

    def run(self, session: Session) -> None:
        console = self._interactive_console_override or self._auto_interactive_console()
        if console is not None:
            self._run_interactive(session, console)
            return
        try:
            if self._activate(session):
                self._resume_active()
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

    def _auto_interactive_console(self) -> InteractiveConsole | None:
        if self.input_fn is not input:
            return None
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            return None
        return TerminalConsole()

    def _shutdown(self) -> None:
        try:
            if self.session is not None:
                self.repository.save_session(self.session)
        finally:
            self.orchestrator.tools.close()
            self.presenter.close()
            if self.session is not None:
                self.presenter.print(f"Session: {self.session.id}")
                self.presenter.print(f"Resume with: fonck resume {self.session.id}")

    def _activate(self, session: Session) -> bool:
        self.session = session
        self.presenter.print(f"Session: {session.id}")
        self.presenter.print(f"Workspace: {session.workspace}")
        if session.objectives and session.status is SessionStatus.ACTIVE:
            return True
        self._update_status()
        return False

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
        if argument:
            self.presenter.print("Error: Usage: /skills")
            return
        self._list_skills()

    def _handle_tools(self, argument: str) -> None:
        if argument:
            self.presenter.print("Usage: /tools")
            return
        self.presenter.print("\n".join(format_tools(self.orchestrator.tools)))

    def _handle_load_skill(self, argument: str) -> None:
        if argument:
            self.presenter.print("Usage: /load-skill")
            return
        if self.skills is None:
            self.presenter.print("Error: Skills are not configured.")
            return
        skills = self.skills.list_skills()
        if not skills:
            self.presenter.print("No skills found.")
            roots = ", ".join(str(root) for root in self.skills.roots)
            self.presenter.print(f"Searched: {roots}")
            return
        if self._console is not None:
            options = [(skill.name, skill.description) for skill in skills]
            selected = self._console.select("Select a skill to load:", options)
            if selected is None:
                self.presenter.print("Skill selection cancelled.")
                return
            self._load_skill(skills[selected].name)
            return
        for index, skill in enumerate(skills, start=1):
            self.presenter.print_skill(
                skill.name,
                skill.description,
                prefix=f"{index}. ",
            )
        self._prompt_skill_selection(skills)

    def _prompt_skill_selection(self, skills: list[Skill]) -> None:
        prompt = f"Select a skill by number (1-{len(skills)}, or 0 to cancel):"
        while True:
            self.presenter.suspend()
            try:
                selection = self.input_fn(prompt)
            except (EOFError, KeyboardInterrupt):
                self.presenter.print("")
                return
            finally:
                self.presenter.resume()
            if self._resolve_skill_selection(selection, skills):
                return

    def _resolve_skill_selection(self, text: str, skills: list[Skill]) -> bool:
        token = text.strip()
        if token in {"", "0"} or token.lower() == "cancel":
            self.presenter.print("Skill selection cancelled.")
            return True
        try:
            number = int(token)
        except ValueError:
            self.presenter.print(
                f"Error: Enter a skill number from 1 to {len(skills)}, "
                "or 0 to cancel."
            )
            return False
        if number < 1 or number > len(skills):
            available = "1" if len(skills) == 1 else f"1-{len(skills)}"
            self.presenter.print(
                f"Error: Skill number {number} is out of range "
                f"(available: {available})."
            )
            return False
        self._load_skill(skills[number - 1].name)
        return True

    def _list_skills(self) -> None:
        assert self.skills is not None
        skills = self.skills.list_skills()
        if not skills:
            self.presenter.print("No skills found.")
            roots = ", ".join(str(root) for root in self.skills.roots)
            self.presenter.print(f"Searched: {roots}")
            return
        active = (
            self.orchestrator.active_skill(self.session)
            if self.session is not None
            else None
        )
        active_name = active.name if active is not None else None
        for skill in skills:
            label = f"{skill.name} (active)" if skill.name == active_name else skill.name
            self.presenter.print_skill(label, skill.description)

    def _load_skill(self, name: str) -> Skill | None:
        assert self.skills is not None and self.session is not None
        try:
            skill = self.skills.get(name)
        except SkillError as exc:
            self.presenter.print(f"Error: {exc}")
            return None
        content = (
            f'Skill "{skill.name}" loaded. Skill directory: {skill.directory}\n'
            "These instructions are now active and binding for the remainder of this session.\n"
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
            return None
        self.presenter.print(f'Skill "{skill.name}" loaded from {skill.directory}')
        self.presenter.print(
            f"{ACTIVE_SKILL_HEADER} {skill.name} "
            "(binding until another skill is loaded or /unload-skill)"
        )
        self._update_status()
        self._start_skill_execution(skill)
        return skill

    def _handle_unload_skill(self, argument: str) -> None:
        assert self.session is not None
        if argument:
            self.presenter.print("Usage: /unload-skill")
            return
        skill = self.orchestrator.active_skill(self.session)
        if skill is None:
            self.presenter.print("No active skill to unload.")
            return
        try:
            self.repository.append_event(
                self.session,
                SKILL_UNLOADED_EVENT,
                {"name": skill.name, "path": str(skill.path)},
            )
        except SessionStorageError as exc:
            self.presenter.print(f"Error: {exc}")
            return
        self.presenter.print(
            f'Skill "{skill.name}" is no longer binding. '
            "Use /skills to see the current state."
        )
        self._update_status()

    def _start_skill_execution(self, skill: Skill) -> None:
        objective = SKILL_EXECUTION_PROMPT.format(name=skill.name)
        if self._console is not None:
            self._start_interactive_worker(objective)
            return
        self._run_objective(objective)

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
        elif command == "/load-skill":
            self._handle_load_skill(argument.strip())
        elif command == "/unload-skill":
            self._handle_unload_skill(argument.strip())
        elif command == "/tools":
            self._handle_tools(argument.strip())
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
        needs_resume = self._activate(session)
        if needs_resume:
            if self._console is not None:
                self._start_interactive_worker(None)
            else:
                self._resume_active()

    def _run_interactive(self, session: Session, console: InteractiveConsole) -> None:
        previous_presenter = self.presenter
        self._console = console
        self.presenter = console
        self._interactive_exit = False
        self._queue.clear()
        self._worker = None
        self._worker_errors = []
        console.set_commands(COMMANDS)
        console.start()
        try:
            if self._activate(session):
                self._start_interactive_worker(None)
            while not self._interactive_exit:
                self._pump_console(console)
        finally:
            self._close_interactive(console)
            self.presenter = previous_presenter

    def _pump_console(self, console: InteractiveConsole) -> None:
        """Handle the keys the console collected and start the next queued prompt."""
        for action in console.poll(0.05):
            self._handle_console_action(action)
            if self._interactive_exit:
                return
        if self._worker is not None and not self._worker.is_alive():
            self._finish_interactive_worker()
        if self._worker is None and self._queue and not self._interactive_exit:
            next_text = self._queue.popleft()
            console.set_queued(len(self._queue))
            self._handle_interactive_input(next_text)

    def _close_interactive(self, console: InteractiveConsole) -> None:
        if self._worker is not None and self._worker.is_alive():
            console.close()
            self._worker.join()
            self._worker = None
        self._queue.clear()
        console.set_queued(0)
        self._console = None
        self._shutdown()

    def _handle_console_action(self, action: ConsoleAction) -> None:
        if action.kind == "exit":
            self._interactive_exit = True
            return
        if action.kind == "clear_queue":
            self._clear_queued()
            return
        text = action.text.strip()
        if not text:
            return
        if self._worker is not None:
            self._queue.append(text)
            assert self._console is not None
            self._console.set_queued(len(self._queue))
            self._console.print(f"Queued ({len(self._queue)}): {text}")
            return
        self._handle_interactive_input(text)

    def _clear_queued(self) -> None:
        assert self._console is not None
        count = len(self._queue)
        self._queue.clear()
        self._console.set_queued(0)
        if count:
            self._console.print(f"Cleared {count} queued prompt(s).")
        else:
            self._console.print("No queued prompts to cancel.")

    def _handle_interactive_input(self, text: str) -> None:
        if text.startswith("/"):
            if self._handle_command(text):
                self._queue.clear()
                if self._console is not None:
                    self._console.set_queued(0)
                self._interactive_exit = True
            return
        self._start_interactive_worker(text)

    def _start_interactive_worker(self, objective: str | None) -> None:
        assert self.session is not None
        assert self._console is not None
        session = self.session
        errors: list[str] = []

        def run() -> None:
            try:
                self.orchestrator.run(
                    session,
                    objective,
                    approval_handler=self._approve,
                    progress_handler=self._on_progress,
                )
            except (OrchestrationError, SessionStorageError) as exc:
                errors.append(str(exc))

        worker = threading.Thread(target=run, name="fonck-objective", daemon=True)
        self._worker = worker
        self._worker_errors = errors
        self._console.set_busy(True)
        worker.start()

    def _finish_interactive_worker(self) -> None:
        worker = self._worker
        if worker is None:
            return
        worker.join()
        self._worker = None
        assert self._console is not None
        self._console.set_busy(False)
        errors = self._worker_errors
        self._worker_errors = []
        if errors:
            # a failed objective must not leave its last step on the hint line
            self._update_status()
            self._console.print(f"Error: {errors[0]}")
            return
        self._show_final_response()

    def _resume_active(self) -> None:
        assert self.session is not None
        try:
            self.orchestrator.run(
                self.session,
                approval_handler=self._approve,
                progress_handler=self._on_progress,
            )
        except (OrchestrationError, SessionStorageError) as exc:
            self._update_status()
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
            self._update_status()
            self.presenter.print(f"Error: {exc}")
            return
        self._show_final_response()

    def _on_progress(self, event: ProgressEvent) -> None:
        self.presenter.print_styled(
            format_progress(event, model_label=self.model_label),
            kind=progress_kind(event),
        )
        if event.output:
            self.presenter.print_output(output_box_title(event), event.output)
        self._update_status(
            iteration=event.iteration,
            phase=event.phase,
            step=progress_detail(event, model_label=self.model_label),
        )

    def _update_status(
        self,
        *,
        iteration: int | None = None,
        phase: str = "",
        step: str = "",
    ) -> None:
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
                context_tokens=progress.context_tokens,
                context_limit_tokens=progress.context_limit_tokens,
                session_usage=self.session.usage,
                version=__version__,
                phase=phase,
                step=step,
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
            self.presenter.print_final(response)
            usage = self.session.usage
            self.presenter.print(
                f"Tokens: {usage.total_tokens}; {format_token_split(usage)}"
            )

    def _approve(self, request: ApprovalRequest) -> bool:
        if self._console is not None:
            return self._console.approve(request)
        self.presenter.suspend()
        try:
            self.presenter.print(request.title)
            for label, value in request.details:
                self.presenter.print(f"{label}: {value}")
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
