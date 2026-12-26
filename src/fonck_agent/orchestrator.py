from collections.abc import Callable
from dataclasses import asdict, dataclass

from fonck_agent.compaction import (
    CompactionError,
    CompactionResult,
    compact,
    estimate_context_tokens,
    needs_compaction,
)
from fonck_agent.config import (
    DEFAULT_AUTO_COMPACTION,
    DEFAULT_COMPACTION_KEEP_RECENT_MESSAGES,
    DEFAULT_COMPACTION_THRESHOLD_PERCENT,
    DEFAULT_CONTEXT_LIMIT_TOKENS,
    DEFAULT_LOOP_REPETITION_LIMIT,
    DEFAULT_MAX_ITERATIONS,
)
from fonck_agent.loop_guard import (
    ActionFingerprint,
    LoopDetection,
    find_repetitive_loop,
    payload_action_fingerprint,
)
from fonck_agent.models.base import (
    ChatMessage,
    ModelAdapter,
    ModelError,
    ModelResponse,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)
from fonck_agent.sessions.models import Session, SessionStatus
from fonck_agent.sessions.repository import SQLiteSessionRepository
from fonck_agent.skills import Skill, SkillError, SkillRegistry
from fonck_agent.tools.shell import (
    SHELL_TOOL_DEFINITION,
    ShellRequest,
    ShellRequestError,
    ShellResult,
    ShellTool,
    record_shell_audit,
)
from fonck_agent.tools.skills import SKILL_TOOL_DEFINITION, SkillTool

SYSTEM_PROMPT = (
    "You are FonckAgent, a general-purpose coding and task assistant. "
    "Use the shell tool when local actions are needed, inspect results, and provide a concise final answer. "
    "A skill loaded in a session is binding: once a skill is loaded, follow its instructions "
    "for every objective in that session."
)
ACTIVE_SKILL_EVENT = "skill.loaded"
ACTIVE_SKILL_HEADER = "Active skill:"
ACTIVE_SKILL_BLOCK = (
    ACTIVE_SKILL_HEADER + " {name}\n"
    "Skill directory: {directory}\n"
    "The developer loaded this skill for the remainder of this session. Its instructions are\n"
    "binding: follow them for every objective, starting with the current one. Do not ask the\n"
    "developer to restate them.\n"
    "\n"
    "{body}"
)
ApprovalHandler = Callable[[ShellRequest], bool]


@dataclass(frozen=True, slots=True)
class ProgressEvent:
    phase: str
    iteration: int
    max_iterations: int
    message: str = ""
    output: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ObjectiveProgress:
    iterations: int
    context_tokens: int
    context_limit_tokens: int


ProgressHandler = Callable[[ProgressEvent], None]


class OrchestrationError(RuntimeError):
    pass


class AgentOrchestrator:
    def __init__(
        self,
        *,
        model: ModelAdapter,
        repository: SQLiteSessionRepository,
        shell: ShellTool,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        loop_repetition_limit: int = DEFAULT_LOOP_REPETITION_LIMIT,
        context_limit_tokens: int = DEFAULT_CONTEXT_LIMIT_TOKENS,
        auto_compaction: bool = DEFAULT_AUTO_COMPACTION,
        compaction_threshold_percent: int = DEFAULT_COMPACTION_THRESHOLD_PERCENT,
        compaction_keep_recent_messages: int = DEFAULT_COMPACTION_KEEP_RECENT_MESSAGES,
        skills: SkillRegistry | None = None,
    ) -> None:
        self.model = model
        self.repository = repository
        self.shell = shell
        self.max_iterations = max_iterations
        self.loop_repetition_limit = loop_repetition_limit
        self.context_limit_tokens = context_limit_tokens
        self.auto_compaction = auto_compaction
        self.compaction_threshold_percent = compaction_threshold_percent
        self.compaction_keep_recent_messages = compaction_keep_recent_messages
        self.skills = skills
        self.skill_tool = SkillTool(skills) if skills is not None else None
        self._skill_cache: dict[str, Skill | None] = {}

    def run(
        self,
        session: Session,
        objective: str | None = None,
        *,
        approval_handler: ApprovalHandler | None = None,
        progress_handler: ProgressHandler | None = None,
    ) -> Session:
        try:
            return self._run(session, objective, approval_handler, progress_handler)
        except OrchestrationError:
            raise
        except (ModelError, ShellRequestError) as exc:
            self._fail(session, str(exc))
            raise OrchestrationError(str(exc)) from exc

    def _run(
        self,
        session: Session,
        objective: str | None,
        approval_handler: ApprovalHandler | None,
        progress_handler: ProgressHandler | None,
    ) -> Session:
        if objective is not None:
            self._start_objective(session, objective)
        if session.status in (SessionStatus.COMPLETED, SessionStatus.FAILED):
            return session
        while True:
            if session.next_action == "model":
                response = self._generate(session, progress_handler)
                if not response.tool_calls:
                    return session
                continue
            if session.next_action.startswith(("tool:", "approval:")):
                if not self._advance_tool(session, approval_handler, progress_handler):
                    return session
                continue
            raise OrchestrationError(f"Unknown orchestration state: {session.next_action}")

    def objective_progress(self, session: Session) -> ObjectiveProgress:
        return ObjectiveProgress(
            iterations=objective_iterations(session),
            context_tokens=estimate_context_tokens(session),
            context_limit_tokens=self.context_limit_tokens,
        )

    def compact_session(self, session: Session) -> CompactionResult:
        if session.next_action not in {"model", "completed"}:
            raise OrchestrationError(
                "Cannot compact while an objective is pending; "
                "approve or finish pending tools first"
            )
        try:
            result = compact(session, self.model, self.compaction_keep_recent_messages)
        except CompactionError as exc:
            raise OrchestrationError(f"Context compaction failed: {exc}") from exc
        if result.compacted:
            session.usage = _add_usage(session.usage, result.usage)
            self.repository.append_event(
                session,
                "context.compacted",
                _compaction_payload(result),
            )
        else:
            self.repository.save_session(session)
        return result

    def _start_objective(self, session: Session, objective: str) -> None:
        if not objective.strip():
            raise OrchestrationError("Objective must not be empty")
        if session.status is SessionStatus.ACTIVE and not session.next_action.startswith(
            ("model", "completed")
        ):
            raise OrchestrationError("Cannot start a new objective while another is pending")
        self._sync_system_prompt(session)
        session.status = SessionStatus.ACTIVE
        session.next_action = "model"
        session.objectives.append(objective)
        session.messages.append(ChatMessage(role="user", content=objective))
        self.repository.append_event(session, "objective", {"content": objective})

    def _generate(
        self,
        session: Session,
        progress_handler: ProgressHandler | None,
    ) -> ModelResponse:
        iterations = objective_iterations(session)
        if iterations >= self.max_iterations:
            self._fail(session, "Maximum model iterations exceeded")
            raise OrchestrationError("Maximum model iterations exceeded")
        iteration = iterations + 1
        self._sync_system_prompt(session)
        self._maybe_compact(session, iteration, progress_handler)
        self._emit(
            session,
            progress_handler,
            "model.request",
            iteration=iteration,
            message="requesting model response",
        )
        response = self.model.generate(session.messages, self._tool_definitions())
        session.usage = _add_usage(session.usage, response.usage)
        session.messages.append(
            ChatMessage(
                role="assistant",
                content=response.content,
                tool_calls=response.tool_calls,
            )
        )
        session.next_action = (
            f"tool:{response.tool_calls[0].id}" if response.tool_calls else "completed"
        )
        if not response.tool_calls:
            session.status = SessionStatus.COMPLETED
        self.repository.append_event(
            session,
            "model.response",
            {
                "content": response.content,
                "tool_calls": [asdict(call) for call in response.tool_calls],
                "usage": asdict(response.usage),
            },
        )
        if not response.tool_calls:
            self.repository.append_event(
                session, "final_response", {"content": response.content}
            )
        self._emit(
            session,
            progress_handler,
            "model.response",
            iteration=iteration,
            message=f"model response received ({response.usage.total_tokens} tokens)",
        )
        if response.tool_calls:
            detection = self._repetitive_loop(session)
            if detection is not None:
                self.repository.append_event(
                    session, "loop.detected", detection.payload()
                )
                self._fail(session, detection.message)
                raise OrchestrationError(detection.message)
        return response

    def _maybe_compact(
        self,
        session: Session,
        iteration: int,
        progress_handler: ProgressHandler | None,
    ) -> None:
        if not self.auto_compaction or session.next_action != "model":
            return
        if not needs_compaction(
            session,
            self.compaction_threshold_percent,
            self.context_limit_tokens,
        ):
            return
        self._emit(session, progress_handler, "compaction.start", iteration=iteration)
        try:
            result = compact(session, self.model, self.compaction_keep_recent_messages)
        except CompactionError as exc:
            message = f"Context compaction failed: {exc}"
            self._fail(session, message)
            raise OrchestrationError(message) from exc
        if result.compacted:
            session.usage = _add_usage(session.usage, result.usage)
            self.repository.append_event(
                session,
                "context.compacted",
                _compaction_payload(result),
            )
            message = (
                f"context compacted ({result.replaced_messages} messages summarized)"
            )
        else:
            self.repository.save_session(session)
            message = "nothing to compact"
        self._emit(
            session,
            progress_handler,
            "compaction.finish",
            iteration=iteration,
            message=message,
        )

    def _advance_tool(
        self,
        session: Session,
        approval_handler: ApprovalHandler | None,
        progress_handler: ProgressHandler | None,
    ) -> bool:
        call = _next_pending_tool(session)
        if call is None:
            session.next_action = "model"
            self.repository.save_session(session)
            return True
        if call.name == SHELL_TOOL_DEFINITION.name:
            return self._advance_shell_tool(session, call, approval_handler, progress_handler)
        if call.name == SKILL_TOOL_DEFINITION.name and self.skill_tool is not None:
            return self._advance_skill_tool(session, call, progress_handler)
        message = f"Unsupported tool: {call.name}"
        self._fail(session, message)
        raise OrchestrationError(message)

    def _advance_shell_tool(
        self,
        session: Session,
        call: ToolCall,
        approval_handler: ApprovalHandler | None,
        progress_handler: ProgressHandler | None,
    ) -> bool:
        request = self.shell.create_request(call, session.workspace)
        decision = self.shell.policy.evaluate(request.working_directory)
        approved = True if decision.auto_approved else None
        if not decision.auto_approved and approval_handler is not None:
            approved = approval_handler(request)
        self._persist_request_once(session, call, request, decision.auto_approved, approved)
        if approved is None:
            session.next_action = f"approval:{call.id}"
            self.repository.save_session(session)
            return False
        session.next_action = f"tool:{call.id}"
        self.repository.save_session(session)
        self._emit(
            session,
            progress_handler,
            "tool.start",
            message=f"running shell: {_command_preview(request.command)}",
            output=_command_block(request.command),
        )
        result = self.shell.execute(request, approved=approved)
        session.messages.append(
            ChatMessage(
                role="tool",
                content=result.model_content(),
                tool_call_id=call.id,
            )
        )
        next_call = _next_pending_tool(session)
        session.next_action = f"tool:{next_call.id}" if next_call else "model"
        record_shell_audit(self.repository, session, request, result)
        self._emit(
            session,
            progress_handler,
            "tool.finish",
            message=f"shell finished ({_shell_outcome(result)})",
            output=_shell_output_lines(result),
        )
        return True

    def _advance_skill_tool(
        self,
        session: Session,
        call: ToolCall,
        progress_handler: ProgressHandler | None,
    ) -> bool:
        assert self.skill_tool is not None
        skill_name = str(call.arguments.get("name", "")).strip()
        self._emit(
            session,
            progress_handler,
            "tool.start",
            message=f"loading skill: {skill_name}",
        )
        content, skill = self.skill_tool.handle(call.arguments)
        session.messages.append(
            ChatMessage(role="tool", content=content, tool_call_id=call.id)
        )
        next_call = _next_pending_tool(session)
        session.next_action = f"tool:{next_call.id}" if next_call else "model"
        if skill is not None:
            self.repository.append_event(
                session,
                "skill.loaded",
                {
                    "name": skill.name,
                    "path": str(skill.path),
                    "tool_call_id": call.id,
                },
            )
        else:
            self.repository.save_session(session)
        message = (
            f"skill loaded: {skill.name}" if skill is not None else "skill load failed"
        )
        self._emit(session, progress_handler, "tool.finish", message=message)
        return True

    def active_skill(self, session: Session) -> Skill | None:
        if self.skills is None:
            return None
        for event in reversed(session.events):
            if event.kind != ACTIVE_SKILL_EVENT:
                continue
            name = event.payload.get("name")
            if not isinstance(name, str) or not name.strip():
                return None
            return self._resolve_skill(name)
        return None

    def _resolve_skill(self, name: str) -> Skill | None:
        assert self.skills is not None
        if name in self._skill_cache:
            return self._skill_cache[name]
        try:
            skill: Skill | None = self.skills.get(name)
        except SkillError:
            skill = None
        self._skill_cache[name] = skill
        return skill

    def _sync_system_prompt(self, session: Session) -> None:
        desired = self._system_prompt(session)
        for index, message in enumerate(session.messages):
            if message.role != "system":
                continue
            if message.content != desired:
                session.messages[index] = ChatMessage(role="system", content=desired)
            return
        session.messages.insert(0, ChatMessage(role="system", content=desired))

    def _system_prompt(self, session: Session | None = None) -> str:
        prompt = self._skill_listing_prompt()
        skill = self.active_skill(session) if session is not None else None
        if skill is None:
            return prompt
        block = ACTIVE_SKILL_BLOCK.format(
            name=skill.name,
            directory=skill.directory,
            body=skill.body.strip(),
        )
        return f"{prompt}\n\n{block}"

    def _skill_listing_prompt(self) -> str:
        if self.skills is None:
            return SYSTEM_PROMPT
        skills = self.skills.list_skills()
        if not skills:
            return SYSTEM_PROMPT
        lines = ["", "", "Available skills:"]
        lines.extend(f"- {skill.name} - {skill.description}" for skill in skills)
        lines.append(
            "When a skill applies to the current objective, call the load_skill tool "
            "with its name before following the skill instructions."
        )
        return SYSTEM_PROMPT + "\n".join(lines)

    def _tool_definitions(self) -> tuple[ToolDefinition, ...]:
        if self.skill_tool is None:
            return (SHELL_TOOL_DEFINITION,)
        return (SHELL_TOOL_DEFINITION, SKILL_TOOL_DEFINITION)

    def _persist_request_once(
        self,
        session: Session,
        call: ToolCall,
        request: ShellRequest,
        trusted: bool,
        approved: bool | None,
    ) -> None:
        if any(
            event.kind == "shell.request" and event.payload.get("tool_call_id") == call.id
            for event in session.events
        ):
            return
        session.next_action = f"approval:{call.id}"
        self.repository.append_event(
            session,
            "shell.request",
            {
                "tool_call_id": call.id,
                "command": request.command,
                "working_directory": str(request.working_directory),
                "trusted": trusted,
                "approved": approved,
            },
        )

    def _emit(
        self,
        session: Session,
        progress_handler: ProgressHandler | None,
        phase: str,
        *,
        iteration: int | None = None,
        message: str = "",
        output: tuple[str, ...] = (),
    ) -> None:
        if progress_handler is None:
            return
        completed = objective_iterations(session)
        progress_handler(
            ProgressEvent(
                phase=phase,
                iteration=iteration if iteration is not None else max(completed, 1),
                max_iterations=self.max_iterations,
                message=message,
                output=output,
            )
        )

    def _repetitive_loop(self, session: Session) -> LoopDetection | None:
        objective_sequence = _objective_sequence(session)
        actions: list[ActionFingerprint] = []
        for event in session.events:
            if event.kind != "model.response" or (event.sequence or 0) <= objective_sequence:
                continue
            action = payload_action_fingerprint(event.payload.get("tool_calls"))
            if action is not None:
                actions.append(action)
        return find_repetitive_loop(
            actions,
            repetition_limit=self.loop_repetition_limit,
        )

    def _fail(self, session: Session, message: str) -> None:
        session.status = SessionStatus.FAILED
        session.next_action = "failed"
        self.repository.append_event(session, "error", {"message": message})


def objective_iterations(session: Session) -> int:
    sequence = _objective_sequence(session)
    return sum(
        event.kind == "model.response" and (event.sequence or 0) > sequence
        for event in session.events
    )


def _objective_sequence(session: Session) -> int:
    for event in reversed(session.events):
        if event.kind == "objective":
            return event.sequence or 0
    return 0


def _next_pending_tool(session: Session) -> ToolCall | None:
    answered = {
        message.tool_call_id for message in session.messages if message.role == "tool"
    }
    for message in reversed(session.messages):
        if message.role == "assistant" and message.tool_calls:
            return next((call for call in message.tool_calls if call.id not in answered), None)
    return None


def _compaction_payload(result: CompactionResult) -> dict[str, object]:
    return {
        "summary": result.summary,
        "replaced_messages": result.replaced_messages,
        "before_tokens": result.before_tokens,
        "after_tokens": result.after_tokens,
        "usage": asdict(result.usage),
    }


def _shell_outcome(result: ShellResult) -> str:
    status = f"exit {result.exit_code}" if result.exit_code is not None else result.status
    return f"{status}, {result.duration_seconds:.2f}s"


def _command_preview(command: str) -> str:
    """One-line opener for a command, so a heredoc cannot flood the transcript.

    The whole command rides along as the progress event output, which the
    console writes as a collapsible block; the transcript row only needs the
    first line to say what is running.
    """
    lines = command.splitlines()
    head = next((line.strip() for line in lines if line.strip()), "")
    if len(lines) < 2:
        return head
    return f"{head} …"


def _command_block(command: str) -> tuple[str, ...]:
    """Rows of the command's collapsible block, empty for a one-line command.

    A command that fits in one row is already described by its progress row, so
    it gets no block. A command that spans lines — a heredoc, chained steps —
    is written as one collapsed header instead of flooding the transcript, and
    the whole command is the body ``Ctrl+O`` opens.
    """
    lines = command.splitlines()
    if len(lines) < 2:
        return ()
    return tuple(lines)


def _shell_output_lines(result: ShellResult) -> tuple[str, ...]:
    """Collect the console-friendly output lines of a finished shell command."""
    lines: list[str] = []
    if result.timed_out:
        lines.append(f"timed out after {result.duration_seconds:.2f}s")
    if result.error:
        lines.append(f"error: {result.error}")
    lines.extend(_output_stream_lines(result.stdout, result.stdout_truncated))
    lines.extend(_output_stream_lines(result.stderr, result.stderr_truncated, prefix="! "))
    if not lines:
        lines.append("(no output)")
    return tuple(lines)


def _output_stream_lines(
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


def _add_usage(current: TokenUsage, new: TokenUsage) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=current.prompt_tokens + new.prompt_tokens,
        completion_tokens=current.completion_tokens + new.completion_tokens,
        total_tokens=current.total_tokens + new.total_tokens,
        cache_hit_tokens=current.cache_hit_tokens + new.cache_hit_tokens,
        cache_miss_tokens=current.cache_miss_tokens + new.cache_miss_tokens,
    )
