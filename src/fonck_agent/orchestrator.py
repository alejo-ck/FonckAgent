from collections.abc import Callable

from pydantic import BaseModel, ConfigDict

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
)
from fonck_agent.sessions.models import Session, SessionStatus
from fonck_agent.sessions.repository import SQLiteSessionRepository
from fonck_agent.skills import Skill, SkillError, SkillRegistry
from fonck_agent.tools.base import (
    ApprovalHandler,
    Tool,
    ToolContext,
    ToolError,
    ToolEvent,
    ToolOutcome,
    ToolProgress,
    error_content,
)
from fonck_agent.tools.registry import ToolRegistry
from fonck_agent.tools.schema import validate_arguments

SYSTEM_PROMPT = (
    "You are FonckAgent, a general-purpose coding and task assistant. "
    "Use the shell tool when local actions are needed, inspect results, and provide a concise final answer. "
    "A skill loaded in a session is binding: once a skill is loaded, follow its instructions "
    "for every objective in that session, until another skill is loaded or the developer "
    "deactivates it."
)
_ACTIVE_SKILL_EVENT = "skill.loaded"
SKILL_UNLOADED_EVENT = "skill.unloaded"
ACTIVE_SKILL_HEADER = "Active skill:"
_ACTIVE_SKILL_BLOCK = (
    ACTIVE_SKILL_HEADER + " {name}\n"
    "Skill directory: {directory}\n"
    "The developer loaded this skill and has not deactivated it. Its instructions are binding:\n"
    "follow them for every objective, starting with the current one. Do not ask the developer\n"
    "to restate them.\n"
    "\n"
    "{body}"
)
class ProgressEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    phase: str
    iteration: int
    max_iterations: int
    message: str = ""
    output: tuple[str, ...] = ()


class ObjectiveProgress(BaseModel):
    model_config = ConfigDict(frozen=True)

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
        tools: ToolRegistry,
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
        self.tools = tools
        self.max_iterations = max_iterations
        self.loop_repetition_limit = loop_repetition_limit
        self.context_limit_tokens = context_limit_tokens
        self.auto_compaction = auto_compaction
        self.compaction_threshold_percent = compaction_threshold_percent
        self.compaction_keep_recent_messages = compaction_keep_recent_messages
        self.skills = skills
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
        except (ModelError, ToolError) as exc:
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
            iterations=_objective_iterations(session),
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
        iterations = _objective_iterations(session)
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
        response = self.model.generate(session.messages, self.tools.definitions())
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
                "tool_calls": [call.model_dump() for call in response.tool_calls],
                "usage": response.usage.model_dump(),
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
        tool = self.tools.get(call.name)
        if tool is None:
            message = f"Unsupported tool: {call.name}"
            self._fail(session, message)
            raise OrchestrationError(message)
        problem = validate_arguments(tool.definition.parameters, call.arguments)
        if problem is not None:
            invalid = ToolOutcome(
                content=error_content(problem),
                message="invalid arguments",
            )
            return self._answer_tool(session, call, invalid, progress_handler)
        return self._run_tool(session, call, tool, approval_handler, progress_handler)

    def _run_tool(
        self,
        session: Session,
        call: ToolCall,
        tool: Tool,
        approval_handler: ApprovalHandler | None,
        progress_handler: ProgressHandler | None,
        *,
        approved: bool | None = None,
    ) -> bool:
        context = self._tool_context(session, progress_handler, approved=approved)
        outcome = tool.execute(call, context)
        if outcome.needs_approval and approved is None:
            return self._await_approval(
                session, call, tool, outcome, approval_handler, progress_handler
            )
        return self._answer_tool(session, call, outcome, progress_handler)

    def _await_approval(
        self,
        session: Session,
        call: ToolCall,
        tool: Tool,
        outcome: ToolOutcome,
        approval_handler: ApprovalHandler | None,
        progress_handler: ProgressHandler | None,
    ) -> bool:
        decision = (
            approval_handler(outcome.approval)
            if approval_handler is not None and outcome.approval is not None
            else None
        )
        if decision is None:
            self._append_events(session, outcome.events)
            session.next_action = f"approval:{call.id}"
            self.repository.save_session(session)
            return False
        return self._run_tool(
            session,
            call,
            tool,
            approval_handler,
            progress_handler,
            approved=decision,
        )

    def _answer_tool(
        self,
        session: Session,
        call: ToolCall,
        outcome: ToolOutcome,
        progress_handler: ProgressHandler | None,
    ) -> bool:
        session.messages.append(
            ChatMessage(role="tool", content=outcome.content, tool_call_id=call.id)
        )
        next_call = _next_pending_tool(session)
        session.next_action = f"tool:{next_call.id}" if next_call else "model"
        self._append_events(session, outcome.events)
        self.repository.save_session(session)
        self._emit(
            session,
            progress_handler,
            "tool.finish",
            message=outcome.message,
            output=outcome.output,
        )
        return True

    def _append_events(self, session: Session, events: tuple[ToolEvent, ...]) -> None:
        for event in events:
            self.repository.append_event(session, event.kind, event.payload)

    def _tool_context(
        self,
        session: Session,
        progress_handler: ProgressHandler | None,
        *,
        approved: bool | None = None,
    ) -> ToolContext:
        def emit(event: ToolProgress) -> None:
            self._emit(
                session,
                progress_handler,
                event.phase,
                message=event.message,
                output=event.output,
            )

        return ToolContext(
            session=session,
            workspace=session.workspace,
            approved=approved,
            emit=emit,
        )

    def active_skill(self, session: Session) -> Skill | None:
        """The skill the newest load/unload event leaves active, if any."""
        if self.skills is None:
            return None
        for event in reversed(session.events):
            if event.kind == SKILL_UNLOADED_EVENT:
                return None
            if event.kind != _ACTIVE_SKILL_EVENT:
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
        block = _ACTIVE_SKILL_BLOCK.format(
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
        completed = _objective_iterations(session)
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


def _objective_iterations(session: Session) -> int:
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
        "usage": result.usage.model_dump(),
    }


def _add_usage(current: TokenUsage, new: TokenUsage) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=current.prompt_tokens + new.prompt_tokens,
        completion_tokens=current.completion_tokens + new.completion_tokens,
        total_tokens=current.total_tokens + new.total_tokens,
        cache_hit_tokens=current.cache_hit_tokens + new.cache_hit_tokens,
        cache_miss_tokens=current.cache_miss_tokens + new.cache_miss_tokens,
    )
