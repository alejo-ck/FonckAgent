from collections.abc import Callable
from dataclasses import asdict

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
from fonck_agent.tools.shell import (
    SHELL_TOOL_DEFINITION,
    ShellRequest,
    ShellRequestError,
    ShellTool,
    record_shell_audit,
)

SYSTEM_PROMPT = (
    "You are FonckAgent, a general-purpose coding and task assistant. "
    "Use the shell tool when local actions are needed, inspect results, and provide a concise final answer."
)
ApprovalHandler = Callable[[ShellRequest], bool]


class OrchestrationError(RuntimeError):
    pass


class AgentOrchestrator:
    def __init__(
        self,
        *,
        model: ModelAdapter,
        repository: SQLiteSessionRepository,
        shell: ShellTool,
        max_iterations: int = 8,
        token_budget: int = 100_000,
    ) -> None:
        self.model = model
        self.repository = repository
        self.shell = shell
        self.max_iterations = max_iterations
        self.token_budget = token_budget

    def run(
        self,
        session: Session,
        objective: str | None = None,
        *,
        approval_handler: ApprovalHandler | None = None,
    ) -> Session:
        try:
            return self._run(session, objective, approval_handler)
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
    ) -> Session:
        if objective is not None:
            self._start_objective(session, objective)
        if session.status in (SessionStatus.COMPLETED, SessionStatus.FAILED):
            return session
        while True:
            if session.next_action == "model":
                response = self._generate(session)
                if not response.tool_calls:
                    return session
                continue
            if session.next_action.startswith(("tool:", "approval:")):
                if not self._advance_tool(session, approval_handler):
                    return session
                continue
            raise OrchestrationError(f"Unknown orchestration state: {session.next_action}")

    def _start_objective(self, session: Session, objective: str) -> None:
        if not objective.strip():
            raise OrchestrationError("Objective must not be empty")
        if session.status is SessionStatus.ACTIVE and not session.next_action.startswith(
            ("model", "completed")
        ):
            raise OrchestrationError("Cannot start a new objective while another is pending")
        if not any(message.role == "system" for message in session.messages):
            session.messages.insert(0, ChatMessage(role="system", content=SYSTEM_PROMPT))
        session.status = SessionStatus.ACTIVE
        session.next_action = "model"
        session.objectives.append(objective)
        session.messages.append(ChatMessage(role="user", content=objective))
        self.repository.append_event(
            session,
            "objective",
            {"content": objective, "usage_at_start": session.usage.total_tokens},
        )

    def _generate(self, session: Session) -> ModelResponse:
        usage_at_start, iterations = self._objective_progress(session)
        if iterations >= self.max_iterations:
            self._fail(session, "Maximum model iterations exceeded")
            raise OrchestrationError("Maximum model iterations exceeded")
        if session.usage.total_tokens - usage_at_start >= self.token_budget:
            self._fail(session, "Objective token budget exceeded")
            raise OrchestrationError("Objective token budget exceeded")
        response = self.model.generate(session.messages, (SHELL_TOOL_DEFINITION,))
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
        return response

    def _advance_tool(
        self,
        session: Session,
        approval_handler: ApprovalHandler | None,
    ) -> bool:
        call = _next_pending_tool(session)
        if call is None:
            session.next_action = "model"
            self.repository.save_session(session)
            return True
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
        return True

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

    def _objective_progress(self, session: Session) -> tuple[int, int]:
        objective_sequence = 0
        usage_at_start = 0
        for event in reversed(session.events):
            if event.kind == "objective":
                objective_sequence = event.sequence or 0
                usage_at_start = event.payload.get("usage_at_start", 0)
                break
        iterations = sum(
            event.kind == "model.response"
            and (event.sequence or 0) > objective_sequence
            for event in session.events
        )
        return usage_at_start, iterations

    def _fail(self, session: Session, message: str) -> None:
        session.status = SessionStatus.FAILED
        session.next_action = "failed"
        self.repository.append_event(session, "error", {"message": message})


def _next_pending_tool(session: Session) -> ToolCall | None:
    answered = {
        message.tool_call_id for message in session.messages if message.role == "tool"
    }
    for message in reversed(session.messages):
        if message.role == "assistant" and message.tool_calls:
            return next((call for call in message.tool_calls if call.id not in answered), None)
    return None


def _add_usage(current: TokenUsage, new: TokenUsage) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=current.prompt_tokens + new.prompt_tokens,
        completion_tokens=current.completion_tokens + new.completion_tokens,
        total_tokens=current.total_tokens + new.total_tokens,
        cache_hit_tokens=current.cache_hit_tokens + new.cache_hit_tokens,
        cache_miss_tokens=current.cache_miss_tokens + new.cache_miss_tokens,
    )
