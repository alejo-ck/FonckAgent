import json
from pathlib import Path

import pytest

from fonck_agent.models.base import (
    ChatMessage,
    ModelProviderError,
    ModelResponse,
    TokenUsage,
    ToolCall,
)
from fonck_agent.models.fake import FakeModelAdapter
from fonck_agent.orchestrator import AgentOrchestrator, OrchestrationError
from fonck_agent.policy import TrustedRootPolicy
from fonck_agent.sessions.models import SessionStatus
from fonck_agent.sessions.repository import SQLiteSessionRepository
from fonck_agent.tools.shell import ShellTool


def _tool_response(call_id: str, command: str, tokens: int = 10) -> ModelResponse:
    return ModelResponse(
        tool_calls=(ToolCall(id=call_id, name="shell", arguments={"command": command}),),
        usage=TokenUsage(total_tokens=tokens, prompt_tokens=tokens),
    )


def _orchestrator(
    repository: SQLiteSessionRepository,
    trusted_root: Path,
    responses: list[ModelResponse],
    **kwargs: int,
) -> AgentOrchestrator:
    return AgentOrchestrator(
        model=FakeModelAdapter(responses),
        repository=repository,
        shell=ShellTool(TrustedRootPolicy((trusted_root,))),
        **kwargs,
    )


def test_direct_final_response_completes_session(data_dir: Path, workspace: Path) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    orchestrator = _orchestrator(
        repository, workspace, [ModelResponse(content="Hello", usage=TokenUsage(total_tokens=3))]
    )

    result = orchestrator.run(session, "Say hello")

    assert result.status is SessionStatus.COMPLETED
    assert result.next_action == "completed"
    assert result.messages[-1].content == "Hello"
    assert result.usage.total_tokens == 3
    assert result.messages[0].role == "system"


def test_shell_result_is_returned_to_model(data_dir: Path, workspace: Path) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    orchestrator = _orchestrator(
        repository,
        workspace,
        [_tool_response("call-1", "printf orchestrated"), ModelResponse(content="Done")],
    )

    result = orchestrator.run(session, "Run a command")

    tool_messages = [message for message in result.messages if message.role == "tool"]
    assert len(tool_messages) == 1
    assert json.loads(tool_messages[0].content)["stdout"] == "orchestrated"
    assert result.status is SessionStatus.COMPLETED
    assert result.events[-2].kind == "model.response"
    assert result.events[-1].kind == "final_response"


def test_untrusted_approval_pause_resumes_without_duplicate_result(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    output = workspace / "ran.txt"
    command = f"printf ran > {output.name}"
    first = _orchestrator(repository, data_dir, [_tool_response("call-1", command)])

    paused = first.run(session, "Run after approval")

    assert paused.next_action == "approval:call-1"
    assert not output.exists()
    restored = repository.get_session(session.id)
    second = _orchestrator(repository, data_dir, [ModelResponse(content="Approved and done")])
    resumed = second.run(restored, approval_handler=lambda request: True)

    assert resumed.status is SessionStatus.COMPLETED
    assert output.read_text() == "ran"
    assert len([message for message in resumed.messages if message.role == "tool"]) == 1
    message_count = len(resumed.messages)
    second.run(resumed)
    assert len(resumed.messages) == message_count


def test_denied_command_is_reported_without_creating_files(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    orchestrator = _orchestrator(
        repository,
        data_dir,
        [_tool_response("call-1", "printf denied > denied.txt"), ModelResponse(content="Denied")],
    )

    result = orchestrator.run(session, "Try a command", approval_handler=lambda request: False)

    tool_message = next(message for message in result.messages if message.role == "tool")
    assert json.loads(tool_message.content)["status"] == "denied"
    assert not (workspace / "denied.txt").exists()

def test_multiple_tool_calls_are_answered_sequentially(data_dir: Path, workspace: Path) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    response = ModelResponse(
        tool_calls=(
            ToolCall(id="call-1", name="shell", arguments={"command": "printf one"}),
            ToolCall(id="call-2", name="shell", arguments={"command": "printf two"}),
        )
    )
    orchestrator = _orchestrator(repository, workspace, [response, ModelResponse(content="Both")])

    result = orchestrator.run(session, "Run two commands")

    outputs = [
        json.loads(message.content)["stdout"]
        for message in result.messages
        if message.role == "tool"
    ]
    assert outputs == ["one", "two"]
    assert result.status is SessionStatus.COMPLETED


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        ({"max_iterations": 1}, "Maximum model iterations"),
        ({"token_budget": 5}, "token budget"),
    ],
)
def test_execution_budgets_fail_cleanly(
    limits: dict[str, int],
    message: str,
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    orchestrator = _orchestrator(
        repository,
        workspace,
        [_tool_response("call-1", "printf bounded"), ModelResponse(content="Too late")],
        **limits,
    )

    with pytest.raises(OrchestrationError, match=message):
        orchestrator.run(session, "Exceed a budget")

    restored = repository.get_session(session.id)
    assert restored.status is SessionStatus.FAILED
    assert restored.next_action == "failed"
    assert message.lower() in restored.events[-1].payload["message"].lower()


def test_provider_error_marks_session_failed(data_dir: Path, workspace: Path) -> None:
    class BrokenAdapter:
        def generate(self, messages: object, tools: object = ()) -> ModelResponse:
            raise ModelProviderError("Provider unavailable")

    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    orchestrator = AgentOrchestrator(
        model=BrokenAdapter(),
        repository=repository,
        shell=ShellTool(TrustedRootPolicy((workspace,))),
    )

    with pytest.raises(OrchestrationError, match="Provider unavailable"):
        orchestrator.run(session, "Test provider failure")

    assert session.status is SessionStatus.FAILED
    assert session.events[-1].kind == "error"


def test_orchestrator_has_no_concrete_provider_dependency() -> None:
    import fonck_agent.orchestrator as module

    assert not hasattr(module, "DeepSeekAdapter")
    assert ChatMessage(role="user", content="provider neutral").role == "user"
