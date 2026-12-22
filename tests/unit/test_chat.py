from pathlib import Path

from fonck_agent.chat import ChatInterface, scripted_input
from fonck_agent.models.base import ModelProviderError, ModelResponse, ToolCall
from fonck_agent.models.fake import FakeModelAdapter
from fonck_agent.orchestrator import AgentOrchestrator
from fonck_agent.policy import TrustedRootPolicy
from fonck_agent.sessions.repository import SessionStorageError, SQLiteSessionRepository
from fonck_agent.tools.shell import ShellTool


def _interface(
    repository: SQLiteSessionRepository,
    trusted_root: Path,
    responses: list[ModelResponse],
    inputs: list[str],
) -> tuple[ChatInterface, list[str]]:
    output: list[str] = []
    orchestrator = AgentOrchestrator(
        model=FakeModelAdapter(responses),
        repository=repository,
        shell=ShellTool(TrustedRootPolicy((trusted_root,))),
    )
    chat = ChatInterface(
        repository=repository,
        orchestrator=orchestrator,
        input_fn=scripted_input(iter(inputs)),
        output=output.append,
    )
    return chat, output


def test_new_chat_objective_sessions_help_and_exit(data_dir: Path, workspace: Path) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    chat, output = _interface(
        repository,
        workspace,
        [ModelResponse(content="Objective complete")],
        ["Do the objective", "/sessions", "/help", "/exit"],
    )

    chat.run(session)

    rendered = "\n".join(output)
    assert session.id in rendered
    assert "Objective complete" in rendered
    assert "Tokens:" in rendered
    assert "/resume SESSION_ID" in rendered
    assert session.status.value == "completed"


def test_completed_session_can_be_resumed_for_another_objective(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    first = repository.create_session(workspace)
    second = repository.create_session(workspace)
    chat, output = _interface(
        repository,
        workspace,
        [ModelResponse(content="First done"), ModelResponse(content="Second done")],
        ["First objective", f"/resume {second.id}", "Second objective", "/exit"],
    )

    chat.run(first)

    assert first.objectives == ["First objective"]
    resumed_second = repository.get_session(second.id)
    assert resumed_second.objectives == ["Second objective"]
    assert resumed_second.messages[0].content == first.messages[0].content
    assert "Second done" in output


def test_in_chat_resume_continues_interrupted_tool_state(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    pending = repository.create_session(workspace)
    other = repository.create_session(workspace)
    call = ToolCall(
        id="call-1",
        name="shell",
        arguments={"command": "printf resumed > resumed.txt"},
    )
    pauser = AgentOrchestrator(
        model=FakeModelAdapter([ModelResponse(tool_calls=(call,))]),
        repository=repository,
        shell=ShellTool(TrustedRootPolicy((data_dir,))),
    )
    pauser.run(pending, "Pause for approval")
    chat, output = _interface(
        repository,
        workspace,
        [ModelResponse(content="Resume complete")],
        [f"/resume {pending.id}", "/exit"],
    )

    chat.run(other)

    assert (workspace / "resumed.txt").read_text() == "resumed"
    assert "Resume complete" in output
    restored = repository.get_session(pending.id)
    assert len([message for message in restored.messages if message.role == "tool"]) == 1


def test_untrusted_denial_and_unknown_session_are_reported(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    call = ToolCall(
        id="call-1",
        name="shell",
        arguments={"command": "printf no > denied.txt"},
    )
    chat, output = _interface(
        repository,
        data_dir,
        [ModelResponse(tool_calls=(call,)), ModelResponse(content="Command denied")],
        ["Try a command", "n", "/resume missing", "/exit"],
    )

    chat.run(session)

    assert not (workspace / "denied.txt").exists()
    assert "Command denied" in output
    assert "Session not found: missing" in output
    assert any(line.startswith("Command:") for line in output)

def test_provider_error_is_displayed_without_credentials(
    data_dir: Path,
    workspace: Path,
) -> None:
    class BrokenAdapter:
        def generate(self, messages: object, tools: object = ()) -> ModelResponse:
            raise ModelProviderError("Provider unavailable")

    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    output: list[str] = []
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=BrokenAdapter(),
            repository=repository,
            shell=ShellTool(TrustedRootPolicy((workspace,))),
        ),
        input_fn=scripted_input(iter(["Test failure", "/exit"])),
        output=output.append,
    )

    chat.run(session)

    assert "Error: Provider unavailable" in output
    assert not any("DEEPSEEK_API_KEY" in line for line in output)


def test_storage_error_is_displayed(data_dir: Path, workspace: Path) -> None:
    class FailingRepository(SQLiteSessionRepository):
        def append_event(self, session: object, kind: str, payload: object) -> object:
            raise SessionStorageError("Storage unavailable")

    repository = FailingRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    output: list[str] = []
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=FakeModelAdapter([ModelResponse(content="Unused")]),
            repository=repository,
            shell=ShellTool(TrustedRootPolicy((workspace,))),
        ),
        input_fn=scripted_input(iter(["Test storage", "/exit"])),
        output=output.append,
    )

    chat.run(session)

    assert "Error: Storage unavailable" in output
