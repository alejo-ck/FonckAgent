import shlex
import sys
from pathlib import Path

from fonck_agent.chat import ChatInterface, scripted_input
from fonck_agent.models.base import ModelResponse, TokenUsage, ToolCall
from fonck_agent.models.fake import FakeModelAdapter
from fonck_agent.orchestrator import AgentOrchestrator
from fonck_agent.policy import TrustedRootPolicy
from fonck_agent.sessions.repository import SQLiteSessionRepository
from fonck_agent.tools.shell import ShellTool


def _python(command: str) -> str:
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(command)}"


def _write(path: Path, content: str) -> str:
    statement = f"from pathlib import Path; Path({str(path)!r}).write_text({content!r})"
    return _python(statement)


def _call(call_id: str, command: str) -> ModelResponse:
    return ModelResponse(
        tool_calls=(ToolCall(id=call_id, name="shell", arguments={"command": command}),),
        usage=TokenUsage(
            prompt_tokens=8,
            completion_tokens=2,
            total_tokens=10,
            cache_hit_tokens=5,
            cache_miss_tokens=3,
        ),
    )


def _chat(
    repository: SQLiteSessionRepository,
    workspace: Path,
    responses: list[ModelResponse],
    inputs: list[str],
) -> ChatInterface:
    return ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=FakeModelAdapter(responses),
            repository=repository,
            shell=ShellTool(TrustedRootPolicy((workspace,))),
        ),
        input_fn=scripted_input(iter(inputs)),
    )


def test_coding_workflow_and_resume(data_dir: Path, workspace: Path) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    source = workspace / "calculator.py"
    test_source = workspace / "test_calculator.py"
    responses = [
        _call("call-1", _write(source, "def add(a, b):\n    return a + b\n\nif __name__ == '__main__':\n    print('FONCK_OK')\n")),
        _call("call-2", _write(test_source, "from calculator import add\n\ndef test_add():\n    assert add(2, 3) == 5\n")),
        _call("call-3", f"{shlex.quote(sys.executable)} -m py_compile calculator.py"),
        _call("call-4", f"{shlex.quote(sys.executable)} -m pytest -q test_calculator.py"),
        _call("call-5", f"{shlex.quote(sys.executable)} calculator.py"),
        ModelResponse(content="All coding checks passed"),
    ]
    output: list[str] = []
    chat = _chat(repository, workspace, responses, ["Build and verify a calculator", "/exit"])
    chat.output = output.append

    chat.run(session)

    assert "FONCK_OK" in source.read_text()
    assert "def test_add" in test_source.read_text()
    assert "All coding checks passed" in output
    shell_events = [event for event in session.events if event.kind == "shell.result"]
    assert len(shell_events) == 5
    assert all(event.payload["result"]["exit_code"] == 0 for event in shell_events)
    assert session.usage.total_tokens == 50
    assert session.usage.cache_hit_tokens == 25

    restored = SQLiteSessionRepository(data_dir / "sessions.db").get_session(session.id)
    resumed_output: list[str] = []
    resumed = _chat(
        repository,
        workspace,
        [ModelResponse(content="Documentation added conceptually")],
        ["Add documentation", "/exit"],
    )
    resumed.output = resumed_output.append
    resumed.run(restored)

    assert "Documentation added conceptually" in resumed_output
    assert len([event for event in restored.events if event.kind == "shell.result"]) == 5
    assert len([message for message in restored.messages if message.role == "tool"]) == 5
