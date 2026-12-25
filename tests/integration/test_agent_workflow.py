import shlex
import sys
from pathlib import Path

from fonck_agent.chat import ChatInterface, scripted_input
from fonck_agent.models.base import ModelResponse, TokenUsage, ToolCall
from fonck_agent.models.fake import FakeModelAdapter
from fonck_agent.orchestrator import AgentOrchestrator
from fonck_agent.policy import TrustedRootPolicy
from fonck_agent.sessions.repository import SQLiteSessionRepository
from fonck_agent.skills import SkillRegistry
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


def test_chat_ux_workflow_with_skills_clear_and_compaction(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    skill_dir = workspace / ".fonck" / "skills" / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: Integration demo skill\n---\n"
        "Follow the integration steps.\n",
        encoding="utf-8",
    )
    skills = SkillRegistry([workspace / ".fonck" / "skills"])
    responses = [
        _call("call-1", _write(workspace / "note.txt", "hello")),
        ModelResponse(
            content="Note created",
            usage=TokenUsage(prompt_tokens=12, completion_tokens=4, total_tokens=16),
        ),
        ModelResponse(
            content="Big answer",
            usage=TokenUsage(prompt_tokens=900, completion_tokens=200, total_tokens=1100),
        ),
        ModelResponse(
            content="Summary of first big objective",
            usage=TokenUsage(prompt_tokens=20, completion_tokens=5, total_tokens=25),
        ),
        ModelResponse(
            content="Final after compaction",
            usage=TokenUsage(prompt_tokens=30, completion_tokens=5, total_tokens=35),
        ),
    ]
    adapter = FakeModelAdapter(responses)
    orchestrator = AgentOrchestrator(
        model=adapter,
        repository=repository,
        shell=ShellTool(TrustedRootPolicy((workspace,))),
        skills=skills,
        context_limit_tokens=2000,
        compaction_threshold_percent=50,
        compaction_keep_recent_messages=2,
    )
    output: list[str] = []
    chat = ChatInterface(
        repository=repository,
        orchestrator=orchestrator,
        input_fn=scripted_input(
            iter(
                [
                    "/skills load demo-skill",
                    "Create note",
                    "/clear",
                    "First big objective",
                    "Second objective after compaction",
                    "/exit",
                ]
            )
        ),
        output=output.append,
        presenter=None,
        model_label="deepseek-api/deepseek-flash",
        skills=skills,
    )

    chat.run(session)

    assert (workspace / "note.txt").read_text() == "hello"
    rendered = "\n".join(output)
    assert f'Skill "demo-skill" loaded from {skill_dir.resolve()}' in rendered
    assert "[iter 1/1000] requesting deepseek-api/deepseek-flash…" in rendered
    assert "running shell:" in rendered
    assert "shell finished (exit 0" in rendered
    assert "[iter 1/1000] compacting context…" in rendered
    assert "context compacted (1 messages summarized)" in rendered
    assert any(
        line.startswith(f"session {session.id} | deepseek-api/deepseek-flash |")
        for line in output
    )
    assert chat.session is not None
    new_id = chat.session.id
    assert new_id != session.id
    assert any(
        line.startswith(f"session {new_id} | deepseek-api/deepseek-flash |")
        for line in output
    )
    assert rendered.count(f"Resume with: fonck resume {new_id}") == 1
    assert rendered.count(f"Session: {new_id}") == 2

    old_session = SQLiteSessionRepository(data_dir / "sessions.db").get_session(session.id)
    assert old_session.objectives == ["Create note"]
    assert old_session.status.value == "completed"
    assert old_session.messages[1].content.startswith('Skill "demo-skill" loaded.')
    assert any(event.kind == "skill.loaded" for event in old_session.events)

    new_session = repository.get_session(new_id)
    assert new_session.objectives == ["First big objective", "Second objective after compaction"]
    assert new_session.status.value == "completed"
    compacted_events = [
        event for event in new_session.events if event.kind == "context.compacted"
    ]
    assert len(compacted_events) == 1
    assert compacted_events[0].payload["summary"] == "Summary of first big objective"
    assert new_session.messages[1].content == (
        "Conversation summary (auto-compacted):\nSummary of first big objective"
    )

    resume_output: list[str] = []
    resumed = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=FakeModelAdapter(
                [ModelResponse(content="Old session resumed", usage=TokenUsage(total_tokens=5))]
            ),
            repository=repository,
            shell=ShellTool(TrustedRootPolicy((workspace,))),
            skills=skills,
            context_limit_tokens=2000,
            compaction_threshold_percent=50,
            compaction_keep_recent_messages=2,
        ),
        input_fn=scripted_input(iter(["Follow up", "/exit"])),
        output=resume_output.append,
        model_label="deepseek-api/deepseek-flash",
        skills=skills,
    )

    resumed.run(old_session)

    assert "Old session resumed" in resume_output
    resumed_old = repository.get_session(session.id)
    assert resumed_old.objectives == ["Create note", "Follow up"]
    assert resumed_old.status.value == "completed"
