from pathlib import Path

import pytest

from fonck_agent.chat import ChatInterface, scripted_input
from fonck_agent.models.base import (
    ChatMessage,
    ModelProviderError,
    ModelResponse,
    TokenUsage,
    ToolCall,
)
from fonck_agent.models.fake import FakeModelAdapter
from fonck_agent.orchestrator import AgentOrchestrator
from fonck_agent.policy import TrustedRootPolicy
from fonck_agent.sessions.repository import SessionStorageError, SQLiteSessionRepository
from fonck_agent.skills import SkillRegistry
from fonck_agent.tools.shell import ShellTool


def _skill_registry(root: Path, *, name: str = "demo") -> SkillRegistry:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Demo skill\n---\nUse the demo workflow.\n",
        encoding="utf-8",
    )
    return SkillRegistry([root])


def _interface(
    repository: SQLiteSessionRepository,
    trusted_root: Path,
    responses: list[ModelResponse],
    inputs: list[str],
    *,
    model_label: str | None = None,
    skills: SkillRegistry | None = None,
) -> tuple[ChatInterface, list[str]]:
    output: list[str] = []
    orchestrator = AgentOrchestrator(
        model=FakeModelAdapter(responses),
        repository=repository,
        shell=ShellTool(TrustedRootPolicy((trusted_root,))),
        skills=skills,
    )
    chat = ChatInterface(
        repository=repository,
        orchestrator=orchestrator,
        input_fn=scripted_input(iter(inputs)),
        output=output.append,
        model_label=model_label,
        skills=skills,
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
    assert "/clear" in rendered
    assert "/skills" in rendered
    assert "/compact" in rendered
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

def test_prompt_suspends_presenter_while_reading_input(
    data_dir: Path,
    workspace: Path,
) -> None:
    events: list[object] = []

    class RecordingPresenter:
        def print(self, message: str) -> None:
            events.append(("print", message))

        def update_status(self, snapshot: object) -> None:
            events.append("status")

        def suspend(self) -> None:
            events.append("suspend")

        def resume(self) -> None:
            events.append("resume")

        def close(self) -> None:
            events.append("close")

    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    values = iter(["First objective", "/exit"])
    prompts: list[str] = []

    def input_fn(prompt: str) -> str:
        prompts.append(prompt)
        events.append(("input", prompt))
        return next(values)

    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=FakeModelAdapter([ModelResponse(content="Done")]),
            repository=repository,
            shell=ShellTool(TrustedRootPolicy((workspace,))),
        ),
        input_fn=input_fn,
        presenter=RecordingPresenter(),
    )

    chat.run(session)

    assert prompts == ["fonck> ", "fonck> "]
    prompt_starts = [index for index, event in enumerate(events) if event == "suspend"]
    assert len(prompt_starts) == 2
    for index in prompt_starts:
        assert events[index + 1] == ("input", "fonck> ")
        assert events[index + 2] == "resume"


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


def test_objective_renders_progress_lines_and_status_updates(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    call = ToolCall(
        id="call-1",
        name="shell",
        arguments={"command": "printf decorated"},
    )
    chat, output = _interface(
        repository,
        workspace,
        [ModelResponse(tool_calls=(call,)), ModelResponse(content="Done")],
        ["Run a command", "/exit"],
        model_label="deepseek-api/deepseek-flash",
    )

    chat.run(session)

    assert any(line.startswith("[iter 1/") and "requesting deepseek-api/" in line for line in output)
    assert any("running shell: printf decorated" in line for line in output)
    assert any("shell finished (exit 0" in line for line in output)
    status_lines = [
        line for line in output if line.startswith(f"session {session.id} | deepseek-api/deepseek-flash |")
    ]
    assert len(status_lines) >= 4
    assert any("ctx " in line and "objective " in line for line in status_lines)


@pytest.mark.parametrize("inputs", [["/exit"], []])
def test_exit_footer_reports_session_id_and_resume_command(
    inputs: list[str],
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    chat, output = _interface(
        repository,
        workspace,
        [ModelResponse(content="Saved")],
        ["Do something", *inputs],
    )

    chat.run(session)

    assert f"Session: {session.id}" in output
    assert f"Resume with: fonck resume {session.id}" in output
    assert output.count(f"Session: {session.id}") == 2
    restored = repository.get_session(session.id)
    assert restored.objectives == ["Do something"]
    assert restored.status.value == "completed"


def test_clear_starts_new_session_and_keeps_previous_resumable(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    first = repository.create_session(workspace)
    chat, output = _interface(
        repository,
        workspace,
        [ModelResponse(content="First done"), ModelResponse(content="Second done")],
        ["First objective", "/clear", "Second objective", "/exit"],
    )

    chat.run(first)

    assert chat.session is not None
    new_id = chat.session.id
    assert new_id != first.id
    assert f"Session: {new_id}" in output
    assert f"Resume with: fonck resume {new_id}" in output
    old = repository.get_session(first.id)
    assert old.objectives == ["First objective"]
    assert old.status.value == "completed"
    assert [message.role for message in old.messages] == ["system", "user", "assistant"]
    new_session = repository.get_session(new_id)
    assert new_session.objectives == ["Second objective"]
    assert new_session.status.value == "completed"
    assert new_session.messages[1].content == "Second objective"


@pytest.mark.parametrize("failing_method", ["save_session", "create_session"])
def test_clear_storage_failure_keeps_current_session(
    failing_method: str,
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    original_method = getattr(repository, failing_method)

    def fail(*args: object, **kwargs: object) -> object:
        raise SessionStorageError("Storage unavailable")

    base_input = scripted_input(iter(["First objective", "/clear", "Second objective", "/exit"]))

    def guarded_input(prompt: str) -> str:
        value = base_input(prompt)
        if value == "/clear":
            monkeypatch.setattr(repository, failing_method, fail)
        elif value == "Second objective":
            monkeypatch.setattr(repository, failing_method, original_method)
        return value

    output: list[str] = []
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=FakeModelAdapter(
                [ModelResponse(content="First done"), ModelResponse(content="Second done")]
            ),
            repository=repository,
            shell=ShellTool(TrustedRootPolicy((workspace,))),
        ),
        input_fn=guarded_input,
        output=output.append,
    )

    chat.run(session)

    assert chat.session is not None
    assert chat.session.id == session.id
    assert "Error: Storage unavailable" in output
    restored = repository.get_session(session.id)
    assert restored.objectives == ["First objective", "Second objective"]


def test_clear_with_argument_reports_usage_without_clearing(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    chat, output = _interface(
        repository,
        workspace,
        [],
        ["/clear now", "/exit"],
    )

    chat.run(session)

    assert "Usage: /clear" in output
    assert chat.session is not None
    assert chat.session.id == session.id


def test_skills_command_lists_available_skills_and_empty_state(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    registry = _skill_registry(workspace / "skills")
    chat, output = _interface(repository, workspace, [], ["/skills", "/exit"], skills=registry)

    chat.run(session)

    assert "demo - Demo skill" in output

    empty_chat, empty_output = _interface(
        repository,
        workspace,
        [],
        ["/skills", "/exit"],
        skills=SkillRegistry([workspace / "missing-skills"]),
    )
    empty_chat.run(session)
    assert "No skills found." in empty_output
    assert any(line.startswith("Searched:") for line in empty_output)


def test_skills_load_appends_skill_message_and_sends_it_to_model(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    registry = _skill_registry(workspace / "skills")
    adapter = FakeModelAdapter([ModelResponse(content="Skill acknowledged")])
    output: list[str] = []
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=adapter,
            repository=repository,
            shell=ShellTool(TrustedRootPolicy((workspace,))),
            skills=registry,
        ),
        input_fn=scripted_input(iter(["/skills load demo", "Use the skill", "/exit"])),
        output=output.append,
        skills=registry,
    )

    chat.run(session)

    skill_dir = (workspace / "skills" / "demo").resolve()
    assert f'Skill "demo" loaded from {skill_dir}' in output
    skill_events = [event for event in session.events if event.kind == "skill.loaded"]
    assert len(skill_events) == 1
    assert skill_events[0].payload == {
        "name": "demo",
        "path": str(skill_dir / "SKILL.md"),
    }
    skill_message = session.messages[1]
    assert skill_message.role == "user"
    assert f'Skill "demo" loaded. Skill directory: {skill_dir}' in (skill_message.content or "")
    assert "Use the demo workflow." in (skill_message.content or "")
    assert any(
        (message.content or "").startswith('Skill "demo" loaded.')
        for message in adapter.requests[0][0]
    )
    assert session.messages[-2].content == "Use the skill"


@pytest.mark.parametrize(
    ("inputs", "with_registry", "expected_error"),
    [
        (["/skills load missing"], True, "Error: Skill not found: missing"),
        (["/skills load"], True, "Error: Usage: /skills [load NAME]"),
        (["/skills show"], True, "Error: Usage: /skills [load NAME]"),
        (["/skills"], False, "Error: Skills are not configured."),
    ],
)
def test_skills_command_errors_leave_session_unchanged(
    inputs: list[str],
    with_registry: bool,
    expected_error: str,
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    registry = _skill_registry(workspace / "skills") if with_registry else None
    chat, output = _interface(
        repository,
        workspace,
        [],
        [*inputs, "/exit"],
        skills=registry,
    )

    chat.run(session)

    assert expected_error in output
    assert chat.session is not None
    assert chat.session.messages == []


def test_compact_command_summarizes_and_records_event(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    adapter = FakeModelAdapter(
        [
            ModelResponse(content="First answer", usage=TokenUsage(total_tokens=10)),
            ModelResponse(
                content="Compact summary",
                usage=TokenUsage(prompt_tokens=4, completion_tokens=2, total_tokens=6),
            ),
        ]
    )
    output: list[str] = []
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=adapter,
            repository=repository,
            shell=ShellTool(TrustedRootPolicy((workspace,))),
            compaction_keep_recent_messages=1,
        ),
        input_fn=scripted_input(iter(["First objective", "/compact", "/exit"])),
        output=output.append,
    )

    chat.run(session)

    assert any(line.startswith("Context compacted:") for line in output)
    assert any("1 messages summarized" in line for line in output)
    assert session.messages[1].content == (
        'Conversation summary (auto-compacted):\nCompact summary'
    )
    compacted_events = [event for event in session.events if event.kind == "context.compacted"]
    assert len(compacted_events) == 1
    assert compacted_events[0].payload["summary"] == "Compact summary"
    assert session.usage.total_tokens == 16


def test_compact_command_reports_nothing_to_compact(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    chat, output = _interface(repository, workspace, [], ["/compact", "/exit"])

    chat.run(session)

    assert "Nothing to compact." in output
    assert not [event for event in session.events if event.kind == "context.compacted"]


@pytest.mark.parametrize(
    ("scenario", "expected_error"),
    [
        ("pending", "Error: Cannot compact while an objective is pending"),
        ("provider_failure", "Error: Context compaction failed: Provider unavailable"),
    ],
)
def test_compact_command_errors_leave_session_unchanged(
    scenario: str,
    expected_error: str,
    data_dir: Path,
    workspace: Path,
) -> None:
    class BrokenAdapter:
        def generate(self, messages: object, tools: object = ()) -> ModelResponse:
            raise ModelProviderError("Provider unavailable")

    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    if scenario == "pending":
        session.next_action = "approval:call-1"
        model: object = FakeModelAdapter([])
    else:
        session.messages = [
            ChatMessage(role="system", content="system"),
            ChatMessage(role="user", content="hello"),
            ChatMessage(role="assistant", content="answer"),
        ]
        model = BrokenAdapter()
    before = list(session.messages)
    output: list[str] = []
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=model,
            repository=repository,
            shell=ShellTool(TrustedRootPolicy((workspace,))),
            compaction_keep_recent_messages=1,
        ),
        input_fn=scripted_input(iter(["/compact", "/exit"])),
        output=output.append,
    )

    chat.run(session)

    assert any(expected_error in line for line in output)
    assert session.messages == before


def test_auto_compaction_renders_progress_and_status_updates(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    call = ToolCall(
        id="call-1",
        name="shell",
        arguments={"command": "printf context"},
    )
    adapter = FakeModelAdapter(
        [
            ModelResponse(
                tool_calls=(call,),
                usage=TokenUsage(prompt_tokens=80, completion_tokens=20, total_tokens=100),
            ),
            ModelResponse(content="Auto summary"),
            ModelResponse(content="Done after auto compaction"),
        ]
    )
    output: list[str] = []
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=adapter,
            repository=repository,
            shell=ShellTool(TrustedRootPolicy((workspace,))),
            context_limit_tokens=100,
            compaction_threshold_percent=50,
            compaction_keep_recent_messages=2,
        ),
        input_fn=scripted_input(iter(["Do work", "/exit"])),
        output=output.append,
    )

    chat.run(session)

    assert "[iter 2/100] compacting context…" in output
    assert any("context compacted (1 messages summarized)" in line for line in output)
    assert any(line.startswith(f"session {session.id} |") and "objective " in line for line in output)
    assert [event for event in session.events if event.kind == "context.compacted"]
    assert "Done after auto compaction" in output
