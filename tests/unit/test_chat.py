import threading
from pathlib import Path

import pytest
from support import shell_tools

import fonck_agent
from fonck_agent.chat import SKILL_EXECUTION_PROMPT, ChatInterface, scripted_input
from fonck_agent.commands import COMMANDS
from fonck_agent.models.base import (
    ChatMessage,
    ModelAdapter,
    ModelProviderError,
    ModelResponse,
    TokenUsage,
    ToolCall,
)
from fonck_agent.models.fake import FakeModelAdapter
from fonck_agent.orchestrator import AgentOrchestrator
from fonck_agent.sessions.repository import SessionStorageError, SQLiteSessionRepository
from fonck_agent.skills import SkillRegistry
from fonck_agent.terminal import ConsoleAction, InteractiveConsole
from fonck_agent.ui import ChatPresenter, StatusSnapshot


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
        tools=shell_tools(trusted_root, skills=skills),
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
    assert "Select a skill and start applying it (its instructions become binding)" in rendered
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
        tools=shell_tools(data_dir),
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

def test_final_response_uses_presenter_final_hook(
    data_dir: Path,
    workspace: Path,
) -> None:
    events: list[tuple[str, str]] = []

    class FinalRecordingPresenter(ChatPresenter):
        def print(self, message: str) -> None:
            events.append(("print", message))

        def print_styled(self, message: str, *, kind: str = "") -> None:
            events.append(("styled", message))

        def print_output(self, title: str, lines: object) -> None:
            events.append(("output", title))

        def print_final(self, message: str) -> None:
            events.append(("final", message))

        def update_status(self, snapshot: object) -> None:
            pass

        def close(self) -> None:
            pass

    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=FakeModelAdapter([ModelResponse(content="Task done")]),
            repository=repository,
            tools=shell_tools(workspace),
        ),
        input_fn=scripted_input(iter(["Do the task", "/exit"])),
        presenter=FinalRecordingPresenter(),
    )

    chat.run(session)

    assert ("final", "Task done") in events
    assert any(kind == "print" and message.startswith("Tokens:") for kind, message in events)
    assert any(
        kind == "print" and message == "Tokens: 0; cached 0 | uncached 0 | out 0"
        for kind, message in events
    )


def test_tool_activity_is_styled_and_its_output_lands_in_a_box(
    data_dir: Path,
    workspace: Path,
) -> None:
    styled: list[tuple[str, str]] = []
    boxes: list[tuple[str, tuple[str, ...]]] = []

    class BoxPresenter(ChatPresenter):
        def print(self, message: str) -> None:
            pass

        def print_styled(self, message: str, *, kind: str = "") -> None:
            styled.append((kind, message))

        def print_output(self, title: str, lines: object) -> None:
            boxes.append((title, tuple(lines)))

        def print_final(self, message: str) -> None:
            pass

        def update_status(self, snapshot: object) -> None:
            pass

        def close(self) -> None:
            pass

    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    responses = [
        ModelResponse(
            content="",
            tool_calls=(ToolCall(id="call-1", name="shell", arguments={"command": "printf hi"}),),
        ),
        ModelResponse(content="Done"),
    ]
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=FakeModelAdapter(responses),
            repository=repository,
            tools=shell_tools(workspace),
        ),
        input_fn=scripted_input(iter(["Print hi", "/exit"])),
        presenter=BoxPresenter(),
    )

    chat.run(session)

    tool_lines = [message for kind, message in styled if kind == "tool"]
    assert any("running shell: printf hi" in line for line in tool_lines)
    assert any("shell finished (exit 0" in line for line in tool_lines)
    assert all(kind == "tool" for kind, _message in styled if "shell" in _message)
    assert any(kind == "" for kind, message in styled if "requesting" in message)
    assert len(boxes) == 1
    title, lines = boxes[0]
    assert title.startswith("shell finished (exit 0")
    assert title.endswith("· 1 line")
    assert lines == ("hi",)


def test_a_multiline_command_becomes_a_block_instead_of_transcript_rows(
    data_dir: Path,
    workspace: Path,
) -> None:
    styled: list[str] = []
    boxes: list[tuple[str, tuple[str, ...]]] = []

    class BoxPresenter(ChatPresenter):
        def print(self, message: str) -> None:
            pass

        def print_styled(self, message: str, *, kind: str = "") -> None:
            styled.append(message)

        def print_output(self, title: str, lines: object) -> None:
            boxes.append((title, tuple(lines)))

        def print_final(self, message: str) -> None:
            pass

        def update_status(self, snapshot: object) -> None:
            pass

        def close(self) -> None:
            pass

    command = "cat > notes.txt <<'EOF'\nalpha\nbeta\nEOF\nwc -l notes.txt"
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=FakeModelAdapter(
                [
                    ModelResponse(
                        content="",
                        tool_calls=(
                            ToolCall(
                                id="call-1",
                                name="shell",
                                arguments={"command": command},
                            ),
                        ),
                    ),
                    ModelResponse(content="Done"),
                ]
            ),
            repository=repository,
            tools=shell_tools(workspace),
        ),
        input_fn=scripted_input(iter(["Write notes", "/exit"])),
        presenter=BoxPresenter(),
    )

    chat.run(session)

    assert all("\n" not in message for message in styled)
    assert any(
        message.endswith("running shell: cat > notes.txt <<'EOF' …")
        for message in styled
    )
    command_title, command_lines = boxes[0]
    assert command_title == "running shell: cat > notes.txt <<'EOF' … · 5 lines"
    assert command_lines == (
        "cat > notes.txt <<'EOF'",
        "alpha",
        "beta",
        "EOF",
        "wc -l notes.txt",
    )


def test_prompt_suspends_presenter_while_reading_input(
    data_dir: Path,
    workspace: Path,
) -> None:
    events: list[object] = []

    class RecordingPresenter(ChatPresenter):
        def print(self, message: str) -> None:
            events.append(("print", message))

        def print_styled(self, message: str, *, kind: str = "") -> None:
            events.append(("styled", message))

        def print_output(self, title: str, lines: object) -> None:
            events.append(("output", title))

        def print_final(self, message: str) -> None:
            self.print(message)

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
            tools=shell_tools(workspace),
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
    class BrokenAdapter(ModelAdapter):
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
            tools=shell_tools(workspace),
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
            tools=shell_tools(workspace),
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
        [
            ModelResponse(
                tool_calls=(call,),
                usage=TokenUsage(
                    prompt_tokens=100,
                    completion_tokens=10,
                    total_tokens=110,
                    cache_hit_tokens=90,
                    cache_miss_tokens=10,
                ),
            ),
            ModelResponse(
                content="Done",
                usage=TokenUsage(
                    prompt_tokens=200,
                    completion_tokens=20,
                    total_tokens=220,
                    cache_hit_tokens=150,
                    cache_miss_tokens=50,
                ),
            ),
        ],
        ["Run a command", "/exit"],
        model_label="deepseek-api/deepseek-flash",
    )

    chat.run(session)

    assert any(line.startswith("[iter 1/") and "requesting deepseek-api/" in line for line in output)
    assert any("running shell: printf decorated" in line for line in output)
    assert any("shell finished (exit 0" in line for line in output)
    status_lines = [
        line
        for line in output
        if line.startswith(f"session {session.id} | fonck {fonck_agent.__version__} |")
    ]
    assert len(status_lines) >= 4
    assert any(
        "ctx " in line and "tokens 330 (cached 240 | uncached 60 | out 30)" in line
        for line in status_lines
    )
    assert "Tokens: 330; cached 240 | uncached 60 | out 30" in output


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
            tools=shell_tools(workspace),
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
    _skill_registry(workspace / "skills", name="alpha")
    registry = _skill_registry(workspace / "skills")
    chat, output = _interface(repository, workspace, [], ["/skills", "/exit"], skills=registry)

    chat.run(session)

    assert "alpha - Demo skill" in output
    assert "demo - Demo skill" in output
    assert not any(line.startswith("1.") for line in output)

    empty_chat, empty_output = _interface(
        repository,
        workspace,
        [],
        ["/skills", "/skills load", "/exit"],
        skills=SkillRegistry([workspace / "missing-skills"]),
    )
    empty_chat.run(session)
    assert "No skills found." in empty_output
    assert "Error: Usage: /skills" in empty_output
    assert any(line.startswith("Searched:") for line in empty_output)


@pytest.mark.parametrize(
    ("commands", "active_skill"),
    [
        pytest.param(["/skills", "/exit"], None, id="no-skill-loaded"),
        pytest.param(
            ["/load-skill", "2", "/skills", "/exit"], "demo", id="skill-loaded"
        ),
    ],
)
def test_skills_command_marks_only_the_active_skill(
    commands: list[str],
    active_skill: str | None,
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    _skill_registry(workspace / "skills", name="alpha")
    registry = _skill_registry(workspace / "skills")
    chat, output = _interface(
        repository,
        workspace,
        [ModelResponse(content="Skill acknowledged")],
        commands,
        skills=registry,
    )

    chat.run(session)

    assert "alpha - Demo skill" in output
    if active_skill is None:
        assert "demo - Demo skill" in output
        assert not any("(active)" in line for line in output)
    else:
        assert f"{active_skill} (active) - Demo skill" in output
        assert "alpha (active) - Demo skill" not in output


@pytest.mark.parametrize(
    ("commands", "expected_line", "unloaded_events", "active_skill"),
    [
        pytest.param(
            ["/unload-skill", "/skills", "Final objective", "/exit"],
            "No active skill to unload.",
            0,
            None,
            id="no-active-skill",
        ),
        pytest.param(
            [
                "/load-skill",
                "2",
                "/unload-skill",
                "/skills",
                "Final objective",
                "/exit",
            ],
            'Skill "demo" is no longer binding. Use /skills to see the current state.',
            1,
            None,
            id="active-skill-unloaded",
        ),
        pytest.param(
            ["/unload-skill extra", "/skills", "Final objective", "/exit"],
            "Usage: /unload-skill",
            0,
            None,
            id="unexpected-argument",
        ),
        pytest.param(
            ["/load-skill", "2", "/unload-skill", "/load-skill", "1", "/skills", "/exit"],
            'Skill "demo" is no longer binding. Use /skills to see the current state.',
            1,
            "alpha",
            id="unload-then-reload",
        ),
    ],
)
def test_unload_skill_command_drops_the_active_skill_block(
    commands: list[str],
    expected_line: str,
    unloaded_events: int,
    active_skill: str | None,
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    _skill_registry(workspace / "skills", name="alpha")
    registry = _skill_registry(workspace / "skills")
    adapter = FakeModelAdapter(
        [
            ModelResponse(content="Skill acknowledged"),
            ModelResponse(content="Skill acknowledged"),
            ModelResponse(content="Objective complete"),
        ]
    )
    output: list[str] = []
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=adapter,
            repository=repository,
            tools=shell_tools(workspace, skills=registry),
            skills=registry,
        ),
        input_fn=scripted_input(iter(commands)),
        output=output.append,
        skills=registry,
    )

    chat.run(session)

    assert expected_line in output
    unloaded = [event for event in session.events if event.kind == "skill.unloaded"]
    assert len(unloaded) == unloaded_events
    if unloaded:
        assert unloaded[0].payload["name"] == "demo"
    system_prompt = adapter.requests[-1][0][0].content or ""
    if active_skill is None:
        assert "Active skill:" not in system_prompt
        assert not any("(active)" in line for line in output)
    else:
        assert f"Active skill: {active_skill}\n" in system_prompt
        assert f"{active_skill} (active) - Demo skill" in output
        assert "demo (active) - Demo skill" not in output


def test_load_skill_command_prompts_for_numbered_skill(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    _skill_registry(workspace / "skills", name="alpha")
    registry = _skill_registry(workspace / "skills")
    adapter = FakeModelAdapter(
        [
            ModelResponse(content="Skill started"),
            ModelResponse(content="Skill acknowledged"),
        ]
    )
    output: list[str] = []
    prompts: list[str] = []
    values = iter(["/load-skill", "2", "Use the skill", "/exit"])

    def recording_input(prompt: str) -> str:
        prompts.append(prompt)
        return next(values)

    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=adapter,
            repository=repository,
            tools=shell_tools(workspace, skills=registry),
            skills=registry,
        ),
        input_fn=recording_input,
        output=output.append,
        skills=registry,
    )

    chat.run(session)

    assert "1. alpha - Demo skill" in output
    assert "2. demo - Demo skill" in output
    assert "Select a skill by number (1-2, or 0 to cancel):" in prompts
    skill_dir = (workspace / "skills" / "demo").resolve()
    assert f'Skill "demo" loaded from {skill_dir}' in output
    assert "Active skill: demo (binding until another skill is loaded or /unload-skill)" in output
    skill_events = [event for event in session.events if event.kind == "skill.loaded"]
    assert len(skill_events) == 1
    assert skill_events[0].payload == {
        "name": "demo",
        "path": str(skill_dir / "SKILL.md"),
    }
    assert 'Skill "demo" loaded.' in (session.messages[1].content or "")
    assert (
        "These instructions are now active and binding for the remainder of this session."
        in (session.messages[1].content or "")
    )
    assert "Use the demo workflow." in (session.messages[1].content or "")
    execution_prompt = SKILL_EXECUTION_PROMPT.format(name="demo")
    assert session.objectives == [execution_prompt, "Use the skill"]
    assert session.messages[2].content == execution_prompt
    assert "Skill started" in output
    first_request = adapter.requests[0][0]
    assert any(
        (message.content or "").startswith('Skill "demo" loaded.')
        for message in first_request
    )
    assert f"Active skill: demo\nSkill directory: {skill_dir}\n" in (
        first_request[0].content or ""
    )
    assert first_request[-1].content == execution_prompt
    assert session.messages[-2].content == "Use the skill"


@pytest.mark.parametrize(
    ("selections", "expected_lines", "expected_skill"),
    [
        (
            ["9", "1"],
            ["Error: Skill number 9 is out of range (available: 1-2)."],
            "alpha",
        ),
        (
            ["nope", "0"],
            [
                "Error: Enter a skill number from 1 to 2, or 0 to cancel.",
                "Skill selection cancelled.",
            ],
            None,
        ),
    ],
)
def test_load_skill_selection_handles_invalid_input_and_cancel(
    selections: list[str],
    expected_lines: list[str],
    expected_skill: str | None,
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    _skill_registry(workspace / "skills", name="alpha")
    registry = _skill_registry(workspace / "skills")
    chat, output = _interface(
        repository,
        workspace,
        [ModelResponse(content="Skill started")],
        ["/load-skill", *selections, "/exit"],
        skills=registry,
    )

    chat.run(session)

    for expected in expected_lines:
        assert expected in output
    loaded_events = [event for event in session.events if event.kind == "skill.loaded"]
    if expected_skill is None:
        assert loaded_events == []
        assert session.messages == []
        assert session.objectives == []
    else:
        assert len(loaded_events) == 1
        assert loaded_events[0].payload["name"] == expected_skill
        assert session.objectives == [SKILL_EXECUTION_PROMPT.format(name=expected_skill)]


@pytest.mark.parametrize(
    ("inputs", "with_registry", "expected_error"),
    [
        (["/skills load demo"], True, "Error: Usage: /skills"),
        (["/skills load"], True, "Error: Usage: /skills"),
        (["/skills show"], True, "Error: Usage: /skills"),
        (["/skills 1"], True, "Error: Usage: /skills"),
        (["/skills"], False, "Error: Skills are not configured."),
        (["/load-skill extra"], True, "Usage: /load-skill"),
        (["/load-skill"], False, "Error: Skills are not configured."),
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
    assert [event for event in chat.session.events if event.kind == "skill.loaded"] == []


def test_load_skill_command_empty_registry(data_dir: Path, workspace: Path) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    chat, output = _interface(
        repository,
        workspace,
        [],
        ["/load-skill", "/exit"],
        skills=SkillRegistry([workspace / "missing-skills"]),
    )

    chat.run(session)

    assert "No skills found." in output
    assert any(line.startswith("Searched:") for line in output)
    assert session.messages == []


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
            tools=shell_tools(workspace),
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
    class BrokenAdapter(ModelAdapter):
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
            tools=shell_tools(workspace),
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
            tools=shell_tools(workspace),
            context_limit_tokens=100,
            compaction_threshold_percent=50,
            compaction_keep_recent_messages=2,
        ),
        input_fn=scripted_input(iter(["Do work", "/exit"])),
        output=output.append,
    )

    chat.run(session)

    assert "[iter 2/1000] compacting context…" in output
    assert any("context compacted (1 messages summarized)" in line for line in output)
    assert any(
        line.startswith(f"session {session.id} |") and "tokens " in line
        for line in output
    )
    assert [event for event in session.events if event.kind == "context.compacted"]
    assert "Done after auto compaction" in output


MULTILINE_PROMPT = "Second objective\nwith a newline"


class _BlockingAdapter(ModelAdapter):
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def generate(self, messages: object, tools: object = ()) -> ModelResponse:
        self.calls += 1
        if self.calls == 1:
            self.started.set()
            if not self.release.wait(timeout=5):
                raise ModelProviderError("test adapter was not released")
        return ModelResponse(
            content=f"Response {self.calls}",
            usage=TokenUsage(total_tokens=5),
        )


class _QueueConsole(InteractiveConsole):
    def __init__(
        self,
        adapter: object,
        session: object,
        chat_holder: dict[str, ChatInterface],
    ) -> None:
        self.adapter = adapter
        self.session = session
        self.chat_holder = chat_holder
        self.step = 0
        self.queued_counts: list[int] = []
        self.busy_states: list[bool] = []
        self.messages: list[str] = []
        self.outputs: list[str] = []
        self.statuses: list[object] = []
        self.approvals: list[object] = []
        self.commands: tuple[object, ...] = ()
        self.closed = False

    def set_commands(self, commands: object) -> None:
        self.commands = tuple(commands)

    def start(self) -> None:
        pass

    def poll(self, timeout: float) -> list[ConsoleAction]:
        if self.step == 0:
            self.step = 1
            return [ConsoleAction("submit", "First objective")]
        if self.step == 1:
            assert self.adapter.started.wait(timeout=2)
            self.step = 2
            return [ConsoleAction("submit", "Second objective")]
        if self.step == 2:
            self.step = 3
            return [ConsoleAction("submit", "Third objective")]
        if self.step == 3:
            assert self.queued_counts[-1] == 2
            self.step = 4
            self.adapter.release.set()
            return []
        if self._idle_completed(objectives=3):
            self.step = 5
            return [ConsoleAction("exit")]
        return []

    def set_busy(self, busy: bool) -> None:
        self.busy_states.append(busy)

    def set_queued(self, count: int) -> None:
        self.queued_counts.append(count)

    def select(self, prompt: str, options: list[tuple[str, str]]) -> int | None:
        return None

    def approve(self, request: object) -> bool:
        self.approvals.append(request)
        return True

    def print(self, message: str) -> None:
        self.messages.append(message)

    def print_final(self, message: str) -> None:
        self.print(message)

    def print_output(self, title: str, lines: object) -> None:
        self.outputs.append(title)

    def update_status(self, snapshot: object) -> None:
        self.statuses.append(snapshot)

    def close(self) -> None:
        self.closed = True

    def _idle_completed(self, *, objectives: int) -> bool:
        return (
            self.session.status.value == "completed"
            and len(self.session.objectives) == objectives
            and (not self.queued_counts or self.queued_counts[-1] == 0)
            and (not self.busy_states or self.busy_states[-1] is False)
        )


class _CancelQueueConsole(_QueueConsole):
    def poll(self, timeout: float) -> list[ConsoleAction]:
        if self.step == 0:
            self.step = 1
            return [ConsoleAction("submit", "First objective")]
        if self.step == 1:
            assert self.adapter.started.wait(timeout=2)
            self.step = 2
            return [ConsoleAction("submit", "Second objective")]
        if self.step == 2:
            self.step = 3
            return [ConsoleAction("submit", "Third objective")]
        if self.step == 3:
            assert self.queued_counts[-1] == 2
            self.step = 4
            return [ConsoleAction("clear_queue")]
        if self.step == 4:
            assert self.queued_counts[-1] == 0
            self.step = 5
            self.adapter.release.set()
            return []
        if self._idle_completed(objectives=1):
            self.step = 6
            return [ConsoleAction("exit")]
        return []


class _MultilineQueueConsole(_QueueConsole):
    def poll(self, timeout: float) -> list[ConsoleAction]:
        if self.step == 0:
            self.step = 1
            return [ConsoleAction("submit", "First objective")]
        if self.step == 1:
            assert self.adapter.started.wait(timeout=2)
            self.step = 2
            return [ConsoleAction("submit", MULTILINE_PROMPT)]
        if self.step == 2:
            self.step = 3
            return []
        if self.step == 3:
            assert self.queued_counts[-1] == 1
            self.step = 4
            self.adapter.release.set()
            return []
        if self._idle_completed(objectives=2):
            self.step = 5
            return [ConsoleAction("exit")]
        return []


class _ApprovalConsole(_QueueConsole):
    def poll(self, timeout: float) -> list[ConsoleAction]:
        if self.step == 0:
            self.step = 1
            return [ConsoleAction("submit", "Run command")]
        if self._idle_completed(objectives=1):
            self.step = 2
            return [ConsoleAction("exit")]
        return []

def _interactive_chat(
    repository: SQLiteSessionRepository,
    trusted_root: Path,
    adapter: object,
    console_type: type[_QueueConsole],
) -> tuple[ChatInterface, _QueueConsole, object]:
    session = repository.create_session(trusted_root / "workspace")
    holder: dict[str, ChatInterface] = {}
    console = console_type(adapter, session, holder)
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=adapter,
            repository=repository,
            tools=shell_tools(trusted_root),
        ),
        interactive_console=console,
    )
    holder["chat"] = chat
    return chat, console, session


def test_interactive_mode_queues_and_runs_multiple_prompts_in_order(
    data_dir: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    adapter = _BlockingAdapter()
    chat, console, session = _interactive_chat(
        repository, data_dir, adapter, _QueueConsole
    )

    chat.run(session)

    assert session.objectives == [
        "First objective",
        "Second objective",
        "Third objective",
    ]
    assert [
        message.content for message in session.messages if message.role == "assistant"
    ] == ["Response 1", "Response 2", "Response 3"]
    assert any("Queued (1): Second objective" in line for line in console.messages)
    assert any("Queued (2): Third objective" in line for line in console.messages)
    assert console.queued_counts[-1] == 0
    assert console.busy_states[0] is True
    assert console.busy_states[-1] is False
    assert console.closed is True


def test_interactive_mode_queues_a_multiline_prompt_as_one_entry(
    data_dir: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    adapter = _BlockingAdapter()
    chat, console, session = _interactive_chat(
        repository, data_dir, adapter, _MultilineQueueConsole
    )

    chat.run(session)

    assert session.objectives == ["First objective", MULTILINE_PROMPT]
    assert any(
        f"Queued (1): {MULTILINE_PROMPT}" in line for line in console.messages
    )
    assert console.queued_counts[-1] == 0
    assert console.closed is True


def test_interactive_mode_clears_queued_prompts(data_dir: Path) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    adapter = _BlockingAdapter()
    chat, console, session = _interactive_chat(
        repository, data_dir, adapter, _CancelQueueConsole
    )

    chat.run(session)

    assert session.objectives == ["First objective"]
    assert any("Cleared 2 queued prompt(s)." in line for line in console.messages)
    assert console.queued_counts[-1] == 0
    assert console.closed is True


class _ScriptedConsole(InteractiveConsole):
    def __init__(
        self,
        actions: list[ConsoleAction],
        *,
        selection: int | None = 0,
    ) -> None:
        self.actions = list(actions)
        self.selection = selection
        self.messages: list[str] = []
        self.outputs: list[str] = []
        self.selections: list[tuple[str, list[tuple[str, str]]]] = []
        self.commands: tuple[object, ...] = ()
        self.closed = False

    def set_commands(self, commands: object) -> None:
        self.commands = tuple(commands)

    def start(self) -> None:
        pass

    def poll(self, timeout: float) -> list[ConsoleAction]:
        if self.actions:
            return [self.actions.pop(0)]
        return []

    def select(self, prompt: str, options: list[tuple[str, str]]) -> int | None:
        self.selections.append((prompt, list(options)))
        return self.selection

    def set_busy(self, busy: bool) -> None:
        pass

    def set_queued(self, count: int) -> None:
        pass

    def approve(self, request: object) -> bool:
        return True

    def print(self, message: str) -> None:
        self.messages.append(message)

    def print_final(self, message: str) -> None:
        self.print(message)

    def print_output(self, title: str, lines: object) -> None:
        self.outputs.append(title)

    def update_status(self, snapshot: object) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def test_interactive_load_skill_uses_selector(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    _skill_registry(workspace / "skills", name="alpha")
    registry = _skill_registry(workspace / "skills")
    console = _ScriptedConsole(
        [
            ConsoleAction("submit", "/load-skill"),
            ConsoleAction("exit"),
        ],
        selection=0,
    )
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=FakeModelAdapter([ModelResponse(content="Skill started")]),
            repository=repository,
            tools=shell_tools(workspace, skills=registry),
            skills=registry,
        ),
        interactive_console=console,
        skills=registry,
    )

    chat.run(session)

    assert console.selections == [
        (
            "Select a skill to load:",
            [("alpha", "Demo skill"), ("demo", "Demo skill")],
        )
    ]
    assert any('Skill "alpha" loaded from' in line for line in console.messages)
    assert session.objectives == [SKILL_EXECUTION_PROMPT.format(name="alpha")]
    assert [
        message.content for message in session.messages if message.role == "assistant"
    ] == ["Skill started"]
    loaded_events = [event for event in session.events if event.kind == "skill.loaded"]
    assert [event.payload["name"] for event in loaded_events] == ["alpha"]
    assert console.closed is True


def test_interactive_load_skill_selector_cancel(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    registry = _skill_registry(workspace / "skills")
    console = _ScriptedConsole(
        [
            ConsoleAction("submit", "/load-skill"),
            ConsoleAction("exit"),
        ],
        selection=None,
    )
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=FakeModelAdapter([]),
            repository=repository,
            tools=shell_tools(workspace, skills=registry),
            skills=registry,
        ),
        interactive_console=console,
        skills=registry,
    )

    chat.run(session)

    assert "Skill selection cancelled." in console.messages
    assert session.messages == []
    assert session.objectives == []
    assert [event for event in session.events if event.kind == "skill.loaded"] == []
    assert console.closed is True


class _SkillQueueConsole(_QueueConsole):
    def poll(self, timeout: float) -> list[ConsoleAction]:
        if self.step == 0:
            self.step = 1
            return [ConsoleAction("submit", "/load-skill")]
        if self.step == 1:
            assert self.adapter.started.wait(timeout=2)
            self.step = 2
            return [ConsoleAction("submit", "Typed while skill runs")]
        if self.step == 2:
            assert self.queued_counts[-1] == 1
            self.step = 3
            self.adapter.release.set()
            return []
        if self._idle_completed(objectives=2):
            self.step = 4
            return [ConsoleAction("exit")]
        return []

    def select(self, prompt: str, options: list[tuple[str, str]]) -> int | None:
        return 0


def test_interactive_skill_objective_starts_and_queues_typed_prompts(
    data_dir: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    workspace = data_dir / "ws"
    workspace.mkdir()
    session = repository.create_session(workspace)
    registry = _skill_registry(workspace / "skills", name="alpha")
    adapter = _BlockingAdapter()
    console = _SkillQueueConsole(adapter, session, {})
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=adapter,
            repository=repository,
            tools=shell_tools(workspace, skills=registry),
            skills=registry,
        ),
        interactive_console=console,
        skills=registry,
    )

    chat.run(session)

    assert session.objectives == [
        SKILL_EXECUTION_PROMPT.format(name="alpha"),
        "Typed while skill runs",
    ]
    assert any("Queued (1): Typed while skill runs" in line for line in console.messages)
    assert console.queued_counts[-1] == 0
    assert console.busy_states[0] is True
    assert console.busy_states[-1] is False
    assert console.closed is True


def test_interactive_approval_is_routed_through_console(data_dir: Path) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(data_dir / "workspace-outside")
    session.workspace.mkdir()
    call = ToolCall(
        id="call-1",
        name="shell",
        arguments={"command": "printf approved > approved.txt"},
    )
    adapter = FakeModelAdapter(
        [ModelResponse(tool_calls=(call,)), ModelResponse(content="Approval complete")]
    )
    holder: dict[str, ChatInterface] = {}
    console = _ApprovalConsole(adapter, session, holder)
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=adapter,
            repository=repository,
            tools=shell_tools(data_dir / "trusted"),
        ),
        interactive_console=console,
    )
    holder["chat"] = chat

    chat.run(session)

    assert len(console.approvals) == 1
    assert (session.workspace / "approved.txt").read_text() == "approved"
    assert "Approval complete" in console.messages
    assert session.status.value == "completed"


def test_status_snapshots_carry_the_step_the_agent_is_on(
    data_dir: Path,
    workspace: Path,
) -> None:
    snapshots: list[StatusSnapshot] = []

    class SnapshotPresenter(ChatPresenter):
        def print(self, message: str) -> None:
            pass

        def print_final(self, message: str) -> None:
            pass

        def update_status(self, snapshot: StatusSnapshot) -> None:
            snapshots.append(snapshot)

        def close(self) -> None:
            pass

    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=FakeModelAdapter(
                [
                    ModelResponse(
                        content="",
                        tool_calls=(
                            ToolCall(
                                id="call-1",
                                name="shell",
                                arguments={"command": "printf hi"},
                            ),
                        ),
                    ),
                    ModelResponse(content="Done"),
                ]
            ),
            repository=repository,
            tools=shell_tools(workspace),
        ),
        input_fn=scripted_input(iter(["Do the task", "/exit"])),
        presenter=SnapshotPresenter(),
        model_label="fake/model",
    )

    chat.run(session)

    steps = [snapshot.step for snapshot in snapshots]
    assert "requesting fake/model…" in steps
    assert "running shell: printf hi" in steps
    assert any(step.startswith("shell finished (exit 0") for step in steps)
    # the completed objective must not leave its last step on screen
    assert steps[-1] == ""


def test_a_failing_model_step_does_not_stay_on_screen(
    data_dir: Path,
    workspace: Path,
) -> None:
    steps: list[str] = []

    class StepPresenter(ChatPresenter):
        def print(self, message: str) -> None:
            pass

        def print_final(self, message: str) -> None:
            pass

        def update_status(self, snapshot: StatusSnapshot) -> None:
            steps.append(snapshot.step)

        def close(self) -> None:
            pass

    class BrokenAdapter(ModelAdapter):
        def generate(self, messages: object, tools: object = ()) -> ModelResponse:
            raise ModelProviderError("boom")

    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=BrokenAdapter(),
            repository=repository,
            tools=shell_tools(workspace),
        ),
        input_fn=scripted_input(iter(["Do the task", "/exit"])),
        presenter=StepPresenter(),
    )

    chat.run(session)

    assert "requesting model…" in steps
    assert steps[-1] == ""


def test_interactive_console_receives_the_shared_command_catalogue(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    console = _ScriptedConsole([ConsoleAction("exit")])
    chat = ChatInterface(
        repository=repository,
        orchestrator=AgentOrchestrator(
            model=FakeModelAdapter([]),
            repository=repository,
            tools=shell_tools(workspace),
        ),
        interactive_console=console,
    )

    chat.run(session)

    assert console.commands == COMMANDS


def test_tools_command_prints_the_same_rows_as_the_cli(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    chat, output = _interface(
        repository, workspace, [], ["/tools", "/tools extra", "/exit"]
    )

    chat.run(session)

    shell_row = next(line for line in output if line.startswith("shell"))
    assert "built-in" in shell_row
    assert "Run any shell command" in shell_row
    assert "Usage: /tools" in output



def test_the_chat_closes_the_tools_on_exit(data_dir: Path, workspace: Path) -> None:
    from fonck_agent.models.base import ToolDefinition
    from fonck_agent.tools.base import Tool, ToolOutcome
    from fonck_agent.tools.registry import ToolRegistry

    closers: list[str] = []

    class ClosableTool(Tool):
        definition = ToolDefinition(
            name="closable",
            description="Holds a resource the chat must release.",
            parameters={"type": "object", "properties": {}},
        )

        def execute(self, call: ToolCall, context: object) -> ToolOutcome:
            return ToolOutcome(content="")

        def close(self) -> None:
            closers.append("closed")

    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    registry = ToolRegistry()
    registry.register(ClosableTool())
    orchestrator = AgentOrchestrator(
        model=FakeModelAdapter([]),
        repository=repository,
        tools=registry,
    )
    chat = ChatInterface(
        repository=repository,
        orchestrator=orchestrator,
        input_fn=scripted_input(iter(["/exit"])),
        output=lambda message: None,
    )

    chat.run(session)

    assert closers == ["closed"]
