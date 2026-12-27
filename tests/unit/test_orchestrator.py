import json
from pathlib import Path

import pytest
from support import shell_tools

from fonck_agent.compaction import COMPACTION_PROMPT, SUMMARY_PREFIX
from fonck_agent.models.base import (
    ChatMessage,
    ModelAdapter,
    ModelProviderError,
    ModelResponse,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)
from fonck_agent.models.fake import FakeModelAdapter
from fonck_agent.orchestrator import (
    SYSTEM_PROMPT,
    AgentOrchestrator,
    OrchestrationError,
    ProgressEvent,
)
from fonck_agent.sessions.models import SessionStatus
from fonck_agent.sessions.repository import SQLiteSessionRepository
from fonck_agent.skills import SkillRegistry
from fonck_agent.tools.base import ApprovalRequest, Tool, ToolContext, ToolOutcome
from fonck_agent.tools.registry import ToolRegistry


def _skill_registry(root: Path, *, name: str = "demo") -> SkillRegistry:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Demo skill\n---\nUse the demo workflow.\n",
        encoding="utf-8",
    )
    return SkillRegistry([root])


def _tool_response(call_id: str, command: str, tokens: int = 10) -> ModelResponse:
    return ModelResponse(
        tool_calls=(ToolCall(id=call_id, name="shell", arguments={"command": command}),),
        usage=TokenUsage(total_tokens=tokens, prompt_tokens=tokens),
    )


def _orchestrator(
    repository: SQLiteSessionRepository,
    trusted_root: Path,
    responses: list[ModelResponse],
    *,
    skills: SkillRegistry | None = None,
    **kwargs: object,
) -> AgentOrchestrator:
    return AgentOrchestrator(
        model=FakeModelAdapter(responses),
        repository=repository,
        tools=shell_tools(trusted_root, skills=skills),
        skills=skills,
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


def test_iteration_budget_fails_cleanly(data_dir: Path, workspace: Path) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    orchestrator = _orchestrator(
        repository,
        workspace,
        [_tool_response("call-1", "printf bounded"), ModelResponse(content="Too late")],
        max_iterations=1,
    )
    events: list[ProgressEvent] = []

    with pytest.raises(OrchestrationError, match="Maximum model iterations"):
        orchestrator.run(session, "Exceed a budget", progress_handler=events.append)

    restored = repository.get_session(session.id)
    assert restored.status is SessionStatus.FAILED
    assert restored.next_action == "failed"
    assert "maximum model iterations" in restored.events[-1].payload["message"].lower()
    assert events[-1].phase == "tool.finish"
    assert events[-1].iteration == 1
    assert _token_kinds(restored.usage) == (0, 10, 0)


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (
            TokenUsage(
                prompt_tokens=11_000_000,
                completion_tokens=250_000,
                total_tokens=11_250_000,
                cache_hit_tokens=10_000_000,
                cache_miss_tokens=1_000_000,
            ),
            (10_000_090, 1_000_010, 250_010),
        ),
        (TokenUsage(prompt_tokens=800, completion_tokens=40, total_tokens=840), (90, 810, 50)),
    ],
)
def test_session_usage_accumulates_by_token_kind_without_a_token_limit(
    usage: TokenUsage,
    expected: tuple[int, int, int],
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    first = ModelResponse(
        content="First",
        usage=TokenUsage(
            prompt_tokens=100,
            completion_tokens=10,
            total_tokens=110,
            cache_hit_tokens=90,
            cache_miss_tokens=10,
        ),
    )
    orchestrator = _orchestrator(
        repository,
        workspace,
        [first, ModelResponse(content="Second", usage=usage)],
    )

    orchestrator.run(session, "First objective")
    orchestrator.run(session, "Second objective")

    assert _token_kinds(session.usage) == expected
    assert session.usage.total_tokens == 110 + usage.total_tokens
    assert orchestrator.objective_progress(session).iterations == 1
    assert session.status is SessionStatus.COMPLETED


def _token_kinds(usage: TokenUsage) -> tuple[int, int, int]:
    return (
        usage.cached_input_tokens,
        usage.uncached_input_tokens,
        usage.output_tokens,
    )


def test_repetitive_action_opens_circuit_breaker_before_executing_it_again(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    orchestrator = _orchestrator(
        repository,
        workspace,
        [
            _tool_response("call-1", "printf loop"),
            _tool_response("call-2", "printf loop"),
            _tool_response("call-3", "printf loop"),
            ModelResponse(content="Too late"),
        ],
    )

    with pytest.raises(OrchestrationError, match="Repetitive loop detected"):
        orchestrator.run(session, "Loop on one action")

    restored = repository.get_session(session.id)
    assert restored.status is SessionStatus.FAILED
    assert restored.next_action == "failed"
    assert len([message for message in restored.messages if message.role == "tool"]) == 2
    loop_events = [event for event in restored.events if event.kind == "loop.detected"]
    assert len(loop_events) == 1
    assert loop_events[0].payload["cycle_length"] == 1
    assert loop_events[0].payload["repetitions"] == 3
    assert restored.events[-1].kind == "error"
    assert "Repetitive loop detected" in restored.events[-1].payload["message"]


def test_repetitive_cycle_detection_catches_alternating_actions(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    commands = ["printf a", "printf b"] * 3
    responses = [
        _tool_response(f"call-{index}", command)
        for index, command in enumerate(commands, start=1)
    ]
    orchestrator = _orchestrator(
        repository,
        workspace,
        [*responses, ModelResponse(content="Too late")],
    )

    with pytest.raises(OrchestrationError, match="Repetitive loop detected"):
        orchestrator.run(session, "Loop on two actions")

    restored = repository.get_session(session.id)
    loop_event = next(event for event in restored.events if event.kind == "loop.detected")
    assert loop_event.payload["cycle_length"] == 2
    assert loop_event.payload["repetitions"] == 3
    assert len([message for message in restored.messages if message.role == "tool"]) == 5


def test_action_repeated_twice_is_allowed(data_dir: Path, workspace: Path) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    orchestrator = _orchestrator(
        repository,
        workspace,
        [
            _tool_response("call-1", "printf twice"),
            _tool_response("call-2", "printf twice"),
            ModelResponse(content="Done"),
        ],
    )

    result = orchestrator.run(session, "Repeat twice")

    assert result.status is SessionStatus.COMPLETED
    assert not [event for event in result.events if event.kind == "loop.detected"]


def test_default_iteration_limit_allows_long_non_repetitive_objectives(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    responses = [
        _tool_response(f"call-{index}", f"printf {index}")
        for index in range(1, 11)
    ]
    orchestrator = _orchestrator(
        repository,
        workspace,
        [*responses, ModelResponse(content="Done")],
    )

    result = orchestrator.run(session, "Run ten distinct actions")

    assert result.status is SessionStatus.COMPLETED
    assert orchestrator.max_iterations >= 100
    assert len([message for message in result.messages if message.role == "tool"]) == 10


def test_repetitive_loop_history_survives_approval_pause_and_resume(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    command = "printf resumed-loop"
    pauser = _orchestrator(
        repository,
        data_dir,
        [_tool_response("call-1", command)],
    )
    paused = pauser.run(session, "Pause before loop")
    assert paused.next_action == "approval:call-1"
    restored = repository.get_session(session.id)
    resumed = _orchestrator(
        repository,
        data_dir,
        [
            _tool_response("call-2", command),
            _tool_response("call-3", command),
            ModelResponse(content="Too late"),
        ],
    )

    with pytest.raises(OrchestrationError, match="Repetitive loop detected"):
        resumed.run(restored, approval_handler=lambda request: True)

    final = repository.get_session(session.id)
    assert final.status is SessionStatus.FAILED
    assert any(event.kind == "loop.detected" for event in final.events)
    assert len([message for message in final.messages if message.role == "tool"]) == 2


def test_progress_events_follow_phase_order_for_direct_answer(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    orchestrator = _orchestrator(
        repository, workspace, [ModelResponse(content="Direct", usage=TokenUsage(total_tokens=4))]
    )
    events: list[ProgressEvent] = []

    orchestrator.run(session, "Answer directly", progress_handler=events.append)

    assert [event.phase for event in events] == ["model.request", "model.response"]
    assert [event.iteration for event in events] == [1, 1]
    assert session.usage.total_tokens == 4
    assert events[-1].max_iterations == orchestrator.max_iterations


def test_progress_events_follow_phase_order_for_tool_call(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    orchestrator = _orchestrator(
        repository,
        workspace,
        [
            _tool_response("call-1", "printf decorated"),
            ModelResponse(content="Done", usage=TokenUsage(total_tokens=5)),
        ],
    )
    events: list[ProgressEvent] = []

    orchestrator.run(session, "Run a command", progress_handler=events.append)

    assert [event.phase for event in events] == [
        "model.request",
        "model.response",
        "tool.start",
        "tool.finish",
        "model.request",
        "model.response",
    ]
    assert [event.iteration for event in events] == [1, 1, 1, 1, 2, 2]
    assert "printf decorated" in events[2].message
    assert "exit 0" in events[3].message


def test_shell_finish_event_carries_the_command_output(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    orchestrator = _orchestrator(
        repository,
        workspace,
        [
            _tool_response("call-1", "printf 'first\\nsecond'"),
            ModelResponse(content="Done", usage=TokenUsage(total_tokens=5)),
        ],
    )
    events: list[ProgressEvent] = []

    orchestrator.run(session, "Run a command", progress_handler=events.append)

    finish = next(event for event in events if event.phase == "tool.finish")
    assert finish.output == ("first", "second")
    assert all(event.output == () for event in events if event.phase != "tool.finish")


def test_multiline_command_keeps_the_progress_row_on_one_line(
    data_dir: Path,
    workspace: Path,
) -> None:
    command = "cat > notes.txt <<'EOF'\nalpha\nbeta\nEOF\nwc -l notes.txt"
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    orchestrator = _orchestrator(
        repository,
        workspace,
        [
            _tool_response("call-1", command),
            ModelResponse(content="Done", usage=TokenUsage(total_tokens=5)),
        ],
    )
    events: list[ProgressEvent] = []

    orchestrator.run(session, "Write notes", progress_handler=events.append)

    start = next(event for event in events if event.phase == "tool.start")
    # a heredoc must not be pasted into the transcript row, or into the status
    # bar step: the row stays the opener and the body is the expandable block
    assert start.message == "running shell: cat > notes.txt <<'EOF' …"
    assert "\n" not in start.message
    assert start.output == (
        "cat > notes.txt <<'EOF'",
        "alpha",
        "beta",
        "EOF",
        "wc -l notes.txt",
    )


@pytest.mark.parametrize("outcome", ["completed", "failed", "paused"])
def test_objective_progress_matches_persisted_events(
    outcome: str,
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    if outcome == "completed":
        responses = [
            _tool_response("call-1", "printf done", tokens=12),
            ModelResponse(
                content="Done",
                usage=TokenUsage(prompt_tokens=8, completion_tokens=2, total_tokens=10),
            ),
        ]
        limits: dict[str, int] = {}
    elif outcome == "failed":
        responses = [_tool_response("call-1", "printf done", tokens=12)]
        limits = {"max_iterations": 1}
    else:
        responses = [_tool_response("call-1", "printf done", tokens=12)]
        limits = {}
    orchestrator = _orchestrator(
        repository,
        data_dir if outcome == "paused" else workspace,
        responses,
        **limits,
    )

    if outcome == "paused":
        result = orchestrator.run(session, "Pause before output")
        restored = repository.get_session(result.id)
        assert restored.next_action == "approval:call-1"
        progress = _orchestrator(repository, data_dir, []).objective_progress(restored)
    elif outcome == "failed":
        with pytest.raises(OrchestrationError):
            orchestrator.run(session, "Fail on budget")
        restored = repository.get_session(session.id)
        progress = orchestrator.objective_progress(restored)
    else:
        result = orchestrator.run(session, "Complete")
        restored = repository.get_session(result.id)
        progress = orchestrator.objective_progress(restored)

    response_events = [
        event for event in restored.events if event.kind == "model.response"
    ]
    expected_context = sum(
        event.payload["usage"]["prompt_tokens"] + event.payload["usage"]["completion_tokens"]
        for event in response_events[-1:]
    )
    assert progress.iterations == len(response_events)
    assert progress.context_limit_tokens == orchestrator.context_limit_tokens
    if outcome == "completed":
        assert expected_context == 10
        assert progress.context_tokens == expected_context
    else:
        assert expected_context == 12
        if outcome == "paused":
            assert progress.context_tokens == expected_context
        else:
            assert progress.context_tokens > expected_context


def test_provider_error_marks_session_failed(data_dir: Path, workspace: Path) -> None:
    class BrokenAdapter(ModelAdapter):
        def generate(self, messages: object, tools: object = ()) -> ModelResponse:
            raise ModelProviderError("Provider unavailable")

    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    orchestrator = AgentOrchestrator(
        model=BrokenAdapter(),
        repository=repository,
        tools=shell_tools(workspace),
    )

    with pytest.raises(OrchestrationError, match="Provider unavailable"):
        orchestrator.run(session, "Test provider failure")

    assert session.status is SessionStatus.FAILED
    assert session.events[-1].kind == "error"


def test_load_skill_tool_returns_body_directory_and_records_event(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    registry = _skill_registry(workspace / "skills")
    skill_dir = (workspace / "skills" / "demo").resolve()
    adapter = FakeModelAdapter(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(id="skill-1", name="load_skill", arguments={"name": "demo"}),
                )
            ),
            ModelResponse(content="Following demo"),
        ]
    )
    orchestrator = AgentOrchestrator(
        model=adapter,
        repository=repository,
        tools=shell_tools(workspace, skills=registry),
        skills=registry,
    )

    result = orchestrator.run(session, "Use the demo skill")

    assert result.status is SessionStatus.COMPLETED
    tool_message = next(message for message in result.messages if message.role == "tool")
    payload = json.loads(tool_message.content)
    assert payload["name"] == "demo"
    assert payload["directory"] == str(skill_dir)
    assert "Use the demo workflow." in payload["body"]
    assert payload["instructions"] == (
        "This skill is now the active skill of this session. Its instructions are binding: "
        "follow them for every objective, starting with the current one."
    )
    skill_events = [event for event in result.events if event.kind == "skill.loaded"]
    assert len(skill_events) == 1
    assert skill_events[0].payload == {
        "name": "demo",
        "path": str(skill_dir / "SKILL.md"),
        "tool_call_id": "skill-1",
    }
    first_messages, first_tools = adapter.requests[0]
    system_prompt = first_messages[0].content or ""
    assert "Available skills:" in system_prompt
    assert "- demo - Demo skill" in system_prompt
    assert "load_skill" in system_prompt
    assert [tool.name for tool in first_tools] == ["shell", "load_skill"]


def test_load_skill_unknown_returns_error_content_and_continues(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    orchestrator = _orchestrator(
        repository,
        workspace,
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(id="skill-1", name="load_skill", arguments={"name": "missing"}),
                )
            ),
            ModelResponse(content="Recovered"),
        ],
        skills=_skill_registry(workspace / "skills"),
    )

    result = orchestrator.run(session, "Try a missing skill")

    tool_message = next(message for message in result.messages if message.role == "tool")
    assert "Skill not found: missing" in json.loads(tool_message.content)["error"]
    assert not [event for event in result.events if event.kind == "skill.loaded"]
    assert result.status is SessionStatus.COMPLETED
    assert result.messages[-1].content == "Recovered"


@pytest.mark.parametrize(
    ("with_registry", "events", "expected"),
    [
        pytest.param(
            False, [("skill.loaded", {"name": "demo"})], None, id="no-registry"
        ),
        pytest.param(True, [], None, id="no-skill-event"),
        pytest.param(
            True, [("skill.loaded", {"name": "demo"})], "demo", id="single-load"
        ),
        pytest.param(
            True,
            [("skill.loaded", {"name": "demo"}), ("skill.loaded", {"name": "other"})],
            "other",
            id="last-load-wins",
        ),
        pytest.param(
            True,
            [("skill.loaded", {"name": "demo"}), ("skill.loaded", {"name": "demo"})],
            "demo",
            id="same-skill-twice",
        ),
        pytest.param(
            True,
            [("skill.loaded", {"name": "ghost"}), ("skill.loaded", {"name": "demo"})],
            "demo",
            id="older-ghost-newest-ok",
        ),
        pytest.param(
            True,
            [("skill.loaded", {"name": "demo"}), ("skill.loaded", {"name": "ghost"})],
            None,
            id="newest-ghost-no-fallback",
        ),
        pytest.param(
            True, [("skill.loaded", {"name": "demo"}), ("skill.loaded", {})], None,
            id="newest-event-without-name",
        ),
        pytest.param(
            True,
            [("skill.loaded", {"name": "demo"}), ("skill.loaded", {"name": 7})],
            None,
            id="newest-event-name-not-str",
        ),
        pytest.param(
            True,
            [("skill.loaded", {"name": "demo"}), ("skill.loaded", {"name": "   "})],
            None,
            id="newest-event-name-blank",
        ),
        pytest.param(
            True,
            [("skill.loaded", {"name": "demo"}), ("skill.unloaded", {"name": "demo"})],
            None,
            id="unloaded-skill",
        ),
        pytest.param(
            True, [("skill.unloaded", {"name": "demo"})], None, id="unload-without-load"
        ),
        pytest.param(
            True,
            [("skill.unloaded", {"name": "demo"}), ("skill.loaded", {"name": "other"})],
            "other",
            id="load-after-unload",
        ),
        pytest.param(
            True,
            [
                ("skill.loaded", {"name": "demo"}),
                ("skill.unloaded", {"name": "demo"}),
                ("skill.loaded", {"name": "demo"}),
            ],
            "demo",
            id="load-unload-reload",
        ),
    ],
)
def test_active_skill_derives_from_newest_skill_event(
    with_registry: bool,
    events: list[tuple[str, dict[str, object]]],
    expected: str | None,
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    registry: SkillRegistry | None = None
    if with_registry:
        registry = _skill_registry(workspace / "skills")
        _skill_registry(workspace / "skills", name="other")
    for kind, payload in events:
        repository.append_event(session, kind, payload)
    repository.append_event(session, "objective", {"content": "not a skill event"})
    orchestrator = _orchestrator(repository, workspace, [], skills=registry)

    active = orchestrator.active_skill(session)

    assert (active.name if active is not None else None) == expected


def test_active_skill_objective_completes_when_skill_file_is_gone(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    registry = _skill_registry(workspace / "skills")
    repository.append_event(session, "skill.loaded", {"name": "demo"})
    (workspace / "skills" / "demo" / "SKILL.md").unlink()
    orchestrator = _orchestrator(
        repository,
        workspace,
        [ModelResponse(content="Done")],
        skills=registry,
    )

    result = orchestrator.run(session, "Continue without the skill")

    assert result.status is SessionStatus.COMPLETED
    assert orchestrator.active_skill(session) is None


def test_active_skill_resolution_is_cached_per_name(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    registry = _skill_registry(workspace / "skills")
    repository.append_event(session, "skill.loaded", {"name": "demo"})
    orchestrator = _orchestrator(repository, workspace, [], skills=registry)

    first = orchestrator.active_skill(session)
    (workspace / "skills" / "demo" / "SKILL.md").unlink()

    assert first is not None
    assert orchestrator.active_skill(session) is first


@pytest.mark.parametrize(
    ("with_skills", "has_skill", "active_skill"),
    [
        pytest.param(False, False, False, id="no-registry"),
        pytest.param(True, False, False, id="registry-without-skills"),
        pytest.param(True, True, False, id="registry-idle"),
        pytest.param(True, True, True, id="registry-active-skill"),
    ],
)
def test_system_prompt_lists_skills_only_when_available(
    with_skills: bool,
    has_skill: bool,
    active_skill: bool,
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    skill_dir = (workspace / "skills" / "demo").resolve()
    skills = None
    if with_skills:
        roots = workspace / "skills"
        if has_skill:
            skills = _skill_registry(roots)
        else:
            roots.mkdir(parents=True, exist_ok=True)
            skills = SkillRegistry([roots])
    if active_skill:
        repository.append_event(session, "skill.loaded", {"name": "demo"})
    adapter = FakeModelAdapter([ModelResponse(content="Done")])
    orchestrator = AgentOrchestrator(
        model=adapter,
        repository=repository,
        tools=shell_tools(workspace, skills=skills),
        skills=skills,
    )

    orchestrator.run(session, "Check prompt")

    expect_listing = with_skills and has_skill
    messages, tools = adapter.requests[0]
    prompt = messages[0].content or ""
    if expect_listing:
        assert "Available skills:" in prompt
        assert "- demo - Demo skill" in prompt
    else:
        assert prompt == SYSTEM_PROMPT
        assert "Available skills:" not in prompt
    if active_skill:
        assert prompt.startswith(SYSTEM_PROMPT)
        assert f"Active skill: demo\nSkill directory: {skill_dir}\n" in prompt
        assert "Use the demo workflow." in prompt
        assert prompt.index("Available skills:") < prompt.index("Active skill: demo")
    else:
        assert "Active skill:" not in prompt
    assert [tool.name for tool in tools] == (
        ["shell", "load_skill"] if with_skills else ["shell"]
    )


def test_active_skill_block_is_used_for_every_objective_with_one_system_message(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    skill_dir = (workspace / "skills" / "demo").resolve()
    repository.append_event(session, "skill.loaded", {"name": "demo"})
    adapter = FakeModelAdapter([ModelResponse(content="First"), ModelResponse(content="Second")])
    orchestrator = AgentOrchestrator(
        model=adapter,
        repository=repository,
        tools=shell_tools(workspace, skills=_skill_registry(workspace / "skills")),
        skills=_skill_registry(workspace / "skills"),
    )

    orchestrator.run(session, "First objective")
    result = orchestrator.run(session, "Second objective")

    assert result.status is SessionStatus.COMPLETED
    system_messages = [message for message in result.messages if message.role == "system"]
    assert len(system_messages) == 1
    assert result.messages[0] is system_messages[0]
    assert "Use the demo workflow." in (system_messages[0].content or "")
    assert len(adapter.requests) == 2
    for messages, _ in adapter.requests:
        assert messages[0].role == "system"
        prompt = messages[0].content or ""
        assert f"Active skill: demo\nSkill directory: {skill_dir}\n" in prompt
        assert "Use the demo workflow." in prompt


def test_skill_loaded_between_objectives_rewrites_the_system_message_in_place(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    adapter = FakeModelAdapter([ModelResponse(content="First"), ModelResponse(content="Second")])
    orchestrator = AgentOrchestrator(
        model=adapter,
        repository=repository,
        tools=shell_tools(workspace, skills=_skill_registry(workspace / "skills")),
        skills=_skill_registry(workspace / "skills"),
    )

    first = orchestrator.run(session, "First objective")
    repository.append_event(first, "skill.loaded", {"name": "demo"})
    second = orchestrator.run(first, "Second objective")

    system_messages = [message for message in second.messages if message.role == "system"]
    assert len(system_messages) == 1
    assert second.messages.index(system_messages[0]) == 0
    first_prompt = adapter.requests[0][0][0].content or ""
    assert "Available skills:" in first_prompt
    assert "Active skill:" not in first_prompt
    second_prompt = adapter.requests[1][0][0].content or ""
    assert "Available skills:" in second_prompt
    assert "Active skill: demo" in second_prompt
    assert "Use the demo workflow." in second_prompt


def test_active_skill_block_survives_auto_compaction(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    repository.append_event(session, "skill.loaded", {"name": "demo"})
    adapter = FakeModelAdapter(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="call-1",
                        name="shell",
                        arguments={"command": "printf compacted"},
                    ),
                ),
                usage=TokenUsage(prompt_tokens=80, completion_tokens=20, total_tokens=100),
            ),
            ModelResponse(
                content="Summary of work",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            ),
            ModelResponse(
                content="Done after compaction",
                usage=TokenUsage(prompt_tokens=30, completion_tokens=5, total_tokens=35),
            ),
        ]
    )
    orchestrator = AgentOrchestrator(
        model=adapter,
        repository=repository,
        tools=shell_tools(workspace, skills=_skill_registry(workspace / "skills")),
        skills=_skill_registry(workspace / "skills"),
        context_limit_tokens=100,
        compaction_threshold_percent=50,
        compaction_keep_recent_messages=2,
    )

    result = orchestrator.run(session, "Stay within context")

    assert result.status is SessionStatus.COMPLETED
    assert len([event for event in result.events if event.kind == "context.compacted"]) == 1
    assert result.messages[0].role == "system"
    assert "Active skill: demo" in (result.messages[0].content or "")
    assert "Use the demo workflow." in (result.messages[0].content or "")
    assert result.messages[1].content == f"{SUMMARY_PREFIX}\nSummary of work"
    compaction_messages, compaction_tools = adapter.requests[1]
    assert compaction_tools == ()
    assert compaction_messages[0].content == COMPACTION_PROMPT
    assert [message.role for message in compaction_messages[1:]] == ["user"]
    after_compaction_messages, _ = adapter.requests[2]
    assert "Active skill: demo" in (after_compaction_messages[0].content or "")
    assert "Use the demo workflow." in (after_compaction_messages[0].content or "")


def test_system_message_is_reused_when_the_active_skill_did_not_change(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    repository.append_event(session, "skill.loaded", {"name": "demo"})
    adapter = FakeModelAdapter(
        [
            _tool_response("call-1", "printf one"),
            ModelResponse(content="First"),
            ModelResponse(content="Second"),
        ]
    )
    orchestrator = AgentOrchestrator(
        model=adapter,
        repository=repository,
        tools=shell_tools(workspace, skills=_skill_registry(workspace / "skills")),
        skills=_skill_registry(workspace / "skills"),
    )

    orchestrator.run(session, "First objective")
    result = orchestrator.run(session, "Second objective")

    prompts = [messages[0] for messages, _ in adapter.requests]
    assert len(prompts) == 3
    assert len({id(prompt) for prompt in prompts}) == 1
    assert result.messages[0] is prompts[0]


@pytest.mark.parametrize(
    ("tool_name", "with_skills"),
    [("mystery", False), ("mystery", True), ("load_skill", False)],
)
def test_unknown_tool_name_fails_objective(
    tool_name: str,
    with_skills: bool,
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    skills = _skill_registry(workspace / "skills") if with_skills else None
    orchestrator = _orchestrator(
        repository,
        workspace,
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(id="call-1", name=tool_name, arguments={"name": "demo"}),
                )
            )
        ],
        skills=skills,
    )

    with pytest.raises(OrchestrationError, match=f"Unsupported tool: {tool_name}"):
        orchestrator.run(session, "Call an unknown tool")

    restored = repository.get_session(session.id)
    assert restored.status is SessionStatus.FAILED
    assert restored.events[-1].kind == "error"


def test_auto_compaction_runs_before_next_model_request_and_resumes(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    adapter = FakeModelAdapter(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="call-1",
                        name="shell",
                        arguments={"command": "printf compacted"},
                    ),
                ),
                usage=TokenUsage(prompt_tokens=80, completion_tokens=20, total_tokens=100),
            ),
            ModelResponse(
                content="Summary of work",
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            ),
            ModelResponse(
                content="Done after compaction",
                usage=TokenUsage(prompt_tokens=30, completion_tokens=5, total_tokens=35),
            ),
        ]
    )
    orchestrator = AgentOrchestrator(
        model=adapter,
        repository=repository,
        tools=shell_tools(workspace),
        context_limit_tokens=200,
        compaction_threshold_percent=50,
        compaction_keep_recent_messages=2,
    )
    events: list[ProgressEvent] = []

    result = orchestrator.run(session, "Stay within context", progress_handler=events.append)

    assert result.status is SessionStatus.COMPLETED
    assert [event.phase for event in events] == [
        "model.request",
        "model.response",
        "tool.start",
        "tool.finish",
        "compaction.start",
        "compaction.finish",
        "model.request",
        "model.response",
    ]
    compacted_events = [event for event in result.events if event.kind == "context.compacted"]
    assert len(compacted_events) == 1
    payload = compacted_events[0].payload
    assert payload["summary"] == "Summary of work"
    assert payload["replaced_messages"] == 1
    assert payload["usage"]["total_tokens"] == 15
    assert result.usage.total_tokens == 150
    progress = orchestrator.objective_progress(result)
    assert progress.iterations == 2
    assert len(adapter.requests) == 3
    compaction_messages, compaction_tools = adapter.requests[1]
    assert compaction_tools == ()
    assert compaction_messages[0].content == COMPACTION_PROMPT
    assert list(compaction_messages[1:]) == [
        ChatMessage(role="user", content="Stay within context")
    ]
    assert result.messages[1].content == f"{SUMMARY_PREFIX}\nSummary of work"
    assert result.messages[2].role == "assistant"
    assert result.messages[3].role == "tool"
    assert [tool.name for tool in adapter.requests[2][1]] == ["shell"]

    restored = repository.get_session(result.id)
    resumed = AgentOrchestrator(
        model=FakeModelAdapter([ModelResponse(content="Resumed")]),
        repository=repository,
        tools=shell_tools(workspace),
        context_limit_tokens=200,
        compaction_threshold_percent=50,
        compaction_keep_recent_messages=2,
    ).run(restored, "Next objective")

    assert resumed.status is SessionStatus.COMPLETED
    assert resumed.messages[-1].content == "Resumed"
    assert len([event for event in resumed.events if event.kind == "context.compacted"]) == 1


def test_compaction_failure_fails_objective_and_persists_error(
    data_dir: Path,
    workspace: Path,
) -> None:
    class FailingAdapter(ModelAdapter):
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages: object, tools: object = ()) -> ModelResponse:
            self.calls += 1
            if self.calls == 1:
                return ModelResponse(
                    tool_calls=(
                        ToolCall(
                            id="call-1",
                            name="shell",
                            arguments={"command": "printf compaction"},
                        ),
                    ),
                    usage=TokenUsage(prompt_tokens=80, completion_tokens=20, total_tokens=100),
                )
            raise ModelProviderError("Compaction provider down")

    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    orchestrator = AgentOrchestrator(
        model=FailingAdapter(),
        repository=repository,
        tools=shell_tools(workspace),
        context_limit_tokens=100,
        compaction_threshold_percent=50,
        compaction_keep_recent_messages=2,
    )

    with pytest.raises(
        OrchestrationError,
        match="Context compaction failed: Compaction provider down",
    ):
        orchestrator.run(session, "Fail compaction")

    restored = repository.get_session(session.id)
    assert restored.status is SessionStatus.FAILED
    assert restored.next_action == "failed"
    assert restored.events[-1].kind == "error"
    assert (
        restored.events[-1].payload["message"]
        == "Context compaction failed: Compaction provider down"
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {
            "context_limit_tokens": 100,
            "compaction_threshold_percent": 50,
            "auto_compaction": False,
        },
    ],
)
def test_compaction_is_skipped_below_threshold_or_when_disabled(
    kwargs: dict[str, object],
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    orchestrator = _orchestrator(
        repository,
        workspace,
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="call-1",
                        name="shell",
                        arguments={"command": "printf skipped"},
                    ),
                ),
                usage=TokenUsage(prompt_tokens=80, completion_tokens=20, total_tokens=100),
            ),
            ModelResponse(content="Done"),
        ],
        **kwargs,
    )
    events: list[ProgressEvent] = []

    result = orchestrator.run(session, "Skip compaction", progress_handler=events.append)

    assert result.status is SessionStatus.COMPLETED
    assert not [event for event in result.events if event.kind == "context.compacted"]
    assert [event.phase for event in events] == [
        "model.request",
        "model.response",
        "tool.start",
        "tool.finish",
        "model.request",
        "model.response",
    ]


def test_compaction_skipped_and_refused_while_approval_pending(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    pauser = _orchestrator(
        repository,
        data_dir,
        [_tool_response("call-1", "printf paused", tokens=100)],
        context_limit_tokens=100,
        compaction_threshold_percent=50,
    )

    paused = pauser.run(session, "Pause for approval")

    assert paused.next_action == "approval:call-1"
    assert not [event for event in paused.events if event.kind == "context.compacted"]
    restored = repository.get_session(session.id)
    resumed = _orchestrator(
        repository,
        data_dir,
        [ModelResponse(content="Approved")],
        context_limit_tokens=100,
        compaction_threshold_percent=50,
    )
    resumed.run(restored)
    assert restored.next_action == "approval:call-1"
    assert not [event for event in restored.events if event.kind == "context.compacted"]
    with pytest.raises(OrchestrationError, match="Cannot compact"):
        resumed.compact_session(restored)


def test_compact_session_compacts_on_demand_and_records_event(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    _orchestrator(
        repository,
        workspace,
        [ModelResponse(content="First answer", usage=TokenUsage(total_tokens=10))],
    ).run(session, "First objective")
    restored = repository.get_session(session.id)
    compactor = _orchestrator(
        repository,
        workspace,
        [
            ModelResponse(
                content="Manual summary",
                usage=TokenUsage(prompt_tokens=4, completion_tokens=2, total_tokens=6),
            )
        ],
        compaction_keep_recent_messages=1,
    )

    result = compactor.compact_session(restored)

    assert result.compacted is True
    assert result.replaced_messages == 1
    assert restored.usage.total_tokens == 16
    compacted_events = [event for event in restored.events if event.kind == "context.compacted"]
    assert len(compacted_events) == 1
    assert compacted_events[0].payload["summary"] == "Manual summary"
    assert restored.messages[1].content == f"{SUMMARY_PREFIX}\nManual summary"
    reloaded = repository.get_session(session.id)
    assert any(
        (message.content or "").startswith(SUMMARY_PREFIX)
        for message in reloaded.messages
    )


def test_orchestrator_has_no_concrete_provider_dependency() -> None:
    import fonck_agent.orchestrator as module

    assert not hasattr(module, "DeepSeekAdapter")
    assert ChatMessage(role="user", content="provider neutral").role == "user"


class _EchoTool(Tool):
    """A tool that exists only in the registry: the orchestrator knows nothing of it."""

    def __init__(self, *, requires_approval: bool = False) -> None:
        self._definition = ToolDefinition(
            name="echo",
            description="Echo a message back to the model.",
            parameters={
                "type": "object",
                "properties": {"message": {"type": "string", "minLength": 1}},
                "required": ["message"],
                "additionalProperties": False,
            },
        )
        self.requires_approval = requires_approval
        self.executions: list[dict[str, object]] = []

    @property
    def definition(self) -> ToolDefinition:
        return self._definition

    def execute(self, call: ToolCall, context: ToolContext) -> ToolOutcome:
        if self.requires_approval and context.approved is None:
            return ToolOutcome(
                content="",
                approval=ApprovalRequest(
                    tool="echo",
                    title="Echo approval",
                    details=(("Message", str(call.arguments["message"])),),
                ),
            )
        self.executions.append(dict(call.arguments))
        return ToolOutcome(
            content=json.dumps({"echo": call.arguments["message"]}),
            message="echo finished",
        )


def _registry_with(*tools: object) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    return registry


def _echo_response(call_id: str, arguments: dict[str, object]) -> ModelResponse:
    return ModelResponse(
        tool_calls=(ToolCall(id=call_id, name="echo", arguments=arguments),)
    )


def test_a_tool_registered_only_in_the_registry_is_dispatched(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    echo = _EchoTool()
    model = FakeModelAdapter(
        [_echo_response("call-1", {"message": "hello"}), ModelResponse(content="Done")]
    )
    orchestrator = AgentOrchestrator(
        model=model,
        repository=repository,
        tools=_registry_with(echo),
    )

    result = orchestrator.run(session, "Echo something")

    assert result.status is SessionStatus.COMPLETED
    assert echo.executions == [{"message": "hello"}]
    tool_message = next(message for message in result.messages if message.role == "tool")
    assert json.loads(tool_message.content) == {"echo": "hello"}
    assert [definition.name for definition in model.requests[0][1]] == ["echo"]


def test_argument_validation_failures_go_back_to_the_model(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    echo = _EchoTool()
    model = FakeModelAdapter(
        [
            _echo_response("call-1", {"message": ""}),
            _echo_response("call-2", {"message": "fixed"}),
            ModelResponse(content="Recovered"),
        ]
    )
    orchestrator = AgentOrchestrator(
        model=model,
        repository=repository,
        tools=_registry_with(echo),
    )

    result = orchestrator.run(session, "Echo something")

    assert result.status is SessionStatus.COMPLETED
    tool_messages = [message for message in result.messages if message.role == "tool"]
    assert json.loads(tool_messages[0].content) == {
        "error": "message must be at least 1 characters long"
    }
    assert json.loads(tool_messages[1].content) == {"echo": "fixed"}
    assert echo.executions == [{"message": "fixed"}]


def test_a_generic_tool_approval_pause_resumes_with_the_stored_decision(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    echo = _EchoTool(requires_approval=True)
    first = AgentOrchestrator(
        model=FakeModelAdapter([_echo_response("call-1", {"message": "gated"})]),
        repository=repository,
        tools=_registry_with(echo),
    )

    paused = first.run(session, "Echo with approval")

    assert paused.next_action == "approval:call-1"
    assert echo.executions == []
    restored = repository.get_session(session.id)
    second = AgentOrchestrator(
        model=FakeModelAdapter([ModelResponse(content="Approved and echoed")]),
        repository=repository,
        tools=_registry_with(echo),
    )
    requests: list[ApprovalRequest] = []

    def approve(request: ApprovalRequest) -> bool:
        requests.append(request)
        return True

    resumed = second.run(restored, approval_handler=approve)

    assert resumed.status is SessionStatus.COMPLETED
    assert [request.title for request in requests] == ["Echo approval"]
    assert echo.executions == [{"message": "gated"}]
    assert len([message for message in resumed.messages if message.role == "tool"]) == 1
