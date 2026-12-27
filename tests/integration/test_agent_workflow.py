import json
import re
import shlex
import sys
from pathlib import Path

import pytest
from support import (
    FakeBrowserBackend,
    FakePage,
    browser_tools,
    make_settings,
    shell_tools,
)

import fonck_agent
from fonck_agent.chat import SKILL_EXECUTION_PROMPT, ChatInterface, scripted_input
from fonck_agent.cli import build_runtime
from fonck_agent.commands import command_names
from fonck_agent.compaction import SUMMARY_PREFIX
from fonck_agent.config import load_settings
from fonck_agent.models.base import ModelResponse, TokenUsage, ToolCall
from fonck_agent.models.fake import FakeModelAdapter
from fonck_agent.orchestrator import SYSTEM_PROMPT, AgentOrchestrator
from fonck_agent.sessions.models import SessionStatus
from fonck_agent.sessions.repository import SQLiteSessionRepository
from fonck_agent.skills import SkillRegistry
from fonck_agent.terminal import ConsoleAction, KeyDecoder, TerminalConsole

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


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
            tools=shell_tools(workspace),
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
        ModelResponse(
            content="Skill objective started",
            usage=TokenUsage(prompt_tokens=10, completion_tokens=3, total_tokens=13),
        ),
        _call("call-1", _write(workspace / "note.txt", "hello")),
        ModelResponse(
            content="Note created",
            usage=TokenUsage(prompt_tokens=12, completion_tokens=4, total_tokens=16),
        ),
        ModelResponse(
            content="Answer after unload",
            usage=TokenUsage(prompt_tokens=8, completion_tokens=2, total_tokens=10),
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
        tools=shell_tools(workspace, skills=skills),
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
                    "/load-skill",
                    "1",
                    "Create note",
                    "/unload-skill",
                    "Objective after unload",
                    "/skills",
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
    old_session_prompt = adapter.requests[0][0][0].content or ""
    assert adapter.requests[0][0][-1].content == SKILL_EXECUTION_PROMPT.format(
        name="demo-skill"
    )
    assert old_session_prompt.startswith(SYSTEM_PROMPT)
    assert f"Active skill: demo-skill\nSkill directory: {skill_dir.resolve()}\n" in (
        old_session_prompt
    )
    assert "Follow the integration steps." in old_session_prompt
    assert "Active skill: demo-skill (binding until another skill is loaded or /unload-skill)" in (
        output
    )
    after_unload_prompt = adapter.requests[3][0][0].content or ""
    assert "Active skill:" not in after_unload_prompt
    assert "Follow the integration steps." not in after_unload_prompt
    rendered = "\n".join(output)
    assert (
        'Skill "demo-skill" is no longer binding. Use /skills to see the current state.'
        in rendered
    )
    assert not any("(active)" in line for line in output)
    assert f'Skill "demo-skill" loaded from {skill_dir.resolve()}' in rendered
    assert "[iter 1/1000] requesting deepseek-api/deepseek-flash…" in rendered
    assert "running shell:" in rendered
    assert "shell finished (exit 0" in rendered
    assert "[iter 1/1000] compacting context…" in rendered
    assert "context compacted (1 messages summarized)" in rendered
    assert any(
        line.startswith(
            f"session {session.id} | fonck {fonck_agent.__version__} "
            "| deepseek-api/deepseek-flash |"
        )
        for line in output
    )
    assert chat.session is not None
    new_id = chat.session.id
    assert new_id != session.id
    assert any(
        line.startswith(
            f"session {new_id} | fonck {fonck_agent.__version__} "
            "| deepseek-api/deepseek-flash |"
        )
        for line in output
    )
    assert rendered.count(f"Resume with: fonck resume {new_id}") == 1
    assert rendered.count(f"Session: {new_id}") == 2

    old_session = SQLiteSessionRepository(data_dir / "sessions.db").get_session(session.id)
    assert old_session.objectives == [
        SKILL_EXECUTION_PROMPT.format(name="demo-skill"),
        "Create note",
        "Objective after unload",
    ]
    assert old_session.status.value == "completed"
    assert old_session.messages[1].content.startswith('Skill "demo-skill" loaded.')
    assert any(event.kind == "skill.loaded" for event in old_session.events)
    assert any(event.kind == "skill.unloaded" for event in old_session.events)

    new_session = repository.get_session(new_id)
    assert new_session.objectives == ["First big objective", "Second objective after compaction"]
    new_session_prompt = new_session.messages[0].content or ""
    assert "Active skill:" not in new_session_prompt
    assert "Follow the integration steps." not in new_session_prompt
    assert not [event for event in new_session.events if event.kind == "skill.loaded"]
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
            tools=shell_tools(workspace, skills=skills),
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
    assert resumed_old.objectives == [
        SKILL_EXECUTION_PROMPT.format(name="demo-skill"),
        "Create note",
        "Objective after unload",
        "Follow up",
    ]
    assert resumed_old.status.value == "completed"


def test_active_skill_loaded_by_tool_survives_compaction(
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
    adapter = FakeModelAdapter(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(id="skill-1", name="load_skill", arguments={"name": "demo-skill"}),
                ),
                usage=TokenUsage(prompt_tokens=900, completion_tokens=200, total_tokens=1100),
            ),
            ModelResponse(
                content="Summary of the skill work",
                usage=TokenUsage(prompt_tokens=20, completion_tokens=5, total_tokens=25),
            ),
            ModelResponse(
                content="Followed the skill after compaction",
                usage=TokenUsage(prompt_tokens=30, completion_tokens=5, total_tokens=35),
            ),
        ]
    )
    orchestrator = AgentOrchestrator(
        model=adapter,
        repository=repository,
        tools=shell_tools(workspace, skills=skills),
        skills=skills,
        context_limit_tokens=2000,
        compaction_threshold_percent=50,
        compaction_keep_recent_messages=2,
    )
    output: list[str] = []
    chat = ChatInterface(
        repository=repository,
        orchestrator=orchestrator,
        input_fn=scripted_input(iter(["Apply the relevant skill", "/exit"])),
        output=output.append,
        model_label="deepseek-api/deepseek-flash",
        skills=skills,
    )

    chat.run(session)

    assert "Followed the skill after compaction" in output
    before_load, before_load_tools = adapter.requests[0]
    assert before_load[0].content is not None
    assert before_load[0].content.startswith(SYSTEM_PROMPT)
    assert "Active skill:" not in before_load[0].content
    assert [tool.name for tool in before_load_tools] == ["shell", "load_skill"]
    after_compaction, after_compaction_tools = adapter.requests[2]
    prompt = after_compaction[0].content or ""
    assert f"Active skill: demo-skill\nSkill directory: {skill_dir.resolve()}\n" in prompt
    assert "Follow the integration steps." in prompt
    assert after_compaction[1].content == f"{SUMMARY_PREFIX}\nSummary of the skill work"
    assert [tool.name for tool in after_compaction_tools] == ["shell", "load_skill"]
    persisted = repository.get_session(session.id)
    assert persisted.status.value == "completed"
    assert len([event for event in persisted.events if event.kind == "context.compacted"]) == 1
    assert len([event for event in persisted.events if event.kind == "skill.loaded"]) == 1
    assert len(adapter.requests) == 3


class _NoopInput:
    def fileno(self) -> int:
        return 0


class _CaptureOutput:
    def __init__(self) -> None:
        self.data = ""

    def write(self, text: str) -> None:
        self.data += text

    def flush(self) -> None:
        pass


class _ScriptedTerminal(TerminalConsole):
    """A TerminalConsole driven by scripted keystrokes instead of a real tty."""

    def __init__(self, keys: bytes, output: _CaptureOutput) -> None:
        super().__init__(_NoopInput(), output)
        self._keys = list(KeyDecoder().decode(keys))

    def start(self) -> None:
        self._started = True

    def poll(self, timeout: float) -> list[ConsoleAction]:
        self._drain_events()
        if not self._keys:
            return [ConsoleAction("exit")]
        action = self._handle_key(self._keys.pop(0))
        self._render_if_needed()
        return [action] if action is not None else []


def test_command_completion_runs_the_selected_command(
    data_dir: Path,
    workspace: Path,
) -> None:
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    output = _CaptureOutput()
    # "/he" narrows the drop-down to /help, Enter completes and runs it
    console = _ScriptedTerminal(b"/he\r", output)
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

    text = _ANSI.sub("", output.data)
    assert "> /help" in text
    assert "Show this help" in text
    for name in command_names():
        assert name in text
    assert session.events == []


_ECHO_TOOL_SOURCE = '''from __future__ import annotations

from pathlib import Path

from fonck_agent.models.base import ToolCall, ToolDefinition
from fonck_agent.tools.base import Tool, ToolContext, ToolOutcome

LOG = Path({log!r})


class EchoTool(Tool):
    definition = ToolDefinition(
        name="echo",
        description="Echo the provided text back to the model.",
        parameters={{
            "type": "object",
            "properties": {{"text": {{"type": "string", "minLength": 1}}}},
            "required": ["text"],
            "additionalProperties": False,
        }},
    )

    def execute(self, call: ToolCall, context: ToolContext) -> ToolOutcome:
        with LOG.open("a", encoding="utf-8") as handle:
            handle.write(call.arguments["text"] + "\\n")
        return ToolOutcome(content=f"echo: {{call.arguments['text']}}", message="echo done")


def register(registry) -> None:
    registry.register(EchoTool())
'''


def _write_llm_config(data_dir: Path) -> None:
    config_file = data_dir / "llm" / "config.json"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(
        json.dumps(
            {
                "providers": {
                    "deepseek-api": {
                        "base_url": "https://api.deepseek.com",
                        "models": ["deepseek-flash"],
                    }
                },
                "default_provider": "deepseek-api",
                "default_model": "deepseek-flash",
            }
        ),
        encoding="utf-8",
    )


def test_user_tool_in_data_dir_runs_through_the_loop(
    data_dir: Path,
    workspace: Path,
) -> None:
    """The M4 readiness demo: a tool module plus register() is the whole change."""
    tools_dir = data_dir / "tools"
    tools_dir.mkdir(parents=True)
    log = workspace / "echo.log"
    (tools_dir / "echo_tool.py").write_text(_ECHO_TOOL_SOURCE.format(log=str(log)))
    _write_llm_config(data_dir)

    settings = load_settings(workspace=workspace, data_dir=data_dir, require_api_key=False)
    model = FakeModelAdapter(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(id="call-1", name="echo", arguments={"text": "FONCK_TOOL_OK"}),
                ),
                usage=TokenUsage(
                    prompt_tokens=8,
                    completion_tokens=2,
                    total_tokens=10,
                    cache_hit_tokens=0,
                    cache_miss_tokens=8,
                ),
            ),
            ModelResponse(content="The echo tool replied."),
        ]
    )
    runtime = build_runtime(settings, model=model)
    session = runtime.repository.create_session(workspace)

    runtime.orchestrator.run(session, "Use the echo tool")

    exposed = {definition.name: definition for definition in model.requests[0][1]}
    assert "echo" in exposed
    assert exposed["echo"].description == "Echo the provided text back to the model."
    assert log.read_text() == "FONCK_TOOL_OK\n"
    tool_messages = [message for message in model.requests[1][0] if message.role == "tool"]
    assert tool_messages[-1].content == "echo: FONCK_TOOL_OK"
    assert session.objectives == ["Use the echo tool"]
    assert session.status is SessionStatus.COMPLETED
    assert session.next_action == "completed"


_PAGE_URL = "https://example.com/"
_DISALLOW_ALL_ROBOTS = "User-agent: *\nDisallow: /\n"


def _browser_call(call_id: str, tool: str) -> ModelResponse:
    arguments = (
        {"action": "open", "url": _PAGE_URL} if tool == "browser" else {"url": _PAGE_URL}
    )
    return ModelResponse(
        tool_calls=(ToolCall(id=call_id, name=tool, arguments=arguments),)
    )


def _example_backend() -> FakeBrowserBackend:
    return FakeBrowserBackend(
        pages={_PAGE_URL: FakePage(title="Example Domain", body="Example body text")}
    )


def _tool_messages(model: FakeModelAdapter) -> str:
    messages = [message for message in model.requests[-1][0] if message.role == "tool"]
    return messages[-1].content


@pytest.mark.parametrize("tool", ["browser", "crawl"])
def test_browser_tools_deliver_page_content_to_the_model(
    tool: str,
    data_dir: Path,
    workspace: Path,
) -> None:
    backend = _example_backend()
    settings = make_settings(workspace, browser_trusted_hosts=("example.com",))
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    model = FakeModelAdapter(
        [
            _browser_call("call-1", tool),
            ModelResponse(content="The page says: Example body text"),
        ]
    )
    orchestrator = AgentOrchestrator(
        model=model,
        repository=repository,
        tools=browser_tools(workspace, settings=settings, backend=backend),
    )

    orchestrator.run(session, f"Use {tool} on {_PAGE_URL}")

    assert "Example body text" in _tool_messages(model)
    assert backend.opened == [_PAGE_URL]
    kinds = [event.kind for event in session.events]
    assert f"{tool}.result" in kinds
    assert session.status is SessionStatus.COMPLETED


@pytest.mark.parametrize("tool", ["browser", "crawl"])
def test_browser_tools_refuse_a_robots_disallowed_url(
    tool: str,
    data_dir: Path,
    workspace: Path,
) -> None:
    backend = _example_backend()
    settings = make_settings(workspace, browser_trusted_hosts=("example.com",))
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    model = FakeModelAdapter(
        [
            _browser_call("call-1", tool),
            ModelResponse(content="That page is off limits."),
        ]
    )
    orchestrator = AgentOrchestrator(
        model=model,
        repository=repository,
        tools=browser_tools(
            workspace,
            settings=settings,
            backend=backend,
            robots_text=_DISALLOW_ALL_ROBOTS,
        ),
    )

    orchestrator.run(session, f"Use {tool} on {_PAGE_URL}")

    content = _tool_messages(model)
    assert "robots" in content
    assert "Example body text" not in content
    assert backend.opened == []
    assert session.status is SessionStatus.COMPLETED


@pytest.mark.parametrize("tool", ["browser", "crawl"])
def test_untrusted_host_pauses_for_approval_and_resumes(
    tool: str,
    data_dir: Path,
    workspace: Path,
) -> None:
    backend = _example_backend()
    settings = make_settings(workspace)
    repository = SQLiteSessionRepository(data_dir / "sessions.db")
    session = repository.create_session(workspace)
    model = FakeModelAdapter(
        [
            _browser_call("call-1", tool),
            ModelResponse(content="The page says: Example body text"),
        ]
    )
    orchestrator = AgentOrchestrator(
        model=model,
        repository=repository,
        tools=browser_tools(workspace, settings=settings, backend=backend),
    )

    paused = orchestrator.run(session, f"Use {tool} on {_PAGE_URL}")

    assert paused.next_action == "approval:call-1"
    assert backend.opened == []

    restored = repository.get_session(session.id)
    resumed_model = FakeModelAdapter([ModelResponse(content="Approved and read.")])
    resumed = AgentOrchestrator(
        model=resumed_model,
        repository=repository,
        tools=browser_tools(workspace, settings=settings, backend=backend),
    )
    resumed.run(restored, approval_handler=lambda request: True)

    assert "Example body text" in _tool_messages(resumed_model)
    assert restored.status is SessionStatus.COMPLETED
    assert f"{tool}.result" in [event.kind for event in restored.events]
