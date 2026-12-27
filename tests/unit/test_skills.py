import json
from pathlib import Path

import pytest

from fonck_agent.models.base import ToolCall
from fonck_agent.sessions.models import Session
from fonck_agent.skills import SkillError, SkillNotFoundError, SkillRegistry
from fonck_agent.tools.base import ToolContext
from fonck_agent.tools.skills import SkillToolAdapter


def _write_skill(root: Path, name: str, content: str, *, dir_name: str | None = None) -> Path:
    directory = root / (dir_name or name)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text(content, encoding="utf-8")
    return directory


@pytest.mark.parametrize(
    ("content", "dir_name", "expected_name", "expected_description", "body_fragment"),
    [
        (
            (
                "---\n"
                "name: spec-driven-development\n"
                'description: "Spec-driven development workflow"\n'
                "metadata:\n"
                "  author: Cline\n"
                "compatibility: claude\n"
                "allowed-tools: Read, Write\n"
                "---\n"
                "# Spec driven\n"
                "Follow the workflow.\n"
            ),
            None,
            "spec-driven-development",
            "Spec-driven development workflow",
            "Follow the workflow.",
        ),
        (
            "---\nname: quoted\ndescription: 'Single quoted summary'\n---\nBody\n",
            None,
            "quoted",
            "Single quoted summary",
            "Body",
        ),
        (
            "---\nname: no-description\n---\nFirst body line\nSecond line\n",
            None,
            "no-description",
            "First body line",
            "Second line",
        ),
        (
            "# No front matter\nSecond line\n",
            "plain-skill",
            "plain-skill",
            "# No front matter",
            "Second line",
        ),
    ],
)
def test_skill_discovery_parses_front_matter_and_body(
    content: str,
    dir_name: str | None,
    expected_name: str,
    expected_description: str,
    body_fragment: str,
    tmp_path: Path,
) -> None:
    root = tmp_path / "skills"
    directory = _write_skill(root, expected_name, content, dir_name=dir_name)
    registry = SkillRegistry([root])

    skills = registry.list_skills()

    assert [skill.name for skill in skills] == [expected_name]
    skill = skills[0]
    assert skill.description == expected_description
    assert body_fragment in skill.body
    assert skill.directory == directory.resolve()
    assert skill.path == (directory / "SKILL.md").resolve()


def test_non_skill_directories_and_invalid_names_are_ignored(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    _write_skill(root, "valid", "---\nname: valid\ndescription: ok\n---\nBody\n")
    (root / "empty-dir").mkdir(parents=True)
    _write_skill(root, "ignored", "Body\n", dir_name="bad name")
    _write_skill(root, "broken", "---\nname: bad/name\ndescription: invalid\n---\nBody\n")

    skills = SkillRegistry([root]).list_skills()

    assert [skill.name for skill in skills] == ["valid"]


def test_later_root_overrides_earlier_root(tmp_path: Path) -> None:
    user_root = tmp_path / "user"
    workspace_root = tmp_path / "workspace"
    _write_skill(user_root, "demo", "---\nname: demo\ndescription: user version\n---\nUser\n")
    _write_skill(
        workspace_root,
        "demo",
        "---\nname: demo\ndescription: workspace version\n---\nWorkspace\n",
    )

    registry = SkillRegistry([user_root, workspace_root])

    assert registry.get("demo").description == "workspace version"
    assert registry.get("demo").directory == (workspace_root / "demo").resolve()


def test_missing_roots_yield_no_skills(tmp_path: Path) -> None:
    assert SkillRegistry([tmp_path / "missing"]).list_skills() == []


def test_get_reports_missing_skill_and_missing_skill_file(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    root.mkdir()
    registry = SkillRegistry([root])

    with pytest.raises(SkillNotFoundError, match="Skill not found: unknown"):
        registry.get("unknown")

    (root / "empty").mkdir()
    with pytest.raises(SkillNotFoundError, match="SKILL.md"):
        registry.get("empty")


@pytest.mark.parametrize("name", ["../escape", "a/b", "..", ".", "bad name"])
def test_get_rejects_path_traversal_names(name: str, tmp_path: Path) -> None:
    with pytest.raises(SkillError, match="Invalid skill name"):
        SkillRegistry([tmp_path]).get(name)


def test_get_rejects_malformed_skill_name_in_front_matter(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    _write_skill(root, "broken", "---\nname: \"bad name\"\ndescription: x\n---\nBody\n")

    with pytest.raises(SkillError, match="Invalid skill name"):
        SkillRegistry([root]).get("broken")

def _adapter_context(workspace: Path, phases: list[str]) -> ToolContext:
    return ToolContext(
        session=Session.new(workspace),
        workspace=workspace,
        emit=lambda event: phases.append(event.phase),
    )


def test_adapter_loads_a_skill_and_records_the_loaded_event(
    workspace: Path,
    tmp_path: Path,
) -> None:
    root = tmp_path / "skills"
    directory = _write_skill(
        root,
        "demo",
        "---\nname: demo\ndescription: Demo skill\n---\nUse the demo workflow.\n",
    )
    phases: list[str] = []
    call = ToolCall(id="call-7", name="load_skill", arguments={"name": "demo"})

    outcome = SkillToolAdapter(SkillRegistry([root])).execute(
        call, _adapter_context(workspace, phases)
    )

    payload = json.loads(outcome.content)
    assert payload["name"] == "demo"
    assert payload["directory"] == str(directory)
    assert payload["body"].strip() == "Use the demo workflow."
    assert payload["instructions"].startswith("This skill is now the active skill")
    assert outcome.message == "skill loaded: demo"
    assert phases == ["tool.start"]
    assert [event.kind for event in outcome.events] == ["skill.loaded"]
    assert outcome.events[0].payload == {
        "name": "demo",
        "path": str(directory / "SKILL.md"),
        "tool_call_id": "call-7",
    }


@pytest.mark.parametrize(
    ("arguments", "expected_error"),
    [
        ({"name": "missing"}, "Skill not found: missing"),
        ({"name": "   "}, "load_skill requires a non-empty skill name"),
    ],
)
def test_adapter_reports_failures_as_model_content_without_an_event(
    workspace: Path,
    tmp_path: Path,
    arguments: dict[str, str],
    expected_error: str,
) -> None:
    root = tmp_path / "skills"
    _write_skill(
        root, "demo", "---\nname: demo\ndescription: Demo skill\n---\nBody.\n"
    )
    phases: list[str] = []
    call = ToolCall(id="call-8", name="load_skill", arguments=arguments)

    outcome = SkillToolAdapter(SkillRegistry([root])).execute(
        call, _adapter_context(workspace, phases)
    )

    assert json.loads(outcome.content) == {"error": expected_error}
    assert outcome.message == "skill load failed"
    assert outcome.events == ()
