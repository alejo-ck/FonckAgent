import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

import fonck_agent
from fonck_agent import cli, selfupdate

runner = CliRunner()


def _llm_files(data_dir: Path) -> tuple[Path, Path]:
    llm_config_file = data_dir / "llm" / "config.json"
    llm_keys_file = data_dir / "secrets" / "llm_keys.json"
    return llm_config_file, llm_keys_file


def _write_llm_config(data_dir: Path) -> Path:
    llm_config_file, _ = _llm_files(data_dir)
    llm_config_file.parent.mkdir(parents=True, exist_ok=True)
    llm_config_file.write_text(
        json.dumps(
            {
                "providers": {
                    "deepseek-api": {
                        "base_url": "https://api.deepseek.com",
                        "models": ["deepseek-flash", "deepseek-chat", "deepseek-reasoner"],
                    }
                },
                "default_provider": "deepseek-api",
                "default_model": "deepseek-flash",
            }
        ),
        encoding="utf-8",
    )
    return llm_config_file


def _error_output(result: object) -> str:
    output = getattr(result, "output", "") or ""
    stderr = getattr(result, "stderr", "") or ""
    return output + stderr


def test_build_skill_registry_reads_only_the_data_dir_skills_folder(
    tmp_path: Path,
    data_dir: Path,
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / ".fonck" / "skills").mkdir(parents=True)
    _write_llm_config(data_dir)
    config_file.write_text(
        f'trusted_roots = [{json.dumps(str(workspace))}]\nskill_roots = ["{tmp_path}"]\n',
        encoding="utf-8",
    )
    settings = cli.load_settings(workspace=workspace, require_api_key=False)

    registry = cli.build_skill_registry(settings)

    assert registry.roots == ((data_dir / "skills").resolve(),)


def test_help_displays_cli_name() -> None:
    result = runner.invoke(cli.app, ["--help"])

    assert result.exit_code == 0
    assert "FonckAgent" in result.output


def test_bare_command_starts_new_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    called = False

    def start() -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(cli, "start_new_chat", start)
    result = runner.invoke(cli.app)

    assert result.exit_code == 0
    assert called is True


def test_sessions_command_uses_session_workflow(monkeypatch: pytest.MonkeyPatch) -> None:
    called = False

    def show() -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(cli, "show_sessions", show)
    result = runner.invoke(cli.app, ["sessions"])

    assert result.exit_code == 0
    assert called is True


def test_resume_command_passes_session_id(monkeypatch: pytest.MonkeyPatch) -> None:
    resumed: list[str] = []
    monkeypatch.setattr(cli, "resume_chat", resumed.append)

    result = runner.invoke(cli.app, ["resume", "session-123"])

    assert result.exit_code == 0
    assert resumed == ["session-123"]


def test_models_select_sets_active_provider_and_model(
    config_file: Path,
    data_dir: Path,
) -> None:
    llm_config_file = _write_llm_config(data_dir)

    result = runner.invoke(
        cli.app, ["models", "select", "deepseek-api", "deepseek-chat"]
    )

    assert result.exit_code == 0
    assert "Active model set to deepseek-api/deepseek-chat" in result.output
    data = json.loads(llm_config_file.read_text(encoding="utf-8"))
    assert data["active_provider"] == "deepseek-api"
    assert data["active_model"] == "deepseek-chat"


def test_models_add_bootstraps_config_file_from_first_provider(
    config_file: Path,
    data_dir: Path,
) -> None:
    llm_config_file, _ = _llm_files(data_dir)

    result = runner.invoke(
        cli.app,
        [
            "models",
            "add",
            "deepseek-api",
            "https://api.deepseek.com",
            "deepseek-flash,deepseek-chat",
        ],
    )

    assert result.exit_code == 0
    data = json.loads(llm_config_file.read_text(encoding="utf-8"))
    assert data == {
        "providers": {
            "deepseek-api": {
                "base_url": "https://api.deepseek.com",
                "models": ["deepseek-flash", "deepseek-chat"],
            }
        },
        "default_provider": "deepseek-api",
        "default_model": "deepseek-flash",
    }


def test_models_add_requires_a_model_for_the_first_provider(
    config_file: Path,
    data_dir: Path,
) -> None:
    llm_config_file, _ = _llm_files(data_dir)

    result = runner.invoke(
        cli.app, ["models", "add", "deepseek-api", "https://api.deepseek.com"]
    )

    assert result.exit_code != 0
    assert "Provide at least one model" in _error_output(result)
    assert not llm_config_file.exists()


def test_models_add_second_provider_preserves_defaults(
    config_file: Path,
    data_dir: Path,
) -> None:
    llm_config_file, _ = _llm_files(data_dir)
    assert (
        runner.invoke(
            cli.app,
            ["models", "add", "deepseek-api", "https://api.deepseek.com", "deepseek-flash"],
        ).exit_code
        == 0
    )

    result = runner.invoke(
        cli.app, ["models", "add", "openai", "https://api.openai.com/v1"]
    )

    assert result.exit_code == 0
    data = json.loads(llm_config_file.read_text(encoding="utf-8"))
    assert data["default_provider"] == "deepseek-api"
    assert data["default_model"] == "deepseek-flash"
    assert set(data["providers"]) == {"deepseek-api", "openai"}
    assert data["providers"]["openai"] == {
        "base_url": "https://api.openai.com/v1",
        "models": [],
    }


def test_models_edit_updates_provider_positional_arguments(
    config_file: Path,
    data_dir: Path,
) -> None:
    llm_config_file = _write_llm_config(data_dir)

    result = runner.invoke(
        cli.app,
        [
            "models",
            "edit",
            "deepseek-api",
            "https://api.deepseek.com/v1",
            "deepseek-chat,deepseek-reasoner",
        ],
    )

    assert result.exit_code == 0
    data = json.loads(llm_config_file.read_text(encoding="utf-8"))
    assert data["providers"]["deepseek-api"] == {
        "base_url": "https://api.deepseek.com/v1",
        "models": ["deepseek-chat", "deepseek-reasoner"],
    }


def test_models_remove_clears_defaults_and_active_selection(
    config_file: Path,
    data_dir: Path,
) -> None:
    llm_config_file = _write_llm_config(data_dir)

    result = runner.invoke(cli.app, ["models", "remove", "deepseek-api"])

    assert result.exit_code == 0
    data = json.loads(llm_config_file.read_text(encoding="utf-8"))
    assert data["providers"] == {}
    assert data["default_provider"] == ""
    assert data["default_model"] == ""
    assert "active_provider" not in data
    assert "active_model" not in data


def test_models_list_reports_missing_config_file(
    data_dir: Path,
) -> None:
    result = runner.invoke(cli.app, ["models", "list"])

    assert result.exit_code != 0
    assert "LLM config file not found" in _error_output(result)
    assert "fonck models add" in _error_output(result)


def test_models_select_reports_missing_config_file(
    data_dir: Path,
) -> None:
    result = runner.invoke(
        cli.app, ["models", "select", "deepseek-api", "deepseek-flash"]
    )

    assert result.exit_code != 0
    assert "LLM config file not found" in _error_output(result)


def test_model_command_is_no_longer_available() -> None:
    result = runner.invoke(
        cli.app, ["model", "select", "deepseek-api", "deepseek-flash"]
    )

    assert result.exit_code != 0


def test_models_key_stores_api_key_with_restricted_permissions(
    config_file: Path,
    data_dir: Path,
) -> None:
    _write_llm_config(data_dir)
    _, llm_keys_file = _llm_files(data_dir)

    result = runner.invoke(cli.app, ["models", "key", "deepseek-api", "secret-key"])

    assert result.exit_code == 0
    assert "API key stored for deepseek-api" in result.output
    assert json.loads(llm_keys_file.read_text(encoding="utf-8")) == {
        "deepseek-api": {"api_key": "secret-key"}
    }
    assert llm_keys_file.stat().st_mode & 0o077 == 0


def test_models_key_prompts_when_key_is_omitted(
    config_file: Path,
    data_dir: Path,
) -> None:
    _write_llm_config(data_dir)
    _, llm_keys_file = _llm_files(data_dir)

    result = runner.invoke(
        cli.app, ["models", "key", "deepseek-api"], input="prompted-key\n"
    )

    assert result.exit_code == 0
    assert json.loads(llm_keys_file.read_text(encoding="utf-8")) == {
        "deepseek-api": {"api_key": "prompted-key"}
    }


def test_models_key_rejects_unknown_provider(
    config_file: Path,
    data_dir: Path,
) -> None:
    _write_llm_config(data_dir)

    result = runner.invoke(cli.app, ["models", "key", "unknown-provider", "secret-key"])

    assert result.exit_code != 0
    assert "Unknown provider: unknown-provider" in _error_output(result)


@pytest.mark.parametrize("args", [["--version"]])
def test_version_flag_prints_version_without_creating_a_session_database(
    args: list[str],
    data_dir: Path,
) -> None:
    result = runner.invoke(cli.app, args)

    assert result.exit_code == 0
    assert result.output.strip() == f"fonck {fonck_agent.__version__}"
    assert not (data_dir / "sessions.db").exists()


def test_repo_run_never_shells_out_to_uv(
    config_file: Path,
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_llm_config(data_dir)
    monkeypatch.delenv("FONCK_NO_AUTO_UPDATE", raising=False)
    calls: list[list[str]] = []

    def forbidden_runner(args, **kwargs):
        calls.append(list(args))
        raise AssertionError("uv must not run from a repository checkout")

    monkeypatch.setattr(selfupdate.subprocess, "run", forbidden_runner)

    result = runner.invoke(cli.app, ["models", "show"])

    assert result.exit_code == 0
    assert calls == []


def test_build_tools_registers_built_ins_before_user_tools(
    data_dir: Path,
    config_file: Path,
    workspace: Path,
) -> None:
    _write_llm_config(data_dir)
    tools_dir = data_dir / "tools"
    tools_dir.mkdir(parents=True)
    (tools_dir / "aaa.py").write_text(
        (
            "from fonck_agent.models.base import ToolDefinition\n"
            "from fonck_agent.tools.base import Tool, ToolOutcome\n"
            "\n"
            "class AaaTool(Tool):\n"
            "    definition = ToolDefinition(\n"
            "        name='aaa',\n"
            "        description='First user tool by filename.',\n"
            "        parameters={'type': 'object', 'properties': {}},\n"
            "    )\n"
            "\n"
            "    def execute(self, call, context):\n"
            "        return ToolOutcome(content='')\n"
            "\n"
            "def register(registry):\n"
            "    registry.register(AaaTool())\n"
        ),
        encoding="utf-8",
    )
    settings = cli.load_settings(workspace=workspace, require_api_key=False)

    registry = cli.build_tools(settings)

    assert registry.names() == ("shell", "load_skill", "browser", "crawl", "aaa")
    assert registry.sources() == {
        "shell": "built-in",
        "load_skill": "built-in",
        "browser": "built-in",
        "crawl": "built-in",
        "aaa": "user:aaa.py",
    }


def test_tools_command_lists_built_in_and_user_tools(
    data_dir: Path,
    workspace: Path,
) -> None:
    _write_llm_config(data_dir)
    tools_dir = data_dir / "tools"
    tools_dir.mkdir(parents=True)
    (tools_dir / "echo.py").write_text(
        (
            "from fonck_agent.models.base import ToolDefinition\n"
            "from fonck_agent.tools.base import Tool, ToolOutcome\n"
            "\n"
            "class EchoTool(Tool):\n"
            "    definition = ToolDefinition(\n"
            "        name='echo',\n"
            "        description='Echo a message.',\n"
            "        parameters={'type': 'object', 'properties': {}},\n"
            "    )\n"
            "\n"
            "    def execute(self, call, context):\n"
            "        return ToolOutcome(content='')\n"
            "\n"
            "def register(registry):\n"
            "    registry.register(EchoTool())\n"
        ),
        encoding="utf-8",
    )
    (tools_dir / "broken.py").write_text("raise RuntimeError('bad tool')\n", encoding="utf-8")
    result = runner.invoke(cli.app, ["tools"])

    assert result.exit_code == 0
    lines = result.output.splitlines()
    assert "Skipping user tool" in result.output
    assert any(line.startswith("shell") and "built-in" in line for line in lines)
    assert any(line.startswith("load_skill") and "built-in" in line for line in lines)
    assert any(line.startswith("browser") and "built-in" in line for line in lines)
    assert any(line.startswith("crawl") and "built-in" in line for line in lines)
    assert any(line.startswith("echo") and "user:echo.py" in line for line in lines)
    assert not any("(disabled)" in line for line in lines)



class _FakeChromium:
    """Stands in for PlaywrightBackend so a test can watch it being built and closed."""

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


def test_built_in_browser_tools_start_no_browser_until_they_are_called(
    data_dir: Path,
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_llm_config(data_dir)
    built: list[_FakeChromium] = []

    def build(**kwargs: object) -> _FakeChromium:
        backend = _FakeChromium(**kwargs)
        built.append(backend)
        return backend

    monkeypatch.setattr(cli, "PlaywrightBackend", build)
    settings = cli.load_settings(workspace=workspace, require_api_key=False)

    registry = cli.build_tools(settings)
    registry.close()
    registry.close()

    assert registry.names() == ("shell", "load_skill", "browser", "crawl")
    assert built == []


def test_browser_tools_close_their_browser_once(
    data_dir: Path,
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_llm_config(data_dir)
    built: list[_FakeChromium] = []
    monkeypatch.setattr(cli, "PlaywrightBackend", lambda **kwargs: built.append(_FakeChromium(**kwargs)) or built[-1])
    settings = cli.load_settings(workspace=workspace, require_api_key=False)
    registry = cli.build_tools(settings)
    browser_tool = registry.get("browser")

    assert browser_tool is not None
    backend = browser_tool.started_backend()
    registry.close()
    registry.close()

    assert built == [backend]
    assert backend.kwargs == {"headless": settings.browser_headless}
    assert backend.closed == 1
