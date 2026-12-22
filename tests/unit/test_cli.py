import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fonck_agent import cli

runner = CliRunner()


def _isolate_llm_files(monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> tuple[Path, Path]:
    llm_config_file = data_dir / "llm" / "config.json"
    llm_keys_file = data_dir / "secrets" / "llm_keys.json"
    monkeypatch.setenv("FONCK_LLM_CONFIG_FILE", str(llm_config_file))
    monkeypatch.setenv("FONCK_LLM_KEYS_FILE", str(llm_keys_file))
    return llm_config_file, llm_keys_file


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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm_config_file, _ = _isolate_llm_files(monkeypatch, data_dir)

    result = runner.invoke(
        cli.app, ["models", "select", "deepseek-api", "deepseek-chat"]
    )

    assert result.exit_code == 0
    assert "Active model set to deepseek-api/deepseek-chat" in result.output
    data = json.loads(llm_config_file.read_text(encoding="utf-8"))
    assert data["active_provider"] == "deepseek-api"
    assert data["active_model"] == "deepseek-chat"


def test_model_command_is_no_longer_available() -> None:
    result = runner.invoke(
        cli.app, ["model", "select", "deepseek-api", "deepseek-flash"]
    )

    assert result.exit_code != 0


def test_models_key_stores_api_key_with_restricted_permissions(
    config_file: Path,
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, llm_keys_file = _isolate_llm_files(monkeypatch, data_dir)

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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, llm_keys_file = _isolate_llm_files(monkeypatch, data_dir)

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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_llm_files(monkeypatch, data_dir)

    result = runner.invoke(cli.app, ["models", "key", "unknown-provider", "secret-key"])

    assert result.exit_code != 0
