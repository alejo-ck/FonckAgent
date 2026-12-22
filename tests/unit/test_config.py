import json
from pathlib import Path

import pytest

from fonck_agent.config import ConfigurationError, load_settings, save_llm_api_key


def _environment(config_file: Path, data_dir: Path) -> dict[str, str]:
    return {
        "FONCK_CONFIG_FILE": str(config_file),
        "FONCK_DATA_DIR": str(data_dir),
        "FONCK_LLM_KEYS_FILE": str(data_dir / "secrets" / "llm_keys.json"),
    }


def _write_llm_keys(data_dir: Path) -> Path:
    path = data_dir / "secrets" / "llm_keys.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"deepseek-api": {"api_key": "test-key"}}))
    path.chmod(0o600)
    return path


def test_load_settings_reads_trusted_roots_and_defaults(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    env = _environment(config_file, data_dir)
    _write_llm_keys(data_dir)

    settings = load_settings(env, workspace=workspace)

    assert settings.api_key == "test-key"
    assert settings.model == "deepseek-flash"
    assert settings.trusted_roots == (workspace.resolve(),)
    assert settings.database_path == data_dir / "sessions.db"
    assert settings.request_timeout_seconds == 60
    assert settings.max_retries == 2
    assert settings.max_iterations == 8
    assert settings.token_budget == 100_000


def test_api_key_is_required_for_deepseek(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    with pytest.raises(ConfigurationError, match="is required"):
        load_settings(_environment(config_file, data_dir), workspace=workspace)


def test_secret_file_permissions_are_enforced(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    path = data_dir / "secrets" / "llm_keys.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"deepseek": {"api_key": "test-key"}}))
    path.chmod(0o644)

    with pytest.raises(ConfigurationError, match="permissions"):
        load_settings(_environment(config_file, data_dir), workspace=workspace)


def test_invalid_json_secret_file_is_rejected(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    path = data_dir / "secrets" / "llm_keys.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not valid json")
    path.chmod(0o600)

    with pytest.raises(ConfigurationError, match="Cannot read LLM secret file"):
        load_settings(_environment(config_file, data_dir), workspace=workspace)


def test_missing_deepseek_key_is_rejected(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    path = data_dir / "secrets" / "llm_keys.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({}))
    path.chmod(0o600)

    with pytest.raises(ConfigurationError, match="Secret file missing provider"):
        load_settings(_environment(config_file, data_dir), workspace=workspace)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("FONCK_REQUEST_TIMEOUT_SECONDS", "0"),
        ("FONCK_MAX_RETRIES", "-1"),
        ("FONCK_MAX_ITERATIONS", "invalid"),
        ("FONCK_TOKEN_BUDGET", "0"),
        ("FONCK_SHELL_OUTPUT_LIMIT_BYTES", "invalid"),
    ],
)
def test_invalid_numeric_settings_are_rejected(
    name: str,
    value: str,
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    env = _environment(config_file, data_dir)
    env[name] = value

    with pytest.raises(ConfigurationError, match=name):
        load_settings(env, workspace=workspace, require_api_key=False)


def test_malformed_config_is_rejected(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    config_file.write_text("trusted_roots = [\n")

    with pytest.raises(ConfigurationError, match="Cannot read configuration"):
        load_settings(
            _environment(config_file, data_dir),
            workspace=workspace,
            require_api_key=False,
        )


def test_load_settings_uses_llm_config_provider_and_model(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    env = _environment(config_file, data_dir)
    path = data_dir / "secrets" / "llm_keys.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "deepseek-api": {"api_key": "deepseek-key"},
                "openai": {"api_key": "openai-key"},
            }
        )
    )
    path.chmod(0o600)
    llm_config_file = data_dir / "llm" / "config.json"
    llm_config_file.parent.mkdir(parents=True)
    llm_config_file.write_text(
        json.dumps(
            {
                "providers": {
                    "openai": {
                        "base_url": "https://api.openai.com/v1",
                        "models": ["gpt-4o", "gpt-3.5-turbo"],
                    }
                },
                "default_provider": "openai",
                "default_model": "gpt-4o",
                "active_provider": "openai",
                "active_model": "gpt-4o",
            }
        )
    )
    env["FONCK_LLM_CONFIG_FILE"] = str(llm_config_file)

    settings = load_settings(env, workspace=workspace)

    assert settings.provider == "openai"
    assert settings.model == "gpt-4o"
    assert settings.base_url == "https://api.openai.com/v1"
    assert settings.api_key == "openai-key"


def test_load_settings_falls_back_to_defaults_without_config_file(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    env = _environment(config_file, data_dir)
    _write_llm_keys(data_dir)

    settings = load_settings(env, workspace=workspace)

    assert settings.provider == "deepseek-api"
    assert settings.model == "deepseek-flash"
    assert settings.base_url == "https://api.deepseek.com"


def test_env_base_url_overrides_llm_config(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    env = _environment(config_file, data_dir)
    _write_llm_keys(data_dir)
    llm_config_file = data_dir / "llm" / "config.json"
    llm_config_file.parent.mkdir(parents=True)
    llm_config_file.write_text(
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
                "active_provider": "deepseek-api",
                "active_model": "deepseek-flash",
            }
        )
    )
    env["FONCK_LLM_CONFIG_FILE"] = str(llm_config_file)
    env["FONCK_DEEPSEEK_BASE_URL"] = "https://custom.deepseek.example.com"

    settings = load_settings(env, workspace=workspace)

    assert settings.base_url == "https://custom.deepseek.example.com"


def test_save_llm_api_key_creates_secret_file_with_restricted_permissions(
    tmp_path: Path,
) -> None:
    llm_keys_file = tmp_path / "secrets" / "llm_keys.json"

    save_llm_api_key(llm_keys_file, "deepseek-api", "secret-key")

    assert json.loads(llm_keys_file.read_text(encoding="utf-8")) == {
        "deepseek-api": {"api_key": "secret-key"}
    }
    assert llm_keys_file.stat().st_mode & 0o077 == 0


def test_save_llm_api_key_preserves_other_providers(tmp_path: Path) -> None:
    llm_keys_file = tmp_path / "secrets" / "llm_keys.json"
    llm_keys_file.parent.mkdir(parents=True)
    llm_keys_file.write_text(
        json.dumps(
            {
                "deepseek-api": {"api_key": "old-key"},
                "openai": {"api_key": "openai-key"},
            }
        )
    )
    llm_keys_file.chmod(0o600)

    save_llm_api_key(llm_keys_file, "deepseek-api", "new-key")

    assert json.loads(llm_keys_file.read_text(encoding="utf-8")) == {
        "deepseek-api": {"api_key": "new-key"},
        "openai": {"api_key": "openai-key"},
    }


def test_save_llm_api_key_rejects_empty_key(tmp_path: Path) -> None:
    llm_keys_file = tmp_path / "secrets" / "llm_keys.json"

    with pytest.raises(ConfigurationError, match="API key"):
        save_llm_api_key(llm_keys_file, "deepseek-api", "  ")
