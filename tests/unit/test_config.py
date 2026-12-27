import json
from pathlib import Path

import pytest

from fonck_agent.config import ConfigurationError, load_settings, save_llm_api_key


def _write_llm_keys(data_dir: Path) -> Path:
    path = data_dir / "secrets" / "llm_keys.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"deepseek-api": {"api_key": "test-key"}}))
    path.chmod(0o600)
    return path


def _write_llm_config(data_dir: Path) -> Path:
    path = data_dir / "llm" / "config.json"
    path.parent.mkdir(parents=True)
    path.write_text(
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
        )
    )
    return path


def test_load_settings_reads_trusted_roots_and_defaults(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    _write_llm_config(data_dir)
    _write_llm_keys(data_dir)

    settings = load_settings(workspace=workspace)

    assert settings.api_key == "test-key"
    assert settings.model == "deepseek-flash"
    assert settings.trusted_roots == (workspace.resolve(),)
    assert settings.database_path == data_dir / "sessions.db"
    assert settings.request_timeout_seconds == 60
    assert settings.max_retries == 2
    assert settings.max_iterations == 1_000
    assert settings.loop_repetition_limit == 3
    assert settings.context_limit_tokens == 200_000
    assert settings.auto_compaction is True
    assert settings.compaction_threshold_percent == 80
    assert settings.compaction_keep_recent_messages == 4
    assert settings.browser_headless is True
    assert settings.browser_timeout_seconds == 30
    assert settings.browser_output_limit_chars == 20_000
    assert settings.browser_trusted_hosts == ()
    assert settings.browser_crawl_max_pages == 5
    assert settings.browser_crawl_delay_seconds == 1
    assert settings.browser_respect_robots is True
    assert settings.browser_login_timeout_seconds == 120


def test_api_key_is_required_for_deepseek(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    _write_llm_config(data_dir)

    with pytest.raises(ConfigurationError, match="is required"):
        load_settings(workspace=workspace)


def test_secret_file_permissions_are_enforced(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    _write_llm_config(data_dir)
    path = data_dir / "secrets" / "llm_keys.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"deepseek": {"api_key": "test-key"}}))
    path.chmod(0o644)

    with pytest.raises(ConfigurationError, match="permissions"):
        load_settings(workspace=workspace)


def test_invalid_json_secret_file_is_rejected(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    _write_llm_config(data_dir)
    path = data_dir / "secrets" / "llm_keys.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not valid json")
    path.chmod(0o600)

    with pytest.raises(ConfigurationError, match="Cannot read LLM secret file"):
        load_settings(workspace=workspace)


def test_missing_deepseek_key_is_rejected(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    _write_llm_config(data_dir)
    path = data_dir / "secrets" / "llm_keys.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({}))
    path.chmod(0o600)

    with pytest.raises(ConfigurationError, match="Secret file missing provider"):
        load_settings(workspace=workspace)


def test_load_settings_reads_compaction_overrides(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    _write_llm_config(data_dir)
    config_file.write_text(
        f"trusted_roots = [{json.dumps(str(workspace))}]\n"
        "context_limit_tokens = 128000\n"
        "auto_compaction = false\n"
        "compaction_threshold_percent = 70\n"
        "compaction_keep_recent_messages = 6\n"
        "auto_update = false\n"
        "self_update_timeout_seconds = 5\n"
    )

    settings = load_settings(workspace=workspace, require_api_key=False)

    assert settings.context_limit_tokens == 128_000
    assert settings.auto_compaction is False
    assert settings.compaction_threshold_percent == 70
    assert settings.compaction_keep_recent_messages == 6


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("request_timeout_seconds", "0"),
        ("max_retries", "-1"),
        ("max_iterations", '"invalid"'),
        ("loop_repetition_limit", "0"),
        ("loop_repetition_limit", "1"),
        ("loop_repetition_limit", '"invalid"'),
        ("shell_output_limit_bytes", '"invalid"'),
        ("context_limit_tokens", "0"),
        ("context_limit_tokens", "-5"),
        ("auto_compaction", '"yes"'),
        ("compaction_threshold_percent", "0"),
        ("compaction_threshold_percent", "101"),
        ("compaction_threshold_percent", '"80"'),
        ("compaction_keep_recent_messages", "0"),
        ("browser_headless", '"yes"'),
        ("browser_timeout_seconds", "0"),
        ("browser_output_limit_chars", "0"),
        ("browser_trusted_hosts", '"example.com"'),
        ("browser_trusted_hosts", '[""]'),
        ("browser_trusted_hosts", "[1]"),
        ("browser_crawl_max_pages", "0"),
        ("browser_crawl_delay_seconds", "-1"),
        ("browser_respect_robots", '"true"'),
        ("browser_login_timeout_seconds", "-5"),
    ],
)
def test_invalid_settings_are_rejected(
    name: str,
    value: str,
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    config_file.write_text(
        f"trusted_roots = [{json.dumps(str(workspace))}]\n{name} = {value}\n"
    )

    with pytest.raises(ConfigurationError, match=name):
        load_settings(workspace=workspace, require_api_key=False)


def test_malformed_config_is_rejected(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    config_file.write_text("trusted_roots = [\n")

    with pytest.raises(ConfigurationError, match="Cannot read configuration"):
        load_settings(workspace=workspace, require_api_key=False)


def test_file_config_overrides_limits(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    _write_llm_config(data_dir)
    config_file.write_text(
        "\n".join(
            [
                f"trusted_roots = [{json.dumps(str(workspace))}]",
                "request_timeout_seconds = 15.5",
                "max_retries = 0",
                "max_iterations = 3",
                "token_budget = 2048",
                "loop_repetition_limit = 4",
                "shell_timeout_seconds = 10",
                "shell_output_limit_bytes = 1024",
            ]
        )
        + "\n"
    )

    settings = load_settings(workspace=workspace, require_api_key=False)

    assert settings.request_timeout_seconds == 15.5
    assert settings.max_retries == 0
    assert settings.max_iterations == 3
    assert settings.loop_repetition_limit == 4
    assert settings.shell_timeout_seconds == 10
    assert settings.shell_output_limit_bytes == 1024


def test_file_config_reads_browser_limits(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    _write_llm_config(data_dir)
    config_file.write_text(
        "\n".join(
            [
                f"trusted_roots = [{json.dumps(str(workspace))}]",
                "browser_headless = false",
                "browser_timeout_seconds = 12.5",
                "browser_output_limit_chars = 4096",
                'browser_trusted_hosts = ["Example.COM", "docs.example.org"]',
                "browser_crawl_max_pages = 2",
                "browser_crawl_delay_seconds = 0",
                "browser_respect_robots = false",
                "browser_login_timeout_seconds = 45",
            ]
        )
        + "\n"
    )

    settings = load_settings(workspace=workspace, require_api_key=False)

    assert settings.browser_headless is False
    assert settings.browser_timeout_seconds == 12.5
    assert settings.browser_output_limit_chars == 4096
    assert settings.browser_trusted_hosts == ("example.com", "docs.example.org")
    assert settings.browser_crawl_max_pages == 2
    assert settings.browser_crawl_delay_seconds == 0
    assert settings.browser_respect_robots is False
    assert settings.browser_login_timeout_seconds == 45


def test_load_settings_uses_llm_config_provider_and_model(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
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
    settings = load_settings(workspace=workspace)

    assert settings.provider == "openai"
    assert settings.model == "gpt-4o"
    assert settings.base_url == "https://api.openai.com/v1"
    assert settings.api_key == "openai-key"


def test_load_settings_rejects_missing_llm_config_file(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    _write_llm_keys(data_dir)

    with pytest.raises(ConfigurationError, match="LLM config file not found"):
        load_settings(workspace=workspace)


def test_llm_config_requires_explicit_defaults(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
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
                }
            }
        )
    )

    with pytest.raises(ConfigurationError, match="must define default_provider"):
        load_settings(workspace=workspace, require_api_key=False)


def test_llm_config_rejects_unconfigured_provider(
    config_file: Path,
    data_dir: Path,
    workspace: Path,
) -> None:
    llm_config_file = data_dir / "llm" / "config.json"
    llm_config_file.parent.mkdir(parents=True)
    llm_config_file.write_text(
        json.dumps(
            {
                "providers": {},
                "default_provider": "deepseek-api",
                "default_model": "deepseek-flash",
            }
        )
    )

    with pytest.raises(ConfigurationError, match="is not configured"):
        load_settings(workspace=workspace, require_api_key=False)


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


