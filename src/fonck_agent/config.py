import json
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_DATA_DIR = "~/.fonck"
DEFAULT_TRUSTED_ROOT = "~/Workspace"
DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_ITERATIONS = 1_000
DEFAULT_TOKEN_BUDGET = 10_000_000
DEFAULT_LOOP_REPETITION_LIMIT = 3
DEFAULT_SHELL_TIMEOUT_SECONDS = 60.0
DEFAULT_SHELL_OUTPUT_LIMIT_BYTES = 65_536
DEFAULT_CONTEXT_LIMIT_TOKENS = 200_000
DEFAULT_AUTO_COMPACTION = True
DEFAULT_COMPACTION_THRESHOLD_PERCENT = 80
DEFAULT_COMPACTION_KEEP_RECENT_MESSAGES = 4
DEFAULT_AUTO_UPDATE = True
DEFAULT_SELF_UPDATE_TIMEOUT_SECONDS = 30.0


class ConfigurationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class LLMProviderConfig:
    base_url: str
    models: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LLMConfig:
    providers: dict[str, LLMProviderConfig] = field(default_factory=dict)
    default_provider: str = ""
    default_model: str = ""
    active_provider: str | None = None
    active_model: str | None = None

    def resolve_model(self) -> tuple[str, str]:
        provider = self.active_provider or self.default_provider
        model = self.active_model or self.default_model
        if not provider or not model:
            raise ConfigurationError(
                "No LLM provider/model configured. "
                "Run 'fonck models add PROVIDER BASE_URL MODEL' and "
                "'fonck models select PROVIDER MODEL'."
            )
        return provider, model

    def provider_config(self, provider: str) -> LLMProviderConfig | None:
        return self.providers.get(provider)

    def is_valid_model(self, provider: str, model: str) -> bool:
        provider_config = self.providers.get(provider)
        if provider_config is None:
            return False
        if not provider_config.models:
            return True
        return model in provider_config.models


@dataclass(frozen=True, slots=True)
class Settings:
    api_key: str | None
    model: str
    base_url: str
    provider: str
    workspace: Path
    data_dir: Path
    config_file: Path
    llm_config_file: Path
    llm_keys_file: Path
    trusted_roots: tuple[Path, ...]
    request_timeout_seconds: float
    max_retries: int
    max_iterations: int
    token_budget: int
    loop_repetition_limit: int
    shell_timeout_seconds: float
    shell_output_limit_bytes: int
    context_limit_tokens: int
    auto_compaction: bool
    compaction_threshold_percent: int
    compaction_keep_recent_messages: int
    auto_update: bool
    self_update_timeout_seconds: float

    @property
    def database_path(self) -> Path:
        return self.data_dir / "sessions.db"


@dataclass(frozen=True, slots=True)
class FileConfig:
    trusted_roots: tuple[Path, ...]
    request_timeout_seconds: float
    max_retries: int
    max_iterations: int
    token_budget: int
    loop_repetition_limit: int
    shell_timeout_seconds: float
    shell_output_limit_bytes: int
    context_limit_tokens: int
    auto_compaction: bool
    compaction_threshold_percent: int
    compaction_keep_recent_messages: int
    auto_update: bool
    self_update_timeout_seconds: float


def default_data_dir() -> Path:
    return Path(DEFAULT_DATA_DIR).expanduser().resolve()


def llm_config_path(data_dir: Path | None = None) -> Path:
    base_dir = (data_dir or default_data_dir()).expanduser().resolve()
    return base_dir / "llm" / "config.json"


def load_settings(
    *,
    workspace: Path | None = None,
    data_dir: Path | None = None,
    require_api_key: bool = True,
) -> Settings:
    resolved_data_dir = (data_dir or default_data_dir()).expanduser().resolve()
    config_file = resolved_data_dir / "config.toml"
    llm_config_file = llm_config_path(resolved_data_dir)
    llm_keys_file = resolved_data_dir / "secrets" / "llm_keys.json"
    file_config = _load_file_config(config_file)
    llm_config = load_llm_config(llm_config_file)
    provider, model = llm_config.resolve_model()
    provider_config = llm_config.provider_config(provider)
    if provider_config is None:
        raise ConfigurationError(
            f"LLM provider {provider!r} is not configured in {llm_config_file}. "
            "Configure it with 'fonck models add PROVIDER BASE_URL MODEL'."
        )
    base_url = provider_config.base_url
    api_key = _load_deepseek_api_key(llm_keys_file, provider) if require_api_key else None
    return Settings(
        api_key=api_key,
        model=model,
        base_url=base_url,
        provider=provider,
        workspace=(workspace or Path.cwd()).expanduser().resolve(),
        data_dir=resolved_data_dir,
        config_file=config_file,
        llm_config_file=llm_config_file,
        llm_keys_file=llm_keys_file,
        trusted_roots=file_config.trusted_roots,
        request_timeout_seconds=file_config.request_timeout_seconds,
        max_retries=file_config.max_retries,
        max_iterations=file_config.max_iterations,
        token_budget=file_config.token_budget,
        loop_repetition_limit=file_config.loop_repetition_limit,
        shell_timeout_seconds=file_config.shell_timeout_seconds,
        shell_output_limit_bytes=file_config.shell_output_limit_bytes,
        context_limit_tokens=file_config.context_limit_tokens,
        auto_compaction=file_config.auto_compaction,
        compaction_threshold_percent=file_config.compaction_threshold_percent,
        compaction_keep_recent_messages=file_config.compaction_keep_recent_messages,
        auto_update=file_config.auto_update,
        self_update_timeout_seconds=file_config.self_update_timeout_seconds,
    )


def load_llm_config(llm_config_file: Path) -> LLMConfig:
    if not llm_config_file.is_file():
        raise ConfigurationError(
            f"LLM config file not found: {llm_config_file}. "
            "Configure a provider with 'fonck models add PROVIDER BASE_URL MODEL'."
        )
    try:
        with llm_config_file.open(encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"Cannot read LLM config file: {llm_config_file}") from exc
    if not isinstance(data, dict):
        raise ConfigurationError("LLM config file must contain a JSON object")
    return LLMConfig(
        providers=_parse_llm_providers(data.get("providers")),
        default_provider=_required_config_string(data, "default_provider"),
        default_model=_required_config_string(data, "default_model"),
        active_provider=_optional_config_string(data, "active_provider"),
        active_model=_optional_config_string(data, "active_model"),
    )


def _parse_llm_providers(raw_providers: object) -> dict[str, LLMProviderConfig]:
    if not isinstance(raw_providers, dict):
        raise ConfigurationError("providers must be a JSON object")
    providers: dict[str, LLMProviderConfig] = {}
    for name, raw_cfg in raw_providers.items():
        if not isinstance(raw_cfg, dict):
            raise ConfigurationError(f"Provider {name!r} must be a JSON object")
        base_url = raw_cfg.get("base_url")
        models = raw_cfg.get("models", [])
        if not isinstance(base_url, str):
            raise ConfigurationError(f"Provider {name!r} base_url must be a string")
        if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
            raise ConfigurationError(f"Provider {name!r} models must be a list of strings")
        providers[name] = LLMProviderConfig(base_url=base_url, models=tuple(models))
    return providers


def _required_config_string(data: dict[str, object], name: str) -> str:
    value = data.get(name)
    if not isinstance(value, str):
        raise ConfigurationError(f"LLM config file must define {name} as a string")
    return value


def _optional_config_string(data: dict[str, object], name: str) -> str | None:
    value = data.get(name)
    if value is not None and not isinstance(value, str):
        raise ConfigurationError(f"LLM config file {name} must be a string")
    return value


def save_llm_config(llm_config: LLMConfig, llm_config_file: Path) -> None:
    llm_config_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    data = {
        "providers": {
            name: {"base_url": cfg.base_url, "models": list(cfg.models)}
            for name, cfg in llm_config.providers.items()
        },
        "default_provider": llm_config.default_provider,
        "default_model": llm_config.default_model,
    }
    if llm_config.active_provider is not None:
        data["active_provider"] = llm_config.active_provider
    if llm_config.active_model is not None:
        data["active_model"] = llm_config.active_model
    try:
        with llm_config_file.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2)
            stream.write("\n")
    except OSError as exc:
        raise ConfigurationError(f"Cannot write LLM config file: {llm_config_file}") from exc
    try:
        os.chmod(llm_config_file, 0o600)
    except OSError:
        pass


def save_llm_api_key(llm_keys_file: Path, provider: str, api_key: str) -> None:
    if not provider.strip():
        raise ConfigurationError("Provider name must be a non-empty string")
    if not api_key.strip():
        raise ConfigurationError("API key must be a non-empty string")
    existing: dict[str, object] = {}
    if llm_keys_file.is_file():
        try:
            with llm_keys_file.open(encoding="utf-8") as stream:
                loaded = json.load(stream)
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigurationError(f"Cannot read LLM secret file: {llm_keys_file}") from exc
        if not isinstance(loaded, dict):
            raise ConfigurationError("LLM secret file must contain a JSON object")
        existing = loaded
    llm_keys_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    provider_entry = existing.get(provider)
    if not isinstance(provider_entry, dict):
        provider_entry = {}
    existing[provider] = {**provider_entry, "api_key": api_key}
    try:
        with llm_keys_file.open("w", encoding="utf-8") as stream:
            json.dump(existing, stream, indent=2)
            stream.write("\n")
    except OSError as exc:
        raise ConfigurationError(f"Cannot write LLM secret file: {llm_keys_file}") from exc
    try:
        os.chmod(llm_keys_file, 0o600)
    except OSError:
        pass


def _load_file_config(config_file: Path) -> FileConfig:
    if not config_file.exists():
        data: dict[str, object] = {}
    else:
        try:
            with config_file.open("rb") as stream:
                data = tomllib.load(stream)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ConfigurationError(f"Cannot read configuration: {config_file}") from exc
    roots = data.get("trusted_roots", [DEFAULT_TRUSTED_ROOT])
    if not isinstance(roots, list) or not all(isinstance(root, str) for root in roots):
        raise ConfigurationError("trusted_roots must be an array of directory strings")
    return FileConfig(
        trusted_roots=tuple(Path(root).expanduser().resolve() for root in roots),
        request_timeout_seconds=_positive_float(
            data.get("request_timeout_seconds", DEFAULT_REQUEST_TIMEOUT_SECONDS),
            "request_timeout_seconds",
        ),
        max_retries=_nonnegative_int(
            data.get("max_retries", DEFAULT_MAX_RETRIES),
            "max_retries",
        ),
        max_iterations=_positive_int(
            data.get("max_iterations", DEFAULT_MAX_ITERATIONS),
            "max_iterations",
        ),
        token_budget=_positive_int(
            data.get("token_budget", DEFAULT_TOKEN_BUDGET),
            "token_budget",
        ),
        loop_repetition_limit=_at_least_two_int(
            data.get("loop_repetition_limit", DEFAULT_LOOP_REPETITION_LIMIT),
            "loop_repetition_limit",
        ),
        shell_timeout_seconds=_positive_float(
            data.get("shell_timeout_seconds", DEFAULT_SHELL_TIMEOUT_SECONDS),
            "shell_timeout_seconds",
        ),
        shell_output_limit_bytes=_positive_int(
            data.get("shell_output_limit_bytes", DEFAULT_SHELL_OUTPUT_LIMIT_BYTES),
            "shell_output_limit_bytes",
        ),
        context_limit_tokens=_positive_int(
            data.get("context_limit_tokens", DEFAULT_CONTEXT_LIMIT_TOKENS),
            "context_limit_tokens",
        ),
        auto_compaction=_boolean(
            data.get("auto_compaction", DEFAULT_AUTO_COMPACTION),
            "auto_compaction",
        ),
        compaction_threshold_percent=_percent(
            data.get(
                "compaction_threshold_percent",
                DEFAULT_COMPACTION_THRESHOLD_PERCENT,
            ),
            "compaction_threshold_percent",
        ),
        compaction_keep_recent_messages=_positive_int(
            data.get(
                "compaction_keep_recent_messages",
                DEFAULT_COMPACTION_KEEP_RECENT_MESSAGES,
            ),
            "compaction_keep_recent_messages",
        ),
        auto_update=_boolean(
            data.get("auto_update", DEFAULT_AUTO_UPDATE),
            "auto_update",
        ),
        self_update_timeout_seconds=_positive_float(
            data.get("self_update_timeout_seconds", DEFAULT_SELF_UPDATE_TIMEOUT_SECONDS),
            "self_update_timeout_seconds",
        ),
    )


def _load_deepseek_api_key(llm_keys_file: Path, provider: str) -> str:
    if not llm_keys_file.is_file():
        raise ConfigurationError(f"LLM API key file is required: {llm_keys_file}")
    if llm_keys_file.stat().st_mode & 0o077:
        raise ConfigurationError(f"Set permissions to 600 on secret file: {llm_keys_file}")
    try:
        with llm_keys_file.open(encoding="utf-8") as stream:
            config = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"Cannot read LLM secret file: {llm_keys_file}") from exc
    if not isinstance(config, dict):
        raise ConfigurationError("LLM secret file must contain a JSON object")
    provider_cfg = config.get(provider)
    if not isinstance(provider_cfg, dict):
        raise ConfigurationError(f"Secret file missing provider: {provider}")
    api_key = provider_cfg.get("api_key")
    if not isinstance(api_key, str) or not api_key.strip():
        raise ConfigurationError(f"{provider}.api_key must be a non-empty string")
    return api_key


def _positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be a number")
    if value <= 0:
        raise ConfigurationError(f"{name} must be greater than zero")
    return float(value)


def _positive_int(value: object, name: str) -> int:
    parsed = _nonnegative_int(value, name)
    if parsed == 0:
        raise ConfigurationError(f"{name} must be greater than zero")
    return parsed


def _percent(value: object, name: str) -> int:
    parsed = _nonnegative_int(value, name)
    if not 1 <= parsed <= 100:
        raise ConfigurationError(f"{name} must be between 1 and 100")
    return parsed


def _at_least_two_int(value: object, name: str) -> int:
    parsed = _positive_int(value, name)
    if parsed < 2:
        raise ConfigurationError(f"{name} must be at least 2")
    return parsed


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigurationError(f"{name} must be a boolean")
    return value


def _nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{name} must be an integer")
    if value < 0:
        raise ConfigurationError(f"{name} must not be negative")
    return value
