import json
import os
import tomllib
from pathlib import Path
from typing import Annotated

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
)

DEFAULT_DATA_DIR = "~/.fonck"
_DEFAULT_TRUSTED_ROOT = "~/Workspace"
_DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0
_DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_ITERATIONS = 1_000
DEFAULT_LOOP_REPETITION_LIMIT = 3
_DEFAULT_SHELL_TIMEOUT_SECONDS = 60.0
_DEFAULT_SHELL_OUTPUT_LIMIT_BYTES = 65_536
DEFAULT_CONTEXT_LIMIT_TOKENS = 200_000
DEFAULT_AUTO_COMPACTION = True
DEFAULT_COMPACTION_THRESHOLD_PERCENT = 80
DEFAULT_COMPACTION_KEEP_RECENT_MESSAGES = 4
_DEFAULT_AUTO_UPDATE = True
DEFAULT_SELF_UPDATE_TIMEOUT_SECONDS = 30.0
DEFAULT_BROWSER_HEADLESS = True
_DEFAULT_BROWSER_TIMEOUT_SECONDS = 30.0
_DEFAULT_BROWSER_OUTPUT_LIMIT_CHARS = 20_000
DEFAULT_BROWSER_CRAWL_MAX_PAGES = 5
_DEFAULT_BROWSER_CRAWL_DELAY_SECONDS = 1.0
DEFAULT_BROWSER_RESPECT_ROBOTS = True
_DEFAULT_BROWSER_LOGIN_TIMEOUT_SECONDS = 120.0


class ConfigurationError(ValueError):
    pass


def _trusted_roots(value: object) -> tuple[Path, ...]:
    if not isinstance(value, list) or not all(isinstance(root, str) for root in value):
        raise ConfigurationError("trusted_roots must be an array of directory strings")
    return tuple(Path(root).expanduser().resolve() for root in value)


def _positive_float(value: object, info: ValidationInfo) -> float:
    name = info.field_name
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be a number")
    if value <= 0:
        raise ConfigurationError(f"{name} must be greater than zero")
    return float(value)


def _host_list(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(host, str) for host in value):
        raise ConfigurationError("browser_trusted_hosts must be an array of host strings")
    hosts = tuple(host.strip().lower() for host in value)
    if any(not host for host in hosts):
        raise ConfigurationError("browser_trusted_hosts must not contain empty hosts")
    return hosts


def _nonnegative_float(value: object, info: ValidationInfo) -> float:
    name = info.field_name
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be a number")
    if value < 0:
        raise ConfigurationError(f"{name} must not be negative")
    return float(value)


def _nonnegative_int(value: object, info: ValidationInfo) -> int:
    name = info.field_name
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{name} must be an integer")
    if value < 0:
        raise ConfigurationError(f"{name} must not be negative")
    return value


def _positive_int(value: object, info: ValidationInfo) -> int:
    parsed = _nonnegative_int(value, info)
    if parsed == 0:
        raise ConfigurationError(f"{info.field_name} must be greater than zero")
    return parsed


def _percent(value: object, info: ValidationInfo) -> int:
    parsed = _nonnegative_int(value, info)
    if not 1 <= parsed <= 100:
        raise ConfigurationError(f"{info.field_name} must be between 1 and 100")
    return parsed


def _at_least_two_int(value: object, info: ValidationInfo) -> int:
    parsed = _positive_int(value, info)
    if parsed < 2:
        raise ConfigurationError(f"{info.field_name} must be at least 2")
    return parsed


def _boolean(value: object, info: ValidationInfo) -> bool:
    if not isinstance(value, bool):
        raise ConfigurationError(f"{info.field_name} must be a boolean")
    return value


def _configuration_error(exc: ValidationError) -> ConfigurationError:
    for error in exc.errors():
        cause = error.get("ctx", {}).get("error")
        if isinstance(cause, ConfigurationError):
            return cause
    return ConfigurationError(str(exc))


class LLMProviderConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    base_url: str
    models: tuple[str, ...] = ()


class LLMConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    providers: dict[str, LLMProviderConfig] = Field(default_factory=dict)
    default_provider: str = ""
    default_model: str = ""
    active_provider: str | None = None
    active_model: str | None = None

    @field_validator("providers", mode="before")
    @classmethod
    def _check_providers(cls, value: object) -> object:
        if not isinstance(value, dict):
            raise ConfigurationError("providers must be a JSON object")
        for name, entry in value.items():
            if isinstance(entry, LLMProviderConfig):
                continue
            if not isinstance(entry, dict):
                raise ConfigurationError(f"Provider {name!r} must be a JSON object")
            if not isinstance(entry.get("base_url"), str):
                raise ConfigurationError(f"Provider {name!r} base_url must be a string")
            models = entry.get("models", [])
            if not isinstance(models, list) or not all(
                isinstance(model, str) for model in models
            ):
                raise ConfigurationError(
                    f"Provider {name!r} models must be a list of strings"
                )
        return value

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



class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    api_key: str | None
    model: str
    base_url: str
    provider: str
    workspace: Path
    data_dir: Path
    llm_keys_file: Path
    trusted_roots: tuple[Path, ...]
    request_timeout_seconds: float
    max_retries: int
    max_iterations: int
    loop_repetition_limit: int
    shell_timeout_seconds: float
    shell_output_limit_bytes: int
    context_limit_tokens: int
    auto_compaction: bool
    compaction_threshold_percent: int
    compaction_keep_recent_messages: int
    browser_headless: bool
    browser_timeout_seconds: float
    browser_output_limit_chars: int
    browser_trusted_hosts: tuple[str, ...]
    browser_crawl_max_pages: int
    browser_crawl_delay_seconds: float
    browser_respect_robots: bool
    browser_login_timeout_seconds: float

    @property
    def database_path(self) -> Path:
        return self.data_dir / "sessions.db"

    @property
    def tools_dir(self) -> Path:
        return self.data_dir / "tools"


class FileConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    trusted_roots: Annotated[tuple[Path, ...], BeforeValidator(_trusted_roots)]
    request_timeout_seconds: Annotated[float, BeforeValidator(_positive_float)]
    max_retries: Annotated[int, BeforeValidator(_nonnegative_int)]
    max_iterations: Annotated[int, BeforeValidator(_positive_int)]
    loop_repetition_limit: Annotated[int, BeforeValidator(_at_least_two_int)]
    shell_timeout_seconds: Annotated[float, BeforeValidator(_positive_float)]
    shell_output_limit_bytes: Annotated[int, BeforeValidator(_positive_int)]
    context_limit_tokens: Annotated[int, BeforeValidator(_positive_int)]
    auto_compaction: Annotated[bool, BeforeValidator(_boolean)]
    compaction_threshold_percent: Annotated[int, BeforeValidator(_percent)]
    compaction_keep_recent_messages: Annotated[int, BeforeValidator(_positive_int)]
    auto_update: Annotated[bool, BeforeValidator(_boolean)]
    self_update_timeout_seconds: Annotated[float, BeforeValidator(_positive_float)]
    browser_headless: Annotated[bool, BeforeValidator(_boolean)]
    browser_timeout_seconds: Annotated[float, BeforeValidator(_positive_float)]
    browser_output_limit_chars: Annotated[int, BeforeValidator(_positive_int)]
    browser_trusted_hosts: Annotated[tuple[str, ...], BeforeValidator(_host_list)]
    browser_crawl_max_pages: Annotated[int, BeforeValidator(_positive_int)]
    browser_crawl_delay_seconds: Annotated[float, BeforeValidator(_nonnegative_float)]
    browser_respect_robots: Annotated[bool, BeforeValidator(_boolean)]
    browser_login_timeout_seconds: Annotated[float, BeforeValidator(_positive_float)]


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
    provider_config = llm_config.providers.get(provider)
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
        llm_keys_file=llm_keys_file,
        trusted_roots=file_config.trusted_roots,
        request_timeout_seconds=file_config.request_timeout_seconds,
        max_retries=file_config.max_retries,
        max_iterations=file_config.max_iterations,
        loop_repetition_limit=file_config.loop_repetition_limit,
        shell_timeout_seconds=file_config.shell_timeout_seconds,
        shell_output_limit_bytes=file_config.shell_output_limit_bytes,
        context_limit_tokens=file_config.context_limit_tokens,
        auto_compaction=file_config.auto_compaction,
        compaction_threshold_percent=file_config.compaction_threshold_percent,
        compaction_keep_recent_messages=file_config.compaction_keep_recent_messages,
        browser_headless=file_config.browser_headless,
        browser_timeout_seconds=file_config.browser_timeout_seconds,
        browser_output_limit_chars=file_config.browser_output_limit_chars,
        browser_trusted_hosts=file_config.browser_trusted_hosts,
        browser_crawl_max_pages=file_config.browser_crawl_max_pages,
        browser_crawl_delay_seconds=file_config.browser_crawl_delay_seconds,
        browser_respect_robots=file_config.browser_respect_robots,
        browser_login_timeout_seconds=file_config.browser_login_timeout_seconds,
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
    try:
        return LLMConfig.model_validate(_llm_config_document(data))
    except ValidationError as exc:
        raise _configuration_error(exc) from exc


def _llm_config_document(data: object) -> dict[str, object]:
    if not isinstance(data, dict):
        raise ConfigurationError("LLM config file must contain a JSON object")
    for name in ("default_provider", "default_model"):
        if not isinstance(data.get(name), str):
            raise ConfigurationError(f"LLM config file must define {name} as a string")
    for name in ("active_provider", "active_model"):
        value = data.get(name)
        if value is not None and not isinstance(value, str):
            raise ConfigurationError(f"LLM config file {name} must be a string")
    return data


def save_llm_config(llm_config: LLMConfig, llm_config_file: Path) -> None:
    llm_config_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with llm_config_file.open("w", encoding="utf-8") as stream:
            json.dump(llm_config.model_dump(mode="json", exclude_none=True), stream, indent=2)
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
    try:
        return FileConfig(
            trusted_roots=data.get("trusted_roots", [_DEFAULT_TRUSTED_ROOT]),
            request_timeout_seconds=data.get(
                "request_timeout_seconds", _DEFAULT_REQUEST_TIMEOUT_SECONDS
            ),
            max_retries=data.get("max_retries", _DEFAULT_MAX_RETRIES),
            max_iterations=data.get("max_iterations", DEFAULT_MAX_ITERATIONS),
            loop_repetition_limit=data.get(
                "loop_repetition_limit", DEFAULT_LOOP_REPETITION_LIMIT
            ),
            shell_timeout_seconds=data.get(
                "shell_timeout_seconds", _DEFAULT_SHELL_TIMEOUT_SECONDS
            ),
            shell_output_limit_bytes=data.get(
                "shell_output_limit_bytes", _DEFAULT_SHELL_OUTPUT_LIMIT_BYTES
            ),
            context_limit_tokens=data.get(
                "context_limit_tokens", DEFAULT_CONTEXT_LIMIT_TOKENS
            ),
            auto_compaction=data.get("auto_compaction", DEFAULT_AUTO_COMPACTION),
            compaction_threshold_percent=data.get(
                "compaction_threshold_percent", DEFAULT_COMPACTION_THRESHOLD_PERCENT
            ),
            compaction_keep_recent_messages=data.get(
                "compaction_keep_recent_messages",
                DEFAULT_COMPACTION_KEEP_RECENT_MESSAGES,
            ),
            auto_update=data.get("auto_update", _DEFAULT_AUTO_UPDATE),
            self_update_timeout_seconds=data.get(
                "self_update_timeout_seconds", DEFAULT_SELF_UPDATE_TIMEOUT_SECONDS
            ),
            browser_headless=data.get("browser_headless", DEFAULT_BROWSER_HEADLESS),
            browser_timeout_seconds=data.get(
                "browser_timeout_seconds", _DEFAULT_BROWSER_TIMEOUT_SECONDS
            ),
            browser_output_limit_chars=data.get(
                "browser_output_limit_chars", _DEFAULT_BROWSER_OUTPUT_LIMIT_CHARS
            ),
            browser_trusted_hosts=data.get("browser_trusted_hosts", []),
            browser_crawl_max_pages=data.get(
                "browser_crawl_max_pages", DEFAULT_BROWSER_CRAWL_MAX_PAGES
            ),
            browser_crawl_delay_seconds=data.get(
                "browser_crawl_delay_seconds", _DEFAULT_BROWSER_CRAWL_DELAY_SECONDS
            ),
            browser_respect_robots=data.get(
                "browser_respect_robots", DEFAULT_BROWSER_RESPECT_ROBOTS
            ),
            browser_login_timeout_seconds=data.get(
                "browser_login_timeout_seconds", _DEFAULT_BROWSER_LOGIN_TIMEOUT_SECONDS
            ),
        )
    except ValidationError as exc:
        raise _configuration_error(exc) from exc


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


