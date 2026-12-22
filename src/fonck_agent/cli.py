from dataclasses import dataclass
from pathlib import Path

import typer

from fonck_agent.chat import ChatInterface, format_sessions
from fonck_agent.config import (
    DEFAULT_MODEL,
    ConfigurationError,
    LLMConfig,
    LLMProviderConfig,
    Settings,
    load_settings,
    save_llm_api_key,
    save_llm_config,
)
from fonck_agent.models.base import ModelAdapter
from fonck_agent.models.deepseek import DeepSeekAdapter
from fonck_agent.orchestrator import AgentOrchestrator
from fonck_agent.policy import TrustedRootPolicy
from fonck_agent.sessions.repository import (
    SessionStorageError,
    SQLiteSessionRepository,
)
from fonck_agent.tools.shell import ShellTool

app = typer.Typer(
    name="fonck",
    help="FonckAgent interactive CLI",
    invoke_without_command=True,
    no_args_is_help=False,
)

models_app = typer.Typer(name="models", help="Manage LLM model provider configurations")
app.add_typer(models_app, name="models")


@dataclass(slots=True)
class Runtime:
    settings: Settings
    repository: SQLiteSessionRepository
    orchestrator: AgentOrchestrator


def build_runtime(settings: Settings, model: ModelAdapter | None = None) -> Runtime:
    if model is None:
        if not settings.api_key:
            raise ConfigurationError(f"DeepSeek API key file is required: {settings.llm_keys_file}")
        model = DeepSeekAdapter(
            api_key=settings.api_key,
            model=settings.model,
            base_url=settings.base_url,
            timeout_seconds=settings.request_timeout_seconds,
            max_retries=settings.max_retries,
        )
    repository = SQLiteSessionRepository(settings.database_path)
    shell = ShellTool(
        TrustedRootPolicy(settings.trusted_roots),
        timeout_seconds=settings.shell_timeout_seconds,
        output_limit_bytes=settings.shell_output_limit_bytes,
    )
    orchestrator = AgentOrchestrator(
        model=model,
        repository=repository,
        shell=shell,
        max_iterations=settings.max_iterations,
        token_budget=settings.token_budget,
    )
    return Runtime(settings=settings, repository=repository, orchestrator=orchestrator)


def _load_config_file() -> tuple[LLMConfig, Path]:
    settings = load_settings(require_api_key=False)
    return _load_llm_config_file(settings.llm_config_file), settings.llm_config_file


def _load_llm_config_file(llm_config_file: Path) -> LLMConfig:
    import json

    if not llm_config_file.is_file():
        return LLMConfig(
            providers={
                "deepseek-api": LLMProviderConfig(
                    base_url="https://api.deepseek.com",
                    models=("deepseek-flash", "deepseek-chat", "deepseek-reasoner"),
                )
            },
            default_provider="deepseek-api",
            default_model="deepseek-flash",
            active_provider="deepseek-api",
            active_model="deepseek-flash",
        )
    try:
        with llm_config_file.open(encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"Cannot read LLM config file: {llm_config_file}") from exc
    if not isinstance(data, dict):
        raise ConfigurationError("LLM config file must contain a JSON object")
    providers: dict[str, LLMProviderConfig] = {}
    raw_providers = data.get("providers", {})
    if not isinstance(raw_providers, dict):
        raise ConfigurationError("providers must be a JSON object")
    for name, raw_cfg in raw_providers.items():
        if not isinstance(raw_cfg, dict):
            raise ConfigurationError(f"Provider {name!r} must be a JSON object")
        base_url = raw_cfg.get("base_url", "")
        models = tuple(raw_cfg.get("models", ()))
        if not isinstance(base_url, str):
            raise ConfigurationError(f"Provider {name!r} base_url must be a string")
        if not all(isinstance(m, str) for m in models):
            raise ConfigurationError(f"Provider {name!r} models must be strings")
        providers[name] = LLMProviderConfig(base_url=base_url, models=models)
    return LLMConfig(
        providers=providers,
        default_provider=data.get("default_provider", "deepseek-api"),
        default_model=data.get("default_model", DEFAULT_MODEL),
        active_provider=data.get("active_provider"),
        active_model=data.get("active_model"),
    )


def select_model(provider: str, model: str) -> None:
    try:
        llm_config, llm_config_file = _load_config_file()
        if provider not in llm_config.providers:
            raise ConfigurationError(f"Unknown provider: {provider}")
        provider_config = llm_config.providers[provider]
        if provider_config.models and model not in provider_config.models:
            raise ConfigurationError(
                f"Model {model!r} is not configured for provider {provider!r}. "
                f"Configured models: {', '.join(provider_config.models) or 'none'}"
            )
        llm_config = LLMConfig(
            providers=llm_config.providers,
            default_provider=llm_config.default_provider,
            default_model=llm_config.default_model,
            active_provider=provider,
            active_model=model,
        )
        save_llm_config(llm_config, llm_config_file)
        typer.echo(f"Active model set to {provider}/{model}")
    except (ConfigurationError, OSError) as exc:
        raise typer.ClickException(str(exc)) from exc


def start_new_chat() -> None:
    try:
        runtime = build_runtime(load_settings())
        session = runtime.repository.create_session(runtime.settings.workspace)
        ChatInterface(
            repository=runtime.repository,
            orchestrator=runtime.orchestrator,
        ).run(session)
    except (ConfigurationError, SessionStorageError) as exc:
        raise typer.ClickException(str(exc)) from exc


def show_sessions() -> None:
    try:
        settings = load_settings(require_api_key=False)
        repository = SQLiteSessionRepository(settings.database_path)
        typer.echo(format_sessions(repository.list_sessions()))
    except (ConfigurationError, SessionStorageError) as exc:
        raise typer.ClickException(str(exc)) from exc


def resume_chat(session_id: str) -> None:
    try:
        runtime = build_runtime(load_settings())
        session = runtime.repository.get_session(session_id)
        ChatInterface(
            repository=runtime.repository,
            orchestrator=runtime.orchestrator,
        ).run(session)
    except (ConfigurationError, SessionStorageError) as exc:
        raise typer.ClickException(str(exc)) from exc


@app.callback()
def main(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        start_new_chat()


@app.command("sessions")
def sessions_command() -> None:
    """List saved sessions without starting the model provider."""
    show_sessions()


@app.command("resume")
def resume_command(session_id: str) -> None:
    """Resume SESSION_ID in an interactive chat."""
    resume_chat(session_id)


@models_app.command("select")
def models_select(provider: str, model: str) -> None:
    """Select the active LLM provider and model."""
    select_model(provider, model)


@models_app.command("list")
def models_list() -> None:
    """List configured LLM providers and models."""
    llm_config, _ = _load_config_file()
    if not llm_config.providers:
        typer.echo("No LLM providers configured.")
        return
    for name in sorted(llm_config.providers):
        cfg = llm_config.providers[name]
        models = ", ".join(cfg.models) if cfg.models else "(any)"
        active = " (active)" if name == llm_config.active_provider else ""
        default = " (default)" if name == llm_config.default_provider else ""
        typer.echo(f"{name}{active}{default}: {cfg.base_url}  [{models}]")




@models_app.command("show")
def models_show() -> None:
    """Show the currently configured LLM provider and model."""
    llm_config, _ = _load_config_file()
    if not llm_config.providers:
        typer.echo("No LLM providers configured.")
        typer.echo(f"Default provider: {llm_config.default_provider}")
        typer.echo(f"Default model: {llm_config.default_model}")
        return
    active_provider = llm_config.active_provider or llm_config.default_provider
    active_model = llm_config.active_model or llm_config.default_model
    cfg = llm_config.providers.get(active_provider)
    models_str = ", ".join(cfg.models) if cfg.models else "(any)"
    typer.echo(f"Active provider: {active_provider}")
    typer.echo(f"Active model: {active_model}")
    typer.echo(f"Configured models: {models_str}")
    typer.echo(f"Provider URL: {cfg.base_url if cfg else "N/A"}")

@models_app.command("add")
def models_add(
    provider: str,
    base_url: str,
    models: str = "",
) -> None:
    """Add or update an LLM provider configuration."""
    try:
        llm_config, llm_config_file = _load_config_file()
        model_tuple = tuple(m.strip() for m in models.split(",") if m.strip()) if models else ()
        llm_config = LLMConfig(
            providers={
                **llm_config.providers,
                provider: LLMProviderConfig(base_url=base_url, models=model_tuple),
            },
            default_provider=llm_config.default_provider,
            default_model=llm_config.default_model,
            active_provider=llm_config.active_provider,
            active_model=llm_config.active_model,
        )
        save_llm_config(llm_config, llm_config_file)
        typer.echo(f"Provider {provider} configured at {base_url}")
    except (ConfigurationError, OSError) as exc:
        raise typer.ClickException(str(exc)) from exc


@models_app.command("remove")
def models_remove(provider: str) -> None:
    """Remove an LLM provider configuration."""
    try:
        llm_config, llm_config_file = _load_config_file()
        if provider not in llm_config.providers:
            raise ConfigurationError(f"Unknown provider: {provider}")
        new_providers = {k: v for k, v in llm_config.providers.items() if k != provider}
        active_provider = llm_config.active_provider
        active_model = llm_config.active_model
        if active_provider == provider:
            active_provider = None
            active_model = None
        llm_config = LLMConfig(
            providers=new_providers,
            default_provider=llm_config.default_provider,
            default_model=llm_config.default_model,
            active_provider=active_provider,
            active_model=active_model,
        )
        save_llm_config(llm_config, llm_config_file)
        typer.echo(f"Provider {provider} removed")
    except (ConfigurationError, OSError) as exc:
        raise typer.ClickException(str(exc)) from exc


@models_app.command("edit")
def models_edit(
    provider: str,
    base_url: str | None = None,
    models: str = "",
) -> None:
    """Edit an LLM provider configuration."""
    try:
        llm_config, llm_config_file = _load_config_file()
        if provider not in llm_config.providers:
            raise ConfigurationError(f"Unknown provider: {provider}")
        cfg = llm_config.providers[provider]
        new_base_url = base_url if base_url is not None else cfg.base_url
        new_models = cfg.models
        if models:
            new_models = tuple(m.strip() for m in models.split(",") if m.strip())
        llm_config = LLMConfig(
            providers={
                **llm_config.providers,
                provider: LLMProviderConfig(base_url=new_base_url, models=new_models),
            },
            default_provider=llm_config.default_provider,
            default_model=llm_config.default_model,
            active_provider=llm_config.active_provider,
            active_model=llm_config.active_model,
        )
        save_llm_config(llm_config, llm_config_file)
        typer.echo(f"Provider {provider} updated")
    except (ConfigurationError, OSError) as exc:
        raise typer.ClickException(str(exc)) from exc


@models_app.command("key")
def models_key(
    provider: str,
    api_key: str | None = typer.Argument(
        None,
        help="API key for the provider; prompted securely when omitted.",
    ),
) -> None:
    """Store the API key for a configured LLM provider."""
    try:
        llm_config, _ = _load_config_file()
        if provider not in llm_config.providers:
            raise ConfigurationError(
                f"Unknown provider: {provider}. Add it first with 'fonck models add'."
            )
        if not api_key:
            api_key = typer.prompt(f"API key for {provider}", hide_input=True)
        settings = load_settings(require_api_key=False)
        save_llm_api_key(settings.llm_keys_file, provider, api_key)
        typer.echo(f"API key stored for {provider} at {settings.llm_keys_file}")
    except (ConfigurationError, OSError) as exc:
        raise typer.ClickException(str(exc)) from exc
