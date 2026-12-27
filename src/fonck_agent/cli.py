from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer

from fonck_agent import __version__
from fonck_agent.chat import ChatInterface, format_sessions
from fonck_agent.config import (
    ConfigurationError,
    LLMConfig,
    LLMProviderConfig,
    Settings,
    llm_config_path,
    load_llm_config,
    load_settings,
    save_llm_api_key,
    save_llm_config,
)
from fonck_agent.models.base import ModelAdapter
from fonck_agent.models.deepseek import DeepSeekAdapter
from fonck_agent.orchestrator import AgentOrchestrator
from fonck_agent.policy import TrustedRootPolicy
from fonck_agent.selfupdate import maybe_update
from fonck_agent.sessions.repository import (
    SessionStorageError,
    SQLiteSessionRepository,
)
from fonck_agent.skills import SkillRegistry
from fonck_agent.tools.browser import (
    BrowserBackend,
    BrowserBackendFactory,
    BrowserToolAdapter,
    CrawlToolAdapter,
    PlaywrightBackend,
)
from fonck_agent.tools.discovery import discover_tools
from fonck_agent.tools.registry import ToolRegistry, format_tools
from fonck_agent.tools.robots import RobotsPolicy, deferred_httpx_fetcher
from fonck_agent.tools.shell import ShellTool, ShellToolAdapter
from fonck_agent.tools.skills import SkillToolAdapter
from fonck_agent.ui import create_presenter

app = typer.Typer(
    name="fonck",
    help="FonckAgent interactive CLI",
    invoke_without_command=True,
    no_args_is_help=False,
)

_models_app = typer.Typer(name="models", help="Manage LLM model provider configurations")
app.add_typer(_models_app, name="models")


@dataclass(slots=True)
class _Runtime:
    settings: Settings
    repository: SQLiteSessionRepository
    orchestrator: AgentOrchestrator
    skills: SkillRegistry


def build_skill_registry(settings: Settings) -> SkillRegistry:
    """Skills come from one place only: <data_dir>/skills (default ~/.fonck/skills)."""
    return SkillRegistry([settings.data_dir / "skills"])


def _build_shell_tool(settings: Settings) -> ShellTool:
    return ShellTool(
        TrustedRootPolicy(settings.trusted_roots),
        timeout_seconds=settings.shell_timeout_seconds,
        output_limit_bytes=settings.shell_output_limit_bytes,
    )


def _browser_factory(settings: Settings) -> BrowserBackendFactory:
    """A factory building a lazy Chromium backend; one per browser tool."""

    def factory() -> BrowserBackend:
        return PlaywrightBackend(headless=settings.browser_headless)

    return factory


def _browser_tools(settings: Settings) -> tuple[BrowserToolAdapter, CrawlToolAdapter]:
    """The two browser tools, sharing one robots cache and the polite delay."""
    robots = RobotsPolicy(
        deferred_httpx_fetcher(),
        default_delay=settings.browser_crawl_delay_seconds,
    )
    factory = _browser_factory(settings)
    return (
        BrowserToolAdapter(settings, backend_factory=factory, robots=robots),
        CrawlToolAdapter(settings, backend_factory=factory, robots=robots),
    )


def build_tools(
    settings: Settings,
    shell: ShellTool | None = None,
    skills: SkillRegistry | None = None,
) -> ToolRegistry:
    """Built-in tools plus whatever lives in <data_dir>/tools."""
    registry = ToolRegistry()
    shell_tool = shell if shell is not None else _build_shell_tool(settings)
    skill_registry = skills if skills is not None else build_skill_registry(settings)
    registry.register(ShellToolAdapter(shell_tool))
    registry.register(SkillToolAdapter(skill_registry))
    for tool in _browser_tools(settings):
        registry.register(tool)
    for warning in discover_tools(settings.tools_dir, registry):
        typer.echo(warning, err=True)
    return registry


def build_runtime(settings: Settings, model: ModelAdapter | None = None) -> _Runtime:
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
    skills = build_skill_registry(settings)
    tools = build_tools(settings, skills=skills)
    orchestrator = AgentOrchestrator(
        model=model,
        repository=repository,
        tools=tools,
        max_iterations=settings.max_iterations,
        loop_repetition_limit=settings.loop_repetition_limit,
        context_limit_tokens=settings.context_limit_tokens,
        auto_compaction=settings.auto_compaction,
        compaction_threshold_percent=settings.compaction_threshold_percent,
        compaction_keep_recent_messages=settings.compaction_keep_recent_messages,
        skills=skills,
    )
    return _Runtime(
        settings=settings,
        repository=repository,
        orchestrator=orchestrator,
        skills=skills,
    )


def _cli_error(message: str) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(code=1)


def _load_config_file(*, allow_missing: bool = False) -> tuple[LLMConfig, Path]:
    llm_config_file = llm_config_path()
    if allow_missing and not llm_config_file.is_file():
        return LLMConfig(), llm_config_file
    return load_llm_config(llm_config_file), llm_config_file


def _chat_interface(runtime: _Runtime) -> ChatInterface:
    settings = runtime.settings
    return ChatInterface(
        repository=runtime.repository,
        orchestrator=runtime.orchestrator,
        presenter=create_presenter(typer.echo),
        model_label=f"{settings.provider}/{settings.model}",
        skills=runtime.skills,
    )


def start_new_chat() -> None:
    try:
        runtime = build_runtime(load_settings())
        session = runtime.repository.create_session(runtime.settings.workspace)
        _chat_interface(runtime).run(session)
    except (ConfigurationError, SessionStorageError) as exc:
        raise _cli_error(str(exc)) from exc


def show_sessions() -> None:
    try:
        settings = load_settings(require_api_key=False)
        repository = SQLiteSessionRepository(settings.database_path)
        typer.echo(format_sessions(repository.list_sessions()))
    except (ConfigurationError, SessionStorageError) as exc:
        raise _cli_error(str(exc)) from exc


def resume_chat(session_id: str) -> None:
    try:
        runtime = build_runtime(load_settings())
        session = runtime.repository.get_session(session_id)
        _chat_interface(runtime).run(session)
    except (ConfigurationError, SessionStorageError) as exc:
        raise _cli_error(str(exc)) from exc


@app.callback()
def main(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option("--version", help="Show the installed version and exit.", is_eager=True),
    ] = False,
) -> None:
    if version:
        typer.echo(f"fonck {__version__}")
        raise typer.Exit()
    maybe_update(emit=lambda message: typer.echo(message, err=True))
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


@app.command("tools")
def tools_command() -> None:
    """List the tools the agent can call."""
    try:
        settings = load_settings(require_api_key=False)
        typer.echo("\n".join(format_tools(build_tools(settings))))
    except (ConfigurationError, SessionStorageError) as exc:
        raise _cli_error(str(exc)) from exc


@_models_app.command("select")
def models_select(provider: str, model: str) -> None:
    """Select the active LLM provider and model."""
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
        raise _cli_error(str(exc)) from exc


@_models_app.command("list")
def models_list() -> None:
    """List configured LLM providers and models."""
    try:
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
    except (ConfigurationError, OSError) as exc:
        raise _cli_error(str(exc)) from exc


@_models_app.command("show")
def models_show() -> None:
    """Show the currently configured LLM provider and model."""
    try:
        llm_config, _ = _load_config_file()
        if not llm_config.providers:
            typer.echo("No LLM providers configured.")
            typer.echo(f"Default provider: {llm_config.default_provider}")
            typer.echo(f"Default model: {llm_config.default_model}")
            return
        active_provider = llm_config.active_provider or llm_config.default_provider
        active_model = llm_config.active_model or llm_config.default_model
        cfg = llm_config.providers.get(active_provider)
        models_str = ", ".join(cfg.models) if cfg and cfg.models else "(any)"
        typer.echo(f"Active provider: {active_provider}")
        typer.echo(f"Active model: {active_model}")
        typer.echo(f"Configured models: {models_str}")
        typer.echo(f"Provider URL: {cfg.base_url if cfg else 'N/A'}")
    except (ConfigurationError, OSError) as exc:
        raise _cli_error(str(exc)) from exc


@_models_app.command("add")
def models_add(
    provider: str,
    base_url: str,
    models: str = typer.Argument("", help="Comma-separated model names."),
) -> None:
    """Add or update an LLM provider configuration."""
    try:
        llm_config, llm_config_file = _load_config_file(allow_missing=True)
        model_tuple = tuple(m.strip() for m in models.split(",") if m.strip()) if models else ()
        is_first_provider = not llm_config.providers
        if is_first_provider and not model_tuple:
            raise ConfigurationError(
                "Provide at least one model when adding the first provider, for example "
                "'fonck models add deepseek-api https://api.deepseek.com deepseek-flash'."
            )
        llm_config = LLMConfig(
            providers={
                **llm_config.providers,
                provider: LLMProviderConfig(base_url=base_url, models=model_tuple),
            },
            default_provider=provider if is_first_provider else llm_config.default_provider,
            default_model=model_tuple[0] if is_first_provider else llm_config.default_model,
            active_provider=llm_config.active_provider,
            active_model=llm_config.active_model,
        )
        save_llm_config(llm_config, llm_config_file)
        typer.echo(f"Provider {provider} configured at {base_url}")
    except (ConfigurationError, OSError) as exc:
        raise _cli_error(str(exc)) from exc


@_models_app.command("remove")
def models_remove(provider: str) -> None:
    """Remove an LLM provider configuration."""
    try:
        llm_config, llm_config_file = _load_config_file()
        if provider not in llm_config.providers:
            raise ConfigurationError(f"Unknown provider: {provider}")
        new_providers = {k: v for k, v in llm_config.providers.items() if k != provider}
        default_provider = llm_config.default_provider
        default_model = llm_config.default_model
        if default_provider == provider:
            default_provider = ""
            default_model = ""
        active_provider = llm_config.active_provider
        active_model = llm_config.active_model
        if active_provider == provider:
            active_provider = None
            active_model = None
        llm_config = LLMConfig(
            providers=new_providers,
            default_provider=default_provider,
            default_model=default_model,
            active_provider=active_provider,
            active_model=active_model,
        )
        save_llm_config(llm_config, llm_config_file)
        typer.echo(f"Provider {provider} removed")
    except (ConfigurationError, OSError) as exc:
        raise _cli_error(str(exc)) from exc


@_models_app.command("edit")
def models_edit(
    provider: str,
    base_url: str | None = typer.Argument(None, help="New provider base URL."),
    models: str = typer.Argument("", help="Comma-separated model names."),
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
        raise _cli_error(str(exc)) from exc


@_models_app.command("key")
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
        raise _cli_error(str(exc)) from exc
