# FonckAgent

FonckAgent is a general-purpose agentic CLI harness. M1 provides an interactive DeepSeek-backed chat, a guarded shell tool, and resumable SQLite sessions for local coding and automation tasks.

## Requirements

- macOS or Linux
- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- A DeepSeek API key for live chat

## Install

```bash
uv sync --group dev
uv run fonck --help
```

The configuration is bootstrapped via the `fonck models` CLI commands. Running them creates the necessary configuration files under `~/.fonck/`:

```bash
fonck models add deepseek-api https://api.deepseek.com deepseek-flash   # create provider configuration
fonck models key deepseek-api                                            # store the API key (prompted securely)
fonck models select deepseek-api deepseek-flash                          # choose the active model
```

There are no built-in provider or model defaults: `~/.fonck/llm/config.json` must exist and be configured by the user. Until `fonck models add` has been run, `fonck` and the `fonck models` commands fail with an error explaining how to configure the file. The first provider added becomes the default provider, with its first model as the default model.

`fonck models key deepseek-api <API_KEY>` also accepts the key as an argument, but omitting it prompts with hidden input so the key is never recorded in shell history.

After these commands you'll have:

- `~/.fonck/llm/config.json` — provider/model configuration
- `~/.fonck/secrets/llm_keys.json` — API key (written with `600` permissions)
- `~/.fonck/config.toml` — trusted roots and shell policy (created on first run)

You can also select the active model from within chat:

```text
fonck> /models select deepseek-api deepseek-flash
```

Model management commands:

| Command | Behavior |
|---|---|
| `fonck models list` | List configured providers and models |
| `fonck models show` | Show the currently active provider and model |
| `fonck models add PROVIDER BASE_URL [MODELS]` | Add or update a provider (comma-separated models) |
| `fonck models edit PROVIDER [BASE_URL] [MODELS]` | Edit a provider |
| `fonck models remove PROVIDER` | Remove a provider |
| `fonck models key PROVIDER [API_KEY]` | Store the provider API key |
| `fonck models select PROVIDER MODEL` | Set the active provider and model |

## Interactive chat

Start a new chat in the current working directory:

```bash
uv run fonck
```

Type objectives naturally; no `run` subcommand is needed. One objective can involve multiple model calls and shell commands.

```text
fonck> Create a small Python calculator, compile it, run its tests, and run the program.
```

In-chat commands:

| Command | Behavior |
|---|---|
| `/sessions` | List saved sessions |
| `/resume SESSION_ID` | Switch to and resume a saved session |
| `/models select PROVIDER MODEL` | Set the active LLM provider and model |
| `/help` | Show in-chat help |
| `/exit` | Save and exit |

Direct session commands:

```bash
uv run fonck sessions
uv run fonck resume SESSION_ID
```

An interrupted objective continues from its persisted next action. Resuming a completed session preserves its history and accepts another objective. `fonck sessions` does not require an API key.

## Trusted roots and shell safety

Configure trusted roots in `~/.fonck/config.toml`:

```toml
trusted_roots = ["~/Workspace", "/another/directory/you/trust"]
```

If the file does not exist, the default is `~/Workspace`. Paths are expanded and resolved before policy checks.

- Commands launched beneath a configured trusted root are automatically approved.
- Commands elsewhere require interactive `[y/N]` approval.
- Denied commands do not start a process.
- The default command timeout is 60 seconds.
- At most 64 KiB each of stdout and stderr is retained, with truncation marked.
- Commands can create code, compile, test, and run scripts.
- Any command-line tool installed and available to your user account can be run via the shell tool, for example `git`, `python`, `uv`, compilers, linters, and test runners.

**Trusted roots are an approval policy, not filesystem containment.** There is no OS sandbox in M1. A command launched in a trusted directory still has your user permissions and can access paths outside that directory. Only trust directories where you accept automatic command execution.

## Sessions and audit history

Sessions are stored automatically in `~/.fonck/sessions.db` using embedded SQLite. No database server is required. The CLI creates the database and its versioned schema on first use.

Persisted state includes:

- Objectives, model messages, tool calls, and final responses
- Workspace and next orchestration action
- Shell requests, approval decisions, timing, exit status, bounded output, and errors
- Token and cache usage

Provider credentials are not intentionally recorded. Commands and their output can still contain sensitive text supplied by the user or model, so protect the session database. Corrupt or unsupported databases produce an error and are not silently replaced.

All configuration lives under `~/.fonck`: `config.toml`, `llm/config.json`, `secrets/llm_keys.json`, and `sessions.db`. Tests always isolate themselves in temporary data directories.

## Provider limits and caching

Defaults:

| Setting | Default |
|---|---|
| DeepSeek request timeout | 60 seconds |
| Transient network/429/5xx retries | 2 |
| Model/tool iterations per objective | 8 |
| Token budget per objective | 100,000 |

Retries use exponential backoff and respect `Retry-After`. Each limit can be set in `~/.fonck/config.toml` with `request_timeout_seconds`, `max_retries`, `max_iterations`, and `token_budget`.

DeepSeek [Context Caching](https://api-docs.deepseek.com/guides/kv_cache/) is automatic. FonckAgent preserves append-only conversation prefixes and reports `prompt_cache_hit_tokens` and `prompt_cache_miss_tokens` as cache hits and misses after responses. It does not cache generated responses locally. Cache hits are best-effort and are not guaranteed.

Shell limits can be set in `~/.fonck/config.toml` with `shell_timeout_seconds` and `shell_output_limit_bytes`.

## Testing

Unit tests require no network access or provider credentials:

```bash
uv run pytest -q tests/unit
```

Run deterministic integration tests with fake or mocked providers:

```bash
uv run pytest -q tests/integration
```

Run live DeepSeek integration tests only with an API key and explicit opt-in:

```bash
uv run pytest --run-deepseek -q tests/integration -m deepseek
```

The live tests use the configured model and temporary trusted workspaces. The deterministic integration workflow writes, compiles, tests, and runs a small Python program, then resumes its session without replaying shell results.

## Troubleshooting

- **LLM config file not found**: Run `fonck models add PROVIDER BASE_URL MODEL` (for example `fonck models add deepseek-api https://api.deepseek.com deepseek-flash`) to create `~/.fonck/llm/config.json`, then `fonck models select PROVIDER MODEL`.
- **DeepSeek API key not found**: Run `fonck models key deepseek-api` to store the key in `~/.fonck/secrets/llm_keys.json` with `600` permissions.
- **Authentication or rate-limit errors**: Check the key, account access, and provider status. Retry limits are configurable.
- **Approval prompt appears unexpectedly**: Check the session workspace and resolved `trusted_roots` configuration.
- **Command or request timeout**: Increase the corresponding timeout only when necessary.
- **Iteration or token budget exceeded**: Start a more focused objective or raise the relevant budget deliberately.
- **Session not found**: Use `uv run fonck sessions` to list valid UUIDs.
- **Database corruption or unsupported schema**: Preserve the file for diagnosis; FonckAgent does not overwrite it automatically.

## M1 limitations

M1 supports one configured provider and the shell tool. Multi-provider support, Playwright browser automation, Knowledge Memory, autonomous scheduling, stock trading, evaluation workflows, domain extension kits, Windows support, and stronger OS-level sandboxing are deferred to later work.
