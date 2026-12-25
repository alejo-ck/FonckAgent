# FonckAgent

FonckAgent is a general-purpose agentic CLI harness. M1 provides an interactive DeepSeek-backed chat, a guarded shell tool, and resumable SQLite sessions for local coding and automation tasks.

## Requirements

- macOS (the CLI installer is macOS-only; Windows support is tracked as milestone M6, and Linux is unverified)
- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- A DeepSeek API key for live chat

## Install

Two ways to run FonckAgent:

- **As an installed CLI (macOS)** — `./scripts/install.sh` puts `fonck` on your `PATH` so it works from any directory and keeps itself up to date. See [Install as a CLI (macOS)](#install-as-a-cli-macos).
- **From a checkout (development)** — `uv run fonck` runs the working tree without installing anything. See [Run from a checkout](#run-from-a-checkout).

### Install as a CLI (macOS)

Prerequisites: macOS and [`uv`](https://docs.astral.sh/uv/) on `PATH`. The installer refuses to run on other platforms (Windows support is tracked as milestone M6; Linux is unverified).

From a clone of the repository:

```bash
./scripts/install.sh
```

That runs `uv tool install --force` against the repository's `main` branch on GitHub (the stable version), so the installed `fonck` is a normal, non-editable install. The script then:

- prints the exact `export PATH=...` line if the `uv` tool bin directory is not on your `PATH` yet (or tells you to run `uv tool update-shell`),
- verifies the installed binary from an unrelated temporary directory by running `fonck --version`, `fonck --help`, and `fonck models show`. Only a failing `--version` aborts the install; the other two are reported as warnings when, for example, no model provider is configured yet,
- never reads or writes your `~/.fonck` data.

Open a new terminal after the first install, then confirm it works from any directory:

```bash
fonck --version
fonck --help
fonck models show
```

Options:

| Option | Effect |
|---|---|
| `--from <path-or-url>` | Install from a local checkout or any git URL instead of GitHub `main`. `--from .` installs the checkout that contains the script. |
| `--no-verify` | Skip the post-install verification commands |
| `--help` | Show the installer's usage |

The default source is `git+ssh://git@github.com/alejo-ck/FonckAgent` because the repository is private today: the SSH URL requires a GitHub SSH key. Once the repository is public, `./scripts/install.sh --from git+https://github.com/alejo-ck/FonckAgent` works without SSH keys.

#### Upgrades and auto-update

An installed `fonck` refreshes itself from the source it was installed from **on every start**: it runs `uv tool upgrade fonck-agent` before the CLI does anything else. If nothing changed, it stays silent; if a new version is installed, it prints `fonck: updated to <version> (applies on next start)`. Failures, timeouts, and a missing `uv` never block startup — they print one line and continue with the version already installed.

- Installed from GitHub `main` (the default) → each start picks up the latest `main`.
- Installed with `--from .` → each start re-installs from that checkout, so a working tree's code is used while developing.
- `uv run fonck` from a checkout **never** auto-updates: it skips the update entirely, so development runs cost nothing.
- Upgrading on demand is either re-running `scripts/install.sh` or just starting `fonck`.

Auto-update settings in `~/.fonck/config.toml`:

| Setting | Default | Meaning |
|---|---|---|
| `auto_update` | `true` | Refresh the installed CLI on every start. Set to `false` to disable updates permanently |
| `self_update_timeout_seconds` | `30` | How long `uv tool upgrade` may run before the check is abandoned and `fonck` starts anyway |

Opting out of automatic updates:

- Permanently: `auto_update = false` in `~/.fonck/config.toml`.
- Per command: `FONCK_NO_AUTO_UPDATE=1 fonck` (any non-empty value disables the check for that run).

#### Uninstall

```bash
./scripts/uninstall.sh
```

This runs `uv tool uninstall fonck-agent` and leaves `~/.fonck` (configuration, API keys, sessions, skills) untouched, printing the command to remove it by hand. Running it when `fonck` is already uninstalled is a message, not an error.

To also delete your data:

```bash
./scripts/uninstall.sh --purge-data          # asks for confirmation on a terminal
./scripts/uninstall.sh --purge-data --yes    # no question, for scripts
```

`--purge-data` prints the resolved data directory and its top-level entries before asking one `[y/N]` question (default no). When stdin is not a terminal and `--yes` is not given, the data directory is never deleted.

### Run from a checkout

```bash
uv sync --group dev
uv run fonck --help
```

`uv run fonck` stays the development workflow: it runs the working tree, is not installed as a tool, and never auto-updates.

### Configure a model provider

The commands below work the same for the installed CLI and for `uv run fonck` (use `uv run fonck models ...` if you have not installed the CLI). The configuration is bootstrapped via the `fonck models` CLI commands. Running them creates the necessary configuration files under `~/.fonck/`:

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
| `/skills` | List discovered skills |
| `/load-skill` | Open an interactive selector and immediately start applying the chosen skill, whose instructions then become binding |
| `/compact` | Compact conversation context now |
| `/clear` | Start a new session in the same workspace (the old session stays resumable) |
| `/help` | Show in-chat help |
| `/exit` | Save and exit |

Direct session commands:

```bash
uv run fonck sessions
uv run fonck resume SESSION_ID
```

An interrupted objective continues from its persisted next action. Resuming a completed session preserves its history and accepts another objective. `fonck sessions` does not require an API key.

### Prompt editing and queueing

The interactive prompt supports line editing and history:

- `Up` / `Down` browse previously submitted prompts (the prompt you were typing is restored when you return past the newest entry).
- `Left` / `Right`, `Home` / `End`, `Backspace` / `Delete`, and `Ctrl+A` / `Ctrl+E` / `Ctrl+U` / `Ctrl+K` / `Ctrl+W` edit the current line.
- Pasting a multi-line block inserts it into the prompt as one message: the block keeps its line breaks, renders across indented rows, and Enter submits the whole block as a single prompt stored as one history entry. `Ctrl+J` and `Option`/`Alt+Enter` insert a manual newline. Terminals that support bracketed paste (most modern emulators) report the paste as one unit; where the mode is unavailable — inside GNU screen 4.0.x, for example, which does not forward it — `fonck` falls back to treating the line breaks of a fast input burst as inserted newlines, so nothing in the burst submits — including a clipboard that ends with a line break; press Enter afterwards to send the block.
- While an objective is running, the `fonck>` prompt stays visible and editable. Type another prompt and press Enter to queue it; multiple prompts are executed in FIFO order after the current objective finishes (queued slash commands run the same way).
- The hint below the prompt shows the number of queued prompts. Clear the queue with `Ctrl+G` or `Ctrl+Q`. `Ctrl+C` and `Ctrl+D` also clear the queue while an objective is running. At an idle empty prompt, `Ctrl+C` or `Ctrl+D` exits the chat.
- macOS `Cmd+C` / `Cmd+D` are normally handled by Terminal.app itself, so use the Control shortcuts above; `Alt+C` / `Alt+D` are also recognized when your terminal sends Meta/Option.
- If a command needs shell approval, the prompt changes to `Approve? [y/N]`; answer `y` or `n` and press Enter to continue. Any partially typed queued prompt is preserved.

### Progress and status bar

While an objective runs, chat prints progress lines such as:

```text
[iter 1/1000] requesting deepseek-api/deepseek-flash…
[iter 1/1000] running shell: python -m pytest -q
[iter 1/1000] shell finished (exit 0, 0.42s)
[iter 2/1000] model response received (1840 tokens)
```

A one-line status summary is refreshed on every progress event and after each model response:

```text
session 6f1c… | fonck 0.1.0 | deepseek-api/deepseek-flash | iter 42/1000 | ctx 12,340/200,000 (6%) | objective 1,890,000/10,000,000 (19%) | session total 2,450,000
```

Fields: session id, running version (`fonck <version>`), active provider/model, current iteration (`N/M`), estimated context tokens against `context_limit_tokens` (same basis as compaction), objective tokens against `token_budget`, and cumulative session tokens. On a TTY, the status line, editable prompt, and queue hint stay anchored at the bottom of the terminal while progress lines are written above them. Shell approval temporarily switches the prompt to `Approve? [y/N]` and restores the normal prompt afterwards. The version shown is the one the running process was started with: after an auto-update installs a newer version, the status bar keeps reporting the old one until you start `fonck` again, which is why the update message says it applies on the next start. When stdout is not a TTY (pipes, redirects, tests), each update prints the rendered status line once.

When an objective completes, the final assistant response is rendered in bold bright green on a TTY so it stands out from progress lines; non-TTY output remains plain text.

### Exit session id

On every exit path (`/exit`, EOF, Ctrl-C), chat prints the session id and a ready-to-copy resume command:

```text
Session: 6f1c9a7e-2b1a-4d8e-9a4e-3f2c1b0d9e11
Resume with: fonck resume 6f1c9a7e-2b1a-4d8e-9a4e-3f2c1b0d9e11
```

## Skills

FonckAgent loads Cline/Claude-compatible skills laid out as `<name>/SKILL.md` from **one folder only**:

- `~/.fonck/skills` (or `<data_dir>/skills` when the data directory is configured elsewhere)

Install a skill by copying its directory in there, for example
`cp -R ~/.cline/skills/spec-driven-development ~/.fonck/skills/`. Nothing else is scanned: Cline's own
`~/.cline/skills`, a workspace-local `.fonck/skills`, and any `skill_roots` entry are ignored, so the
skills available to `fonck` are exactly the ones you installed yourself.

Each `SKILL.md` starts with a YAML front-matter block between `---` lines:

```markdown
---
name: spec-driven-development
description: Spec-driven development workflow for creating plans and executing tasks
---

# Instructions
...
```

Only `name` and `description` are read; other front-matter keys such as `metadata`, `compatibility`, and `allowed-tools` are ignored. If `name` is missing it defaults to the directory name; if `description` is missing it defaults to the first non-empty body line.

When skills are available, the system prompt lists them and the model can call the built-in `load_skill` tool (no shell approval required). The tool result contains the skill body and its absolute skill directory so relative references resolve. You can also list and load skills directly:

| Command | Behavior |
|---|---|
| `/skills` | List discovered skills, marking the active one with `(active)` |
| `/load-skill` | Open an interactive selector, choose a skill, and start applying it (its instructions become binding) |
| `/compact` | Summarize older messages now (manual context compaction) |

### Active skill

A loaded skill becomes the session's active skill. Its instructions are injected into the system prompt as an `Active skill: <name>` block (name, absolute skill directory, a binding notice, and the skill body), so they are in force for every following objective without you restating them. The block is present from the next objective onward, remains after context compaction, and survives `fonck resume` because the active skill is derived from the session's last `skill.loaded` event.

- Loading another skill replaces the active one (last load wins).
- `/clear` starts a new session with no active skill; the previous session keeps its own active skill when resumed.
- The `load_skill` tool result also states that the skill is now binding, and `/load-skill` prints an `Active skill: <name> (binding until another skill is loaded or /clear)` confirmation.

In the terminal, `/load-skill` opens a selector: use Up/Down to highlight a skill and Enter to load it, type a number for quick selection, or press Ctrl+C to cancel. In non-interactive mode it falls back to a numbered prompt. `/load-skill` and the `load_skill` tool record a `skill.loaded` event (name and path).

### Starting a skill right away

A successful `/load-skill` does not stop at loading: it immediately submits an objective that tells the agent to begin applying the skill now, so the next thing you see is the skill in action. What "applying it" means is the skill's business — a skill that asks which command to run asks you itself, as part of working.

- A cancelled selection, an unknown skill name, or an unavailable skill registry starts nothing.
- The follow-on objective is an ordinary objective: it appears in `session.objectives`, counts toward the iteration and token budgets, and is preserved by `fonck resume`.
- Prompts you typed while a previous objective was running are replayed after it, in order.
- Skills are instructions only; no skill code is executed.

## Context compaction

Long conversations are compacted automatically before the context approaches the configured limit. Configure it in `~/.fonck/config.toml`:

| Setting | Default | Meaning |
|---|---|---|
| `context_limit_tokens` | `200000` | Model context window budget; set it to what your model actually serves (for example `128000` for DeepSeek 128K-context models) |
| `auto_compaction` | `true` | Compact automatically when the threshold is reached |
| `compaction_threshold_percent` | `80` | Compact at this percentage of `context_limit_tokens` |
| `compaction_keep_recent_messages` | `4` | Number of most recent messages kept verbatim |

`context_limit_tokens` is the single window the status line reports as `ctx used/limit`, so its percentage is the distance to compaction. Set it to your model's real window: a value above what the provider serves fails the request before compaction fires, and a value far below wastes usable context.

Context size is estimated from the latest model response usage (`prompt_tokens + completion_tokens`) plus a `len(text) // 4` estimate for messages appended since, falling back to a content estimate when no usage exists.

When the threshold is reached before the next model request, the orchestrator asks the current model (with no tools) to summarize older messages. The initial system prompt and recent messages are preserved, tool-call/tool-result pairs are never split, and the summary is stored as a user message prefixed `Conversation summary (auto-compacted):`. A `context.compacted` event records the summary, replaced message count, before/after estimates, and usage. Compaction usage counts toward session and objective tokens but does not consume a model iteration.

Use `/compact` to run the same compaction on demand. It refuses while an objective has a pending approval or tool. If compaction fails, the objective fails with `Context compaction failed: …`. Compaction requires a model call, so it also consumes tokens, and the summary is lossy by nature.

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
| Model/tool iterations per objective | 1,000 |
| Token budget per objective | 10,000,000 |
| Repeated action cycles before circuit breaker | 3 |

Retries use exponential backoff and respect `Retry-After`. Each limit can be set in `~/.fonck/config.toml` with `request_timeout_seconds`, `max_retries`, `max_iterations`, `token_budget`, and `loop_repetition_limit`.

The default budgets are intentionally generous for long coding and refactoring objectives. `max_iterations` is 10× the earlier value, while `token_budget` is scaled further because every model call resends conversation context, so a practical long-task average is around 10,000 tokens per iteration rather than 1,000. Most objectives finish far below these ceilings; the loop circuit breaker still stops repetitive behavior early, and either budget can be lowered in `~/.fonck/config.toml` if you want tighter cost or runtime control.

`max_iterations` is a high emergency ceiling. To stop unproductive loops sooner, the orchestrator fingerprints each model response's tool-call action (tool names plus canonicalized arguments) within the current objective, including across pause/resume. When the same action or action cycle repeats `loop_repetition_limit` times (default `3`, meaning more than twice), the circuit breaker opens before the repeated action executes again: the objective fails with `Repetitive loop detected…`, records a `loop.detected` event followed by an `error` event, and leaves the session failed for inspection or a fresh objective. Repetition history is reconstructed from persisted events, so resuming a paused objective keeps the same guard state.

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
- **Repetitive loop detected**: The agent repeated the same tool action or action cycle more than twice; inspect the recorded `loop.detected` event, refine the objective or context, and raise `loop_repetition_limit` only if the repetition is intentional.
- **Iteration or token budget exceeded**: Start a more focused objective or raise the relevant budget deliberately.
- **Session not found**: Use `uv run fonck sessions` to list valid UUIDs.
- **`fonck: update failed (...)` or `fonck: update skipped (uv not found on PATH)`**: The self-update check could not reach the install source. `fonck` starts anyway with the version already installed. Check that `uv` is on `PATH` and that you can `git ls-remote` the source, or set `auto_update = false` in `~/.fonck/config.toml`.
- **`fonck: update timed out after 30s; continuing`**: The source was unreachable or slow. Raise `self_update_timeout_seconds` in `~/.fonck/config.toml` if the check is normally slow on your connection.
- **`fonck: command not found` right after installing**: The `uv` tool bin directory is not on your `PATH` yet. The installer printed the exact `export PATH=...` line; add it to your shell profile or run `uv tool update-shell`, then open a new terminal.
- **Database corruption or unsupported schema**: Preserve the file for diagnosis; FonckAgent does not overwrite it automatically.

## M1 limitations

M1 supports one configured provider and the shell tool. Multi-provider support, Playwright browser automation, Knowledge Memory, autonomous scheduling, stock trading, evaluation workflows, domain extension kits, Windows support, and stronger OS-level sandboxing are deferred to later work.

Platform support today: macOS is the supported platform and the only one the CLI installer accepts. Linux is unverified (a checkout run with `uv run fonck` may work, but nothing is tested or guaranteed there). Windows is not available yet — it is tracked as milestone M6. Running from a checkout with `uv run fonck` remains the supported development workflow on macOS.
