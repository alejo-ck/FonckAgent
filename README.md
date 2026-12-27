# FonckAgent

FonckAgent is a general-purpose agentic CLI harness. M1 provides an interactive DeepSeek-backed chat, a guarded shell tool, and resumable SQLite sessions for local coding and automation tasks.

## Requirements

- macOS (the CLI installer is macOS-only; Windows support is tracked as milestone M6, and Linux is unverified)
- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- A DeepSeek API key for live chat

## Install

Two ways to run FonckAgent:

- **As an installed CLI (macOS)** — `./scripts/install.sh`, or `curl -fsSL .../install.sh | bash` without cloning, puts `fonck` on your `PATH` so it works from any directory and keeps itself up to date. See [Install as a CLI (macOS)](#install-as-a-cli-macos).
- **From a checkout (development)** — `uv run fonck` runs the working tree without installing anything. See [Run from a checkout](#run-from-a-checkout).

### Install as a CLI (macOS)

Prerequisites: macOS and [`uv`](https://docs.astral.sh/uv/) on `PATH`. The installer refuses to run on other platforms (Windows support is tracked as milestone M6; Linux is unverified).

Without cloning anything — the same script, piped straight into `bash`:

```bash
curl -fsSL https://raw.githubusercontent.com/alejo-ck/FonckAgent/main/scripts/install.sh | bash
```

Or from a clone of the repository:

```bash
./scripts/install.sh
```

Both run `uv tool install --force` against the repository's `main` branch on GitHub (the stable version), so the installed `fonck` is a normal, non-editable install. Piping only changes where the script comes from: it never needs a checkout, it needs no SSH key, and it installs the same `git+https://` source. The script then:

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
| `--from <path-or-url>` | Install from a local checkout or any git URL instead of GitHub `main`. `--from .` installs the checkout that contains the script, so it is rejected when the script is piped into `bash` (there is no checkout behind a pipe) |
| `--ssh` | Install from `git+ssh://git@github.com/alejo-ck/FonckAgent` instead of the HTTPS source, which needs a GitHub SSH key. Cannot be combined with `--from` |
| `--with-browser` | Also install the browser extra (Playwright, protego, httpx) and download Chromium for the `browser` and `crawl` tools |
| `--no-verify` | Skip the post-install verification commands |
| `--help` | Show the installer's usage |

The default source is `git+https://github.com/alejo-ck/FonckAgent`: it is anonymous, needs no SSH key, and is what the `curl` one-liner uses. If you would rather install over SSH, pass `--ssh` to use `git+ssh://git@github.com/alejo-ck/FonckAgent` (a GitHub SSH key is required).

The `curl` line fetches the script from `main`, which is where the installer lives; the installed `fonck` still updates from the source above, so re-running the same one-liner later is a no-op upgrade.

Note that piping a remote script into `bash` runs it before you have read it. To review it first:

```bash
curl -fsSL https://raw.githubusercontent.com/alejo-ck/FonckAgent/main/scripts/install.sh -o install.sh
less install.sh
bash install.sh
```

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
# or, without a clone:
curl -fsSL https://raw.githubusercontent.com/alejo-ck/FonckAgent/main/scripts/uninstall.sh | bash
```

This runs `uv tool uninstall fonck-agent` and leaves `~/.fonck` (configuration, API keys, sessions, skills) untouched, printing the command to remove it by hand. Running it when `fonck` is already uninstalled is a message, not an error.

To also delete your data:

```bash
./scripts/uninstall.sh --purge-data          # asks for confirmation on a terminal
./scripts/uninstall.sh --purge-data --yes    # no question, for scripts
```

`--purge-data` prints the resolved data directory and its top-level entries before asking one `[y/N]` question (default no). When stdin is not a terminal and `--yes` is not given — including when the script is piped into `bash` — the data directory is never deleted.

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
| `/tools` | List the tools the agent can call |
| `/load-skill` | Open an interactive selector and immediately start applying the chosen skill, whose instructions then become binding |
| `/unload-skill` | Deactivate the active skill so its instructions stop being binding |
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
- Typing `/` opens a drop-down of the available slash commands right under the prompt. Keep typing to narrow the list to the commands whose names start with what you typed (case-insensitive). `Up` / `Down` move the highlight inside the list, `Tab` completes the highlighted command into the prompt so you can add arguments, and `Enter` completes and runs it. Commands that take arguments (`/resume`, `/models`, `/load-skill`) are completed with a trailing space. The list closes as soon as nothing matches, when you type a command name in full, or when you type a space after the name — and `Up` / `Down` go back to browsing prompt history when it is closed. The window shows up to eight entries and scrolls, marking the hidden ones with `… N above` / `… N more`.
- While an objective is running, the `fonck>` prompt stays visible and editable. Type another prompt and press Enter to queue it; multiple prompts are executed in FIFO order after the current objective finishes (queued slash commands run the same way).
- The hint below the prompt shows the number of queued prompts. Clear the queue with `Ctrl+G` or `Ctrl+Q`. `Ctrl+C` and `Ctrl+D` also clear the queue while an objective is running. At an idle empty prompt, `Ctrl+C` or `Ctrl+D` exits the chat.
- macOS `Cmd+C` / `Cmd+D` are normally handled by Terminal.app itself, so use the Control shortcuts above; `Alt+C` / `Alt+D` are also recognized when your terminal sends Meta/Option.
- If a command needs shell approval, the prompt changes to `Approve? [y/N]` (and turns bold red); answer `y` or `n` and press Enter to continue. Any partially typed queued prompt is preserved.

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
session 6f1c… | fonck 0.1.0 | deepseek-api/deepseek-flash | iter 42/1000 | ctx 12,340/200,000 (6%) | tokens 2,450,000 (cached 1,800,000 | uncached 90,000 | out 40,000)
```

Fields: session id, running version (`fonck <version>`), active provider/model, current iteration (`N/M`), estimated context tokens against `context_limit_tokens` (same basis as compaction), and the session's cumulative tokens split into cached input, uncached input, and output tokens. Tokens are counted per session, not per objective: the counters accumulate across every objective, compaction, and resume in the session, and never reset until a new session starts. In a narrow terminal the tail of the line is truncated, so the token split may not fit. On a TTY, the status line, editable prompt, and queue hint stay anchored at the bottom of the terminal while progress lines are written above them. Shell approval temporarily switches the prompt to `Approve? [y/N]` and restores the normal prompt afterwards. The version shown is the one the running process was started with: after an auto-update installs a newer version, the status bar keeps reporting the old one until you start `fonck` again, which is why the update message says it applies on the next start. When stdout is not a TTY (pipes, redirects, tests), each update prints the rendered status line once.

When an objective completes, the final assistant response is rendered in bright green on a TTY so it stands out from progress lines; non-TTY output remains plain text. The token summary line printed with it reports the session totals split by kind: `Tokens: 2,450,000; cached 1,800,000 | uncached 90,000 | out 40,000`.

On a TTY the chat also uses color to separate what is happening: tool activity (`running shell: …`, `shell finished (…)`, `loading skill: …`) is highlighted in bright yellow, the `fonck>` prompt is bold magenta, the approval prompt is bold red, and the status bar is rendered as a white-on-blue band that spans the full terminal width (the status text is padded to the row and truncated with `…` when the terminal is too narrow, so the bar never wraps onto a second line). Non-TTY output stays plain, with no ANSI codes.

### Shell output boxes

Shell output is not dumped into the transcript line by line. Each finished command becomes a collapsible box written into the transcript where the command happened, in order with the rest of the chat output and above the status bar:

```text
[iter 1/1000] running shell: pytest -q
▸ shell finished (exit 1, 0.10s) · 34 lines
[iter 2/1000] running shell: git status
▸ shell finished (exit 0, 0.05s) · 12 lines
[iter 3/1000] running shell: cat > notes.txt <<'EOF' …
▸ running shell: cat > notes.txt <<'EOF' … · 5 lines
▸ shell finished (exit 0, 0.05s) · 1 line
session 6f1c… | fonck 0.1.0 | deepseek-api/deepseek-flash | iter 3/1000 | ctx 12,340/200,000 (6%) | tokens …
fonck>
Ctrl+O toggles the selected block · Ctrl+I/Ctrl+P picks another
```

- One box is always **selected**, and its header (`▸`/`▾` plus the title) is drawn in **teal** so you can see which block `Ctrl+O` acts on. A new box takes the selection when it arrives.
- `Ctrl+I` moves the selection to the previous box and `Ctrl+P` to the next one; the selection stops at the ends of the list. Neither key has to be held down with anything else, and because `Ctrl+I` is the same byte a terminal sends for `Tab`, `Tab` moves the selection up too. `Ctrl+I`/`Tab` moves the box selection only while the command drop-down is closed: while it is open, `Tab` completes the highlighted command instead. The arrow keys keep belonging to the prompt: `↑`/`↓` still browse prompt history even right after picking a box, and `↑`/`↓` never touch the boxes. Picking a box only moves the highlight — it expands nothing.
- Press `Ctrl+O` to expand the selected box (the newest one to begin with): the body is drawn **in place**, right under the `▾` header it belongs to, dimmed and capped to the terminal height, with lines that do not fit summarized as `… N more lines`. The rows that followed the box move down and keep their order, so the output stays attached to the step that produced it. Press `Ctrl+O` again and the body is redrawn as the collapsed `▸` header. The complete output is always on the model side — the box only limits what is drawn.
- Boxes keep their own state: expanding or collapsing one leaves the others as they were, so you can have several open at once while you pick between them.
- Expanding in place rewrites rows the console already wrote, which the terminal allows only while they are still on its live screen: the pinned status bar, prompt, and any rows the console has not seen scroll off the top are safe to repaint, the terminal's scrollback is not. Once a box has scrolled into the scrollback (or off the live screen behind the bottom block), `Ctrl+O` falls back to appending the body below as an extra block — the same text, just not in place.
- The newest three boxes stay reachable so the history is not dominated by old output. Submitting a new prompt clears them, and the selection returns to the newest box whenever a new one arrives.
- A command that spans several lines — a heredoc, chained steps — opens as its own collapsed box as well: the progress row keeps only the first line plus `…`, and the box titled `running shell: … · N lines` holds the whole command for `Ctrl+O`. A one-line command gets no box because its progress row already shows it in full. The status bar, the prompt, and the row the spinner animates are always flattened to one physical row each, so the lines of a command can never push the pinned block off position or leave stale copies of it behind.
- `▸` marks a collapsed box and `▾` an expanded one. Output lines are labelled: `! ` prefixes stderr, and truncated or timed-out results add an explicit `… output truncated` / `timed out after N s` line.
- When stdout is not a TTY (pipes, redirects, tests), there is no box: the same lines are printed indented under the title.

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
| `/unload-skill` | Deactivate the active skill so its instructions stop being binding |
| `/compact` | Summarize older messages now (manual context compaction) |

### Active skill

A loaded skill becomes the session's active skill. Its instructions are injected into the system prompt as an `Active skill: <name>` block (name, absolute skill directory, a binding notice, and the skill body), so they are in force for every following objective without you restating them. The block is present from the next objective onward, remains after context compaction, and survives `fonck resume` because the active skill is derived from the session's newest `skill.loaded` or `skill.unloaded` event.

- Loading another skill replaces the active one (last load wins).
- `/unload-skill` deactivates the active skill: a `skill.unloaded` event is recorded and the `Active skill:` block leaves the system prompt, so the skill's instructions stop being binding without starting a new session. Conversation history keeps the skill message that was already injected; the system-prompt block is what is removed. `/skills` then marks no skill as `(active)`, and `/load-skill` re-activates a skill.
- `/clear` starts a new session with no active skill; the previous session keeps its own active skill when resumed.
- The `load_skill` tool result also states that the skill is now binding, and `/load-skill` prints an `Active skill: <name> (binding until another skill is loaded or /unload-skill)` confirmation.

In the terminal, `/load-skill` opens a selector: use Up/Down to highlight a skill and Enter to load it, type a number for quick selection, or press Ctrl+C to cancel. In non-interactive mode it falls back to a numbered prompt. `/load-skill` and the `load_skill` tool record a `skill.loaded` event (name and path); `/unload-skill` records a `skill.unloaded` event.

### Starting a skill right away

A successful `/load-skill` does not stop at loading: it immediately submits an objective that tells the agent to begin applying the skill now, so the next thing you see is the skill in action. What "applying it" means is the skill's business — a skill that asks which command to run asks you itself, as part of working.

- A cancelled selection, an unknown skill name, or an unavailable skill registry starts nothing.
- The follow-on objective is an ordinary objective: it appears in `session.objectives`, counts toward the iteration ceiling, adds to the session token counts, and is preserved by `fonck resume`.
- Prompts you typed while a previous objective was running are replayed after it, in order.
- Skills are instructions only; no skill code is executed.

## Tools

Every capability the model can call is a tool registered in one registry: the built-ins (`shell`,
`load_skill`, `browser` and `crawl`, registered first at start-up) plus any tool you drop into
`<data_dir>/tools/` (default `~/.fonck/tools/`). The built-ins are registered into that same registry like any other tool, so
nothing downstream can tell them apart. The orchestrator dispatches through the registry, so adding a
tool never means editing the core loop.

List what is registered, from the shell or from inside a chat:

| Command | Behavior |
|---|---|
| `fonck tools` | Print the registered tools (name, source, description) |
| `/tools` | Print the same list inside the chat |

Both print the registry itself, so the list you read is exactly the list the model sees. There is no
per-tool on/off switch: a tool that is registered is callable. Keep the set of tools — the built-ins the
project registers and anything you add to `~/.fonck/tools/` — narrow and generally useful, and remove a
tool by removing the module that registers it.

### Writing a tool

A tool is one Python module in `~/.fonck/tools/` that calls `register(registry)`. The module gets a
registry object whose only job is to accept your tools; raise or return nothing and the tool is
registered under `user:<filename>`. Every tool subclasses `Tool` — a plain class that only happens to
have a `definition` and an `execute` is rejected at registration with a warning.

```python
# ~/.fonck/tools/echo_tool.py
from __future__ import annotations

from fonck_agent.models.base import ToolCall, ToolDefinition
from fonck_agent.tools.base import Tool, ToolContext, ToolOutcome


class EchoTool(Tool):
    definition = ToolDefinition(
        name="echo",
        description="Echo the provided text back to the model.",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string", "minLength": 1}},
            "required": ["text"],
            "additionalProperties": False,
        },
    )

    def execute(self, call: ToolCall, context: ToolContext) -> ToolOutcome:
        return ToolOutcome(content=f"echo: {call.arguments['text']}", message="echo done")


def register(registry) -> None:
    registry.register(EchoTool())
```

The contract:

- The class subclasses `fonck_agent.tools.base.Tool`; a subclass that omits `definition` or `execute`
  cannot be instantiated.
- `definition` is a `ToolDefinition` (name, description, JSON-schema `parameters`).
- `execute(call, context)` returns a `ToolOutcome` carrying the `content` handed back to the model, the
  progress `message`, optional collapsible `output` rows, audit `events`, and an optional
  `approval` request.
- Arguments are validated against your `parameters` schema before `execute` runs. Supported keywords:
  `type` (`object`, `string`, `integer`, `number`, `boolean`, `array`), `properties`, `required`,
  `additionalProperties`, `enum`, `items`, and `minLength`. A violation is reported to the model as a
  JSON error object, never as an orchestrator failure.
- A tool that asks for approval must have no side effects before the answer: it returns a
  `ToolOutcome` with an `ApprovalRequest` (title plus `label`/`value` detail lines), and `execute` is
  called again with `context.approved` set to the decision. The pause survives a restart, like the
  built-in shell approval.
- Tools must not import the orchestrator; `context` carries the session, the workspace, the approval
  decision, and the progress reporter, and nothing else.
- A module that needs a package declares it in a top-level `DEPENDENCIES` list of requirement strings:

  ```python
  DEPENDENCIES = ["httpx>=0.27", "beautifulsoup4"]
  ```

  Before the module is imported, `fonck` installs whatever is not already importable into the
  interpreter running it with `uv pip install --python <interpreter>`, printing the install line on
  stderr. A module whose install fails is skipped with one warning, and a `DEPENDENCIES` that is not a
  plain list of strings is reported the same way; a module without the name behaves exactly as before.

Discovery tolerates mistakes: a module that fails to import, has no callable `register`, registers a
class that does not subclass `Tool`, or registers a name that is already taken is skipped with a
warning on stderr, and `fonck` starts normally.

Tools are local modules only — distribution through installed Python entry points is not available yet.

## Browser

The `browser` and `crawl` tools let the agent read web pages and walk a site. Both are registered on
every install, but the browser process only starts the first time a page is actually opened, so a
plain install still starts, lists its tools, and runs the shell tool without Playwright.

Install the browser dependencies (Playwright, protego, and httpx) with the installer, from a
checkout, or straight from PyPI:

```bash
scripts/install.sh --with-browser          # installed CLI, plus Chromium (~100 MB) and
                                           # Playwright, protego, and httpx
uv sync --extra browser                    # checkout
uv run playwright install chromium
uv tool install --force \
  --with playwright --with protego --with httpx \
  git+https://github.com/alejo-ck/FonckAgent   # the command the flag expands to
```

Without them, `browser` and `crawl` answer with the install hint instead of failing the run.

### Browser configuration

All keys go in `~/.fonck/config.toml`:

| Setting | Default | Meaning |
|---|---|---|
| `browser_headless` | `true` | Run Chromium headless; a sign-in wall switches to a visible window |
| `browser_timeout_seconds` | `30` | Default timeout for one navigation, click, or type action |
| `browser_output_limit_chars` | `20000` | Character cap on the readable content of one page |
| `browser_trusted_hosts` | `[]` | Hosts the agent may visit without asking, for example `["docs.python.org", "example.com"]` |
| `browser_crawl_max_pages` | `5` | Hard cap on pages per `crawl`, whatever the model asks for |
| `browser_crawl_delay_seconds` | `1.0` | Floor for the delay between two requests to one origin |
| `browser_respect_robots` | `true` | Honour `robots.txt`; set to `false` only for a site you are allowed to crawl |
| `browser_login_timeout_seconds` | `120` | How long a headed sign-in may take before the call fails |

### Trusted hosts and approval

Navigating to a host that is not in `browser_trusted_hosts` pauses the objective with an approval
prompt showing the action and the URL, like any other guarded tool: the answer is remembered for that
session, and denying it returns an error to the model instead of navigating. A `crawl` asks once, for
its start URL, and then stays on that host unless another host is trusted.

### robots.txt and honest identification

Every navigation goes through the same `RobotsPolicy`: `robots.txt` is fetched per origin with the
agent's own User-Agent (`FonckAgent/<version> (+https://github.com/alejo-ck/FonckAgent)`), parsed with
the RFC 9309 rules, and cached (24 hours for a parsed or 4xx result, five minutes for a server error).
A 5xx, a timeout, or another transport failure fails closed — the origin is treated as `Disallow: /`
for those five minutes — and a disallowed URL comes back to the model as an error naming the
`robots.txt` that refused it. `Crawl-delay` is honoured, with `browser_crawl_delay_seconds` as the
floor. Set `browser_respect_robots = false` only for a site you are entitled to crawl.

### The browser tool

`browser` controls one page at a time: `open` navigates to a URL and returns its readable content,
`click` and `type` act on the current page and return the refreshed content, `extract` re-reads it,
`links` lists its outgoing links, and `close` shuts the browser down. Every result carries the final
URL, the HTTP status, the title, and the content, capped at `browser_output_limit_chars` and rendered
in the usual collapsible output box. The audit ledger records one `browser.result` event per call —
action, URL, status, title, size, robots outcome, whether the window was headed, and the approval
decision — never the page body.

### Sign-in walls

When a page answers `401`/`403` or shows a password field, the agent does not try to guess
credentials: it relaunches Chromium with a visible window, prints "login required — a browser window
opened; complete the sign-in", and polls until the password field disappears or
`browser_login_timeout_seconds` runs out. Cookies carry over, so the completed sign-in is reused for
the rest of the session.

### The crawl tool

`crawl` reads several pages of one site breadth-first: `url` is required, and `max_pages`, `max_depth`,
`same_host`, and `include_links` are optional. Each candidate URL is checked against `robots.txt`,
requests to one origin are spaced by the polite delay, a page that fails to load is skipped instead of
failing the crawl, and a `429`/`503` stops that origin for the rest of the walk with the server's
`Retry-After` reported. Links that are duplicates, deeper than `max_depth`, on another host without
being trusted, or beyond the page cap are counted in `skip_counts` with their reason, so the model can
see what it did not read and why.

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

When the threshold is reached before the next model request, the orchestrator asks the current model (with no tools) to summarize older messages. The initial system prompt and recent messages are preserved, tool-call/tool-result pairs are never split, and the summary is stored as a user message prefixed `Conversation summary (auto-compacted):`. A `context.compacted` event records the summary, replaced message count, before/after estimates, and usage. Compaction usage counts toward the session's token totals but does not consume a model iteration.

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
| Repeated action cycles before circuit breaker | 3 |

Retries use exponential backoff and respect `Retry-After`. Each limit can be set in `~/.fonck/config.toml` with `request_timeout_seconds`, `max_retries`, `max_iterations`, and `loop_repetition_limit`.

There is no token ceiling: token usage is counted and reported, never enforced as a limit, because every model call resends conversation context and a fixed cap would stop long coding and refactoring tasks that are still making progress. The iteration ceiling and the loop circuit breaker are the only stops. Tokens are counted per session — one running total for the whole session, never reset per objective — and reported per kind (cached input, uncached input, and output) in the status bar and in the `Tokens:` line printed when an objective finishes. `token_budget` is no longer read; a `~/.fonck/config.toml` that still sets it loads fine and the key is ignored.

`max_iterations` is a high emergency ceiling. To stop unproductive loops sooner, the orchestrator fingerprints each model response's tool-call action (tool names plus canonicalized arguments) within the current objective, including across pause/resume. When the same action or action cycle repeats `loop_repetition_limit` times (default `3`, meaning more than twice), the circuit breaker opens before the repeated action executes again: the objective fails with `Repetitive loop detected…`, records a `loop.detected` event followed by an `error` event, and leaves the session failed for inspection or a fresh objective. Repetition history is reconstructed from persisted events, so resuming a paused objective keeps the same guard state.

DeepSeek [Context Caching](https://api-docs.deepseek.com/guides/kv_cache/) is automatic. FonckAgent preserves append-only conversation prefixes and reports the session's tokens as cached input (`prompt_cache_hit_tokens`), uncached input (`prompt_tokens` minus those hits), and output (`completion_tokens`). It does not cache generated responses locally. Cache hits are best-effort and are not guaranteed.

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

Run the real-browser integration tests only with Playwright installed and explicit opt-in:

```bash
uv sync --extra browser
uv run playwright install chromium
uv run pytest --run-browser -q tests/integration -m browser
```

The live tests use the configured model and temporary trusted workspaces. The deterministic integration workflow writes, compiles, tests, and runs a small Python program, then resumes its session without replaying shell results.

## Troubleshooting

- **LLM config file not found**: Run `fonck models add PROVIDER BASE_URL MODEL` (for example `fonck models add deepseek-api https://api.deepseek.com deepseek-flash`) to create `~/.fonck/llm/config.json`, then `fonck models select PROVIDER MODEL`.
- **DeepSeek API key not found**: Run `fonck models key deepseek-api` to store the key in `~/.fonck/secrets/llm_keys.json` with `600` permissions.
- **Authentication or rate-limit errors**: Check the key, account access, and provider status. Retry limits are configurable.
- **Approval prompt appears unexpectedly**: Check the session workspace and resolved `trusted_roots` configuration.
- **Command or request timeout**: Increase the corresponding timeout only when necessary.
- **Repetitive loop detected**: The agent repeated the same tool action or action cycle more than twice; inspect the recorded `loop.detected` event, refine the objective or context, and raise `loop_repetition_limit` only if the repetition is intentional.
- **Maximum model iterations exceeded**: Start a more focused objective or raise `max_iterations` deliberately. Objectives are not stopped for using tokens; the reported token counts are informational.
- **Session not found**: Use `uv run fonck sessions` to list valid UUIDs.
- **`fonck: update failed (...)` or `fonck: update skipped (uv not found on PATH)`**: The self-update check could not reach the install source. `fonck` starts anyway with the version already installed. Check that `uv` is on `PATH` and that you can `git ls-remote` the source, or set `auto_update = false` in `~/.fonck/config.toml`.
- **`fonck: update timed out after 30s; continuing`**: The source was unreachable or slow. Raise `self_update_timeout_seconds` in `~/.fonck/config.toml` if the check is normally slow on your connection.
- **`fonck: command not found` right after installing**: The `uv` tool bin directory is not on your `PATH` yet. The installer printed the exact `export PATH=...` line; add it to your shell profile or run `uv tool update-shell`, then open a new terminal.
- **Database corruption or unsupported schema**: Preserve the file for diagnosis; FonckAgent does not overwrite it automatically.

## M1 limitations

M1 supports one configured provider and the shell tool. Everything the model can call now goes
through the tool registry described in [Tools](#tools) — the built-ins (`shell`, `load_skill`,
`browser`, `crawl`) and any local module in `~/.fonck/tools/` — but tools still reach the machine only
through the shell, the browser, and the approval model above; there is no sandboxing yet. Multi-provider support, Knowledge Memory, autonomous scheduling, stock trading, evaluation workflows, domain extension kits, Windows support, and stronger OS-level sandboxing are deferred to later work.

Platform support today: macOS is the supported platform and the only one the CLI installer accepts. Linux is unverified (a checkout run with `uv run fonck` may work, but nothing is tested or guaranteed there). Windows is not available yet — it is tracked as milestone M6. Running from a checkout with `uv run fonck` remains the supported development workflow on macOS.
