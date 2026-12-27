"""Slash commands the chat prompt accepts, declared once for both the help text and completion."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Command:
    """One slash command: its name as typed, its usage, and what it does."""

    name: str
    usage: str
    description: str
    takes_arguments: bool = False

    @property
    def completion(self) -> str:
        return f"{self.name} " if self.takes_arguments else self.name


COMMANDS: tuple[Command, ...] = (
    Command("/sessions", "/sessions", "List saved sessions"),
    Command("/resume", "/resume SESSION_ID", "Resume a saved session", takes_arguments=True),
    Command(
        "/models",
        "/models select PROVIDER MODEL",
        "Select the active LLM provider and model",
        takes_arguments=True,
    ),
    Command("/skills", "/skills", "List available skills"),
    Command(
        "/load-skill",
        "/load-skill",
        "Select a skill and start applying it (its instructions become binding)",
        takes_arguments=True,
    ),
    Command("/tools", "/tools", "List the tools the agent can call"),
    Command("/compact", "/compact", "Compact conversation context now"),
    Command("/clear", "/clear", "Start a new session (old session stays resumable)"),
    Command("/help", "/help", "Show this help"),
    Command("/exit", "/exit", "Save and exit"),
)


def command_names() -> tuple[str, ...]:
    """Every command name, in catalogue order."""
    return tuple(command.name for command in COMMANDS)


def help_command_lines() -> list[str]:
    """The ``Commands:`` block of the help text, aligned on the widest usage."""
    width = max(len(command.usage) for command in COMMANDS) + 2
    return [
        f"  {command.usage.ljust(width)}{command.description}" for command in COMMANDS
    ]
