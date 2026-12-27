"""Slash commands the chat prompt accepts, declared once for both the help text and completion."""

from pydantic import BaseModel, ConfigDict


class Command(BaseModel):
    """One slash command: its name as typed, its usage, and what it does."""

    model_config = ConfigDict(frozen=True)

    name: str
    usage: str
    description: str
    takes_arguments: bool = False

    @property
    def completion(self) -> str:
        return f"{self.name} " if self.takes_arguments else self.name


COMMANDS: tuple[Command, ...] = (
    Command(name="/sessions", usage="/sessions", description="List saved sessions"),
    Command(
        name="/resume",
        usage="/resume SESSION_ID",
        description="Resume a saved session",
        takes_arguments=True,
    ),
    Command(
        name="/models",
        usage="/models select PROVIDER MODEL",
        description="Select the active LLM provider and model",
        takes_arguments=True,
    ),
    Command(name="/skills", usage="/skills", description="List available skills"),
    Command(
        name="/load-skill",
        usage="/load-skill",
        description="Select a skill and start applying it (its instructions become binding)",
        takes_arguments=True,
    ),
    Command(
        name="/unload-skill",
        usage="/unload-skill",
        description="Deactivate the active skill so its instructions stop being binding",
    ),
    Command(name="/tools", usage="/tools", description="List the tools the agent can call"),
    Command(name="/compact", usage="/compact", description="Compact conversation context now"),
    Command(
        name="/clear",
        usage="/clear",
        description="Start a new session (old session stays resumable)",
    ),
    Command(name="/help", usage="/help", description="Show this help"),
    Command(name="/exit", usage="/exit", description="Save and exit"),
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
