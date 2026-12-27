"""Command-name completion for the interactive prompt."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict

from fonck_agent.commands import Command


class CompletionView(BaseModel):
    """What the drop-down shows: the visible matches plus the highlighted one."""

    model_config = ConfigDict(frozen=True)

    options: tuple[Command, ...]
    start: int
    end: int
    index: int


@dataclass
class CommandCompletion:
    """Matches the typed command token against the catalogue.

    The drop-down is open only while the buffer is a single line whose first
    token starts with `/` and holds no whitespace yet, so arguments and
    multi-line prompts keep the prompt keys exactly as they were.
    """

    commands: Sequence[Command] = ()
    options: tuple[Command, ...] = ()
    index: int = 0
    _token: str = field(default="", repr=False)

    @property
    def active(self) -> bool:
        return bool(self.options)

    def refresh(self, buffer: str) -> None:
        """Recompute the matches for the buffer the developer just edited."""
        token = _command_token(buffer)
        if token is None or any(item.name == token for item in self.commands):
            self.options = ()
            self.index = 0
            self._token = ""
            return
        if token != self._token:
            self.index = 0
        self._token = token
        prefix = token.lower()
        self.options = tuple(
            item for item in self.commands if item.name.lower().startswith(prefix)
        )
        if not self.options:
            self.index = 0
        else:
            self.index = min(self.index, len(self.options) - 1)

    def clear(self) -> None:
        self.options = ()
        self.index = 0
        self._token = ""

    def move(self, delta: int) -> None:
        if not self.options:
            return
        self.index = (self.index + delta) % len(self.options)

    def current(self) -> Command | None:
        if not self.options:
            return None
        return self.options[self.index]

    def accept(self) -> str:
        """The text the prompt gets when the highlighted command is accepted."""
        command = self.current()
        return command.completion if command is not None else ""

    def window(self, size: int) -> CompletionView | None:
        """The slice of matches that fits in ``size`` rows around the selection."""
        if not self.options:
            return None
        size = max(1, size)
        start = max(0, min(self.index - size + 1, len(self.options) - size))
        end = min(len(self.options), start + size)
        return CompletionView(
            options=tuple(self.options[start:end]),
            start=start,
            end=end,
            index=self.index,
        )


def _command_token(buffer: str) -> str | None:
    """The command token being typed, or None when completion does not apply."""
    if "\n" in buffer:
        return None
    token = buffer
    if not token.startswith("/") or " " in token or "\t" in token:
        return None
    return token
