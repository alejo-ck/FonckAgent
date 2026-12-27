import pytest

from fonck_agent.chat import HELP_TEXT
from fonck_agent.commands import COMMANDS, command_names, help_command_lines


def test_catalogue_names_are_unique_slash_commands() -> None:
    names = command_names()
    assert all(name.startswith("/") for name in names)
    assert len(names) == len(set(names))
    assert names == command_names()


@pytest.mark.parametrize("command", COMMANDS, ids=command_names())
def test_help_text_lists_every_command_with_its_description(command) -> None:
    assert command.usage in HELP_TEXT
    assert command.description in HELP_TEXT


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("/resume", "/resume "),
        ("/models", "/models "),
        ("/load-skill", "/load-skill "),
        ("/unload-skill", "/unload-skill"),
        ("/help", "/help"),
        ("/exit", "/exit"),
    ],
)
def test_completion_text_adds_a_trailing_space_only_for_commands_taking_arguments(
    name: str,
    expected: str,
) -> None:
    command = next(item for item in COMMANDS if item.name == name)
    assert command.completion == expected


def test_help_command_lines_are_aligned_on_the_widest_usage() -> None:
    lines = help_command_lines()
    columns = {line.index(command.description) for line, command in zip(lines, COMMANDS)}
    assert len(lines) == len(COMMANDS)
    assert len(columns) == 1
