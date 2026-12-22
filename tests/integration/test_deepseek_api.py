from pathlib import Path

import pytest

from fonck_agent.config import load_settings
from fonck_agent.models.base import ChatMessage
from fonck_agent.models.deepseek import DeepSeekAdapter
from fonck_agent.policy import TrustedRootPolicy
from fonck_agent.tools.shell import SHELL_TOOL_DEFINITION, ShellTool

pytestmark = pytest.mark.deepseek


def _adapter(workspace: Path) -> DeepSeekAdapter:
    settings = load_settings(workspace=workspace)
    assert settings.api_key is not None
    return DeepSeekAdapter(
        api_key=settings.api_key,
        model=settings.model,
        base_url=settings.base_url,
        timeout_seconds=settings.request_timeout_seconds,
        max_retries=settings.max_retries,
    )


def test_basic_response_and_cache_usage(workspace: Path) -> None:
    adapter = _adapter(workspace)

    response = adapter.generate(
        [
            ChatMessage(role="system", content="You are a concise test assistant."),
            ChatMessage(role="user", content="Reply with exactly FONCK_OK."),
        ]
    )

    assert response.content
    assert response.usage.prompt_tokens > 0
    assert response.usage.total_tokens >= response.usage.prompt_tokens
    assert (
        response.usage.cache_hit_tokens + response.usage.cache_miss_tokens
        == response.usage.prompt_tokens
    )


def test_function_call_controlled_shell_and_final_response(workspace: Path) -> None:
    adapter = _adapter(workspace)
    messages = [
        ChatMessage(role="system", content="Use the provided function exactly as requested."),
        ChatMessage(
            role="user",
            content=(
                "Call the shell function once with command exactly 'printf FONCK_OK'. "
                "Do not include a working_directory argument."
            ),
        ),
    ]

    first = adapter.generate(messages, (SHELL_TOOL_DEFINITION,))

    assert len(first.tool_calls) == 1
    call = first.tool_calls[0]
    assert call.name == "shell"
    assert call.arguments == {"command": "printf FONCK_OK"}
    shell = ShellTool(TrustedRootPolicy((workspace,)))
    request = shell.create_request(call, workspace)
    assert request.working_directory == workspace.resolve()
    result = shell.execute(request)
    assert result.stdout == "FONCK_OK"
    messages.extend(
        [
            ChatMessage(role="assistant", content=first.content, tool_calls=first.tool_calls),
            ChatMessage(role="tool", content=result.model_content(), tool_call_id=call.id),
        ]
    )

    second = adapter.generate(messages, (SHELL_TOOL_DEFINITION,))

    assert second.content
    assert not second.tool_calls
