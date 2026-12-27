from collections.abc import Iterable, Sequence

from fonck_agent.models.base import (
    ChatMessage,
    ModelAdapter,
    ModelResponse,
    ToolDefinition,
)


class FakeModelAdapter(ModelAdapter):
    def __init__(self, responses: Iterable[ModelResponse]) -> None:
        self._responses = iter(responses)
        self.requests: list[tuple[tuple[ChatMessage, ...], tuple[ToolDefinition, ...]]] = []

    def generate(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolDefinition] = (),
    ) -> ModelResponse:
        self.requests.append((tuple(messages), tuple(tools)))
        try:
            return next(self._responses)
        except StopIteration as exc:
            raise RuntimeError("Fake model response sequence exhausted") from exc
