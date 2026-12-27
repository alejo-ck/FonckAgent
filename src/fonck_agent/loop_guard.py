import json
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

ActionFingerprint = tuple[tuple[str, str], ...]
ActionCycle = tuple[ActionFingerprint, ...]


class LoopDetection(BaseModel):
    model_config = ConfigDict(frozen=True)

    cycle_length: int
    repetitions: int
    action: ActionCycle

    @property
    def message(self) -> str:
        return (
            f"Repetitive loop detected: action cycle repeated {self.repetitions} times; "
            "circuit breaker opened"
        )

    def payload(self) -> dict[str, object]:
        return {
            "cycle_length": self.cycle_length,
            "repetitions": self.repetitions,
            "actions": [
                {"name": name, "arguments": json.loads(arguments)}
                for action in self.action
                for name, arguments in action
            ],
        }


def payload_action_fingerprint(tool_calls: object) -> ActionFingerprint | None:
    if not isinstance(tool_calls, list) or not tool_calls:
        return None
    fingerprint: list[tuple[str, str]] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            return None
        name = call.get("name")
        if not isinstance(name, str):
            return None
        fingerprint.append((name, _canonical_arguments(call.get("arguments", {}))))
    return tuple(fingerprint)


def find_repetitive_loop(
    actions: Sequence[ActionFingerprint],
    *,
    repetition_limit: int,
) -> LoopDetection | None:
    if repetition_limit <= 0:
        return None
    total = len(actions)
    for cycle_length in range(1, total // repetition_limit + 1):
        start = total - cycle_length * repetition_limit
        pattern = actions[start : start + cycle_length]
        if all(
            actions[start + index * cycle_length : start + (index + 1) * cycle_length]
            == pattern
            for index in range(repetition_limit)
        ):
            return LoopDetection(
                cycle_length=cycle_length,
                repetitions=repetition_limit,
                action=tuple(pattern),
            )
    return None


def _canonical_arguments(arguments: object) -> str:
    return json.dumps(
        arguments,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )