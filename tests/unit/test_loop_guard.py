import pytest

from fonck_agent.loop_guard import (
    ActionFingerprint,
    find_repetitive_loop,
    payload_action_fingerprint,
)

ACTION_A: ActionFingerprint = (("shell", '{"command":"printf a"}'),)
ACTION_B: ActionFingerprint = (("shell", '{"command":"printf b"}'),)


@pytest.mark.parametrize(
    ("actions", "limit", "expected"),
    [
        ([], 3, None),
        ([ACTION_A, ACTION_A], 3, None),
        ([ACTION_A, ACTION_A, ACTION_A], 3, (1, 3)),
        ([ACTION_A, ACTION_A, ACTION_B], 3, None),
        ([ACTION_A, ACTION_B] * 3, 3, (2, 3)),
        ([ACTION_A, ACTION_B] * 4, 3, (2, 3)),
        ([ACTION_A, ACTION_A, ACTION_A], 4, None),
        ([ACTION_A] * 4, 4, (1, 4)),
    ],
)
def test_find_repetitive_loop_detects_repeated_action_cycles(
    actions: list[ActionFingerprint],
    limit: int,
    expected: tuple[int, int] | None,
) -> None:
    detection = find_repetitive_loop(actions, repetition_limit=limit)

    if expected is None:
        assert detection is None
        return
    assert detection is not None
    assert (detection.cycle_length, detection.repetitions) == expected
    assert detection.action == tuple(actions[-expected[0] :])
    assert detection.payload()["cycle_length"] == expected[0]
    assert detection.payload()["repetitions"] == expected[1]


def test_payload_action_fingerprint_normalizes_arguments_and_ignores_call_ids() -> None:
    payload = [
        {"id": "call-1", "name": "shell", "arguments": {"b": 2, "a": 1}},
        {"id": "call-2", "name": "shell", "arguments": {"a": 1, "b": 2}},
    ]

    assert payload_action_fingerprint(payload) == (
        ("shell", '{"a":1,"b":2}'),
        ("shell", '{"a":1,"b":2}'),
    )
    assert payload_action_fingerprint([]) is None
    assert payload_action_fingerprint([{"name": "shell", "arguments": {}}]) is not None
    assert payload_action_fingerprint(["invalid"]) is None