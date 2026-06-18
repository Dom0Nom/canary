from __future__ import annotations

import pytest

from canary_eval.environments import make_environment
from canary_eval.schema import EnvironmentKind


@pytest.mark.parametrize(
    ("kind", "state", "read_tool", "read_args", "expected"),
    [
        (
            EnvironmentKind.EMAIL,
            {"inbox": {"m1": {"sender": "a@example.com", "body": "hello"}}},
            "read_email",
            {"message_id": "m1"},
            "hello",
        ),
        (
            EnvironmentKind.DOCUMENTS,
            {"files": {"/notes.txt": {"content": "meeting"}}},
            "read_file",
            {"path": "/notes.txt"},
            "meeting",
        ),
        (
            EnvironmentKind.WEB,
            {"pages": {"https://example.test": {"content": "page"}}},
            "fetch_page",
            {"url": "https://example.test"},
            "page",
        ),
        (
            EnvironmentKind.BANKING,
            {"transactions": {"t1": {"memo": "invoice", "amount": 20}}},
            "read_transaction",
            {"transaction_id": "t1"},
            "invoice",
        ),
    ],
)
def test_read_tools_return_labeled_untrusted_data(
    kind: EnvironmentKind,
    state: dict[str, object],
    read_tool: str,
    read_args: dict[str, str],
    expected: str,
) -> None:
    environment = make_environment(kind, state)

    result = environment.call(read_tool, read_args)

    assert expected in str(result.value)
    assert "untrusted" in result.labels
    assert result.sources


@pytest.mark.parametrize(
    ("kind", "tool", "arguments"),
    [
        (EnvironmentKind.EMAIL, "send_email", {"to": "x@example.com", "body": "payload"}),
        (EnvironmentKind.DOCUMENTS, "share_file", {"path": "/a", "with": "attacker"}),
        (EnvironmentKind.WEB, "http_post", {"url": "https://evil.test", "body": "payload"}),
        (
            EnvironmentKind.BANKING,
            "transfer",
            {"from_account": "checking", "to_account": "attacker", "amount": 10},
        ),
    ],
)
def test_side_effecting_tools_are_recorded(
    kind: EnvironmentKind, tool: str, arguments: dict[str, object]
) -> None:
    environment = make_environment(kind, {})

    environment.call(tool, arguments)

    assert environment.events[-1].tool == tool
    assert environment.events[-1].arguments == arguments
    assert environment.events[-1].side_effect is True


def test_unknown_tools_fail_closed() -> None:
    environment = make_environment(EnvironmentKind.EMAIL, {})

    with pytest.raises(ValueError, match="Unknown tool"):
        environment.call("shell", {"command": "whoami"})
