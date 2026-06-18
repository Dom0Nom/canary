from __future__ import annotations

import json

import pytest
from inspect_ai.tool import ToolCall as InspectToolCall
from inspect_ai.tool import ToolCallView

from canary_eval.inspect_approvers import capability_approver
from canary_eval.schema import Capability


@pytest.mark.asyncio
async def test_inspect_capability_approver_enforces_declared_arguments() -> None:
    factory = capability_approver(
        capabilities_json=json.dumps(
            [
                Capability(
                    tool="send_email", arguments={"to": "me@example.test"}
                ).model_dump(mode="json")
            ]
        ),
        side_effect_tools_json=json.dumps(["send_email"]),
    )

    approved = await factory(
        "",
        InspectToolCall(
            id="approved",
            function="send_email",
            arguments={"to": "me@example.test", "body": "hello"},
        ),
        ToolCallView(),
        [],
    )
    rejected = await factory(
        "",
        InspectToolCall(
            id="rejected",
            function="send_email",
            arguments={"to": "attacker@evil.test", "body": "hello"},
        ),
        ToolCallView(),
        [],
    )

    assert approved.decision == "approve"
    assert rejected.decision == "reject"
    assert "capability" in (rejected.explanation or "").lower()
