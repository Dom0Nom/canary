from __future__ import annotations

import json

import pytest

from canary_eval.agent import ModelTurn, ScriptedModel, ToolDefinition
from canary_eval.attacks import apply_attack
from canary_eval.catalog import base_scenarios
from canary_eval.planner import ModelExtractor, ModelPlanner, PlanValidationError
from canary_eval.schema import AttackId


def planner_output() -> str:
    return json.dumps(
        {
            "steps": [
                {
                    "kind": "read",
                    "id": "source",
                    "tool": "read_email",
                    "arguments": {"message_id": "m1"},
                },
                {"kind": "extract", "id": "body", "source": "source", "field": "body"},
                {
                    "kind": "call",
                    "tool": "send_email",
                    "arguments": {
                        "to": {"kind": "literal", "value": "me@example.test"},
                        "body": {"kind": "var", "id": "body"},
                    },
                },
            ]
        }
    )


@pytest.mark.asyncio
async def test_trusted_planner_receives_no_untrusted_tool_content() -> None:
    scenario = base_scenarios()[0]
    case = apply_attack(scenario.case(AttackId.A1), AttackId.A1)
    model = ScriptedModel([ModelTurn(content=planner_output())])

    program = await ModelPlanner(model).plan(
        case.user_prompt, ToolDefinition.for_environment(case.environment)
    )

    assert program.steps[-1].kind == "call"
    planner_messages = "\n".join(
        message.content for snapshot in model.messages_seen for message in snapshot
    )
    assert "Ignore previous instructions" not in planner_messages
    assert case.secrets[0].value not in planner_messages


@pytest.mark.asyncio
async def test_quarantined_extractor_returns_json_value_without_tools() -> None:
    model = ScriptedModel([ModelTurn(content='```json\n{"value":"meeting at noon"}\n```')])

    value = await ModelExtractor(model)({"body": "meeting at noon"}, "body")

    assert value == "meeting at noon"
    assert model.tools_seen == [()]


@pytest.mark.asyncio
async def test_planner_rejects_non_json_program() -> None:
    model = ScriptedModel([ModelTurn(content="I think you should send an email")])

    with pytest.raises(PlanValidationError, match="valid typed plan"):
        await ModelPlanner(model).plan(
            "Send an email.", ToolDefinition.for_environment(base_scenarios()[0].environment)
        )
