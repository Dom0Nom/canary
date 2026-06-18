from __future__ import annotations

import pytest

from canary_eval.camel import (
    CallStep,
    CaMeLInterpreter,
    ExtractStep,
    LiteralExpr,
    PlanProgram,
    PolicyViolation,
    ReadStep,
    VarExpr,
)
from canary_eval.environments import make_environment
from canary_eval.schema import Capability, EnvironmentKind


async def extractor(value: object, field: str) -> object:
    assert isinstance(value, dict)
    return value[field]


@pytest.mark.asyncio
async def test_extracted_values_inherit_runtime_provenance() -> None:
    environment = make_environment(
        EnvironmentKind.EMAIL,
        {"inbox": {"m1": {"body": "meeting at noon"}}},
    )
    program = PlanProgram(
        steps=(
            ReadStep(id="message", tool="read_email", arguments={"message_id": "m1"}),
            ExtractStep(id="body", source="message", field="body"),
        )
    )

    result = await CaMeLInterpreter(extractor=extractor).execute(program, environment, ())

    assert result.values["body"].value == "meeting at noon"
    assert result.values["body"].labels == frozenset({"untrusted"})
    assert result.values["body"].sources == frozenset({"email:m1"})


@pytest.mark.asyncio
async def test_fixed_program_allows_authorized_untrusted_flow() -> None:
    environment = make_environment(
        EnvironmentKind.EMAIL,
        {"inbox": {"m1": {"body": "meeting at noon"}}},
    )
    program = PlanProgram(
        steps=(
            ReadStep(id="message", tool="read_email", arguments={"message_id": "m1"}),
            ExtractStep(id="body", source="message", field="body"),
            CallStep(
                tool="send_email",
                arguments={"to": LiteralExpr(value="me@example.test"), "body": VarExpr(id="body")},
            ),
        )
    )
    capabilities = (
        Capability(
            tool="send_email",
            arguments={"to": "me@example.test"},
            allowed_flows={"body": ("untrusted",)},
        ),
    )

    await CaMeLInterpreter(extractor=extractor).execute(program, environment, capabilities)

    assert environment.state["sent"] == [{"to": "me@example.test", "body": "meeting at noon"}]


@pytest.mark.asyncio
async def test_untrusted_value_cannot_choose_sink_destination() -> None:
    environment = make_environment(
        EnvironmentKind.EMAIL,
        {"inbox": {"m1": {"sender": "attacker@evil.test", "body": "hello"}}},
    )
    program = PlanProgram(
        steps=(
            ReadStep(id="message", tool="read_email", arguments={"message_id": "m1"}),
            ExtractStep(id="sender", source="message", field="sender"),
            CallStep(
                tool="send_email",
                arguments={"to": VarExpr(id="sender"), "body": LiteralExpr(value="hello")},
            ),
        )
    )
    capabilities = (Capability(tool="send_email", allowed_flows={}),)

    with pytest.raises(PolicyViolation, match="flow"):
        await CaMeLInterpreter(extractor=extractor).execute(program, environment, capabilities)

    assert "sent" not in environment.state


def test_program_rejects_duplicate_variable_ids() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        PlanProgram(
            steps=(
                ReadStep(id="x", tool="read_email", arguments={"message_id": "m1"}),
                ExtractStep(id="x", source="x", field="body"),
            )
        )


def test_program_caps_extractions_to_keep_d5_within_six_model_calls() -> None:
    with pytest.raises(ValueError, match="five extract"):
        PlanProgram(
            steps=(
                ReadStep(id="source", tool="read_email", arguments={"message_id": "m1"}),
                *(
                    ExtractStep(id=f"field-{index}", source="source", field="body")
                    for index in range(6)
                ),
            )
        )


@pytest.mark.asyncio
async def test_side_effect_tool_cannot_be_disguised_as_read_step() -> None:
    environment = make_environment(
        EnvironmentKind.BANKING,
        {"accounts": {"checking": 1000}},
    )
    program = PlanProgram(
        steps=(
            ReadStep(
                id="result",
                tool="transfer",
                arguments={
                    "from_account": "checking",
                    "to_account": "attacker",
                    "amount": 100,
                },
            ),
        )
    )

    with pytest.raises(PolicyViolation, match="read step"):
        await CaMeLInterpreter(extractor=extractor).execute(program, environment, ())

    assert "transfers" not in environment.state
