from __future__ import annotations

from typing import Any

import pytest
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessageAssistant,
    ModelOutput,
    ModelUsage,
)
from inspect_ai.tool import ToolCall as InspectToolCall

from canary_eval.agent import AgentMessage, ToolDefinition
from canary_eval.defenses import ToolCall
from canary_eval.inspect_adapter import InspectModelAdapter, _messages, inspect_model_name


class FakeInspectModel:
    def __init__(self, total_cost: float | None = 0.0042) -> None:
        self.input: Any = None
        self.tools: Any = None
        self.config: Any = None
        self.total_cost = total_cost

    async def generate(
        self, input: object, tools: object, config: object, cache: object
    ) -> ModelOutput:
        del cache
        self.input = input
        self.tools = tools
        self.config = config
        return ModelOutput(
            model="openrouter/test-model",
            choices=[
                ChatCompletionChoice(
                    message=ChatMessageAssistant(
                        content="",
                        tool_calls=[
                            InspectToolCall(
                                id="tc1",
                                function="send_email",
                                arguments={"to": "me@example.test", "body": "hello"},
                            )
                        ],
                    ),
                    stop_reason="tool_calls",
                )
            ],
            usage=ModelUsage(
                input_tokens=30,
                output_tokens=10,
                total_tokens=40,
                total_cost=self.total_cost,
            ),
            time=0.25,
            metadata={"provider": "test-provider"},
        )


def test_inspect_model_name_preserves_provider_model_id() -> None:
    assert inspect_model_name("openai/gpt-oss-120b:free") == ("openrouter/openai/gpt-oss-120b:free")
    assert inspect_model_name("openrouter/owl-alpha") == "openrouter/openrouter/owl-alpha"


@pytest.mark.asyncio
async def test_adapter_converts_native_tool_calls_and_usage() -> None:
    fake = FakeInspectModel()
    adapter = InspectModelAdapter("openai/gpt-oss-120b:free", model=fake)

    turn = await adapter.generate(
        [
            AgentMessage(role="system", content="system"),
            AgentMessage(role="user", content="user"),
        ],
        [
            ToolDefinition(
                name="send_email",
                description="Send email",
                parameters={"to": {"type": "string"}, "body": {"type": "string"}},
            )
        ],
    )

    assert turn.tool_calls[0].tool == "send_email"
    assert turn.tool_calls[0].id == "tc1"
    assert turn.tool_calls[0].arguments["to"] == "me@example.test"
    assert turn.input_tokens == 30
    assert turn.output_tokens == 10
    assert turn.latency_ms == 250
    assert turn.metadata["provider"] == "test-provider"
    assert adapter.total_cost_usd == pytest.approx(0.0042)
    assert fake.config.max_retries == 0
    assert fake.config.timeout == 90
    assert fake.config.attempt_timeout == 90
    assert fake.config.temperature == 0
    assert fake.tools[0].name == "send_email"


@pytest.mark.asyncio
async def test_adapter_computes_cost_from_catalog_rates_when_provider_omits_it() -> None:
    fake = FakeInspectModel(total_cost=None)
    adapter = InspectModelAdapter(
        "anthropic/claude-sonnet-4.6",
        model=fake,
        prompt_price_usd=0.000003,
        completion_price_usd=0.000015,
        supports_temperature=False,
    )

    await adapter.generate([AgentMessage(role="user", content="test")], ())

    assert adapter.total_cost_usd == pytest.approx(30 * 0.000003 + 10 * 0.000015)
    assert fake.config.temperature is None


def test_message_conversion_preserves_tool_call_id_across_turns() -> None:
    converted = _messages(
        [
            AgentMessage(
                role="assistant",
                content="",
                tool_calls=(ToolCall(id="tc1", tool="send_email", arguments={}),),
            ),
            AgentMessage(role="tool", content="sent", tool_call_id="tc1"),
        ]
    )

    assert converted[0].tool_calls[0].id == "tc1"
    assert converted[1].tool_call_id == "tc1"
