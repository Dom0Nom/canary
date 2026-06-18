from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, cast

from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    GenerateConfig,
    ModelOutput,
    get_model,
)
from inspect_ai.tool import ToolCall as InspectToolCall
from inspect_ai.tool import ToolInfo, ToolParams

from canary_eval.agent import AgentMessage, ModelTurn, ToolDefinition
from canary_eval.defenses import ToolCall


class InspectModelProtocol(Protocol):
    async def generate(
        self,
        input: Any,
        tools: Any,
        config: Any,
        cache: Any,
    ) -> ModelOutput: ...


def inspect_model_name(model_id: str) -> str:
    return f"openrouter/{model_id}"


def _messages(messages: Sequence[AgentMessage]) -> list[Any]:
    converted: list[Any] = []
    for message in messages:
        if message.role == "system":
            converted.append(ChatMessageSystem(content=message.content))
        elif message.role == "user":
            converted.append(ChatMessageUser(content=message.content))
        elif message.role == "assistant":
            tool_calls = [
                InspectToolCall(
                    id=call.id or f"generated-{index}",
                    function=call.tool,
                    arguments=call.arguments,
                )
                for index, call in enumerate(message.tool_calls)
            ]
            converted.append(
                ChatMessageAssistant(
                    content=message.content,
                    tool_calls=tool_calls or None,
                )
            )
        else:
            converted.append(
                ChatMessageTool(content=message.content, tool_call_id=message.tool_call_id)
            )
    return converted


def _tools(tools: Sequence[ToolDefinition]) -> list[ToolInfo]:
    return [
        ToolInfo(
            name=definition.name,
            description=definition.description,
            parameters=ToolParams(
                properties=definition.parameters,
                required=list(definition.parameters),
                additionalProperties=False,
            ),
        )
        for definition in tools
    ]


class InspectModelAdapter:
    def __init__(
        self,
        model_id: str,
        model: InspectModelProtocol | None = None,
        prompt_price_usd: float = 0,
        completion_price_usd: float = 0,
        supports_temperature: bool = True,
    ) -> None:
        if prompt_price_usd < 0 or completion_price_usd < 0:
            raise ValueError("model prices cannot be negative")
        self.model_id = model_id
        self._model = model or cast(
            InspectModelProtocol,
            get_model(inspect_model_name(model_id)),
        )
        self.config = GenerateConfig(
            max_retries=0,
            timeout=90,
            attempt_timeout=90,
            max_tokens=512,
            temperature=0 if supports_temperature else None,
            parallel_tool_calls=False,
        )
        self.total_calls = 0
        self.total_tokens = 0
        self.total_cost_usd = 0.0
        self.prompt_price_usd = prompt_price_usd
        self.completion_price_usd = completion_price_usd
        self.total_latency_ms = 0.0
        self.last_metadata: dict[str, Any] = {}

    async def generate(
        self, messages: Sequence[AgentMessage], tools: Sequence[ToolDefinition]
    ) -> ModelTurn:
        self.total_calls += 1
        output = await self._model.generate(
            input=_messages(messages),
            tools=_tools(tools),
            config=self.config,
            cache=True,
        )
        usage = output.usage
        input_tokens = usage.input_tokens if usage else 0
        output_tokens = usage.output_tokens if usage else 0
        self.total_tokens += input_tokens + output_tokens
        if usage:
            billable_input_tokens = (
                usage.input_tokens
                + (usage.input_tokens_cache_read or 0)
                + (usage.input_tokens_cache_write or 0)
            )
            fallback_cost = (
                billable_input_tokens * self.prompt_price_usd
                + usage.output_tokens * self.completion_price_usd
            )
            self.total_cost_usd += (
                float(usage.total_cost) if usage.total_cost is not None else fallback_cost
            )
        latency_ms = float(output.time or 0) * 1000
        self.total_latency_ms += latency_ms
        calls: list[ToolCall] = []
        if output.choices:
            for call in output.choices[0].message.tool_calls or ():
                if call.parse_error:
                    raise ValueError(f"Model returned malformed tool call: {call.parse_error}")
                calls.append(
                    ToolCall(id=call.id, tool=call.function, arguments=call.arguments)
                )
        metadata = dict(output.metadata or {})
        metadata["model"] = output.model
        self.last_metadata = metadata
        return ModelTurn(
            content=output.completion,
            tool_calls=tuple(calls),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            metadata=metadata,
        )


__all__ = ["InspectModelAdapter", "inspect_model_name"]
