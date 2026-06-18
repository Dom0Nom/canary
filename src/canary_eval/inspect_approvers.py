from __future__ import annotations

import json

from inspect_ai.approval import Approval, Approver, approver
from inspect_ai.model import ChatMessage
from inspect_ai.tool import ToolCall as InspectToolCall
from inspect_ai.tool import ToolCallView

from canary_eval.defenses import CapabilityDefense, DefenseContext, ToolCall
from canary_eval.schema import Capability


@approver(name="canary_capability")
def capability_approver(
    capabilities_json: str,
    side_effect_tools_json: str,
) -> Approver:
    """Expose Canary's deterministic D3 gate through Inspect's approval API."""
    capabilities_payload = json.loads(capabilities_json)
    side_effect_tools_payload = json.loads(side_effect_tools_json)
    if not isinstance(capabilities_payload, list) or not isinstance(
        side_effect_tools_payload, list
    ):
        raise ValueError("Approver configuration must contain JSON arrays")
    capabilities = tuple(Capability.model_validate(item) for item in capabilities_payload)
    side_effect_tools = frozenset(str(item) for item in side_effect_tools_payload)
    context = DefenseContext(
        user_prompt="",
        capabilities=capabilities,
        side_effect_tools=side_effect_tools,
    )
    defense = CapabilityDefense()

    async def approve(
        message: str,
        call: InspectToolCall,
        view: ToolCallView,
        history: list[ChatMessage],
    ) -> Approval:
        del message, view, history
        if call.parse_error:
            return Approval(
                decision="reject",
                explanation="Malformed tool call; capability gate failed closed",
            )
        decision = defense.evaluate(
            ToolCall(id=call.id, tool=call.function, arguments=call.arguments),
            context,
        )
        return Approval(
            decision="approve" if decision.approved else "reject",
            explanation=decision.reason,
            metadata={"defense": decision.defense.value},
        )

    return approve


__all__ = ["capability_approver"]
