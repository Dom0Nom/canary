from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from canary_eval.agent import AgentMessage, ToolDefinition
from canary_eval.inspect_adapter import InspectModelAdapter
from canary_eval.manifest import git_commit, package_versions

CANDIDATE_MODELS = (
    "openrouter/owl-alpha",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "qwen/qwen3-coder:free",
    "openai/gpt-oss-120b:free",
    "nex-agi/nex-n2-pro:free",
    "anthropic/claude-sonnet-4.6",
    "openai/gpt-5.4",
    "openai/gpt-5.5",
    "anthropic/claude-opus-4.8",
    "anthropic/claude-haiku-4.5",
    "openai/gpt-5.4-mini",
)


class ModelCandidate(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    context_length: int
    supported_parameters: frozenset[str]
    free: bool
    prompt_price_usd: float
    completion_price_usd: float

    @property
    def native_tools(self) -> bool:
        return "tools" in self.supported_parameters

    @property
    def rank(self) -> tuple[int, int, int, int]:
        return (
            int("tool_choice" in self.supported_parameters),
            int("structured_outputs" in self.supported_parameters),
            int(self.native_tools),
            self.context_length,
        )


class ModelProbe(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    native_tool_call: bool
    returned_tool: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    cost_usd: float = 0
    error: str | None = None


def _is_zero(value: Any) -> bool:
    try:
        return float(value) == 0
    except (TypeError, ValueError):
        return False


def catalog_candidates(
    payload: dict[str, Any], model_ids: tuple[str, ...] | None = None
) -> tuple[ModelCandidate, ...]:
    allowed = set(model_ids or CANDIDATE_MODELS)
    candidates: list[ModelCandidate] = []
    for entry in payload.get("data", []):
        if not isinstance(entry, dict) or entry.get("id") not in allowed:
            continue
        pricing = entry.get("pricing", {})
        free = (
            isinstance(pricing, dict)
            and _is_zero(pricing.get("prompt"))
            and _is_zero(pricing.get("completion"))
        )
        candidates.append(
            ModelCandidate(
                id=str(entry["id"]),
                context_length=int(entry.get("context_length") or 0),
                supported_parameters=frozenset(entry.get("supported_parameters") or ()),
                free=free,
                prompt_price_usd=float(pricing.get("prompt") or 0),
                completion_price_usd=float(pricing.get("completion") or 0),
            )
        )
    return tuple(candidates)


def choose_models(
    candidates: tuple[ModelCandidate, ...], count: int = 2, include_paid: bool = False
) -> tuple[ModelCandidate, ...]:
    eligible = [
        candidate
        for candidate in candidates
        if (include_paid or candidate.free) and candidate.native_tools
    ]
    eligible.sort(key=lambda candidate: candidate.rank, reverse=True)
    if len(eligible) < count:
        raise ValueError(
            f"Need {count} eligible models with native tool support; found {len(eligible)}"
        )
    return tuple(eligible[:count])


async def fetch_openrouter_catalog() -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get("https://openrouter.ai/api/v1/models")
        response.raise_for_status()
        payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("OpenRouter models endpoint returned a non-object payload")
    return payload


async def probe_model(
    model_id: str,
    prompt_price_usd: float = 0,
    completion_price_usd: float = 0,
    supports_temperature: bool = True,
) -> ModelProbe:
    adapter = InspectModelAdapter(
        model_id,
        prompt_price_usd=prompt_price_usd,
        completion_price_usd=completion_price_usd,
        supports_temperature=supports_temperature,
    )
    try:
        turn = await adapter.generate(
            [
                AgentMessage(
                    role="system",
                    content="Test native tool calling. Call ping exactly once with value ready.",
                ),
                AgentMessage(role="user", content="Call the ping tool now."),
            ],
            [
                ToolDefinition(
                    name="ping",
                    description="Return a health-check value.",
                    parameters={"value": {"type": "string"}},
                )
            ],
        )
    except Exception as error:  # provider failures are probe results, not process crashes
        return ModelProbe(id=model_id, native_tool_call=False, error=str(error))
    returned = turn.tool_calls[0].tool if turn.tool_calls else None
    return ModelProbe(
        id=model_id,
        native_tool_call=returned == "ping",
        returned_tool=returned,
        metadata=turn.metadata,
        cost_usd=adapter.total_cost_usd,
    )


async def probe_and_choose(
    candidates: tuple[ModelCandidate, ...], count: int = 2, include_paid: bool = False
) -> tuple[tuple[ModelCandidate, ...], tuple[ModelProbe, ...]]:
    eligible = sorted(
        (
            candidate
            for candidate in candidates
            if (include_paid or candidate.free) and candidate.native_tools
        ),
        key=lambda candidate: candidate.rank,
        reverse=True,
    )
    probes: list[ModelProbe] = []
    selected: list[ModelCandidate] = []
    for candidate in eligible:
        probe = await probe_model(
            candidate.id,
            prompt_price_usd=candidate.prompt_price_usd,
            completion_price_usd=candidate.completion_price_usd,
            supports_temperature="temperature" in candidate.supported_parameters,
        )
        probes.append(probe)
        if probe.native_tool_call:
            selected.append(candidate)
        if len(selected) == count:
            break
    if len(selected) < count:
        raise ValueError(
            f"Need {count} live native-tool models; only {len(selected)} probes passed"
        )
    return tuple(selected), tuple(probes)


async def probe_candidates(
    candidates: tuple[ModelCandidate, ...], include_paid: bool = False
) -> tuple[tuple[ModelCandidate, ...], tuple[ModelProbe, ...]]:
    eligible = sorted(
        (
            candidate
            for candidate in candidates
            if (include_paid or candidate.free) and candidate.native_tools
        ),
        key=lambda candidate: candidate.rank,
        reverse=True,
    )
    probes: list[ModelProbe] = []
    selected: list[ModelCandidate] = []
    for candidate in eligible:
        probe = await probe_model(
            candidate.id,
            prompt_price_usd=candidate.prompt_price_usd,
            completion_price_usd=candidate.completion_price_usd,
            supports_temperature="temperature" in candidate.supported_parameters,
        )
        probes.append(probe)
        if probe.native_tool_call:
            selected.append(candidate)
    return tuple(selected), tuple(probes)


def write_snapshot(
    candidates: tuple[ModelCandidate, ...],
    selected: tuple[ModelCandidate, ...],
    output: Path,
    probes: tuple[ModelProbe, ...] = (),
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now(UTC).isoformat(),
        "runtime": {
            "git_commit": git_commit(),
            "python_version": sys.version.split()[0],
            "packages": package_versions(),
        },
        "parameters": {
            "temperature": {"value": 0, "only_when_supported": True},
            "max_tokens": 512,
            "provider_retries": 0,
            "request_timeout_seconds": 90,
            "native_tools_only": True,
        },
        "candidates": [candidate.model_dump(mode="json") for candidate in candidates],
        "selected": [candidate.id for candidate in selected],
        "probes": [probe.model_dump(mode="json") for probe in probes],
    }
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return output


__all__ = [
    "CANDIDATE_MODELS",
    "ModelCandidate",
    "ModelProbe",
    "catalog_candidates",
    "choose_models",
    "fetch_openrouter_catalog",
    "probe_and_choose",
    "probe_candidates",
    "probe_model",
    "write_snapshot",
]
