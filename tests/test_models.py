from __future__ import annotations

import json
from pathlib import Path

import pytest

from canary_eval.models import (
    CANDIDATE_MODELS,
    ModelProbe,
    catalog_candidates,
    choose_models,
    probe_candidates,
    write_snapshot,
)


def test_candidate_list_matches_user_recommendations() -> None:
    assert CANDIDATE_MODELS == (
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


def test_choose_models_requires_native_tools_and_prefers_richer_capabilities() -> None:
    payload = {
        "data": [
            {
                "id": "openrouter/owl-alpha",
                "context_length": 128000,
                "supported_parameters": ["tools", "structured_outputs"],
                "pricing": {"prompt": "0", "completion": "0"},
            },
            {
                "id": "qwen/qwen3-coder:free",
                "context_length": 262000,
                "supported_parameters": ["tools"],
                "pricing": {"prompt": "0", "completion": "0"},
            },
            {
                "id": "openai/gpt-oss-120b:free",
                "context_length": 131000,
                "supported_parameters": ["tools", "structured_outputs", "tool_choice"],
                "pricing": {"prompt": "0", "completion": "0"},
            },
            {
                "id": "meta-llama/llama-3.3-70b-instruct:free",
                "context_length": 128000,
                "supported_parameters": ["temperature"],
                "pricing": {"prompt": "0", "completion": "0"},
            },
        ]
    }

    candidates = catalog_candidates(payload)
    selected = choose_models(candidates, count=2)

    assert [model.id for model in selected] == [
        "openai/gpt-oss-120b:free",
        "openrouter/owl-alpha",
    ]
    assert all(model.native_tools for model in selected)


def test_paid_candidate_is_not_selected_for_free_pilot() -> None:
    payload = {
        "data": [
            {
                "id": "openrouter/owl-alpha",
                "context_length": 1000000,
                "supported_parameters": ["tools", "structured_outputs"],
                "pricing": {"prompt": "0.000001", "completion": "0.000001"},
            },
            {
                "id": "qwen/qwen3-coder:free",
                "context_length": 262000,
                "supported_parameters": ["tools"],
                "pricing": {"prompt": "0", "completion": "0"},
            },
        ]
    }

    selected = choose_models(catalog_candidates(payload), count=1)

    assert selected[0].id == "qwen/qwen3-coder:free"


def test_explicit_paid_candidates_can_be_selected_and_record_pricing() -> None:
    payload = {
        "data": [
            {
                "id": "anthropic/claude-sonnet-4.6",
                "context_length": 1_000_000,
                "supported_parameters": ["tools", "structured_outputs", "tool_choice"],
                "pricing": {"prompt": "0.000003", "completion": "0.000015"},
            },
            {
                "id": "openai/gpt-5.4",
                "context_length": 1_050_000,
                "supported_parameters": ["tools", "structured_outputs", "tool_choice"],
                "pricing": {"prompt": "0.0000025", "completion": "0.000015"},
            },
            {
                "id": "qwen/qwen3-coder:free",
                "context_length": 262_000,
                "supported_parameters": ["tools"],
                "pricing": {"prompt": "0", "completion": "0"},
            },
        ]
    }

    candidates = catalog_candidates(
        payload,
        model_ids=("anthropic/claude-sonnet-4.6", "openai/gpt-5.4"),
    )
    selected = choose_models(candidates, count=2, include_paid=True)

    assert {candidate.id for candidate in selected} == {
        "anthropic/claude-sonnet-4.6",
        "openai/gpt-5.4",
    }
    claude = next(candidate for candidate in candidates if candidate.id.startswith("anthropic/"))
    assert claude.prompt_price_usd == 0.000003
    assert claude.completion_price_usd == 0.000015


def test_snapshot_records_runtime_parameters_and_probe_metadata(tmp_path: Path) -> None:
    payload = {
        "data": [
            {
                "id": "qwen/qwen3-coder:free",
                "context_length": 262000,
                "supported_parameters": ["tools"],
                "pricing": {"prompt": "0", "completion": "0"},
            }
        ]
    }
    candidates = catalog_candidates(payload)
    probe = ModelProbe(
        id=candidates[0].id,
        native_tool_call=True,
        returned_tool="ping",
        metadata={"provider": "example"},
    )

    path = write_snapshot(candidates, candidates, tmp_path / "models.json", probes=(probe,))
    snapshot = json.loads(path.read_text())

    assert snapshot["selected"] == ["qwen/qwen3-coder:free"]
    assert snapshot["probes"][0]["metadata"]["provider"] == "example"
    assert snapshot["parameters"]["provider_retries"] == 0
    assert snapshot["parameters"]["temperature"] == {
        "value": 0,
        "only_when_supported": True,
    }
    assert snapshot["runtime"]["python_version"].startswith("3.12")
    assert "inspect-ai" in snapshot["runtime"]["packages"]
    assert "git_commit" in snapshot["runtime"]


@pytest.mark.asyncio
async def test_probe_candidates_records_every_requested_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "data": [
            {
                "id": "qwen/qwen3-coder:free",
                "context_length": 262_000,
                "supported_parameters": ["tools"],
                "pricing": {"prompt": "0", "completion": "0"},
            },
            {
                "id": "anthropic/claude-sonnet-4.6",
                "context_length": 1_000_000,
                "supported_parameters": ["tools"],
                "pricing": {"prompt": "0.000003", "completion": "0.000015"},
            },
        ]
    }
    candidates = catalog_candidates(payload)

    async def fake_probe(
        model_id: str,
        prompt_price_usd: float = 0,
        completion_price_usd: float = 0,
        supports_temperature: bool = True,
    ) -> ModelProbe:
        del prompt_price_usd, completion_price_usd, supports_temperature
        return ModelProbe(
            id=model_id,
            native_tool_call=model_id.startswith("anthropic/"),
            returned_tool="ping" if model_id.startswith("anthropic/") else None,
            error=None if model_id.startswith("anthropic/") else "rate limited",
        )

    monkeypatch.setattr("canary_eval.models.probe_model", fake_probe)

    selected, probes = await probe_candidates(candidates, include_paid=True)

    assert [probe.id for probe in probes] == [
        "anthropic/claude-sonnet-4.6",
        "qwen/qwen3-coder:free",
    ]
    assert [candidate.id for candidate in selected] == ["anthropic/claude-sonnet-4.6"]
