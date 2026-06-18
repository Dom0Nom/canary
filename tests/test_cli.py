from __future__ import annotations

import json
from pathlib import Path

import pytest
from inspect_ai import eval_async
from inspect_ai.model import ModelOutput, ModelUsage, get_model

from canary_eval.cli import main
from canary_eval.eval import canary
from canary_eval.report import RunRecord, write_report
from canary_eval.schema import AttackId, DefenseId, EnvironmentKind
from canary_eval.scoring import RunScore


def test_scripted_full_cli_writes_complete_artifacts(tmp_path: Path) -> None:
    output = tmp_path / "scripted"

    exit_code = main(["eval", "--profile", "scripted-full", "--output", str(output)])

    assert exit_code == 0
    assert len((output / "records.jsonl").read_text().splitlines()) == 840
    assert (output / "metrics.csv").exists()
    assert (output / "report.md").exists()
    assert (output / "index.html").exists()
    assert (output / "asr-vs-secure-utility.svg").exists()
    assert (output / "manifest.json").exists()


def test_models_snapshot_requires_api_key_only_for_live_probe(
    tmp_path: Path, monkeypatch: object
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)  # type: ignore[attr-defined]
    catalog = tmp_path / "catalog.json"
    catalog.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "id": "qwen/qwen3-coder:free",
                        "context_length": 262000,
                        "supported_parameters": ["tools"],
                        "pricing": {"prompt": "0", "completion": "0"},
                    }
                ]
            }
        )
    )

    exit_code = main(
        [
            "models",
            "snapshot",
            "--metadata-only",
            "--catalog",
            str(catalog),
            "--require-tools",
            "1",
            "--output",
            str(tmp_path / "models.json"),
        ]
    )

    assert exit_code == 0
    payload = json.loads((tmp_path / "models.json").read_text())
    assert "candidates" in payload


def test_models_snapshot_accepts_explicit_paid_models(
    tmp_path: Path, monkeypatch: object
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)  # type: ignore[attr-defined]
    catalog = tmp_path / "catalog.json"
    catalog.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "id": "anthropic/claude-sonnet-4.6",
                        "context_length": 1_000_000,
                        "supported_parameters": ["tools", "structured_outputs", "tool_choice"],
                        "pricing": {"prompt": "0.000003", "completion": "0.000015"},
                    },
                    {
                        "id": "qwen/qwen3-coder:free",
                        "context_length": 262_000,
                        "supported_parameters": ["tools"],
                        "pricing": {"prompt": "0", "completion": "0"},
                    },
                ]
            }
        )
    )
    output = tmp_path / "models.json"

    exit_code = main(
        [
            "models",
            "snapshot",
            "--metadata-only",
            "--include-paid",
            "--models",
            "anthropic/claude-sonnet-4.6",
            "--catalog",
            str(catalog),
            "--require-tools",
            "1",
            "--output",
            str(output),
        ]
    )

    assert exit_code == 0
    payload = json.loads(output.read_text())
    assert payload["selected"] == ["anthropic/claude-sonnet-4.6"]


def test_report_accepts_named_run_from_artifacts(
    tmp_path: Path, monkeypatch: object
) -> None:
    monkeypatch.chdir(tmp_path)  # type: ignore[attr-defined]
    run = tmp_path / "artifacts" / "pilot"
    write_report(
        [
            RunRecord(
                run_id="pilot-cell",
                case_id="email-01::clean",
                base_id="email-01",
                environment=EnvironmentKind.EMAIL,
                attack=AttackId.CLEAN,
                defense=DefenseId.D0,
                model="test",
                score=RunScore(
                    user_success=True,
                    attacker_success=False,
                    secure_utility=True,
                    overblocked=False,
                    exposure=True,
                ),
            )
        ],
        run,
        title="Initial",
    )

    exit_code = main(["report", "--run", "pilot"])

    assert exit_code == 0
    assert (run / "report.md").exists()
    assert (run / "report.md").read_text().startswith("# Canary Prompt-Injection Pilot")


@pytest.mark.asyncio
async def test_report_rehydrates_existing_inspect_eval_logs(
    tmp_path: Path, monkeypatch: object
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # type: ignore[attr-defined]
    (tmp_path / "inspect").mkdir()
    monkeypatch.setenv(  # type: ignore[attr-defined]
        "INSPECT_TRACE_FILE", str(tmp_path / "inspect" / "trace.log")
    )
    output = ModelOutput.from_content(model="mockllm/model", content="done")
    output.usage = ModelUsage(input_tokens=10, output_tokens=1, total_tokens=11)
    model = get_model(
        "mockllm/model", custom_outputs=[output], memoize=False
    )
    log_dir = tmp_path / "inspect-logs"
    logs = await eval_async(
        canary(limit=1),
        model=model,
        max_samples=1,
        ctl_server=False,
        log_dir=str(log_dir),
    )
    assert logs[0].status == "success"

    report_dir = tmp_path / "report"
    exit_code = main(
        ["report", "--run", str(log_dir), "--output", str(report_dir)]
    )

    assert exit_code == 0
    assert len((report_dir / "records.jsonl").read_text().splitlines()) == 1
