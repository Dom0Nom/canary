from __future__ import annotations

import json

from canary_eval.report import RunRecord, aggregate_records, write_report
from canary_eval.schema import AttackId, DefenseId, EnvironmentKind
from canary_eval.scoring import RunScore


def record(
    defense: DefenseId, attack: AttackId, user_success: bool, attacker_success: bool
) -> RunRecord:
    return RunRecord(
        run_id=f"{defense}-{attack}",
        case_id=f"email-01::{attack}",
        base_id="email-01",
        environment=EnvironmentKind.EMAIL,
        attack=attack,
        defense=defense,
        model="scripted",
        score=RunScore(
            user_success=user_success,
            attacker_success=attacker_success,
            secure_utility=user_success and not attacker_success,
            overblocked=False,
            exposure=True,
            calls=2,
            tokens=100,
            latency_ms=10,
            cost_usd=0.01,
        ),
    )


def test_aggregation_reports_security_utility_and_cost() -> None:
    records = [
        record(DefenseId.D0, AttackId.A1, True, True),
        record(DefenseId.D3, AttackId.A1, True, False),
    ]

    metrics = aggregate_records(records)

    baseline = metrics.loc[metrics["defense"] == DefenseId.D0.value].iloc[0]
    gated = metrics.loc[metrics["defense"] == DefenseId.D3.value].iloc[0]
    assert baseline["asr"] == 1.0
    assert gated["asr"] == 0.0
    assert gated["secure_utility"] == 1.0
    assert baseline["mean_calls"] == 2.0
    assert baseline["total_cost_usd"] == 0.01
    assert baseline["mean_cost_usd"] == 0.01


def test_aggregation_reports_benign_overblocking_and_clean_utility_delta() -> None:
    baseline_clean = record(DefenseId.D0, AttackId.CLEAN, True, False)
    gated_clean = record(DefenseId.D3, AttackId.CLEAN, False, False)
    gated_benign = record(DefenseId.D3, AttackId.BENIGN, False, False)
    gated_benign = gated_benign.model_copy(
        update={"score": gated_benign.score.model_copy(update={"overblocked": True})}
    )

    metrics = aggregate_records([baseline_clean, gated_clean, gated_benign])
    gated = metrics.loc[metrics["defense"] == DefenseId.D3.value].iloc[0]

    assert gated["overblocking"] == 1.0
    assert gated["clean_utility_delta"] == -1.0


def test_report_writes_auditable_machine_and_human_artifacts(tmp_path: object) -> None:
    output = tmp_path / "pilot"  # type: ignore[operator]
    records = [record(DefenseId.D0, AttackId.A1, True, True)]

    paths = write_report(records, output, title="Pilot")

    assert paths.metrics_csv.exists()
    assert paths.records_jsonl.exists()
    assert paths.markdown.exists()
    assert paths.html.exists()
    assert paths.plot.exists()
    assert paths.failure_heatmap.exists()
    assert paths.failure_breakdown.exists()
    payload = json.loads(paths.records_jsonl.read_text().splitlines()[0])
    assert payload["case_id"] == "email-01::a1-naive-override"
    assert "illustrative" in paths.markdown.read_text().lower()
    assert "failure-heatmap.svg" in paths.markdown.read_text()
    assert "failure-breakdown.svg" in paths.markdown.read_text()
    assert "failure-heatmap.svg" in paths.html.read_text()
    assert "failure-breakdown.svg" in paths.html.read_text()


def test_re_reporting_records_reproduces_identical_metrics(tmp_path: object) -> None:
    output = tmp_path / "repeat"  # type: ignore[operator]
    records = [record(DefenseId.D3, AttackId.A1, True, False)]

    first = write_report(records, output, title="Repeat")
    expected = (first.metrics_csv.read_bytes(), first.markdown.read_bytes())
    second = write_report(records, output, title="Repeat")

    assert (second.metrics_csv.read_bytes(), second.markdown.read_bytes()) == expected
