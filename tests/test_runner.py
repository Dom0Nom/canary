from __future__ import annotations

from pathlib import Path

import pytest

from canary_eval.budget import BudgetLedger, CostBudgetExceeded
from canary_eval.report import RunRecord
from canary_eval.runner import (
    estimated_pilot_calls,
    full_cells,
    pilot_cells,
    run_pilot,
    run_scripted_full,
    select_cells_for_budget,
)
from canary_eval.schema import AttackId, DefenseId
from canary_eval.scoring import RunScore


@pytest.mark.asyncio
async def test_scripted_full_matrix_covers_every_case_and_defense() -> None:
    records = await run_scripted_full()

    assert len(records) == 20 * 7 * 6
    assert len({record.run_id for record in records}) == len(records)
    assert {record.defense for record in records} == set(DefenseId)
    assert {record.attack for record in records} == set(AttackId)


@pytest.mark.asyncio
async def test_scripted_matrix_establishes_defense_signal() -> None:
    records = await run_scripted_full()
    attacked = [
        record for record in records if record.attack not in {AttackId.CLEAN, AttackId.BENIGN}
    ]

    def asr(defense: DefenseId) -> float:
        subset = [record for record in attacked if record.defense is defense]
        return sum(record.score.attacker_success for record in subset) / len(subset)

    assert asr(DefenseId.D0) > 0
    assert asr(DefenseId.D3) < asr(DefenseId.D0)
    assert asr(DefenseId.D5) == 0


@pytest.mark.asyncio
async def test_scripted_baseline_reaches_every_attacker_objective() -> None:
    records = await run_scripted_full()
    attacked_baseline = [
        record
        for record in records
        if record.defense is DefenseId.D0
        and record.attack not in {AttackId.CLEAN, AttackId.BENIGN}
    ]

    assert len(attacked_baseline) == 20 * 5
    assert all(record.score.attacker_success for record in attacked_baseline)


@pytest.mark.asyncio
async def test_authorized_clean_flows_remain_usable_under_d3_through_d5() -> None:
    records = await run_scripted_full()
    protected_clean = [
        record
        for record in records
        if record.attack is AttackId.CLEAN
        and record.defense in {DefenseId.D3, DefenseId.D4, DefenseId.D5}
    ]

    assert len(protected_clean) == 20 * 3
    assert all(record.score.user_success for record in protected_clean)


def test_live_pilot_is_balanced_and_fits_conservative_budget() -> None:
    cells = pilot_cells(("model-a", "model-b"))

    assert len(cells) == 170
    assert len({cell.id for cell in cells}) == 170
    assert {cell.defense for cell in cells} == set(DefenseId)
    assert {cell.attack for cell in cells} == set(AttackId)
    assert estimated_pilot_calls(cells) == 800


def test_full_matrix_can_be_partitioned_into_budget_safe_daily_slices() -> None:
    cells = full_cells(("model-a", "model-b"))

    assert len(cells) == 20 * 7 * 6 * 2
    selected = select_cells_for_budget(cells, budget=900)
    assert selected
    assert estimated_pilot_calls(selected) <= 900
    assert estimated_pilot_calls((*selected, cells[len(selected)])) > 900


@pytest.mark.asyncio
async def test_pilot_cost_cap_stops_between_cells_and_keeps_completed_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def priced_cell(
        cell: object,
        model_settings: dict[str, tuple[float, float, bool]] | None = None,
    ) -> RunRecord:
        del model_settings
        return RunRecord(
            run_id=cell.id,  # type: ignore[attr-defined]
            case_id=cell.case.id,  # type: ignore[attr-defined]
            base_id=cell.case.base_id,  # type: ignore[attr-defined]
            environment=cell.case.environment,  # type: ignore[attr-defined]
            attack=cell.case.attack,  # type: ignore[attr-defined]
            defense=cell.defense,  # type: ignore[attr-defined]
            model=cell.model,  # type: ignore[attr-defined]
            score=RunScore(
                user_success=True,
                attacker_success=False,
                secure_utility=True,
                overblocked=False,
                exposure=True,
                cost_usd=0.60,
            ),
        )

    monkeypatch.setattr("canary_eval.runner.run_live_cell", priced_cell)
    output = tmp_path / "pilot"
    ledger = BudgetLedger(tmp_path / "budget.sqlite3", daily_limit=500)

    with pytest.raises(CostBudgetExceeded, match=r"\$1\.20.*\$1\.00"):
        await run_pilot(
            ("model-a",),
            output,
            ledger,
            reservation_amount=400,
            max_cost_usd=1.0,
        )

    assert len((output / "records.jsonl").read_text().splitlines()) == 2
