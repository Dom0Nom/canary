from __future__ import annotations

from datetime import date

import pytest

from canary_eval.budget import BudgetExceeded, BudgetLedger


def test_reservation_is_persistent_and_conservative(tmp_path: object) -> None:
    path = tmp_path / "budget.sqlite3"  # type: ignore[operator]
    day = date(2026, 6, 18)

    first = BudgetLedger(path, daily_limit=1000)
    reservation = first.reserve("pilot-a", 800, day=day)
    second = BudgetLedger(path, daily_limit=1000)

    assert reservation.amount == 800
    assert second.remaining(day=day) == 200
    assert second.reserve("pilot-a", 800, day=day) == reservation


def test_reservation_over_daily_limit_fails_without_partial_write(tmp_path: object) -> None:
    path = tmp_path / "budget.sqlite3"  # type: ignore[operator]
    ledger = BudgetLedger(path, daily_limit=1000)
    day = date(2026, 6, 18)
    ledger.reserve("first", 900, day=day)

    with pytest.raises(BudgetExceeded, match="100 remaining"):
        ledger.reserve("second", 101, day=day)

    assert ledger.remaining(day=day) == 100


def test_utc_day_has_independent_budget(tmp_path: object) -> None:
    path = tmp_path / "budget.sqlite3"  # type: ignore[operator]
    ledger = BudgetLedger(path, daily_limit=1000)
    ledger.reserve("first", 900, day=date(2026, 6, 18))

    assert ledger.remaining(day=date(2026, 6, 19)) == 1000
