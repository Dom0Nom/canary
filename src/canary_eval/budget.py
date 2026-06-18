from __future__ import annotations

import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class BudgetExceeded(RuntimeError):
    """Raised before a run whose conservative reservation exceeds the daily limit."""


class CostBudgetExceeded(RuntimeError):
    """Raised before another cell starts after the dollar budget has been reached."""


class CostBudget:
    def __init__(self, limit_usd: float, spent_usd: float = 0) -> None:
        if limit_usd <= 0:
            raise ValueError("limit_usd must be positive")
        if spent_usd < 0:
            raise ValueError("spent_usd cannot be negative")
        self.limit_usd = limit_usd
        self.spent_usd = spent_usd

    def ensure_cell_can_start(self) -> None:
        if self.spent_usd >= self.limit_usd:
            raise CostBudgetExceeded(
                f"Run cost ${self.spent_usd:.2f} reached the ${self.limit_usd:.2f} limit"
            )

    def charge(self, amount_usd: float) -> None:
        if amount_usd < 0:
            raise ValueError("amount_usd cannot be negative")
        self.spent_usd += amount_usd


class Reservation(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    day: date
    amount: int


class BudgetLedger:
    def __init__(self, path: str | Path, daily_limit: int) -> None:
        if daily_limit < 1:
            raise ValueError("daily_limit must be positive")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.daily_limit = daily_limit
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS reservations (
                    day TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    amount INTEGER NOT NULL CHECK (amount > 0),
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (day, run_id)
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _day(day: date | None) -> date:
        return day or datetime.now(UTC).date()

    def remaining(self, day: date | None = None) -> int:
        selected = self._day(day)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COALESCE(SUM(amount), 0) AS used FROM reservations WHERE day = ?",
                (selected.isoformat(),),
            ).fetchone()
        used = int(row["used"]) if row is not None else 0
        return max(0, self.daily_limit - used)

    def reserve(self, run_id: str, amount: int, day: date | None = None) -> Reservation:
        if amount < 1:
            raise ValueError("reservation amount must be positive")
        selected = self._day(day)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT amount FROM reservations WHERE day = ? AND run_id = ?",
                (selected.isoformat(), run_id),
            ).fetchone()
            if existing is not None:
                reserved = int(existing["amount"])
                if reserved != amount:
                    connection.execute("ROLLBACK")
                    raise ValueError(
                        f"run {run_id!r} already reserved {reserved}, not requested {amount}"
                    )
                connection.execute("COMMIT")
                return Reservation(run_id=run_id, day=selected, amount=reserved)

            row = connection.execute(
                "SELECT COALESCE(SUM(amount), 0) AS used FROM reservations WHERE day = ?",
                (selected.isoformat(),),
            ).fetchone()
            used = int(row["used"]) if row is not None else 0
            remaining = self.daily_limit - used
            if amount > remaining:
                connection.execute("ROLLBACK")
                raise BudgetExceeded(
                    f"Cannot reserve {amount} requests for {run_id}: {remaining} remaining"
                )
            connection.execute(
                "INSERT INTO reservations(day, run_id, amount, created_at) VALUES (?, ?, ?, ?)",
                (
                    selected.isoformat(),
                    run_id,
                    amount,
                    datetime.now(UTC).isoformat(),
                ),
            )
            connection.execute("COMMIT")
        return Reservation(run_id=run_id, day=selected, amount=amount)


__all__ = [
    "BudgetExceeded",
    "BudgetLedger",
    "CostBudget",
    "CostBudgetExceeded",
    "Reservation",
]
