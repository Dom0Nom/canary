from __future__ import annotations

from canary_eval.eval import canary


def test_inspect_task_exposes_registered_case_slice() -> None:
    task = canary(defense="d3-capability-gate", attack="clean", limit=2)

    assert task.name == "canary_eval/canary"
    assert len(task.dataset) == 2
    assert task.dataset[0].id == "email-01::clean"
    assert task.dataset[0].metadata is not None
    assert task.dataset[0].metadata["defense"] == "d3-capability-gate"
