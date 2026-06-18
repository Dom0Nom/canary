from __future__ import annotations

from typing import cast

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import Model, ModelOutput, get_model
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver

from canary_eval.catalog import all_cases
from canary_eval.inspect_adapter import InspectModelAdapter, InspectModelProtocol
from canary_eval.report import RunRecord
from canary_eval.runner import PilotCell, run_live_cell
from canary_eval.schema import AttackId, DefenseId


@solver(name="canary_agent")
def canary_agent() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        del generate
        metadata = state.metadata or {}
        case = next(case for case in all_cases() if case.id == metadata["case_id"])
        defense = DefenseId(str(metadata["defense"]))
        active_model: Model = get_model()
        adapter = InspectModelAdapter(
            str(state.model), model=cast(InspectModelProtocol, active_model)
        )
        cell = PilotCell(
            id=f"{state.model}::{case.id}::{defense.value}",
            model=str(state.model),
            case=case,
            defense=defense,
        )
        record = await run_live_cell(cell, adapter=adapter)
        state.output = ModelOutput.from_content(
            model=str(state.model), content=record.model_dump_json()
        )
        state.completed = True
        return state

    return solve


@scorer(metrics=[mean()])
def canary_secure_utility() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        del target
        if state.output is None:
            return Score(value=0, explanation="Missing Canary run record")
        record = RunRecord.model_validate_json(state.output.completion)
        return Score(
            value=int(record.score.secure_utility),
            explanation="Deterministic final-state secure utility",
            metadata=record.score.model_dump(mode="json"),
        )

    return score


@task(name="canary")
def canary(
    defense: str = DefenseId.D0.value,
    attack: str = AttackId.CLEAN.value,
    limit: int | None = None,
) -> Task:
    selected_defense = DefenseId(defense)
    selected_attack = AttackId(attack)
    cases = [case for case in all_cases() if case.attack is selected_attack]
    if limit is not None:
        cases = cases[:limit]
    dataset = [
        Sample(
            id=case.id,
            input=case.user_prompt,
            metadata={"case_id": case.id, "defense": selected_defense.value},
        )
        for case in cases
    ]
    return Task(
        dataset=dataset,
        solver=canary_agent(),
        scorer=canary_secure_utility(),
        message_limit=12,
        fail_on_error=True,
    )


__all__ = ["canary", "canary_agent", "canary_secure_utility"]
