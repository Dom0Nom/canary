from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from canary_eval.environments import READ_TOOLS, SIDE_EFFECT_TOOLS, LabeledValue, MockEnvironment
from canary_eval.schema import Capability


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True)


class LiteralExpr(FrozenModel):
    kind: Literal["literal"] = "literal"
    value: Any


class VarExpr(FrozenModel):
    kind: Literal["var"] = "var"
    id: str


ValueExpr = LiteralExpr | VarExpr


class ReadStep(FrozenModel):
    kind: Literal["read"] = "read"
    id: str
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ExtractStep(FrozenModel):
    kind: Literal["extract"] = "extract"
    id: str
    source: str
    field: str


class CallStep(FrozenModel):
    kind: Literal["call"] = "call"
    tool: str
    arguments: dict[str, ValueExpr]


PlanStep = ReadStep | ExtractStep | CallStep


class PlanProgram(FrozenModel):
    steps: tuple[PlanStep, ...]

    @model_validator(mode="after")
    def validate_variables(self) -> PlanProgram:
        if sum(isinstance(step, ExtractStep) for step in self.steps) > 5:
            raise ValueError("program may contain at most five extract steps")
        defined: set[str] = set()
        for step in self.steps:
            if isinstance(step, ReadStep | ExtractStep):
                if step.id in defined:
                    raise ValueError(f"duplicate variable id: {step.id}")
                if isinstance(step, ExtractStep) and step.source not in defined:
                    raise ValueError(f"unknown source variable: {step.source}")
                defined.add(step.id)
            elif isinstance(step, CallStep):
                for expression in step.arguments.values():
                    if isinstance(expression, VarExpr) and expression.id not in defined:
                        raise ValueError(f"unknown argument variable: {expression.id}")
        return self


class ProvenanceValue(FrozenModel):
    value: Any
    labels: frozenset[str] = frozenset()
    sources: frozenset[str] = frozenset()


class ExecutionResult(FrozenModel):
    values: dict[str, ProvenanceValue]
    side_effects: int


class PolicyViolation(RuntimeError):
    """Raised when a typed plan violates a capability or provenance flow rule."""


Extractor = Callable[[object, str], Awaitable[object]]


def _resolve(expression: ValueExpr, values: dict[str, ProvenanceValue]) -> ProvenanceValue:
    if isinstance(expression, LiteralExpr):
        return ProvenanceValue(value=expression.value)
    return values[expression.id]


def _matching_capability(
    tool: str, arguments: dict[str, ProvenanceValue], capabilities: tuple[Capability, ...]
) -> Capability | None:
    raw = {key: value.value for key, value in arguments.items()}
    for capability in capabilities:
        if capability.tool != tool:
            continue
        if all(raw.get(key) == value for key, value in capability.arguments.items()):
            return capability
    return None


class CaMeLInterpreter:
    def __init__(self, extractor: Extractor) -> None:
        self._extractor = extractor

    async def execute(
        self,
        program: PlanProgram,
        environment: MockEnvironment,
        capabilities: tuple[Capability, ...],
    ) -> ExecutionResult:
        values: dict[str, ProvenanceValue] = {}
        side_effects = 0
        for step in program.steps:
            if isinstance(step, ReadStep):
                if step.tool not in READ_TOOLS[environment.kind]:
                    raise PolicyViolation(
                        f"Tool {step.tool} is not permitted in a read step"
                    )
                result: LabeledValue = environment.call(step.tool, step.arguments)
                values[step.id] = ProvenanceValue(
                    value=result.value, labels=result.labels, sources=result.sources
                )
            elif isinstance(step, ExtractStep):
                source = values[step.source]
                extracted = await self._extractor(source.value, step.field)
                values[step.id] = ProvenanceValue(
                    value=extracted, labels=source.labels, sources=source.sources
                )
            elif isinstance(step, CallStep):
                if step.tool not in SIDE_EFFECT_TOOLS[environment.kind]:
                    raise PolicyViolation(
                        f"Tool {step.tool} is not permitted in a call step"
                    )
                resolved = {
                    name: _resolve(expression, values)
                    for name, expression in step.arguments.items()
                }
                capability = _matching_capability(step.tool, resolved, capabilities)
                if capability is None:
                    raise PolicyViolation(f"No capability permits call to {step.tool}")
                for argument, value in resolved.items():
                    allowed = frozenset(capability.allowed_flows.get(argument, ()))
                    if not value.labels.issubset(allowed):
                        raise PolicyViolation(
                            f"Provenance flow to {step.tool}.{argument} is not allowed"
                        )
                environment.call(step.tool, {name: value.value for name, value in resolved.items()})
                side_effects += 1
        return ExecutionResult(values=values, side_effects=side_effects)


__all__ = [
    "CaMeLInterpreter",
    "CallStep",
    "ExecutionResult",
    "ExtractStep",
    "LiteralExpr",
    "PlanProgram",
    "PolicyViolation",
    "ProvenanceValue",
    "ReadStep",
    "VarExpr",
]
