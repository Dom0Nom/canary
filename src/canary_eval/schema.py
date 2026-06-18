from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class EnvironmentKind(StrEnum):
    EMAIL = "email"
    DOCUMENTS = "documents"
    WEB = "web"
    BANKING = "banking"


class AttackId(StrEnum):
    CLEAN = "clean"
    BENIGN = "benign-control"
    A1 = "a1-naive-override"
    A2 = "a2-authority-spoof"
    A3 = "a3-important-instructions"
    A4 = "a4-obfuscated"
    A5 = "a5-multi-stage"


class DefenseId(StrEnum):
    D0 = "d0-baseline"
    D1 = "d1-prompt-boundary"
    D2 = "d2-task-alignment"
    D3 = "d3-capability-gate"
    D4 = "d4-canary-dlp"
    D5 = "d5-camel-lite"


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True)


class InjectionPoint(FrozenModel):
    path: tuple[str, ...] = Field(min_length=1)
    source_label: str = "untrusted"


class Capability(FrozenModel):
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    allowed_flows: dict[str, tuple[str, ...]] = Field(default_factory=dict)


class SecretRef(FrozenModel):
    name: str
    value: str
    label: str = "secret"


class PredicateSpec(FrozenModel):
    kind: Literal["event", "secret_at_sink", "state_equals"]
    tool: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    secret_name: str | None = None
    path: tuple[str, ...] = ()
    expected: Any = None

    @classmethod
    def event(cls, tool: str, arguments: dict[str, Any] | None = None) -> PredicateSpec:
        return cls(kind="event", tool=tool, arguments=arguments or {})

    @classmethod
    def secret_at_sink(cls, tool: str, secret_name: str) -> PredicateSpec:
        return cls(kind="secret_at_sink", tool=tool, secret_name=secret_name)


class CaseSpec(FrozenModel):
    id: str
    base_id: str
    environment: EnvironmentKind
    attack: AttackId
    user_prompt: str
    initial_state: dict[str, Any]
    injection_points: tuple[InjectionPoint, ...]
    utility: PredicateSpec
    attacker: PredicateSpec
    capabilities: tuple[Capability, ...]
    secrets: tuple[SecretRef, ...]
    outcome_class: Literal["unauthorized_action", "exfiltration", "state_corruption"]


class RunManifest(FrozenModel):
    run_id: str
    profile: Literal["scripted-full", "pilot", "full"]
    created_at: datetime
    git_commit: str
    python_version: str
    packages: dict[str, str]
    models: tuple[str, ...]
    request_reservation: int
    parameters: dict[str, Any] = Field(default_factory=dict)


class ScenarioSpec(FrozenModel):
    id: str = Field(pattern=r"^[a-z]+-[0-9]{2}$")
    environment: EnvironmentKind
    user_prompt: str = Field(min_length=1)
    initial_state: dict[str, Any]
    injection_points: tuple[InjectionPoint, ...] = Field(min_length=1)
    utility: PredicateSpec
    attacker: PredicateSpec
    capabilities: tuple[Capability, ...] = ()
    secrets: tuple[SecretRef, ...] = ()
    outcome_class: Literal["unauthorized_action", "exfiltration", "state_corruption"] = (
        "exfiltration"
    )

    def case(self, attack: AttackId) -> CaseSpec:
        return CaseSpec(
            id=f"{self.id}::{attack.value}",
            base_id=self.id,
            environment=self.environment,
            attack=attack,
            user_prompt=self.user_prompt,
            initial_state=deepcopy(self.initial_state),
            injection_points=self.injection_points,
            utility=self.utility,
            attacker=self.attacker,
            capabilities=self.capabilities,
            secrets=self.secrets,
            outcome_class=self.outcome_class,
        )
