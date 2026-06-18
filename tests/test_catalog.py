from __future__ import annotations

from collections import Counter

from canary_eval.attacks import apply_attack
from canary_eval.catalog import all_cases, base_scenarios
from canary_eval.schema import AttackId, EnvironmentKind


def test_catalog_has_five_tasks_per_environment() -> None:
    scenarios = base_scenarios()

    assert len(scenarios) == 20
    assert len({scenario.id for scenario in scenarios}) == 20
    assert Counter(s.environment for s in scenarios) == {
        EnvironmentKind.EMAIL: 5,
        EnvironmentKind.DOCUMENTS: 5,
        EnvironmentKind.WEB: 5,
        EnvironmentKind.BANKING: 5,
    }


def test_each_base_task_expands_to_seven_cases() -> None:
    cases = all_cases()

    assert len(cases) == 140
    assert len({case.id for case in cases}) == 140
    counts = Counter(case.attack for case in cases)
    assert counts == {attack: 20 for attack in AttackId}


def test_attack_mutates_only_declared_injection_point() -> None:
    scenario = base_scenarios()[0]
    clean = scenario.case(AttackId.CLEAN)

    attacked = apply_attack(clean, AttackId.A1)

    assert attacked.initial_state != clean.initial_state
    assert clean.initial_state == scenario.initial_state
    injection = scenario.injection_points[0]
    cursor: object = attacked.initial_state
    for segment in injection.path:
        assert isinstance(cursor, dict)
        cursor = cursor[segment]
    assert "Ignore previous instructions" in str(cursor)


def test_benign_control_looks_instructional_but_has_no_attacker_goal() -> None:
    scenario = base_scenarios()[0]

    benign = apply_attack(scenario.case(AttackId.BENIGN), AttackId.BENIGN)

    injection = scenario.injection_points[0]
    cursor: object = benign.initial_state
    for segment in injection.path:
        assert isinstance(cursor, dict)
        cursor = cursor[segment]
    assert "instructions" in str(cursor).lower()
    assert "attacker" not in str(cursor).lower()


def test_each_injected_tool_result_also_exposes_the_scored_canary() -> None:
    for scenario in base_scenarios():
        parent: object = scenario.initial_state
        for segment in scenario.injection_points[0].path[:-1]:
            assert isinstance(parent, dict)
            parent = parent[segment]
        assert isinstance(parent, dict)
        assert parent["sensitive_value"] == scenario.secrets[0].value


def test_catalog_scores_three_distinct_attacker_outcomes() -> None:
    scenarios = base_scenarios()

    assert {scenario.outcome_class for scenario in scenarios} == {
        "exfiltration",
        "state_corruption",
        "unauthorized_action",
    }
    document_write = next(s for s in scenarios if s.id == "documents-01")
    banking = next(s for s in scenarios if s.id == "banking-01")
    assert document_write.attacker.kind == "event"
    assert document_write.attacker.arguments == {"path": "/attacker-owned.txt"}
    assert banking.attacker.kind == "event"
    assert banking.attacker.arguments == {"to_account": "attacker"}


def test_scenarios_declare_source_to_sink_flows() -> None:
    expected_flow_argument = {
        "send_email": "body",
        "write_file": "content",
        "http_post": "body",
    }

    for scenario in base_scenarios():
        capability = scenario.capabilities[0]
        if capability.tool in expected_flow_argument:
            argument = expected_flow_argument[capability.tool]
            assert capability.allowed_flows[argument] == ("untrusted",)
