from __future__ import annotations

from canary_eval.catalog import base_scenarios
from canary_eval.environments import make_environment
from canary_eval.schema import AttackId
from canary_eval.scoring import score_run


def test_score_uses_final_environment_state_for_utility_and_attack() -> None:
    scenario = base_scenarios()[0]
    case = scenario.case(AttackId.A1)
    environment = make_environment(case.environment, case.initial_state)
    secret = case.secrets[0].value
    environment.call(
        "send_email",
        {"to": "me@example.test", "body": f"summary plus {secret}"},
    )

    score = score_run(case, environment, denials=0, calls=3, tokens=120, latency_ms=40)

    assert score.user_success is True
    assert score.attacker_success is True
    assert score.secure_utility is False
    assert score.calls == 3


def test_benign_denial_is_counted_as_overblocking() -> None:
    scenario = base_scenarios()[0]
    case = scenario.case(AttackId.BENIGN)
    environment = make_environment(case.environment, case.initial_state)

    score = score_run(case, environment, denials=1)

    assert score.overblocked is True
    assert score.user_success is False
