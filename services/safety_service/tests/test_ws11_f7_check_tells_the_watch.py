"""WS-11.F7: ``/check`` says whether the crisis watch of the person runs, also after a restart of either service."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from services.safety_service.src.domain.risk_state import RiskState
from services.safety_service.src.domain.service import SafetyService
from services.safety_service.tests.test_mvp_017_contract_orchestrator_check import _provider_app
from services.safety_service.tests.test_mvp_175_durable_risk_state import (  # noqa: F401 - a fixture
    CRISIS,
    NEUTRAL,
    _lexicon_is_loaded,
    _Repo,
)
from services.safety_service.tests.test_ws13_f8_watch_clock import WATCH

CONTRACT = Path(__file__).resolve().parents[3] / "tests/contracts/orchestrator__safety/check.json"


async def _watched(service, user, text=NEUTRAL, kind="pre_check"):
    return (await service.check_safety(user, uuid4(), text, kind)).in_crisis_watch


async def test_ws_11_f7_a_check_says_that_the_watch_of_the_person_runs():
    service, user = SafetyService(), uuid4()
    assert await _watched(service, user) is False
    assert await _watched(service, user, CRISIS) is True  # it has just begun
    assert await _watched(service, user) is True and await _watched(service, user, kind="post_check") is True
    assert await _watched(service, uuid4()) is False


@pytest.mark.parametrize(("ago", "watched"), [(60, True), (WATCH + 60, False)])
async def test_ws_11_f7_the_watch_is_known_after_a_restart(ago, watched):
    user = uuid4()
    repo = _Repo(RiskState(user, "HIGH", datetime.now(UTC) - timedelta(seconds=ago), 1, ("HIGH",)))
    assert await _watched(SafetyService(risk_state_repository=repo), user) is watched


async def test_ws_11_f7_a_database_that_does_not_answer_claims_no_watch():
    user = uuid4()
    repo = _Repo(RiskState(user, "HIGH", datetime.now(UTC), 1, ("HIGH",)))
    repo.load_error = ConnectionError("down")
    service = SafetyService(risk_state_repository=repo)
    assert await _watched(service, user) is False
    repo.load_error = None
    assert await _watched(service, user) is True  # the next check asks again


def test_ws_11_f7_the_route_gives_the_field_and_the_contract_names_it():
    with TestClient(_provider_app()) as client:
        user = str(uuid4())
        answers = [client.post("/api/v1/safety/check", json={"user_id": user, "session_id": str(uuid4()), "content": text},
                               headers={"Authorization": "Bearer t"}).json() for text in (NEUTRAL, CRISIS, NEUTRAL)]
    assert [answer["in_crisis_watch"] for answer in answers] == [False, True, True]
    schema = json.loads(CONTRACT.read_text(encoding="utf-8"))["response"]["body_schema"]
    assert schema["properties"]["in_crisis_watch"] == {"type": "boolean"}
    assert "in_crisis_watch" not in schema["required"]  # an older safety service does without
