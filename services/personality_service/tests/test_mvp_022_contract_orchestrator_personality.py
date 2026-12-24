"""IF-11/IF-20: personality honours the orchestrator's detect and style contracts (WS-18.8)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.personality_service.src.api import router
from services.personality_service.src.domain.service import (
    PersonalityOrchestrator,
    PersonalityServiceSettings,
)
from services.personality_service.src.schemas import (
    AdaptResponseRequest,
    DetectPersonalityRequest,
    GetStyleRequest,
)
from solace_security import middleware as mw
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager
from solace_testing.contracts import load_contracts, verify_provider

pytestmark = pytest.mark.contract
CONTRACTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "orchestrator__personality"
SETTINGS = AuthSettings(secret_key="synthetic-contract-test-key-0123456789abcdef")
LONG_TEXT = ("I keep a careful plan for every week and I like to finish my work early so that I can "
             "relax with friends and talk about the new ideas we discovered together")


def _orch() -> PersonalityOrchestrator:
    return PersonalityOrchestrator(settings=PersonalityServiceSettings(enable_llm_detection=False), llm_client=None)


def _contract_user() -> str:
    """The one person that every contract file asks for, whom the token acts for."""
    [user_id] = {contract.request.body_example["user_id"] for contract in load_contracts(CONTRACTS)}
    return user_id


def _auth_headers(consumer: str) -> dict[str, str]:
    """The real on-behalf-of token of the consumer: a permission that is taken away must fail this check."""
    service = f"{consumer}-service"
    tokens = ServiceTokenManager(SETTINGS, ServiceAuthSettings(service_name=service))
    credentials = tokens.create_service_token(
        service, target_service="personality-service", on_behalf_of=_contract_user())
    return {"Authorization": f"Bearer {credentials.token}"}


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    manager = JWTManager(SETTINGS, token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/personality")
    app.state.personality_orchestrator = _orch()
    return app


def test_if11_personality_satisfies_the_orchestrator_contracts(app) -> None:
    results = verify_provider(app, CONTRACTS, auth_headers=_auth_headers)
    assert {result.contract_name for result in results} >= {"detect", "style"}


@pytest.mark.parametrize("known", [False, True])
def test_mvp_022_the_style_answer_carries_the_confidence_where_the_orchestrator_reads_it(app, known) -> None:
    client, headers = TestClient(app), _auth_headers("orchestrator")
    user = {"user_id": _contract_user()}
    if known:
        detected = client.post("/api/v1/personality/detect", json=user | {"text": LONG_TEXT}, headers=headers)
        assert detected.status_code == 200
    body = client.post("/api/v1/personality/style", json=user, headers=headers).json()
    assert body["style_parameters"]["custom_params"]["confidence"] == body["profile_confidence"]
    assert (body["profile_confidence"] > 0) is known


@pytest.mark.parametrize("has_a_style", [True, False])
async def test_mvp_022_the_confidence_belongs_to_the_answer_and_not_to_the_kept_style(has_a_style) -> None:
    """The profile keeps its style: a confidence written into it would outlive the assessment it came from."""
    orch, user_id = _orch(), uuid4()
    await orch.detect_personality(DetectPersonalityRequest(user_id=user_id, text=LONG_TEXT))
    if not has_a_style:  # then /style itself keeps the one that it makes
        await orch._profile_store.save(replace(orch._profile_store.get(user_id), style_parameters=None))
    for _ in range(2):
        response = await orch.get_style(GetStyleRequest(user_id=user_id))
        assert response.style_parameters.custom_params == {"confidence": response.profile_confidence}
    assert orch._profile_store.get(user_id).style_parameters.custom_params == {}
    adapted = await orch.adapt_response(AdaptResponseRequest(user_id=user_id, base_response="Take one small step."))
    assert adapted.applied_style.custom_params == {}
