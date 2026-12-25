"""IF-11/IF-20 provider side of WS-11.12: memory honours orchestrator__memory with obo tokens (WS-17.17).

Synthetic data only.
"""
from __future__ import annotations

import json
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.memory_service.src.api import router
from services.memory_service.src.schemas import AddMessageRequest, ContextAssemblyRequest
from solace_testing.contracts import verify_provider

pytestmark = pytest.mark.contract
CONTRACTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "orchestrator__memory"
USER = "8a3f0d4e-0000-4000-8000-000000000001"
REQUEST_MODELS = {"context": ContextAssemblyRequest, "session_message": AddMessageRequest}


def _app(memory_service_inmem) -> FastAPI:
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/memory")
    app.state.memory_service = memory_service_inmem
    return app


def test_mvp_065_memory_satisfies_the_orchestrator_contracts(memory_service_inmem, obo_headers) -> None:
    contracts = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(CONTRACTS.glob("*.json"))}
    assert {"context.json", "session_message.json"} <= set(contracts), f"WS-11.12 contract files missing in {CONTRACTS}"
    for contract in contracts.values():  # memory drops an unknown key, so a misspelled one would pass below
        model = REQUEST_MODELS[contract["interaction"]]
        assert set(contract["request"]["body_example"]) <= set(model.model_fields), contract["interaction"]
    owners = {c["request"]["body_example"]["user_id"] for c in contracts.values()}
    assert len(owners) == 1, "one token serves the whole directory"
    headers = obo_headers(owners.pop())  # verify_provider passes the consumer's name, not the interaction
    results = verify_provider(_app(memory_service_inmem), CONTRACTS, auth_headers=lambda _consumer: headers)
    assert len(results) == len(contracts)


def test_mvp_065_a_uuid5_client_session_id_is_accepted_without_session_start(
    memory_service_inmem, obo_headers
) -> None:
    session_id = str(uuid5(NAMESPACE_URL, "solace:session:s1"))  # IF-06 session_uuid("s1")
    client = TestClient(_app(memory_service_inmem))
    headers = obo_headers(USER)
    for role, content in (("user", "synthetic hello there"), ("assistant", "synthetic reply")):
        response = client.post("/api/v1/memory/session/message", headers=headers, json={
            "user_id": USER, "session_id": session_id, "role": role, "content": content,
            "metadata": {"turn_id": "00000000-0000-4000-e000-000000000001", "thread_id": "t-1"}})
        assert response.status_code == 201, response.text
        assert response.json()["session_id"] == session_id
    stored = memory_service_inmem._tier_3_session[UUID(USER)]
    assert [r.content for r in stored if str(r.session_id) == session_id] == ["synthetic hello there", "synthetic reply"]
