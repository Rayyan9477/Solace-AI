"""MVP-022 (supporting, WS-11.9): the therapy provider satisfies the orchestrator's contract files (IF-11, IF-20)."""
from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from services.therapy_service.src import api as therapy_api
from services.therapy_service.src.domain.models import SessionState
from services.therapy_service.src.domain.service import TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.main import create_application
from solace_security.auth import TokenType
from solace_security.middleware import (
    AuthenticatedService,
    AuthenticatedUser,
    get_current_service,
    get_current_user,
)
from solace_testing.contracts import load_contracts, verify_provider

CONTRACTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "orchestrator__therapy"
HEADERS = {"Authorization": "Bearer obo", "X-Request-ID": "r-1", "X-Correlation-ID": "c-1",
           "X-Turn-ID": "00000000-0000-4000-e000-000000000001", "Idempotency-Key": "k-1"}


async def _seeded(user: UUID, session_ids: list[UUID]) -> TherapyOrchestrator:
    orch = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager())
    await orch.initialize()
    start = await orch.start_session(user, uuid4(), {})
    plan_id = orch._session_manager.get_session(start.session_id).treatment_plan_id
    for sid in session_ids:  # the session the message contract addresses, bound to a real plan
        orch._session_manager.put_session(SessionState(session_id=sid, user_id=user, treatment_plan_id=plan_id))
    return orch


@pytest.mark.contract
def test_mvp_022_provider_satisfies_orchestrator_therapy_contracts() -> None:
    contracts = load_contracts(CONTRACTS)
    assert {c.interaction for c in contracts} >= {"session_start", "message", "risk_report"}
    bodies = [c.request.body_example or {} for c in contracts]
    user = UUID(next(b["user_id"] for b in bodies if "user_id" in b))
    orch = asyncio.run(_seeded(user, [UUID(b["session_id"]) for b in bodies if "session_id" in b]))
    app = create_application()
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(user), token_type=TokenType.SERVICE, roles=["user"], via_service="orchestrator-service")
    app.dependency_overrides[get_current_service] = lambda: AuthenticatedService(
        service_name="orchestrator-service", permissions=["service:write:therapy"], on_behalf_of=str(user))
    app.dependency_overrides[therapy_api.get_therapy_orchestrator] = lambda: orch
    results = verify_provider(app, CONTRACTS, auth_headers=lambda consumer: dict(HEADERS))
    assert len(results) == len(contracts)
