"""MVP-022 (supporting, WS-11.10): the diagnosis provider satisfies the orchestrator's contract files (IF-11, IF-20)."""
from __future__ import annotations

from pathlib import Path
from uuid import UUID

import pytest

from services.diagnosis_service.src.domain.models import SessionState
from services.diagnosis_service.src.domain.service import DiagnosisService
from services.diagnosis_service.src.domain.symptom_extractor import SymptomExtractor, SymptomExtractorSettings
from services.diagnosis_service.src.main import create_application
from solace_security.auth import TokenType
from solace_security.middleware import AuthenticatedUser, get_current_user
from solace_testing.contracts import load_contracts, verify_provider

CONTRACTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "orchestrator__diagnosis"
OTHER_USER = UUID("00000000-0000-4000-a000-000000000002")
SESSION_OF_OTHER = UUID("00000000-0000-4000-d000-000000000003")  # assess_user_mismatch
HEADERS = {"Authorization": "Bearer obo", "X-Request-ID": "r-1", "X-Correlation-ID": "c-1",
           "X-Turn-ID": "00000000-0000-4000-e000-000000000001", "Idempotency-Key": "k-1"}


@pytest.mark.contract
def test_mvp_022_provider_satisfies_orchestrator_contracts() -> None:
    contracts = load_contracts(CONTRACTS)
    assert {c.interaction for c in contracts} >= {
        "session_start", "assess", "session_end", "assess_user_mismatch", "assess_session_not_found"}
    # Only a contract that is answered needs its session; the refused ones ask for a foreign and an unknown one.
    answered = [c.request.body_example or {} for c in contracts if c.response.status < 400]
    user = UUID(next(body["user_id"] for body in answered if "user_id" in body))
    owners = {UUID(body["session_id"]): UUID(body.get("user_id", str(user)))
              for body in answered if "session_id" in body} | {SESSION_OF_OTHER: OTHER_USER}
    service = DiagnosisService(symptom_extractor=SymptomExtractor(SymptomExtractorSettings()))
    service._initialized = True
    service._active_sessions = {sid: SessionState(session_id=sid, user_id=owner) for sid, owner in owners.items()}
    app = create_application()
    app.state.diagnosis_service = service
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=str(user), token_type=TokenType.SERVICE, roles=["user"], via_service="orchestrator-service")
    results = verify_provider(app, CONTRACTS, auth_headers=lambda consumer: dict(HEADERS))
    assert len(results) == len(contracts)
