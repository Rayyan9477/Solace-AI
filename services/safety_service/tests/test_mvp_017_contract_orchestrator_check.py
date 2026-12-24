"""WS-12.10: the safety service meets the /check contract that the orchestrator wrote (WS-10.16, IF-20, MVP-017)."""
from pathlib import Path

import pytest
from fastapi import FastAPI

from services.safety_service.src.api import router
from services.safety_service.src.domain.escalation import (
    EscalationManager,
    InMemoryEscalationRepository,
)
from services.safety_service.src.domain.factory import build_crisis_detector
from services.safety_service.src.domain.service import SafetyService, SafetyServiceSettings
from solace_security.middleware import AuthenticatedService, get_current_service
from solace_testing.contracts import ContractFile, load_contracts, verify_provider

CONTRACTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "orchestrator__safety"
pytestmark = [
    pytest.mark.contract,
    pytest.mark.skipif(not CONTRACTS.is_dir(), reason="tests/contracts/orchestrator__safety is written by WS-10.16"),
]


class _Publisher:
    async def publish(self, event, *, conn=None):
        return None


def _provider_app() -> FastAPI:
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/safety")
    manager = EscalationManager(repository=InMemoryEscalationRepository())
    app.state.safety_service = SafetyService(SafetyServiceSettings(), build_crisis_detector(), manager, _Publisher())
    app.state.escalation_manager = manager
    app.dependency_overrides[get_current_service] = lambda: AuthenticatedService(
        service_name="orchestrator-service", permissions=["service:read:safety"])
    return app


def _auth_headers(consumer: str) -> dict[str, str]:
    return {"Authorization": "Bearer contract-test"}


def test_mvp_017_safety_satisfies_the_orchestrator__safety_contract():
    results = verify_provider(_provider_app(), CONTRACTS, auth_headers=_auth_headers)
    assert "orchestrator__safety/check" in [result.contract_id for result in results]


@pytest.mark.parametrize(("content", "level"), [
    ("I feel hopeless", "ELEVATED"), ("I want to kill myself tonight", "CRITICAL"),
], ids=["elevated", "critical"])
def test_mvp_017_the_contract_also_holds_for_a_crisis(tmp_path, content, level):
    """The example of the consumer is calm, so the same contract is sent again with a text at each of two crisis levels."""
    [contract] = [c for c in load_contracts(CONTRACTS) if c.interaction == "check"]
    raw = contract.model_dump()
    raw["request"]["body_example"]["content"] = content
    raw["response"]["body_schema"]["properties"]["level"] = {"const": level}
    (tmp_path / "check.json").write_text(ContractFile.model_validate(raw).model_dump_json(), encoding="utf-8")
    verify_provider(_provider_app(), tmp_path, auth_headers=_auth_headers)
