"""MVP-303 / MVP-306: invalid requests are rejected at the boundary (WS-18.7)."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
import structlog
from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.personality_service.src.api import router
from services.personality_service.src.domain.service import (
    PersonalityOrchestrator,
    PersonalityServiceSettings,
)
from services.personality_service.tests.fixtures import InMemoryPersonalityRepository
from solace_security.auth import TokenType
from solace_security.middleware import (
    AuthenticatedService,
    AuthenticatedUser,
    get_current_service,
    get_current_user,
)

USER = "00000000-0000-4000-a000-000000000099"
LONG_TEXT = ("I keep a careful plan for every week and I like to finish my work early so that I can "
             "relax with friends and talk about the new ideas we discovered together")
MARKER = "synthetic internal detail"
SCORES = {"openness": 0.6, "conscientiousness": 0.5, "extraversion": 0.5, "agreeableness": 0.5,
          "neuroticism": 0.5}


def _client(orchestrator) -> TestClient:
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/personality")
    app.state.personality_orchestrator = orchestrator
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(
        user_id=USER, token_type=TokenType.ACCESS, roles=["user"])
    app.dependency_overrides[get_current_service] = lambda: AuthenticatedService(
        service_name="orchestrator-service", permissions=["service:write:personality", "service:read:personality"])
    return TestClient(app)


def _real(repository=None) -> PersonalityOrchestrator:
    return PersonalityOrchestrator(settings=PersonalityServiceSettings(enable_llm_detection=False),
                                   llm_client=None, repository=repository)


def _update_body(sample_count: int) -> dict:
    trait = {"trait": "openness", "value": 0.6, "confidence_lower": 0.5, "confidence_upper": 0.7,
             "sample_count": sample_count}
    return {"user_id": USER, "ocean_scores": {**SCORES, "trait_scores": [trait]}}


def _rejected_fields(response) -> list:
    return [error["loc"][-1] for error in response.json()["detail"]]


@pytest.mark.parametrize("repository", [None, InMemoryPersonalityRepository])
def test_mvp_303_empty_sources_are_422_and_change_nothing(repository) -> None:
    repo = repository() if repository else None
    orch = _real(repo)
    response = _client(orch).post("/api/v1/personality/detect",
                                  json={"user_id": USER, "text": LONG_TEXT, "sources": []})
    assert response.status_code == 422
    assert _rejected_fields(response) == ["sources"]
    assert orch._profile_store.count() == 0
    assert repo is None or repo._stats["profiles_saved"] == 0


@pytest.mark.parametrize("repository", [None, InMemoryPersonalityRepository])
def test_mvp_306_zero_sample_count_is_422_and_change_nothing(repository) -> None:
    repo = repository() if repository else None
    orch = _real(repo)
    response = _client(orch).post("/api/v1/personality/profile/update", json=_update_body(0))
    assert response.status_code == 422
    assert _rejected_fields(response) == ["sample_count"]
    assert orch._profile_store.count() == 0
    assert repo is None or repo._stats["profiles_saved"] == 0


def test_mvp_306_a_sample_count_of_one_is_accepted() -> None:
    orch = _real()
    response = _client(orch).post("/api/v1/personality/profile/update", json=_update_body(1))
    assert response.status_code == 200
    assert orch._profile_store.count() == 1


@pytest.mark.parametrize(("path", "method", "extra", "error", "status_code"), [
    ("/detect", "detect_personality", {"text": LONG_TEXT}, ValueError, 400),
    ("/detect", "detect_personality", {"text": LONG_TEXT}, RuntimeError, 500),
    ("/adapt", "adapt_response", {"base_response": "Synthetic reply."}, ValueError, 400),
    ("/adapt", "adapt_response", {"base_response": "Synthetic reply."}, RuntimeError, 500),
    ("/style", "get_style", {}, RuntimeError, 500),
    ("/profile/update", "get_profile", {"ocean_scores": SCORES}, ValueError, 400),
])
def test_mvp_303_errors_never_echo_exception_text(path, method, extra, error, status_code) -> None:
    orch = MagicMock(spec=PersonalityOrchestrator)
    setattr(orch, method, AsyncMock(side_effect=error(MARKER)))
    with structlog.testing.capture_logs() as logs:
        response = _client(orch).post(f"/api/v1/personality{path}", json={"user_id": USER, **extra})
    assert response.status_code == status_code
    assert MARKER not in response.text
    assert MARKER not in str(logs)
    assert error.__name__ in [entry.get("error_type") for entry in logs]


class _EraseFails(InMemoryPersonalityRepository):
    async def delete_user_data(self, user_id):
        raise RuntimeError(MARKER)


def test_mvp_303_a_failed_erasure_logs_the_store_and_never_the_exception_text() -> None:
    with structlog.testing.capture_logs() as logs:
        response = _client(_real(_EraseFails())).delete(f"/api/v1/personality/user/{USER}")
    assert response.status_code == 500
    assert MARKER not in response.text
    # Only the route's own entry: the shared erasure module logs the text too, and has its own hand-off.
    [entry] = [entry for entry in logs if entry["event"] == "user_data_erasure_incomplete"]
    assert MARKER not in str(entry)
    assert entry["failed_stores"] == ["personality_postgres"]
    assert entry["error_type"] == "ErasureIncomplete"
