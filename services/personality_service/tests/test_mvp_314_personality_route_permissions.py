"""Supports MVP-314: receiver-side permissions and the acting user on personality routes (WS-18.8)."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
import structlog
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from services.personality_service.src.api import router, update_profile
from services.personality_service.src.domain.service import (
    PersonalityOrchestrator,
    PersonalityServiceSettings,
)
from services.personality_service.src.schemas import (
    CommunicationStyleType,
    UpdateProfileRequest,
)
from solace_common.request_context import (
    get_current_user_id,
    reset_current_user_id,
    set_current_user_id,
)
from solace_security import middleware as mw
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from solace_security.middleware import (
    AuthenticatedService,
    find_unguarded_service_routes,
    get_current_service,
)
from solace_security.service_auth import (
    ServiceAuthSettings,
    ServicePermission,
    ServiceTokenManager,
)

READ, WRITE = ServicePermission.READ_PERSONALITY.value, ServicePermission.WRITE_PERSONALITY.value
PREFIX = "/api/v1/personality"
SETTINGS = AuthSettings(secret_key="synthetic-route-permission-key-0123456789")
PRIOR_USER_ID = "00000000-0000-4000-a000-000000000001"
LONG_TEXT = ("I keep a careful plan for every week and I like to finish my work early so that I can "
             "relax with friends and talk about the new ideas we discovered together")
SCORES = {name: 0.6 for name in
          ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism")}
BODIES = {  # every route that takes the person from its body, without the user_id
    "/detect": {"text": LONG_TEXT},
    "/profile/update": {"ocean_scores": SCORES},
    "/style": {},
    "/adapt": {"base_response": "Take one small step today."},
}
WRITES, READS = ("/detect", "/profile/update"), ("/style", "/adapt")
MISMATCH = {"detail": "user_id does not match the acting user"}


def _app(service: AuthenticatedService | None = None, orchestrator=None) -> FastAPI:
    app = FastAPI()
    app.include_router(router, prefix=PREFIX)
    app.state.personality_orchestrator = orchestrator or PersonalityOrchestrator(
        settings=PersonalityServiceSettings(enable_llm_detection=False), llm_client=None)
    if service is not None:
        app.dependency_overrides[get_current_service] = lambda: service
    return app


def _post(app: FastAPI, path: str, user_id: str, **kwargs):
    client = TestClient(app, raise_server_exceptions=False)
    return client.post(PREFIX + path, json={"user_id": user_id, **BODIES[path]}, **kwargs)


def _service(*permissions: str, on_behalf_of: str | None = None) -> AuthenticatedService:
    return AuthenticatedService(service_name="synthetic-service", permissions=list(permissions),
                                on_behalf_of=on_behalf_of)


# --- the permission of each route --------------------------------------------------------------------------------


def test_mvp_314_no_personality_service_route_is_unguarded() -> None:
    assert find_unguarded_service_routes(_app()) == []


@pytest.mark.parametrize("path", WRITES)
def test_mvp_314_a_reader_cannot_write(path) -> None:
    app = _app(_service(READ))
    assert _post(app, path, str(uuid4())).status_code == 403
    assert app.state.personality_orchestrator._profile_store.count() == 0
    assert _post(_app(_service(WRITE)), path, str(uuid4())).status_code == 200


@pytest.mark.parametrize("path", READS)
def test_mvp_314_a_read_needs_the_read_permission(path) -> None:
    assert _post(_app(_service(WRITE)), path, str(uuid4())).status_code == 403
    assert _post(_app(_service(READ)), path, str(uuid4())).status_code == 200


def test_mvp_314_the_status_needs_the_read_permission() -> None:
    assert TestClient(_app(_service(WRITE))).get(f"{PREFIX}/status").status_code == 403
    assert TestClient(_app(_service(READ))).get(f"{PREFIX}/status").status_code == 200


# --- the acting user ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", BODIES)
def test_mvp_314_obo_principal_acts_only_for_its_user(path) -> None:
    acting, other = str(uuid4()), str(uuid4())
    orchestrator = MagicMock(spec=PersonalityOrchestrator)
    app = _app(_service(READ, WRITE, on_behalf_of=acting), orchestrator)
    with structlog.testing.capture_logs() as logs:
        response = _post(app, path, other)
    assert response.status_code == 403
    assert response.json() == MISMATCH
    assert orchestrator.mock_calls == []
    assert other not in str(logs)  # refused before the line that logs the request
    app = _app(_service(READ, WRITE, on_behalf_of=acting))
    assert _post(app, path, acting.upper()).status_code == 200


@pytest.mark.parametrize("path", BODIES)
def test_mvp_314_an_empty_acting_user_is_nobody(path) -> None:
    app = _app(_service(READ, WRITE, on_behalf_of=""))
    assert _post(app, path, str(uuid4())).status_code == 403


# --- the log lines -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("style", "high", "low"), [
    ("analytical", {"conscientiousness"}, set()), ("driver", {"extraversion"}, set()),
    ("expressive", {"extraversion", "agreeableness"}, set()), ("amiable", {"agreeableness"}, {"extraversion"}),
    ("balanced", set(), set())])
@pytest.mark.parametrize("path", BODIES)
def test_mvp_314_no_log_line_names_the_personality_of_a_person(path, style, high, low) -> None:
    """The style is made from the traits alone: beside the user id it says who has which personality."""
    scores = {name: 0.9137 if name in high else 0.1137 if name in low else 0.5137 for name in SCORES}
    app, user_id = _app(_service(READ, WRITE)), str(uuid4())
    client = TestClient(app)
    with structlog.testing.capture_logs() as logs:
        assert client.post(f"{PREFIX}/profile/update",
                           json={"user_id": user_id, "ocean_scores": scores}).status_code == 200
        kept = client.post(f"{PREFIX}/style", json={"user_id": user_id}).json()
        assert _post(app, path, user_id).status_code == 200
    assert kept["style_parameters"]["style_type"] == style  # the answer still has it
    assert any(line.get("user_id") == user_id for line in logs)
    private = {"style_type", *(kind.value for kind in CommunicationStyleType), *SCORES, "0.9137", "0.1137", "0.5137"}
    assert [(word, line) for line in logs for word in private if word in str(line)] == []


# --- the row level security user of /profile/update --------------------------------------------------------------


@pytest.mark.parametrize("error", [None, ValueError("synthetic"), RuntimeError("synthetic")])
@pytest.mark.parametrize("failing", ["get_profile", "update_profile_from_scores"])
async def test_mvp_314_a_profile_update_runs_as_the_person_it_changes(failing, error) -> None:
    """A service token brings no user of its own: without one, RLS hides the row and refuses the write."""
    target, seen = uuid4(), []

    def _record(fails):
        def _call(*_args):
            seen.append(get_current_user_id())
            if fails and error:
                raise error
        return AsyncMock(side_effect=_call)

    orchestrator = MagicMock(spec=PersonalityOrchestrator)
    for name in ("get_profile", "update_profile_from_scores"):
        setattr(orchestrator, name, _record(name == failing))
    token = set_current_user_id(PRIOR_USER_ID)
    try:
        request = UpdateProfileRequest(user_id=target, ocean_scores=SCORES)
        if error is None:
            await update_profile(request, orchestrator, service=_service(WRITE))
        else:
            with pytest.raises((HTTPException, RuntimeError)):
                await update_profile(request, orchestrator, service=_service(WRITE))
        assert get_current_user_id() == PRIOR_USER_ID
    finally:
        reset_current_user_id(token)
    assert seen and set(seen) == {str(target)}


# --- real tokens and the real permission matrix ------------------------------------------------------------------


@pytest.fixture
def jwt_manager(monkeypatch: pytest.MonkeyPatch) -> JWTManager:
    manager = JWTManager(SETTINGS, token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    return manager


def _bearer(service: str, on_behalf_of: str | None = None) -> dict[str, str]:
    tokens = ServiceTokenManager(SETTINGS, ServiceAuthSettings(service_name=service))
    credentials = tokens.create_service_token(service, target_service="personality-service", on_behalf_of=on_behalf_of)
    return {"Authorization": f"Bearer {credentials.token}"}


@pytest.mark.parametrize(("service", "allowed"), [
    ("orchestrator-service", {*WRITES, *READS}), ("therapy-service", set(READS)), ("memory-service", set())])
@pytest.mark.usefixtures("jwt_manager")
def test_mvp_314_the_matrix_decides_which_service_may_call(service, allowed) -> None:
    headers = _bearer(service)
    answers = {path: _post(_app(), path, str(uuid4()), headers=headers).status_code for path in BODIES}
    assert answers == {path: 200 if path in allowed else 403 for path in BODIES}


@pytest.mark.parametrize("path", BODIES)
@pytest.mark.usefixtures("jwt_manager")
def test_mvp_314_a_real_obo_token_reaches_only_its_user(path) -> None:
    acting = str(uuid4())
    headers = _bearer("orchestrator-service", on_behalf_of=acting)
    assert _post(_app(), path, acting, headers=headers).status_code == 200
    response = _post(_app(), path, str(uuid4()), headers=headers)
    assert response.status_code == 403
    assert response.json() == MISMATCH


@pytest.mark.parametrize("path", BODIES)
def test_mvp_314_a_user_token_opens_no_service_route(jwt_manager, path) -> None:
    user_id = str(uuid4())
    token = jwt_manager.create_access_token(user_id, roles=["admin"], permissions=[READ, WRITE])
    assert _post(_app(), path, user_id, headers={"Authorization": f"Bearer {token}"}).status_code == 401
