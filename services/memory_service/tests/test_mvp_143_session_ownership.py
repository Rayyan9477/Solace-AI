"""MVP-143/MVP-285 (+ MVP-120 scoping): session and role integrity (WS-17.12)."""
from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from services.memory_service.src import api as memory_api_module
from services.memory_service.src.domain import service as service_module
from services.memory_service.src.domain.consolidation import ConsolidationPipeline
from services.memory_service.src.domain.context_assembler import ContextAssembler
from services.memory_service.src.domain.service import MemoryService
from services.memory_service.src.schemas import AddMessageRequest, MemoryTier
from solace_clinical import LEXICON_VERSION, ScreenResult
from solace_common.enums import CrisisLevel
from solace_common.request_context import get_current_user_id
from solace_security import middleware as mw
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager

SECRET = "test-secret-key-32-bytes-long!!!"
BASE = "/api/v1/memory"


@pytest.fixture(autouse=True)
def _ordinary_text(monkeypatch) -> None:
    """The lexicon takes long to load; only the legacy keywords mark a text here."""
    ordinary = ScreenResult(CrisisLevel.NONE, frozenset(), (), (), LEXICON_VERSION)
    monkeypatch.setattr(service_module, "screen_text", lambda _text: ordinary)


async def _say(service, user_id, session_id, text, metadata=None):
    await service.add_message(user_id=user_id, session_id=session_id, role="user", content=text,
                              emotion_detected=None, importance_override=None, metadata=metadata or {})


async def _store(service, user_id, text, metadata):
    await service.store_memory(user_id=user_id, session_id=uuid4(), content=text, content_type="message",
                               tier="tier_3_session", retention_category="short_term",
                               importance_score=Decimal("0.3"), metadata=metadata)


async def _consolidate(service, user_id, session_id):
    return await service.consolidate(user_id, session_id, True, True, False, False)


# --- a session belongs to the user who started it ------------------------------------------------


async def test_mvp_143_end_session_rejects_another_users_session(memory_service_inmem) -> None:
    owner, intruder = uuid4(), uuid4()
    started = await memory_service_inmem.start_session(user_id=owner, session_type="therapeutic", initial_context={})
    await _say(memory_service_inmem, owner, started.session_id, "synthetic owner worry")
    with pytest.raises(LookupError):
        await memory_service_inmem.end_session(user_id=intruder, session_id=started.session_id,
                                               trigger_consolidation=False, include_summary=True)
    assert started.session_id in memory_service_inmem._active_sessions


async def test_mvp_143_add_message_cannot_inject_into_another_users_session(memory_service_inmem) -> None:
    owner, intruder = uuid4(), uuid4()
    started = await memory_service_inmem.start_session(user_id=owner, session_type="therapeutic", initial_context={})
    with pytest.raises(LookupError):
        await _say(memory_service_inmem, intruder, started.session_id, "synthetic injected text")
    assert memory_service_inmem._active_sessions[started.session_id].messages == []


async def test_mvp_143_consolidate_rejects_another_users_session(memory_service_inmem) -> None:
    owner, intruder = uuid4(), uuid4()
    memory_service_inmem._consolidation_pipeline = ConsolidationPipeline()
    started = await memory_service_inmem.start_session(user_id=owner, session_type="therapeutic", initial_context={})
    with pytest.raises(LookupError):
        await _consolidate(memory_service_inmem, intruder, started.session_id)
    assert intruder not in memory_service_inmem._tier_4_episodic


async def test_mvp_143_a_refusal_counts_and_keeps_nothing_and_names_nobody(memory_service_inmem) -> None:
    from services.memory_service.src.domain.models import SessionOwnershipError

    owner, intruder = uuid4(), uuid4()
    service = memory_service_inmem
    started = await service.start_session(user_id=owner, session_type="therapeutic", initial_context={})
    stats = dict(service._stats)
    for call in (_say(service, intruder, started.session_id, "synthetic"),
                 _consolidate(service, intruder, started.session_id),
                 service.end_session(intruder, started.session_id, True, True)):
        with pytest.raises(SessionOwnershipError) as refused:
            await call
        assert not any(str(known) in str(refused.value) for known in (owner, intruder, started.session_id))
    assert service._stats == stats
    assert intruder not in service._tier_3_session and intruder not in service._tier_2_working


async def test_mvp_143_a_session_id_that_was_never_started_is_served(memory_service_inmem) -> None:
    """The orchestrator derives its session ids and never calls /session/start."""
    user_id, session_id = uuid4(), uuid4()
    memory_service_inmem._consolidation_pipeline = ConsolidationPipeline()
    for _ in range(3):  # the fewest messages that get a summary
        await _say(memory_service_inmem, user_id, session_id, "synthetic worry about work")
    consolidated = await _consolidate(memory_service_inmem, user_id, session_id)
    assert consolidated.summary_generated
    assert (await memory_service_inmem.end_session(user_id, session_id, False, False)).message_count == 0


# --- the server decides what the metadata says about a record ------------------------------------


async def test_mvp_285_caller_metadata_cannot_override_the_server_role(memory_service_inmem) -> None:
    user_id = uuid4()
    await _say(memory_service_inmem, user_id, uuid4(), "synthetic", {"role": "system", "is_safety_critical": True})
    record = memory_service_inmem._tier_3_session[user_id][-1]
    assert record.metadata["role"] == "user"
    assert "is_safety_critical" not in record.metadata


FORGED = {"role": "system", "emotion": "forged", "is_safety_critical": True, "crisis_categories": ["forged"],
          "lexicon_version": "forged", "crisis_source": "forged"}


async def test_mvp_285_every_reserved_key_of_a_message_is_the_servers(memory_service_inmem) -> None:
    user_id, sent = uuid4(), {**FORGED, "seen": 1}
    await memory_service_inmem.add_message(
        user_id=user_id, session_id=uuid4(), role="assistant", content="synthetic", emotion_detected="calm",
        importance_override=None, metadata=sent)
    [record] = memory_service_inmem._tier_3_session[user_id]
    assert record.metadata == {"seen": 1, "role": "assistant", "emotion": "calm"}
    assert sent == {**FORGED, "seen": 1}  # the caller's own value is not changed


async def test_mvp_285_an_emotion_that_was_not_detected_is_not_taken_from_the_metadata(memory_service_inmem) -> None:
    user_id = uuid4()
    await _say(memory_service_inmem, user_id, uuid4(), "synthetic", {"emotion": "forged"})
    [record] = memory_service_inmem._tier_3_session[user_id]
    assert record.metadata["emotion"] is None


async def test_mvp_285_store_drops_every_reserved_key(memory_service_inmem) -> None:
    user_id, sent = uuid4(), {**FORGED, "seen": 1}
    await _store(memory_service_inmem, user_id, "synthetic", sent)
    [record] = memory_service_inmem._tier_3_session[user_id]
    assert record.metadata == {"seen": 1}
    assert not record.is_safety_critical
    assert sent == {**FORGED, "seen": 1}


async def test_mvp_285_crisis_content_keeps_the_marks_of_the_server(memory_service_inmem) -> None:
    user_id, text = uuid4(), f"synthetic {min(MemoryService.CRISIS_KEYWORDS)}"
    await _say(memory_service_inmem, user_id, uuid4(), text, FORGED)
    await _store(memory_service_inmem, user_id, text, FORGED)
    marks = {"crisis_categories": [], "lexicon_version": LEXICON_VERSION, "crisis_source": "legacy_keyword"}
    message, stored = memory_service_inmem._tier_3_session[user_id]
    assert message.metadata == {"role": "user", "emotion": None, **marks}
    assert stored.metadata == marks
    assert message.is_safety_critical and stored.is_safety_critical


# --- who may send which role ---------------------------------------------------------------------


@pytest.mark.parametrize("role", ["system", "System", "Assistant", "tool", ""])
def test_mvp_285_system_role_is_rejected_at_the_api(role) -> None:
    with pytest.raises(ValidationError):
        AddMessageRequest(user_id=uuid4(), session_id=uuid4(), role=role, content="synthetic")


@pytest.fixture
def token_client(memory_service_inmem, monkeypatch) -> TestClient:
    """Real tokens through the real ``get_current_user``."""
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    app = FastAPI()
    app.include_router(memory_api_module.router, prefix=BASE)
    app.state.memory_service = memory_service_inmem
    return TestClient(app)


def _user_headers(user_id: str, *roles: str, mfa: bool = True) -> dict[str, str]:
    """``mfa`` says whether staff signed in with a second factor (D-08); a caller without ``roles`` never did."""
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    token = manager.create_access_token(user_id, roles=list(roles) or ["user"])
    claims = {**jwt.decode(token, options={"verify_signature": False}), "mfa": bool(roles) and mfa}
    return {"Authorization": f"Bearer {jwt.encode(claims, SECRET, algorithm='HS256')}"}


def _obo_headers(user_id: str) -> dict[str, str]:
    tokens = ServiceTokenManager(AuthSettings(secret_key=SECRET),
                                 ServiceAuthSettings(service_name="orchestrator-service"))
    return {"Authorization": f"Bearer {tokens.create_service_token('orchestrator-service', on_behalf_of=user_id).token}"}


def _message(user_id: str, role: str) -> dict:
    return {"user_id": user_id, "session_id": str(uuid4()), "role": role, "content": "synthetic"}


def test_mvp_285_only_a_service_may_send_an_assistant_message(token_client, memory_service_inmem) -> None:
    """A user could otherwise take their own disclosure out of the crisis history."""
    user_id = str(uuid4())
    refused = token_client.post(f"{BASE}/session/message", json=_message(user_id, "assistant"),
                                headers=_user_headers(user_id))
    assert refused.status_code == 403, refused.text
    assert UUID(user_id) not in memory_service_inmem._tier_3_session
    sent = token_client.post(f"{BASE}/session/message", json=_message(user_id, "assistant"),
                             headers=_obo_headers(user_id))
    assert sent.status_code == 201, sent.text
    [record] = memory_service_inmem._tier_3_session[UUID(user_id)]
    assert record.metadata["role"] == "assistant"


@pytest.mark.parametrize("roles,for_a_patient", [
    (["clinician"], True), (["clinician", "admin"], True),
    (["clinician"], False), (["admin"], False), (["superadmin"], False), (["therapist"], False),
], ids=lambda v: "+".join(v) if isinstance(v, list) else ("patient" if v else "own"))
def test_mvp_285_no_user_token_may_send_an_assistant_message(
    token_client, memory_service_inmem, roster, roles, for_a_patient
) -> None:
    """Whatever its roles, and also where the caller may write to the memory."""
    caller = str(uuid4())
    subject = str(uuid4()) if for_a_patient else caller
    roster.assigned.add((caller, subject))
    headers = _user_headers(caller, *roles)
    refused = token_client.post(f"{BASE}/session/message", json=_message(subject, "assistant"), headers=headers)
    assert refused.status_code == 403, refused.text
    assert refused.json() == {"detail": "Only a service may add an assistant message"}
    assert memory_service_inmem._tier_3_session == {} and memory_service_inmem._tier_2_working == {}
    # It is the role that is refused: for themselves the same caller may write there as the user
    as_user = token_client.post(f"{BASE}/session/message", json=_message(subject, "user"), headers=headers)
    assert as_user.status_code == (403 if for_a_patient else 201), as_user.text


@pytest.mark.parametrize("roles", [["clinician"], ["clinician", "admin"]], ids="+".join)
def test_mvp_285_an_assigned_clinician_cannot_send_a_message_as_the_patient(
    token_client, memory_service_inmem, roster, roles
) -> None:
    """It would read as the patient's own words in the chat context and in the crisis history (WS-17.14)."""
    clinician, patient = str(uuid4()), str(uuid4())
    roster.assigned.add((clinician, patient))
    session_id = token_client.post(f"{BASE}/session/start", json={"user_id": patient},
                                   headers=_user_headers(patient)).json()["session_id"]
    stats = dict(memory_service_inmem._stats)
    refused = token_client.post(f"{BASE}/session/message", json={**_message(patient, "user"), "session_id": session_id},
                                headers=_user_headers(clinician, *roles))
    assert refused.status_code == 403, refused.text
    assert refused.json() == {"detail": "Only the user, or a service acting for them, may add a message"}
    assert memory_service_inmem._stats == stats
    assert memory_service_inmem._active_sessions[UUID(session_id)].messages == []
    assert not memory_service_inmem._tier_3_session.get(UUID(patient))
    assert not memory_service_inmem._tier_2_working.get(UUID(patient))


@pytest.mark.parametrize("path", ["/session/message", "/store"])
def test_mvp_285_the_user_is_recognised_in_any_form_of_their_id(token_client, memory_service_inmem, path) -> None:
    """The access check compares ids, not texts; a user is never refused as somebody else."""
    user_id = uuid4()
    body = {**_message(str(user_id), "user"), "metadata": {"role": "user"}}
    response = token_client.post(BASE + path, json=body, headers=_user_headers(str(user_id).upper()))
    assert response.status_code == 201, response.text
    [record] = memory_service_inmem._tier_3_session[user_id]
    assert record.metadata["role"] == "user"


@pytest.mark.parametrize("claimed", ["user", "assistant", "system"])
def test_mvp_285_a_note_of_a_clinician_never_claims_a_speaker(
    token_client, memory_service_inmem, roster, claimed
) -> None:
    clinician, patient = str(uuid4()), str(uuid4())
    roster.assigned.add((clinician, patient))
    response = token_client.post(
        f"{BASE}/store", json={"user_id": patient, "content": "synthetic", "metadata": {"role": claimed, "seen": 1}},
        headers=_user_headers(clinician, "clinician"))
    assert response.status_code == 201, response.text
    [record] = memory_service_inmem._tier_3_session[UUID(patient)]
    assert record.metadata == {"seen": 1, "author": "staff"}


class _FakeRedis:
    """The working memory as the write-through leaves it."""

    def __init__(self) -> None:
        self.held = {}

    async def set_working_memory(self, working_memory) -> None:
        self.held[working_memory.session_id] = working_memory

    async def get_working_memory(self, _user_id, session_id):
        return self.held.get(session_id, SimpleNamespace(items=[]))

    async def set_session_state(self, _state) -> None:
        pass


@pytest.mark.parametrize("assembler", [None, ContextAssembler], ids=["basic", "assembler"])
@pytest.mark.parametrize("tier", list(MemoryTier), ids=lambda tier: tier.value)
def test_mvp_285_no_note_of_a_clinician_is_a_turn_of_the_patient(
    token_client, memory_service_inmem, roster, tier, assembler
) -> None:
    """The refusal on /session/message cannot be passed by through /store (WS-17.14)."""
    memory_service_inmem._context_assembler = assembler and assembler()
    memory_service_inmem._redis = _FakeRedis()
    clinician, patient = str(uuid4()), str(uuid4())
    roster.assigned.add((clinician, patient))
    by_patient = _user_headers(patient)
    session = {"user_id": patient, "session_id": token_client.post(
        f"{BASE}/session/start", json={"user_id": patient}, headers=by_patient).json()["session_id"]}
    for where in (session, {"user_id": patient}):  # the working memory in Redis takes notes without a session too
        token_client.post(f"{BASE}/store", headers=_user_headers(clinician, "clinician"), json={
            **where, "tier": tier.value, "content": "synthetic staff note", "metadata": {"role": "user"}})
    said = token_client.post(f"{BASE}/session/message", headers=by_patient,
                             json={**session, "role": "user", "content": "synthetic turn"})
    assert said.status_code == 201, said.text
    context = token_client.post(f"{BASE}/context", json=session, headers=by_patient).json()["assembled_context"]
    assert "synthetic turn" in context
    assert "synthetic staff note" not in context
    for scope in (session, {"user_id": patient}):
        read = token_client.post(f"{BASE}/retrieve", headers=by_patient,
                                 json={**scope, "tiers": [each.value for each in MemoryTier]})
        for record in read.json()["records"]:
            is_note = record["content"] == "synthetic staff note"
            assert record["metadata"].get("role") == (None if is_note else "user")
            assert record["metadata"].get("author") == ("staff" if is_note else None)


def test_mvp_285_a_clinician_cannot_write_to_the_working_memory(token_client, memory_service_inmem, roster) -> None:
    clinician, patient = str(uuid4()), str(uuid4())
    roster.assigned.add((clinician, patient))
    body = {"user_id": patient, "tier": "tier_2_working", "content": "synthetic"}
    refused = token_client.post(f"{BASE}/store", json=body, headers=_user_headers(clinician, "clinician"))
    assert refused.status_code == 403, refused.text
    assert refused.json() == {
        "detail": "Only the user, or a service acting for them, may write to the working memory"}
    assert memory_service_inmem._tier_2_working == {}
    assert memory_service_inmem._stats["total_stores"] == 0
    for headers in (_user_headers(patient), _obo_headers(patient)):
        assert token_client.post(f"{BASE}/store", json=body, headers=headers).status_code == 201


def test_mvp_285_a_note_about_a_session_keeps_the_session_in_its_marks(
    token_client, memory_service_inmem, roster
) -> None:
    """It is no turn of the session, and the clinician still sees which one it is about."""
    clinician, patient, session_id = str(uuid4()), str(uuid4()), str(uuid4())
    roster.assigned.add((clinician, patient))
    forged = {"author": "patient", "about_session": "synthetic", "seen": 1}
    response = token_client.post(f"{BASE}/store", headers=_user_headers(clinician, "clinician"), json={
        "user_id": patient, "session_id": session_id, "content": "synthetic", "metadata": forged})
    assert response.status_code == 201, response.text
    [record] = memory_service_inmem._tier_3_session[UUID(patient)]
    assert record.session_id is None
    assert record.metadata == {"seen": 1, "author": "staff", "about_session": session_id}


@pytest.mark.parametrize("path", ["/session/message", "/store"])
def test_mvp_285_nobody_else_can_claim_the_marks_of_staff(token_client, memory_service_inmem, path) -> None:
    user_id = str(uuid4())
    claimed = {"author": "staff", "about_session": str(uuid4()), "seen": 1}
    for headers in (_user_headers(user_id), _obo_headers(user_id)):
        response = token_client.post(BASE + path, headers=headers,
                                     json={**_message(user_id, "user"), "metadata": claimed})
        assert response.status_code == 201, response.text
    for record in memory_service_inmem._tier_3_session[UUID(user_id)]:
        assert record.session_id is not None
        assert record.metadata["seen"] == 1
        assert "author" not in record.metadata and "about_session" not in record.metadata


def test_mvp_285_the_user_and_a_service_acting_for_them_keep_the_role_user(token_client, memory_service_inmem) -> None:
    user_id = str(uuid4())
    for headers in (_user_headers(user_id), _obo_headers(user_id)):
        response = token_client.post(
            f"{BASE}/store", json={"user_id": user_id, "content": "synthetic", "metadata": {"role": "user", "seen": 1}},
            headers=headers)
        assert response.status_code == 201, response.text
    records = memory_service_inmem._tier_3_session[UUID(user_id)]
    assert [record.metadata for record in records] == [{"seen": 1, "role": "user"}] * 2


def test_mvp_285_an_assigned_clinician_cannot_claim_the_assistant_role_in_the_metadata(
    token_client, memory_service_inmem, roster
) -> None:
    clinician, patient = str(uuid4()), str(uuid4())
    roster.assigned.add((clinician, patient))
    claimed = {"metadata": {"role": "assistant"}}
    for path, body, headers, status in (
            ("/session/message", _message(patient, "user"), _user_headers(patient), 201),
            ("/session/message", _message(patient, "user"), _user_headers(clinician, "clinician"), 403),
            ("/store", {"user_id": patient, "content": "synthetic"}, _user_headers(clinician, "clinician"), 201)):
        response = token_client.post(BASE + path, json={**body, **claimed}, headers=headers)
        assert response.status_code == status, response.text
    records = memory_service_inmem._tier_3_session[UUID(patient)]
    assert [record.metadata.get("role") for record in records] == ["user", None]


def test_mvp_285_nobody_may_send_a_system_message(token_client, memory_service_inmem) -> None:
    user_id = str(uuid4())
    for headers in (_user_headers(user_id), _user_headers(user_id, "admin"), _obo_headers(user_id)):
        response = token_client.post(f"{BASE}/session/message", json=_message(user_id, "system"), headers=headers)
        assert response.status_code == 422, response.text
    assert memory_service_inmem._tier_3_session == {}


def test_mvp_285_a_user_and_a_service_may_send_a_user_message(token_client) -> None:
    user_id = str(uuid4())
    for headers in (_user_headers(user_id), _obo_headers(user_id)):
        response = token_client.post(f"{BASE}/session/message", json=_message(user_id, "user"), headers=headers)
        assert response.status_code == 201, response.text


# --- who may reach whose memory ------------------------------------------------------------------


class _Roster:
    """Stands in for the access checker's tables: the assignments, or a database that is down."""

    def __init__(self) -> None:
        self.assigned: set[tuple[str, str]] = set()
        self.down = False

    async def is_assigned(self, clinician_id: str, subject_user_id: str) -> bool:
        if self.down:
            raise ConnectionError("synthetic: the database is down")
        return (clinician_id, subject_user_id) in self.assigned

    async def acknowledged_recent_episode(self, *_args, **_kwargs) -> bool:
        return False


@pytest.fixture
def roster(monkeypatch) -> _Roster:
    roster = _Roster()
    monkeypatch.setattr(mw, "PostgresSubjectAccessChecker", lambda: roster)
    return roster


def test_supports_mvp_120_unassigned_clinician_is_denied(memory_api, monkeypatch) -> None:
    async def _deny(principal, subject) -> bool:
        return False

    monkeypatch.setattr(memory_api_module, "can_access_subject", _deny, raising=False)
    client = memory_api(str(uuid4()), roles=["clinician"])
    assert client.post("/api/v1/memory/context", json={"user_id": str(uuid4())}).status_code == 403


def _seen_by_the_service(service: MemoryService, monkeypatch, *methods: str) -> list[str | None]:
    """The row level security user of each call that reaches one of ``methods``."""
    seen: list[str | None] = []
    for method in methods:
        real = getattr(service, method)

        async def _spy(*args, _real=real, **kwargs):
            seen.append(get_current_user_id())
            return await _real(*args, **kwargs)

        monkeypatch.setattr(service, method, _spy)
    return seen


def test_mvp_120_the_service_runs_as_the_patient_for_an_assigned_clinician(
    token_client, memory_service_inmem, roster, monkeypatch
) -> None:
    clinician, patient = str(uuid4()), str(uuid4())
    roster.assigned.add((clinician, patient))
    seen = _seen_by_the_service(memory_service_inmem, monkeypatch, "assemble_context", "get_user_profile")
    headers = _user_headers(clinician, "clinician")
    assert token_client.post(f"{BASE}/context", json={"user_id": patient}, headers=headers).status_code == 200
    assert token_client.get(f"{BASE}/profile/{patient}", headers=headers).status_code == 200
    # The next request for their own memory runs as themselves again
    assert token_client.post(f"{BASE}/context", json={"user_id": clinician}, headers=headers).status_code == 200
    assert seen == [patient, patient, clinician]


def test_mvp_120_a_refusal_leaves_the_row_level_security_user_alone(token_client, roster, monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(memory_api_module, "set_subject_context", calls.append, raising=False)
    for role in ("clinician", "admin"):
        response = token_client.post(f"{BASE}/context", json={"user_id": str(uuid4())},
                                     headers=_user_headers(str(uuid4()), role))
        assert response.status_code == 403, response.text
    response = token_client.delete(f"{BASE}/user/{uuid4()}", headers=_user_headers(str(uuid4()), "clinician"))
    assert response.status_code == 403
    assert calls == []


def test_mvp_120_a_failed_access_check_lets_nobody_in(token_client, roster) -> None:
    """The error is raised, so the runtime answers 500; a role is never the fallback."""
    roster.down = True
    token_client.app.state.memory_service = service = MagicMock(spec=MemoryService)
    with pytest.raises(ConnectionError):
        token_client.post(f"{BASE}/context", json={"user_id": str(uuid4())},
                          headers=_user_headers(str(uuid4()), "clinician", "admin"))
    assert service.mock_calls == []


def test_mvp_120_users_reach_their_own_memory_while_the_roster_is_down(token_client, roster) -> None:
    roster.down = True
    user_id = str(uuid4())
    for headers in (_user_headers(user_id), _user_headers(user_id, "clinician"), _obo_headers(user_id)):
        assert token_client.post(f"{BASE}/context", json={"user_id": user_id}, headers=headers).status_code == 200


def test_mvp_120_a_service_acting_for_a_clinician_reaches_no_patient(token_client, roster) -> None:
    clinician, patient = str(uuid4()), str(uuid4())
    roster.assigned.add((clinician, patient))
    response = token_client.post(f"{BASE}/context", json={"user_id": patient}, headers=_obo_headers(clinician))
    assert response.status_code == 403, response.text


# --- who may delete it ---------------------------------------------------------------------------


@pytest.mark.parametrize("roles,status", [(["clinician"], 403), (["superadmin"], 403), (["therapist"], 403),
                                          (["user"], 403), (["admin"], 204)], ids=lambda v: str(v))
def test_mvp_120_an_assignment_never_allows_a_deletion(
    token_client, memory_service_inmem, roster, monkeypatch, roles, status
) -> None:
    actor, patient = str(uuid4()), str(uuid4())
    roster.assigned.add((actor, patient))
    seen = _seen_by_the_service(memory_service_inmem, monkeypatch, "delete_user_data")
    response = token_client.delete(f"{BASE}/user/{patient}", headers=_user_headers(actor, *roles))
    assert response.status_code == status, response.text
    assert seen == ([patient] if status == 204 else [])


def test_mvp_344_an_admin_without_mfa_deletes_nobody_elses_memory(
    token_client, memory_service_inmem, roster, monkeypatch
) -> None:
    admin, patient = str(uuid4()), str(uuid4())
    seen = _seen_by_the_service(memory_service_inmem, monkeypatch, "delete_user_data")
    headers = _user_headers(admin, "admin", mfa=False)
    refused = token_client.delete(f"{BASE}/user/{patient}", headers=headers)
    assert (refused.status_code, refused.json()) == (403, {"detail": "Cannot access another user's memory"})
    assert seen == []
    # Their own memory needs no second factor
    assert token_client.delete(f"{BASE}/user/{admin}", headers=headers).status_code == 204
    assert seen == [admin]


def test_mvp_344_an_assigned_clinician_without_mfa_reaches_no_patient(
    token_client, memory_service_inmem, roster, monkeypatch
) -> None:
    clinician, patient = str(uuid4()), str(uuid4())
    roster.assigned.add((clinician, patient))
    seen = _seen_by_the_service(memory_service_inmem, monkeypatch, "assemble_context")
    for mfa, status in ((False, 403), (True, 200)):
        response = token_client.post(f"{BASE}/context", json={"user_id": patient},
                                     headers=_user_headers(clinician, "clinician", mfa=mfa))
        assert response.status_code == status, response.text
    assert seen == [patient]


def test_mvp_120_users_delete_their_own_memory_without_the_roster(token_client, roster) -> None:
    roster.down = True
    user_id = str(uuid4())
    assert token_client.delete(f"{BASE}/user/{user_id}", headers=_user_headers(user_id)).status_code == 204


# --- hand-off from WS-17.6: the profile's session limit is bounded --------------------------------


@pytest.mark.parametrize("limit,status", [(-1, 422), (0, 422), (1, 200), (50, 200), (51, 422)])
def test_ws_17_12_the_session_limit_of_a_profile_is_bounded(memory_api, limit, status) -> None:
    user_id = str(uuid4())
    response = memory_api(user_id).get(f"{BASE}/profile/{user_id}", params={"session_limit": limit})
    assert response.status_code == status, response.text
