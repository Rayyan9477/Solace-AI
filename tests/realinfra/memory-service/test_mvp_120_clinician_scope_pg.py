"""MVP-120/MVP-141 on the migrated schema: a clinician reaches only their own patients (WS-17.12).

The requests carry real tokens, and the service reads and writes as ``solace_app``, which row level security
binds: it is the first path on which it runs as somebody other than the caller.
"""
from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import jwt
import pytest
import pytest_asyncio
from fastapi import FastAPI

from services.memory_service.src import main as memory_main
from services.memory_service.src.api import router
from solace_clinical.lexicon import load_lexicon
from solace_common.request_context import acting_as_user, get_current_user_id
from solace_security import middleware as mw
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
SECRET = "test-secret-key-32-bytes-long!!!"
BASE = "/api/v1/memory"
Call = Callable[..., Awaitable[httpx.Response]]


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    load_lexicon()


@pytest.fixture
def service(cpm_default, phi_codec):
    runtime = SimpleNamespace(pg_pool=object(), redis=None, phi_codec=phi_codec, event_plane=None)
    service = memory_main.build_memory_service(runtime, memory_main.SETTINGS)
    service._stores_not_started = ()  # this service has no Redis, and nothing here is about it
    return service


@pytest_asyncio.fixture(loop_scope="session")
async def call(service, monkeypatch) -> AsyncIterator[Call]:
    """``await call(user_id, role, verb, path, json=None)``: a request with that user's own access token.

    A clinician or an admin signed in with a second factor (D-08), which ``create_access_token`` cannot say."""
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    app = FastAPI()
    app.include_router(router, prefix=BASE)
    app.state.memory_service = service
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://memory") as http:
        async def _call(user_id: UUID, role: str, verb: str, path: str, json: dict | None = None) -> httpx.Response:
            claims = jwt.decode(manager.create_access_token(str(user_id), roles=[role]),
                                options={"verify_signature": False})
            token = jwt.encode({**claims, "mfa": role != "user"}, SECRET, algorithm="HS256")
            return await http.request(verb, BASE + path, json=json, headers={"Authorization": f"Bearer {token}"})

        yield _call


async def _assign(superuser_conn, clinician: UUID, patient: UUID) -> None:
    """The row goes again with its users (ON DELETE CASCADE)."""
    await superuser_conn.execute(
        "INSERT INTO clinician_patient_assignments (id, clinician_id, patient_id, assigned_at) "
        "VALUES ($1, $2, $3, $4)", uuid4(), clinician, patient, datetime.now(UTC))


async def _owners(superuser_conn, *users: UUID) -> list[UUID]:
    rows = await superuser_conn.fetch(
        "SELECT user_id FROM memory_records WHERE user_id = ANY($1::uuid[])", list(users))
    return [row["user_id"] for row in rows]


async def _write_as(service, user_id: UUID, session_id: UUID, text: str) -> None:
    with acting_as_user(user_id):
        await service.add_message(user_id=user_id, session_id=session_id, role="user", content=text,
                                  emotion_detected=None, importance_override=None, metadata={})
    service._forget_user(user_id)  # what follows has to come from Postgres


async def test_mvp_120_an_assigned_clinician_stores_and_reads_the_patients_memory(
        service, call, seed_users, superuser_conn) -> None:
    clinician, patient = await seed_users(2)
    await _assign(superuser_conn, clinician, patient)
    session_id = uuid4()
    await _write_as(service, patient, session_id, "synthetic turn of the patient")
    stored = await call(clinician, "clinician", "POST", "/store",
                        {"user_id": str(patient), "session_id": str(session_id), "content": "synthetic note"})
    assert stored.status_code == 201, stored.text
    assert await _owners(superuser_conn, clinician, patient) == [patient, patient]
    service._forget_user(patient)
    read = await call(clinician, "clinician", "POST", "/retrieve",
                      {"user_id": str(patient), "tiers": ["tier_3_session"]})
    assert read.status_code == 200, read.text
    assert {r["content"] for r in read.json()["records"]} == {"synthetic turn of the patient", "synthetic note"}
    context = await call(clinician, "clinician", "POST", "/context",
                         {"user_id": str(patient), "session_id": str(session_id)})
    assert context.status_code == 200, context.text
    assert "synthetic turn of the patient" in context.json()["assembled_context"]
    # Their next request, for themselves, does not run as the patient
    own = await call(clinician, "clinician", "POST", "/retrieve",
                     {"user_id": str(clinician), "tiers": ["tier_3_session"]})
    assert (own.status_code, own.json()["records"]) == (200, [])


async def test_mvp_285_an_assigned_clinician_never_writes_as_the_patient(
        service, call, seed_users, superuser_conn) -> None:
    """Neither as a message nor by the role of a note (WS-17.14)."""
    clinician, patient = await seed_users(2)
    await _assign(superuser_conn, clinician, patient)
    message = {"user_id": str(patient), "session_id": str(uuid4()), "role": "user", "content": "synthetic message"}
    assert (await call(clinician, "clinician", "POST", "/session/message", message)).status_code == 403
    assert await _owners(superuser_conn, clinician, patient) == []
    note = {"user_id": str(patient), "content": "synthetic note", "metadata": {"role": "user", "seen": 1}}
    for caller, role in ((clinician, "clinician"), (patient, "user")):
        stored = await call(caller, role, "POST", "/store", note)
        assert stored.status_code == 201, stored.text
    service._forget_user(patient)  # what follows has to come from Postgres
    read = await call(patient, "user", "POST", "/retrieve", {"user_id": str(patient), "tiers": ["tier_3_session"]})
    kept = sorted((record["metadata"] for record in read.json()["records"]), key=lambda kept: "role" in kept)
    assert kept == [{"seen": 1, "author": "staff"}, {"seen": 1, "role": "user"}]
    assert (await call(patient, "user", "POST", "/session/message", message)).status_code == 201
    session = {"user_id": str(patient), "session_id": message["session_id"]}
    about = await call(clinician, "clinician", "POST", "/store", {**session, "content": "synthetic staff remark"})
    assert about.status_code == 201, about.text
    service._forget_user(patient)
    context = (await call(patient, "user", "POST", "/context", session)).json()["assembled_context"]
    assert "synthetic message" in context
    assert "synthetic staff remark" not in context


async def test_mvp_120_an_unassigned_clinician_and_an_admin_are_refused(
        service, call, seed_users, superuser_conn, monkeypatch) -> None:
    clinician, other_patient, patient, admin = await seed_users(4)
    await _assign(superuser_conn, clinician, other_patient)
    await _assign(superuser_conn, admin, patient)  # an assignment is not enough without the clinician's role
    await _write_as(service, patient, uuid4(), "synthetic turn of the patient")
    runs_as: list[str | None] = []

    async def _recorded(principal, subject) -> bool:
        allowed = await mw.can_access_subject(principal, subject)
        runs_as.append(get_current_user_id())
        return allowed

    monkeypatch.setattr("services.memory_service.src.api.can_access_subject", _recorded)
    for caller, role in ((clinician, "clinician"), (admin, "admin")):
        for verb, path, body in (
                ("POST", "/store", {"user_id": str(patient), "content": "synthetic note"}),
                ("POST", "/retrieve", {"user_id": str(patient)}),
                ("POST", "/context", {"user_id": str(patient)}),
                ("GET", f"/profile/{patient}", None)):
            refused = await call(caller, role, verb, path, body)
            assert refused.status_code == 403, f"{role} {path}: {refused.text}"
            assert "synthetic turn" not in refused.text
    assert runs_as == [str(clinician)] * 4 + [str(admin)] * 4
    assert await _owners(superuser_conn, clinician, patient, admin) == [patient]


async def test_mvp_120_a_removed_assignment_ends_the_access_at_once(
        service, call, seed_users, superuser_conn) -> None:
    clinician, patient = await seed_users(2)
    await _assign(superuser_conn, clinician, patient)
    path = f"/profile/{patient}"
    assert (await call(clinician, "clinician", "GET", path)).status_code == 200
    await superuser_conn.execute("DELETE FROM clinician_patient_assignments WHERE clinician_id = $1", clinician)
    assert (await call(clinician, "clinician", "GET", path)).status_code == 403


async def test_mvp_120_an_admin_deletes_a_users_memory_and_an_assigned_clinician_does_not(
        service, call, seed_users, superuser_conn) -> None:
    clinician, patient, admin = await seed_users(3)
    await _assign(superuser_conn, clinician, patient)
    await _write_as(service, patient, uuid4(), "synthetic turn of the patient")
    path = f"/user/{patient}"
    assert (await call(clinician, "clinician", "DELETE", path)).status_code == 403
    assert await _owners(superuser_conn, patient) == [patient]
    deleted = await call(admin, "admin", "DELETE", path)
    assert deleted.status_code == 204, deleted.text
    assert await _owners(superuser_conn, patient) == []
