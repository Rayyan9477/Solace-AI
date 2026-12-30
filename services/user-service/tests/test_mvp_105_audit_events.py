"""MVP-105 / MVP-100 (with IF-14): privileged account actions, consent changes, deletion and PHI reads are audited without PHI."""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import io
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import UUID, uuid4

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fixtures import (
    InMemoryAccountTokenRepository,
    InMemoryConsentRepository,
    InMemoryErasureRequestRepository,
    InMemoryUserPreferencesRepository,
    InMemoryUserRepository,
)
from identity_testkit import SECRET, bearer, build_identity_app, client_for, login, seed_user
from runtime_fakes import fake_runtime
from structlog.testing import capture_logs

import src.main as main
from scripts import provision_clinician as cli
from solace_infrastructure.database import ConnectionPoolManager
from solace_infrastructure.runtime import create_service_app
from solace_infrastructure.runtime.bootstrap import ServiceRuntime, stop_service_runtime
from solace_security import audit_runtime
from solace_security import middleware as mw
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.audit_runtime import ALLOWED_DETAIL_KEYS, sanitize_details
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager, TokenType
from solace_security.middleware import AuthenticatedUser
from solace_security.middleware import get_current_user as shared_user
from solace_security.rate_limit import RateLimitMiddleware
from solace_security.service_auth import ServiceAuthSettings, ServiceTokenManager
from src.api import router as api_router
from src.api_deps import get_current_user, get_session_revoker
from src.domain.entities import User
from src.domain.service import UserService
from src.domain.value_objects import AccountStatus, UserRole
from src.infrastructure.password_service import PasswordConfig, PasswordService
from src.internal_api import internal_router

REQUIRED = ("--email", "clin-a@test.invalid", "--display-name", "Dr Audit", "--phone", "+15555550150")
AUDIT_KEY = "synthetic-audit-key-for-tests-only-0123456789"
CONSENT = "/api/v1/users/me/consent"


@pytest.fixture(autouse=True)
def _own_event_loop_policy(request):
    """``asyncio.run`` (here and in the CLI) leaves the policy without a loop; other suites' tests still need theirs."""
    if asyncio.iscoroutinefunction(request.function):  # pytest-asyncio puts the loop of these back itself
        yield
        return
    policy = asyncio.get_event_loop_policy()
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())
    yield
    asyncio.set_event_loop_policy(policy)


@pytest.fixture(autouse=True)
def _no_audit_configuration(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # the audit settings read a .env from the working directory
    monkeypatch.delenv("AUDIT_HMAC_KEY", raising=False)
    monkeypatch.delenv("AUDIT_HMAC_RETIRED_KEYS_JSON", raising=False)
    audit_runtime.reset_audit_runtime()
    yield
    audit_runtime.reset_audit_runtime()


@pytest.fixture
def audits(monkeypatch):
    calls: list = []

    async def _audit(event_type, **kwargs) -> None:
        calls.append((event_type, kwargs))

    monkeypatch.setattr("solace_security.audit_runtime.audit", _audit)
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "https://app.example.test")
    return calls


class _Plane:
    async def publish(self, event, *, conn=None):
        return event.metadata.event_id


class _Revoker:
    """Records who was signed out and how many audit rows there were by then."""

    def __init__(self, audits=(), error: Exception | None = None) -> None:
        self.calls, self.audits, self.error = [], audits, error

    async def revoke_all(self, user_id, *, reason, caller=None) -> int:
        self.calls.append((user_id, len(self.audits)))
        if self.error is not None:
            raise self.error
        return 1


def _svc(**kwargs):
    kwargs = {"erasure_request_repository": InMemoryErasureRequestRepository(), "event_plane": _Plane(), **kwargs}
    return UserService(user_repository=InMemoryUserRepository(), preferences_repository=InMemoryUserPreferencesRepository(),
                       consent_repository=InMemoryConsentRepository(), account_token_repository=InMemoryAccountTokenRepository(),
                       password_service=PasswordService(PasswordConfig()), **kwargs)


def _clean(calls):
    for _, kw in calls:
        details = kw.get("details") or {}
        assert set(details) <= ALLOWED_DETAIL_KEYS
        assert sanitize_details(details) == details  # nothing is dropped or redacted on the way to the row
        assert "@" not in repr(kw) and "Dr Audit" not in repr(kw) and "5555550" not in repr(kw)


def _run_cli(svc, *argv, audits=None) -> tuple[int, list[str], list[str]]:
    async def factory():
        async def _close() -> None:
            if audits is not None:
                audits.append(("closed", {}))
        return svc, _close

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main([*REQUIRED, *argv], service_factory=factory)
    return rc, out.getvalue().splitlines(), err.getvalue().splitlines()


def _patient(svc) -> UUID:
    return asyncio.run(svc.create_user(email="pa@test.invalid", password_hash="h", display_name="Pa")).user.user_id


# --- The operator command ---


def test_mvp_105_cli_provisioning_and_assignment_are_audited(audits) -> None:
    svc = _svc()
    patient = _patient(svc)
    rc, out, _ = _run_cli(svc, "--on-call", "--assign", str(patient), audits=audits)
    assert rc == 0 and len(out) == 2
    clinician = out[0].split("=", 1)[1]
    assert audits.pop() == ("closed", {})  # both rows are written before the pool closes
    assert [t for t, _ in audits] == [AuditEventType.ADMIN_CLINICIAN_PROVISIONED, AuditEventType.ADMIN_ASSIGNMENT_CHANGED]
    provisioned, assigned = audits[0][1], audits[1][1]
    for row in (provisioned, assigned):
        assert (row["actor_type"], row["actor_id"], row["outcome"]) == (
            "system", "provision_clinician_cli", AuditOutcome.SUCCESS)
    assert provisioned["subject_user_id"] == clinician
    assert provisioned["details"] == {"role": "clinician", "on_call": True, "backup": False}
    assert (assigned["subject_user_id"], assigned["resource_id"]) == (str(patient), clinician)
    assert assigned["details"] == {"role": "clinician"}
    _clean(audits)


@pytest.mark.parametrize(("argv", "details"), [
    (("--role", "ADMIN"), {"role": "admin", "on_call": False, "backup": False}),
    (("--on-call", "--backup"), {"role": "clinician", "on_call": True, "backup": True}),
])
def test_mvp_105_cli_audits_the_role_and_the_flags_it_gave(audits, argv, details) -> None:
    assert _run_cli(_svc(), *argv)[0] == 0
    [(event_type, row)] = audits
    assert event_type == AuditEventType.ADMIN_CLINICIAN_PROVISIONED and row["details"] == details


def test_mvp_105_cli_audits_only_what_was_done(audits, monkeypatch) -> None:
    svc = _svc()
    patient = _patient(svc)

    async def broken(*args, **kwargs):
        raise RuntimeError("store down")

    with monkeypatch.context() as patch:
        patch.setattr(svc._user_repo, "save_with_preferences", broken)
        assert _run_cli(svc)[0] == 1
    assert audits == []
    monkeypatch.setattr(svc._user_repo, "assign_patient_to_clinician", broken)
    rc, out, _ = _run_cli(svc, "--assign", str(patient))
    assert rc == 1 and len(out) == 2
    # The assignment is in doubt, which its row says (WS-13.F6): never that it was done.
    assert [(t, row["outcome"]) for t, row in audits] == [
        (AuditEventType.ADMIN_CLINICIAN_PROVISIONED, AuditOutcome.SUCCESS),
        (AuditEventType.ADMIN_ASSIGNMENT_CHANGED, AuditOutcome.ERROR)]
    assert _run_cli(svc)[0] == 3  # the address is taken now
    assert len(audits) == 2


@pytest.mark.parametrize("interrupted", [AuditEventType.ADMIN_CLINICIAN_PROVISIONED,
                                         AuditEventType.ADMIN_ASSIGNMENT_CHANGED])
def test_mvp_105_ctrl_c_during_an_audit_write_loses_neither_the_row_nor_the_link(monkeypatch, audits, interrupted) -> None:
    async def _audit(event_type, **kwargs) -> None:
        if event_type == interrupted:
            main_task.cancel()  # what the first Ctrl-C does to the running command
            await asyncio.sleep(0.05)
        audits.append((event_type, kwargs))

    svc = _svc()
    patient, original = _patient(svc), cli.provision

    async def provision(*args, **kwargs):
        nonlocal main_task
        main_task = asyncio.current_task()
        return await original(*args, **kwargs)

    main_task = None
    monkeypatch.setattr(cli, "provision", provision)
    monkeypatch.setattr("solace_security.audit_runtime.audit", _audit)
    rc, out, err = _run_cli(svc, "--assign", str(patient), audits=audits)
    assert [line.split("=")[0] for line in out] == ["user_id", "set_password_url"]
    clinician = UUID(out[0].removeprefix("user_id="))
    assigned = asyncio.run(svc._user_repo.is_patient_assigned_to_clinician(clinician, patient))
    if interrupted == AuditEventType.ADMIN_CLINICIAN_PROVISIONED:
        assert (rc, assigned) == (1, False) and "not assigned" in err[-1]
        assert [t for t, _ in audits] == [interrupted, "closed"]
    else:
        assert (rc, assigned) == (0, True)
        assert [t for t, _ in audits] == [AuditEventType.ADMIN_CLINICIAN_PROVISIONED, interrupted, "closed"]


def _strict_shell(monkeypatch, audit_key: str | None) -> None:
    """Everything a strict run needs, except perhaps the audit key."""
    for name, value in {
        "ENVIRONMENT": "production", "USER_SERVICE_ENV": "production", "POSTGRES_USER": "solace_app",
        "POSTGRES_PASSWORD": "Synthetic-Pg-Passw0rd-9f3b7c1d", "POSTGRES_SSL_MODE": "verify-full",
        "USER_SERVICE_FRONTEND_URL": "https://app.example.test", "AUDIT_HMAC_KEY": audit_key,
    }.items():
        monkeypatch.delenv(name, raising=False)
        if value is not None:
            monkeypatch.setenv(name, value)


def _factory_pool(monkeypatch) -> list[str]:
    events: list[str] = []

    async def get_pool(name="default", *args, **kwargs):
        events.append("pool")
        return SimpleNamespace(name=name)

    async def close_all_pools(*args, **kwargs):
        events.append("closed")

    monkeypatch.setattr(ConnectionPoolManager, "get_pool", get_pool)
    monkeypatch.setattr(ConnectionPoolManager, "close_all_pools", close_all_pools)
    return events


def _run_default_factory() -> tuple[int, str, list[str]]:
    """The real factory, up to the first use of the service it built."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(list(REQUIRED))
    return rc, out.getvalue(), err.getvalue().splitlines()


@pytest.mark.parametrize("key", [None, " ", "dev-only-insecure-audit-chain-hmac-key", "short-synthetic-key"],
                         ids=["missing", "blank", "dev", "short"])
def test_mvp_105_a_strict_cli_without_a_safe_audit_key_stops_before_the_database(monkeypatch, key) -> None:
    _strict_shell(monkeypatch, key)
    events = _factory_pool(monkeypatch)
    rc, out, err = _run_default_factory()
    assert (rc, out, events) == (1, "", [])
    assert "AUDIT_HMAC_KEY" in err[-1] and (key is None or key == " " or key not in "".join(err))


def test_mvp_105_a_strict_cli_with_an_audit_key_that_is_too_short_writes_nothing(monkeypatch) -> None:
    """The audit runtime refuses the key too, should the guards before it let it pass."""
    _strict_shell(monkeypatch, "short-synthetic-key")
    monkeypatch.setattr(cli.ProductionGuards, "assert_startup", classmethod(lambda cls, *args, **kwargs: None))
    events = _factory_pool(monkeypatch)
    used = []
    monkeypatch.setattr(cli, "provision", lambda *args, **kwargs: used.append(args))
    rc, out, err = _run_default_factory()
    assert (rc, out, used) == (1, "", [])
    assert events == ["pool", "closed"]
    assert err[-1] == "provision_clinician: AUDIT_HMAC_KEY must have at least 32 bytes"


@pytest.mark.parametrize(("strict", "key"), [(True, AUDIT_KEY), (False, AUDIT_KEY), (False, None)])
def test_mvp_105_the_cli_writes_its_audit_rows_as_user_service(monkeypatch, strict, key) -> None:
    if strict:
        _strict_shell(monkeypatch, key)
        monkeypatch.setenv("ENVIRONMENT", "test")  # strict through the service's own variable only
        monkeypatch.setattr(cli.ProductionGuards, "assert_startup", classmethod(lambda cls, *args, **kwargs: None))
    elif key is not None:
        monkeypatch.setenv("AUDIT_HMAC_KEY", key)
    _factory_pool(monkeypatch)

    with capture_logs() as logs:
        asyncio.run(cli.default_service_factory())
    warnings = [line for line in logs if line["event"] == "provision_audit_not_configured"]
    runtime = audit_runtime._runtime
    if key is None:  # a developer's shell: the account can be created, and the log says that no row is written
        assert runtime is None and len(warnings) == 1
        assert warnings[0]["log_level"] == "warning" and "AUDIT_HMAC_KEY" in warnings[0]["reason"]
    else:
        assert warnings == []
        assert (runtime.writer.service_name, runtime.pool.name, runtime.strict) == ("user-service", "default", strict)


# --- The admin routes ---


@pytest.fixture
def world(monkeypatch, audits):
    """The profile, admin and internal routes with real tokens for both token checks, and no override."""
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    app, state = build_identity_app()
    app.include_router(api_router, prefix="/api/v1")
    app.include_router(internal_router, prefix="/api/v1/internal")
    return SimpleNamespace(app=app, state=state, users=state.user_repository, client=client_for(app), audits=audits)


def _token(roles: list[str], sub: str) -> dict[str, str]:
    now = int(time.time())
    return bearer(jwt.encode({"sub": sub, "type": "access", "jti": str(uuid4()), "iat": now, "exp": now + 600,
                              "iss": "solace-ai", "aud": "solace-ai-api", "roles": roles, "mfa": True,
                              "amr": ["pwd", "otp"]}, SECRET, algorithm="HS256"))


def _service_token(service: str) -> dict[str, str]:
    manager = ServiceTokenManager(AuthSettings(secret_key=SECRET), ServiceAuthSettings(service_name=service))
    return bearer(manager.create_service_token(service).token)


async def _clinician(users) -> User:
    return await users.save(User(email=f"clin-{uuid4().hex[:6]}@test.invalid", password_hash="x", display_name="Dr Audit",
                                 role=UserRole.CLINICIAN, status=AccountStatus.ACTIVE, email_verified=True))


@pytest.mark.parametrize(("path", "body", "details"), [
    ("/admin/clinicians/{id}/on-call", {"on_call": True, "backup": True}, {"on_call": True, "backup": True}),
    ("/admin/clinicians/{id}/on-call", {"on_call": False, "backup": True}, {"on_call": False, "backup": False}),
    ("/users/{id}/on-call", {"is_on_call": True}, {"on_call": True, "backup": False}),
])
async def test_mvp_105_every_on_call_change_is_audited(world, path, body, details) -> None:
    admin, clinician = str(uuid4()), await _clinician(world.users)
    url = "/api/v1" + path.format(id=clinician.user_id)
    assert (await world.client.put(url, json=body, headers=_token(["admin"], admin))).status_code == 204
    [(event_type, row)] = world.audits
    assert event_type == AuditEventType.ADMIN_ONCALL_CHANGED and row["details"] == details
    assert (row["actor_type"], row["actor_id"], row["subject_user_id"], row["outcome"]) == (
        "user", admin, str(clinician.user_id), AuditOutcome.SUCCESS)
    assert row["action"] == "PUT /api/v1" + path.format(id="{user_id}")
    _clean(world.audits)


async def test_mvp_105_an_assignment_is_audited_with_both_people(world) -> None:
    admin, clinician, patient = str(uuid4()), await _clinician(world.users), await seed_user(world.state)
    pair = {"clinician_id": str(clinician.user_id), "user_id": str(patient.user_id)}
    created = await world.client.post("/api/v1/admin/assignments", json=pair, headers=_token(["admin"], admin))
    assert created.status_code == 201
    [(event_type, row)] = world.audits
    assert event_type == AuditEventType.ADMIN_ASSIGNMENT_CHANGED and row["details"] == {"role": "clinician"}
    assert (row["actor_type"], row["actor_id"], row["subject_user_id"], row["resource_id"]) == (
        "user", admin, str(patient.user_id), str(clinician.user_id))
    assert row["action"] == "POST /api/v1/admin/assignments"
    _clean(world.audits)


async def test_mvp_105_a_refused_change_is_not_audited_as_one(world) -> None:
    """A 403 leaves a DENIED row (WS-13.F5), a target that is no clinician none."""
    clinician, patient = await _clinician(world.users), await seed_user(world.state)
    on_call = {"on_call": True, "backup": False}
    for roles, target in ((["user"], clinician), (["admin"], patient)):
        headers = _token(roles, str(uuid4()))
        assert (await world.client.put(f"/api/v1/admin/clinicians/{target.user_id}/on-call", json=on_call,
                                       headers=headers)).status_code in (400, 403)
        assert (await world.client.put(f"/api/v1/users/{target.user_id}/on-call", json={"is_on_call": True},
                                       headers=headers)).status_code in (400, 403)
        assert (await world.client.post("/api/v1/admin/assignments", headers=headers, json={
            "clinician_id": str(target.user_id), "user_id": str(uuid4())})).status_code in (403, 404)
    assert [(event_type, row["outcome"], row["subject_user_id"]) for event_type, row in world.audits] == [
        (AuditEventType.PHI_WRITE, AuditOutcome.DENIED, None)] * 3


# --- Consent ---


def _consent_client(svc, uid, revoker) -> TestClient:
    app = FastAPI()
    app.include_router(api_router, prefix="/api/v1")
    app.state.service = SimpleNamespace(user_service=svc)
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(user_id=uid, role="user", session_id=uuid4())
    app.dependency_overrides[get_session_revoker] = lambda: revoker
    app.dependency_overrides[shared_user] = lambda: AuthenticatedUser(user_id=str(uid), token_type=TokenType.ACCESS,
                                                                       roles=["user"])
    return TestClient(app)


def test_mvp_100_consent_change_and_profile_read_are_audited(audits) -> None:
    svc = _svc()
    uid = _patient(svc)
    client = _consent_client(svc, uid, _Revoker())
    client.post(CONSENT, json={"consent_type": "privacy_policy", "granted": True, "version": "1.0"})
    client.get(CONSENT)
    consent = [kw for t, kw in audits if t == AuditEventType.CONSENT_CHANGED]
    assert consent and consent[0]["details"] == {"consent_type": "privacy_policy", "granted": True,
                                                 "consent_version": "1.0"}
    assert (consent[0]["actor_type"], consent[0]["actor_id"], consent[0]["subject_user_id"]) == (
        "user", str(uid), str(uid))
    [record] = asyncio.run(svc.get_consent_records(uid))
    assert consent[0]["resource_id"] == str(record.consent_id)
    reads = [kw for t, kw in audits if t == AuditEventType.PHI_READ]
    assert reads and reads[0]["resource_type"] == "consent_record" and reads[0]["subject_user_id"] == str(uid)
    _clean(audits)


def test_mvp_100_a_revocation_is_audited_before_and_even_when_the_sessions_cannot_be_ended(audits) -> None:
    svc = _svc()
    uid = _patient(svc)
    revoker = _Revoker(audits, ConnectionError("down"))
    response = _consent_client(svc, uid, revoker).post(CONSENT, json={"consent_type": "privacy_policy", "granted": False})
    assert response.status_code == 503 and revoker.calls == [(uid, 1)]
    [(event_type, row)] = audits
    assert event_type == AuditEventType.CONSENT_CHANGED and row["details"]["granted"] is False


def test_mvp_100_a_refused_consent_is_not_audited_as_a_change(audits) -> None:
    svc = _svc()
    client = _consent_client(svc, _patient(svc), _Revoker())
    for body in ({"consent_type": "privacy_policy", "granted": True, "version": "0.9"},
                 {"consent_type": "nonsense", "granted": True}):
        assert client.post(CONSENT, json=body).status_code == 400
    assert audits == []


def test_mvp_100_a_stuck_audit_does_not_keep_the_sessions_of_a_revocation_alive(monkeypatch, audits) -> None:
    async def _stuck(event_type, **kwargs) -> None:
        await asyncio.sleep(30)

    monkeypatch.setattr("solace_security.audit_runtime.audit", _stuck)
    svc = _svc()
    uid, ended = _patient(svc), []

    class _Clock(_Revoker):
        async def revoke_all(self, user_id, *, reason, caller=None) -> int:
            ended.append(time.monotonic())
            return 1

    started = time.monotonic()
    body = {"consent_type": "privacy_policy", "granted": False}
    assert _consent_client(svc, uid, _Clock()).post(CONSENT, json=body).status_code == 201
    assert ended[0] - started < 15


# --- PHI reads, with a real access token through both token checks ---


@pytest.mark.parametrize(("path", "resource_type"), [
    ("/api/v1/users/me", "user_profile"), (CONSENT, "consent_record"),
    ("/api/v1/users/me/preferences", "user_preferences"),
])
async def test_mvp_100_a_real_token_reads_the_profile_and_leaves_one_row(world, path, resource_type) -> None:
    user = await seed_user(world.state)
    tokens = await login(world.client)
    world.audits.clear()
    response = await world.client.get(path, headers=bearer(tokens["access_token"]))
    assert response.status_code == 200, response.text
    [(event_type, row)] = world.audits
    assert (event_type, row["resource_type"], row["action"]) == (AuditEventType.PHI_READ, resource_type, f"GET {path}")
    assert (row["actor_type"], row["actor_id"], row["subject_user_id"], row["outcome"]) == (
        "user", str(user.user_id), str(user.user_id), AuditOutcome.SUCCESS)
    assert row["details"] == {"method": "GET", "route": path, "status_code": 200}
    _clean(world.audits)


async def test_mvp_100_a_read_without_a_valid_token_is_refused(world) -> None:
    for headers in ({}, bearer("not-a-token")):
        for path in ("/api/v1/users/me", CONSENT, "/api/v1/users/me/preferences"):
            assert (await world.client.get(path, headers=headers)).status_code == 401
    assert world.audits == []


# --- The care team ---


async def test_mvp_103_a_care_team_read_is_audited_for_the_calling_service_also_when_the_user_is_unknown(world) -> None:
    patient, unknown = await seed_user(world.state), uuid4()
    for user_id, status, outcome in ((patient.user_id, 200, AuditOutcome.SUCCESS), (unknown, 404, AuditOutcome.DENIED)):
        world.audits.clear()
        response = await world.client.get(f"/api/v1/internal/users/{user_id}/care-team",
                                          headers=_service_token("notification-service"))
        assert response.status_code == status
        [(event_type, row)] = world.audits
        assert (event_type, row["resource_type"], row["outcome"]) == (AuditEventType.PHI_READ, "care_team", outcome)
        assert (row["actor_type"], row["actor_id"], row["subject_user_id"]) == (
            "service", "notification-service", str(user_id))
        assert row["action"] == "GET /api/v1/internal/users/{user_id}/care-team"
        assert row["details"]["status_code"] == status
        _clean(world.audits)


@pytest.mark.parametrize("known", [True, False])
async def test_mvp_103_a_stuck_audit_never_holds_back_the_care_team(monkeypatch, known) -> None:
    """The pager gives up after 3 s. Behind the middleware of the running service, the rate limiter included."""
    release, writing = asyncio.Event(), asyncio.Event()

    async def _stuck(event_type, **kwargs) -> None:
        writing.set()
        await release.wait()

    monkeypatch.setattr("solace_security.audit_runtime.audit", _stuck)
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(mw, "_get_jwt_manager", lambda: manager)
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.delenv("REDIS_URL", raising=False)

    @asynccontextmanager
    async def _no_lifespan(_app):
        yield

    app = create_service_app(dataclasses.replace(main.SPEC, environment="development"), lifespan=_no_lifespan,
                             routers=main.ROUTERS, title="probe")
    assert any(m.cls is RateLimitMiddleware for m in app.user_middleware)
    svc = _svc()
    app.state.service = SimpleNamespace(user_service=svc)
    patient = (await svc.create_user(email="pa@test.invalid", password_hash="h", display_name="Pa")).user.user_id
    path = f"/api/v1/internal/users/{patient if known else uuid4()}/care-team"
    headers = [(k.lower().encode(), v.encode()) for k, v in _service_token("notification-service").items()]
    status, answered, sent_request = [], asyncio.Event(), False

    async def receive():
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await asyncio.Event().wait()

    async def send(message) -> None:
        if message["type"] == "http.response.start":
            status.append(message["status"])
        elif not message.get("more_body", False):
            answered.set()

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1", "method": "GET",
             "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
             "headers": headers, "client": ("127.0.0.1", 1), "server": ("test", 80)}
    request = asyncio.create_task(app(scope, receive, send))
    try:
        async with asyncio.timeout(20):  # the audit never ends by itself, so a slow machine proves the same
            await answered.wait()
            await writing.wait()
        assert status == [200 if known else 404] and not release.is_set()
    finally:
        release.set()
        await asyncio.wait_for(request, 5)


# --- Deletion ---


@pytest.mark.asyncio
async def test_mvp_105_account_deletion_is_audited(audits) -> None:
    svc = _svc()
    user = (await svc.create_user(email="del@test.invalid", password_hash="h", display_name="Del")).user
    result = await svc.delete_user(user.user_id, reason="user_request")
    [kw] = [kw for t, kw in audits if t == AuditEventType.ACCOUNT_DELETED]
    assert kw["subject_user_id"] == str(user.user_id)
    assert kw["details"] == {"erasure_request_id": str(result.erasure_request_id), "count": 2,
                             "stores": "account_tokens,clinician_assignments,user_preferences"}
    # WS-08.14 writes a second row from the route, with action "DELETE /api/v1/users/me".
    assert (kw["action"], kw["actor_type"], kw["actor_id"]) == ("delete_user", "user", str(user.user_id))
    _clean(audits)


async def test_mvp_105_a_deletion_the_user_did_not_ask_for_is_not_put_down_to_them(audits) -> None:
    svc = _svc()
    user = (await svc.create_user(email="del@test.invalid", password_hash="h", display_name="Del")).user
    assert (await svc.delete_user(user.user_id, reason="admin_request")).success
    [(_, row)] = audits
    assert (row["actor_type"], row["actor_id"], row["subject_user_id"]) == (
        "system", "user-service", str(user.user_id))


async def test_mvp_105_a_local_erasure_and_every_store_name_reach_the_row_whole(audits) -> None:
    """Outside strict there may be no fan-out, so no request id. A text over 128 characters would be redacted."""
    async def _none(user_id, *, conn=None) -> int:
        return 0

    svc = _svc(event_plane=None, erase_events=_none, oauth_account_repository=SimpleNamespace(delete_for_user=_none))
    user = (await svc.create_user(email="del@test.invalid", password_hash="h", display_name="Del")).user
    assert (await svc.delete_user(user.user_id)).success
    [(_, row)] = audits
    assert row["details"] == {
        "count": 2, "stores": "account_tokens,clinician_assignments,event_tables,oauth_accounts,user_preferences"}
    _clean(audits)


async def test_mvp_105_a_failed_or_repeated_deletion_is_not_audited_as_one(audits, monkeypatch) -> None:
    svc = _svc()
    user = (await svc.create_user(email="del@test.invalid", password_hash="h", display_name="Del")).user

    async def broken(*args, **kwargs):
        raise RuntimeError("store down")

    with monkeypatch.context() as patch:
        patch.setattr(svc._erasure_requests, "finalize", broken)
        assert (await svc.delete_user(user.user_id)).error_code == "DELETE_FAILED"
    assert [row["outcome"] for _, row in audits] == [AuditOutcome.PARTIAL]  # what it erased is gone (WS-13.F5)
    audits.clear()
    assert (await svc.delete_user(user.user_id)).success
    assert (await svc.delete_user(user.user_id)).error_code == "USER_NOT_FOUND"
    assert [row["outcome"] for _, row in audits] == [AuditOutcome.SUCCESS]


async def test_mvp_105_a_stuck_audit_does_not_hold_back_the_end_of_the_sessions(audits, monkeypatch) -> None:
    """The route ends the sessions of the erased account only after ``delete_user`` returned."""
    async def _stuck(event_type, **kwargs) -> None:
        await asyncio.sleep(30)

    monkeypatch.setattr("solace_security.audit_runtime.audit", _stuck)
    svc = _svc()
    user = (await svc.create_user(email="del@test.invalid", password_hash="h", display_name="Del")).user
    assert (await asyncio.wait_for(svc.delete_user(user.user_id, reason="user_request"), 10)).success


# --- The chain verifier runs in this service ---


def _lifespan_on(monkeypatch, runtime) -> None:
    @asynccontextmanager
    async def _service_runtime(app, spec):
        try:
            yield runtime
        finally:
            if isinstance(runtime, ServiceRuntime):
                await stop_service_runtime(runtime)

    async def _bridge(**_kwargs):
        return SimpleNamespace(stop=lambda: asyncio.sleep(0))

    monkeypatch.setattr(main, "service_runtime", _service_runtime)
    monkeypatch.setattr("src.infrastructure.event_bridge.initialize_event_bridge", _bridge)


async def test_mvp_105_the_service_checks_the_audit_chain_until_it_stops(monkeypatch) -> None:
    monkeypatch.setenv("AUDIT_HMAC_KEY", AUDIT_KEY)
    await audit_runtime.configure_service_audit("user-service", SimpleNamespace())
    started, events = asyncio.Event(), []

    async def _verifier(*, stop_event) -> None:
        started.set()
        await stop_event.wait()
        events.append("stopped by its event")

    monkeypatch.setattr("solace_security.audit_runtime.audit_chain_verifier", _verifier)
    runtime = ServiceRuntime(main.SPEC)

    async def _pool_closed() -> None:
        events.append("pool closed")

    runtime.register_shutdown("postgres", _pool_closed)  # as start_service_runtime does, before the service starts
    _lifespan_on(monkeypatch, runtime)
    async with main.lifespan(FastAPI()):
        await asyncio.wait_for(started.wait(), 2)
        assert list(runtime._background_tasks) == ["on_call_cover", "audit_chain_verifier"]
        assert runtime.dead_background_task() is None
        task = runtime._background_tasks["audit_chain_verifier"]
    assert task.done() and events == ["stopped by its event", "pool closed"]


async def test_mvp_105_without_an_audit_configuration_no_verifier_reports_a_broken_chain(monkeypatch) -> None:
    runtime = fake_runtime(redis=None, environment="development")
    _lifespan_on(monkeypatch, runtime)
    async with main.lifespan(FastAPI()):
        assert set(runtime.background_tasks) == {"on_call_cover"}  # which reads the roster (WS-14.F7)
