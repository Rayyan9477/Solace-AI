"""WS-03.F7: a Postgres that goes back to an earlier time, and the checklist of docs/runbooks/backup-restore.md on it.

``pg_dump`` at the moment to go back to stands for the restore of that moment. The commands run as in the user-service image."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit
from uuid import UUID, uuid4

import asyncpg
import pyotp
import pytest
import pytest_asyncio
import redis.asyncio as aioredis
from identity_testkit import (
    PASSWORD,
    SECRET,
    MFAService,
    PostgresAccountTokenRepository,
    PostgresErasureRequestRepository,
    PostgresMFARepository,
    PostgresOAuthAccountRepository,
    PostgresPasswordResetTokenStore,
    PostgresUserPreferencesRepository,
    PostgresUserRepository,
    RedisFailureCounter,
    RedisRefreshRotationStore,
    UserRole,
    UserService,
    api_router,
    bearer,
    build_identity_app,
    client_for,
    reauth_headers,
    redis_sessions,
    seed_user,
)

from solace_events.schemas import (
    CrisisDetectedEvent,
    EscalationTriggeredEvent,
    EventMetadata,
    UserErasureCompletedKafkaEvent,
)
from solace_events.service_plane import (
    erase_user_events,
    shutdown_service_event_plane,
    start_service_event_plane,
)
from solace_infrastructure.database.connection_manager import ConnectionPoolManager, init_connection
from solace_security import audit_runtime, middleware
from solace_security.audit import AuditEventType, AuditOutcome
from solace_security.auth import AuthSettings, JWTManager
from solace_security.middleware import build_token_blacklist
from solace_security.phi_codec import get_phi_codec, reset_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
REPO = Path(__file__).resolve().parents[3]
SERVICE = REPO / "services" / "user-service"  # from the repository root ``src`` would be the shared package
SQL = REPO / "scripts/db/crisis_events.sql"
AUTH = "/api/v1/auth"
AUDIT_KEY = "synthetic-audit-key-" * 2
NEW_PASSWORD = "Another-Horse-10"
GROUP = "solace-group-notifications"


@pytest.fixture(autouse=True)
def codec(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # the audit settings read a .env from the working directory
    for name, value in {"ENCRYPTION_MASTER_KEY": "ab" * 32, "ENCRYPTION_SEARCH_HASH_SALT": "synthetic-salt-for-tests-only-32b",
                        "ENCRYPTION_KEY_ID": "k1", "AUDIT_HMAC_KEY": AUDIT_KEY, "AUDIT_HMAC_RETIRED_KEYS_JSON": "[]"}.items():
        monkeypatch.setenv(name, value)
    reset_phi_codec()
    audit_runtime.reset_audit_runtime()
    yield get_phi_codec()
    reset_phi_codec()
    audit_runtime.reset_audit_runtime()


class Host:
    """One database at a time behind the service's default pool, and what an operator does with it."""

    def __init__(self, pg_migrated, redis_url: str, monkeypatch) -> None:
        self._server, self._redis_url, self._patch = pg_migrated._server, redis_url, monkeypatch
        self.redis = aioredis.from_url(redis_url, decode_responses=True)
        self.database, self.pool, self.su, self.state, self.app = "", None, None, None, None

    async def use(self, database: str) -> None:
        """Start the identity routes on this database, on the one Redis of the host."""
        from src.infrastructure.postgres_repository import PostgresConsentRepository
        await self.leave()
        self.database = database
        self.pool = await asyncpg.create_pool(self._server.dsn("app", database), min_size=1, max_size=4, init=init_connection)
        self.su = await asyncpg.connect(self._server.dsn("superuser", database))
        await init_connection(self.su)
        self._patch.setitem(ConnectionPoolManager._pools, "default", self.pool)
        await audit_runtime.configure_service_audit("user-service", self.pool)
        plane = await start_service_event_plane("user-service", pool=self.pool, strict=False, use_mock=True)
        users, factors, links = PostgresUserRepository(), PostgresMFARepository(), PostgresPasswordResetTokenStore()
        account_links, prefs = PostgresAccountTokenRepository(), PostgresUserPreferencesRepository()
        blacklist = build_token_blacklist(self.redis)
        self._patch.setattr(middleware, "_get_jwt_manager", lambda: JWTManager(
            AuthSettings(secret_key=SECRET), token_blacklist=blacklist))
        service = UserService(
            user_repository=users, preferences_repository=prefs, account_token_repository=account_links,
            erasure_request_repository=PostgresErasureRequestRepository(), event_plane=plane, erase_events=erase_user_events,
            oauth_account_repository=PostgresOAuthAccountRepository(), mfa_repository=factors, password_reset_store=links,
            consent_repository=PostgresConsentRepository())
        self.app, self.state = build_identity_app(
            user_repository=users, preferences_repository=prefs, mfa_repository=factors, mfa_service=MFAService(factors),
            token_blacklist=blacklist, session_manager=redis_sessions(self.redis), account_token_repository=account_links,
            failure_counter=RedisFailureCounter(self.redis), rotation_store=RedisRefreshRotationStore(self.redis),
            reset_store=links, user_service=service)
        self.app.include_router(api_router, prefix="/api/v1")

    async def leave(self) -> None:
        if self.pool is not None:
            await shutdown_service_event_plane("user-service")
            audit_runtime.reset_audit_runtime()
            await self.su.close()
            await self.pool.close()
            self.pool = None

    async def _in_container(self, script: str) -> None:
        code, output = await asyncio.to_thread(self._server.container.exec, ["sh", "-ec", script])
        assert code == 0, output.decode()[-800:]

    async def dump(self) -> None:
        await self._in_container(f"pg_dump -U postgres -Fc {self.database} > /tmp/f7.dump")

    async def restore_into(self, database: str) -> None:
        await self._in_container(
            f"createdb -U postgres -O solace_migrator {database}; pg_restore -U postgres -d {database} /tmp/f7.dump; "
            f"psql -U postgres -c 'GRANT CONNECT, TEMPORARY ON DATABASE {database} TO solace_app'; rm /tmp/f7.dump")

    async def command(self, module: str, *argv: str, stdin: str = "", **env: str) -> SimpleNamespace:
        """An operator's command in the container of user-service."""
        parts = urlsplit(self._server.dsn("app", self.database))
        environment = {name: os.environ[name] for name in (
            "PATH", "ENCRYPTION_MASTER_KEY", "ENCRYPTION_SEARCH_HASH_SALT", "ENCRYPTION_KEY_ID", "USER_SERVICE_JWT_SECRET_KEY",
            "SECURITY_JWT_SECRET") if name in os.environ}
        environment.update(
            PYTHONPATH=os.pathsep.join([str(SERVICE), str(REPO), str(REPO / "src")]), ENVIRONMENT="test",
            POSTGRES_HOST=parts.hostname, POSTGRES_PORT=str(parts.port), POSTGRES_USER=unquote(parts.username),
            POSTGRES_PASSWORD=unquote(parts.password), POSTGRES_DATABASE=self.database, POSTGRES_SSL_MODE="disable",
            REDIS_URL=self._redis_url, AUDIT_HMAC_KEY=AUDIT_KEY, AUDIT_HMAC_RETIRED_KEYS_JSON="[]",
            KAFKA_BOOTSTRAP_SERVERS="kafka.test.invalid:9092")
        environment.update(env)
        run = await asyncio.to_thread(subprocess.run, [sys.executable, "-m", f"scripts.{module}", *argv], cwd=SERVICE,
                                      env=environment, input=stdin, capture_output=True, text=True, timeout=180)
        text = run.stdout + run.stderr
        assert "Traceback" not in text and AUDIT_KEY not in text and "@example.com" not in text, text[-1500:]
        assert all(isinstance(json.loads(line), dict) for line in run.stderr.splitlines()[:-1]), run.stderr[-800:]
        return SimpleNamespace(code=run.returncode, out=run.stdout.splitlines(), text=run.stdout, said=run.stderr.splitlines()[-1])

    async def somebody(self, role: UserRole, *, enrolled: bool = False, **fields) -> SimpleNamespace:
        email = f"f7-{uuid4().hex[:10]}@example.com"
        user = await seed_user(self.state, email=email, role=role, **fields)
        secret, codes = await self.enroll(user.user_id) if enrolled else (None, [])
        # That was an hour ago: a list takes in the last minutes before its time.
        await self.su.execute("UPDATE user_mfa_factors SET confirmed_at = confirmed_at - interval '1 hour' WHERE user_id = $1", user.user_id)
        await self.su.execute("UPDATE mfa_recovery_codes SET created_at = created_at - interval '1 hour' WHERE user_id = $1", user.user_id)
        return SimpleNamespace(id=user.user_id, email=email, secret=secret, codes=codes)

    async def enroll(self, user_id: UUID) -> tuple[str, list[str]]:
        service = MFAService(PostgresMFARepository())
        _uri, secret = await service.begin_enrollment(user_id, "user@example.com")
        codes = await service.confirm_enrollment(user_id, pyotp.TOTP(secret).at(time.time() - 30))
        assert codes
        return secret, codes

    async def sign_in(self, who: SimpleNamespace, password: str, secret: str | None = None) -> dict | int:
        """The last answer of the login, or the status of a refusal."""
        async with client_for(self.app) as c:
            r = await c.post(f"{AUTH}/login", json={"email": who.email, "password": password})
            if r.status_code == 200 and secret is not None and "mfa_token" in r.json():
                r = await c.post(f"{AUTH}/mfa/verify", json={"mfa_token": r.json()["mfa_token"],
                                                             "code": pyotp.TOTP(secret).now()})
        return r.json() if r.status_code == 200 else r.status_code

    async def forgotten(self, who: SimpleNamespace, password: str) -> None:
        await self.state.password_reset.request_reset(who.email)
        async with client_for(self.app) as c:
            r = await c.post(f"{AUTH}/password/reset", json={
                "token": self.state.reset_mailer.sent[-1][1], "new_password": password})
        assert r.status_code == 200, r.text

    async def admin(self, who: SimpleNamespace, password: str = PASSWORD):
        """Somebody who sends requests with the token of this admin."""
        token = (await self.sign_in(who, password, who.secret))["access_token"]

        async def send(method: str, path: str, body: dict | None = None):
            async with client_for(self.app) as c:
                r = await c.request(method, f"/api/v1{path}", json=body, headers=bearer(token))
            assert r.is_success, r.text
            return r.json() if r.content else None

        return send

    async def crisis(self, user_id: UUID, service: str, status: str, *, kind: type = CrisisDetectedEvent):
        """A crisis event of a service, as its outbox holds it."""
        event = EscalationTriggeredEvent(
            user_id=user_id, escalation_reason="synthetic", priority="CRITICAL", notification_sent=False,
            metadata=EventMetadata(source_service=service)) if kind is EscalationTriggeredEvent else CrisisDetectedEvent(
            user_id=user_id, crisis_level="CRITICAL", trigger_indicators=["SI-ACTIVE"], detection_layer=1, confidence="0.9",
            escalation_action="page", metadata=EventMetadata(source_service=service))
        await self.su.execute(
            "INSERT INTO event_outbox (id, source_service, event_id, event_type, event_payload, aggregate_id, topic, partition_key,"
            " status, published_at) VALUES ($1, $2, $3, $4, $5, $6, 'solace.safety', $6::uuid::text, $7::text,"
            " CASE WHEN $7::text = 'PUBLISHED' THEN now() END)",
            uuid4(), service, event.metadata.event_id, event.event_type, event.to_dict(), user_id, status)
        return event

    async def alert(self, event: CrisisDetectedEvent, status: str = "open", *, level: str = "CRITICAL") -> UUID:
        alert_id = uuid4()
        await self.su.execute(
            "INSERT INTO crisis_alerts (alert_id, user_id, max_level, status, correlation_ids) VALUES ($1, $2, $5, $3, $4)",
            alert_id, event.user_id, status, [event.metadata.correlation_id], level)
        return alert_id

    async def consent(self, who: SimpleNamespace, *, granted: bool) -> None:
        tokens = await self.sign_in(who, PASSWORD)
        async with client_for(self.app) as c:
            r = await c.post("/api/v1/users/me/consent", json={"consent_type": "crisis_contact", "granted": granted},
                             headers=bearer(tokens["access_token"]))
        assert r.status_code == 201, r.text

    async def list_since(self, moment: str, *argv: str, stdin: str = "") -> dict:
        run = await self.command("restore_list", "--since", moment, *argv, stdin=stdin)
        assert run.code == 0, run.said
        return json.loads(run.text)

    async def post(self, path: str, body: dict, token: str = "") -> dict:
        async with client_for(self.app) as c:
            r = await c.post(f"/api/v1{path}", json=body, headers=bearer(token) if token else {})
        assert r.is_success, r.text
        return r.json() if r.content else {}


@pytest_asyncio.fixture(loop_scope="session")
async def host(pg_migrated, redis_url, monkeypatch):
    before = await pg_migrated.create_database(f"f7_{uuid4().hex[:8]}")
    one = Host(pg_migrated, redis_url, monkeypatch)
    await one.use(before.database)
    try:
        yield one
    finally:
        await one.leave()
        await one.redis.aclose()


async def test_ws03_f7_after_a_restore_the_checklist_leaves_nobody_behind_and_nothing_old_alive(host) -> None:
    # --- 11:00: the moment that the restore goes back to
    erased, stolen, patient, untouched = [await host.somebody(UserRole.USER) for _ in range(4)]
    phone = await host.somebody(UserRole.CLINICIAN, enrolled=True)
    dr_a = await host.somebody(UserRole.CLINICIAN, is_on_call=True)
    dr_b = await host.somebody(UserRole.CLINICIAN)
    admin = await host.somebody(UserRole.ADMIN, enrolled=True)
    await host.su.execute("INSERT INTO clinician_patient_assignments (id, clinician_id, patient_id, assigned_at) "
                          "VALUES ($1, $2, $3, now())", uuid4(), dr_a.id, patient.id)
    handled = await host.alert(await host.crisis(patient.id, "safety-service", "PUBLISHED"))
    risen = await host.alert(await host.crisis(untouched.id, "safety-service", "PUBLISHED"), "acknowledged", level="HIGH")
    still_open = await host.alert(await host.crisis(stolen.id, "safety-service", "PUBLISHED"))
    await host.consent(patient, granted=True)
    before = host.database
    await host.dump()
    await asyncio.sleep(1.1)
    target_time = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    await asyncio.sleep(1.1)

    # --- until 15:00: an erasure, a stolen password, a stolen phone, a shift change, an acknowledged and a new crisis
    async with client_for(host.app) as c:
        tokens = await host.sign_in(erased, PASSWORD)
        r = await c.delete("/api/v1/users/me", headers=await reauth_headers(c, tokens))
        assert r.status_code == 202, r.text
    await host.forgotten(stolen, NEW_PASSWORD)
    await host.forgotten(phone, NEW_PASSWORD)
    run = await host.command("reset_mfa", "--user-id", str(phone.id), "--reason", "lost_device", "--operator", "ops.jane", "--confirm")
    assert run.code == 0, run.said
    phone.new_secret, _codes = await host.enroll(phone.id)
    send = await host.admin(admin)
    await send("PUT", f"/admin/clinicians/{dr_b.id}/on-call", {"on_call": True, "backup": False})
    await send("PUT", f"/admin/clinicians/{dr_a.id}/on-call", {"on_call": False, "backup": False})
    await send("POST", "/admin/assignments", {"clinician_id": str(dr_b.id), "user_id": str(patient.id)})
    await host.su.execute("UPDATE crisis_alerts SET status = 'acknowledged', acknowledged_at = now() WHERE alert_id = $1", handled)
    new_event = await host.crisis(untouched.id, "therapy-service", "PUBLISHED")
    lost = await host.alert(new_event)
    rise = await host.crisis(untouched.id, "safety-service", "PUBLISHED")  # the same alert is open again, at a higher level
    await host.su.execute("UPDATE crisis_alerts SET status = 'open', max_level = 'CRITICAL', last_event_at = now(),"
                          " correlation_ids = correlation_ids || $2::uuid WHERE alert_id = $1", risen, rise.metadata.correlation_id)
    await host.consent(patient, granted=False)
    never_paged = await host.crisis(stolen.id, "diagnosis-service", "PUBLISHED")

    # --- before the restore: the one file
    rows = await host.su.fetchval("SELECT count(*) FROM audit_events")
    run = await host.command("restore_list", "--since", target_time)
    assert run.code == 0 and "1 erased" in run.said, run.said
    assert await host.su.fetchval("SELECT count(*) FROM audit_events") == rows  # it only reads
    listed = json.loads(run.text)
    assert [row["user_id"] for row in listed["erased"]] == [str(erased.id)]
    assert {row["user_id"] for row in listed["credentials"]} == {str(stolen.id), str(phone.id)}
    assert {row["user_id"]: row["duty"] for row in listed["staff"]} == {
        str(phone.id): "off", str(dr_a.id): "off", str(dr_b.id): "primary", str(admin.id): "off"}
    assert {row["event_id"]: row["paged"] for row in listed["events"]}[str(never_paged.metadata.event_id)] is False
    private = [who.email for who in (erased, stolen, phone, dr_a, dr_b, admin)] + ["Test User", "$argon2", "enc:v1", "SI-ACTIVE"]
    assert not [one for one in private if one in run.text]

    # --- the restore: everything old is back
    after = f"f7_{uuid4().hex[:8]}"
    await host.restore_into(after)
    await host.use(after)
    assert "access_token" in await host.sign_in(erased, PASSWORD) and "access_token" in await host.sign_in(stolen, PASSWORD)
    assert "access_token" in await host.sign_in(phone, PASSWORD, phone.secret)
    the_list = run.text
    run = await host.command("restore_list", "--compare", "-", stdin=the_list)
    assert run.code == 4
    todo = [line for line in run.out if line.startswith("todo=yes")]
    assert set(todo) == {
        f"todo=yes check=erasure user_id={erased.id} state=live",
        f"todo=yes check=credentials user_id={stolen.id} state=open", f"todo=yes check=credentials user_id={phone.id} state=open",
        f"todo=yes check=roster user_id={dr_a.id} state=differs has=primary wants=off",
        f"todo=yes check=roster user_id={dr_b.id} state=differs has=off wants=primary",
        f"todo=yes check=care_team clinician_id={dr_b.id} user_id={patient.id} state=missing"}
    assert {f"todo=no check=crisis alert_id={handled} user_id={patient.id} level=CRITICAL state=open_again was=acknowledged",
            f"todo=no check=crisis alert_id={lost} user_id={untouched.id} level=CRITICAL state=lost was=open",
            f"todo=no check=crisis event_id={never_paged.metadata.event_id} user_id={stolen.id} state=lost was=not_paged",
            f"todo=no check=crisis alert_id={risen} user_id={untouched.id} level=CRITICAL state=closed_again was=open has_level=HIGH",
            f"todo=no check=consent user_id={patient.id} consent_type=crisis_contact state=granted_again wants=withdrawn",
            } == set(run.out) - set(todo)

    # --- the old credentials
    who = ("--list", "-", "--operator", "ops.jane")
    assert (await host.command("end_credentials", *who, stdin=the_list)).code == 0  # a dry run
    assert "access_token" in await host.sign_in(stolen, PASSWORD)
    run = await host.command("end_credentials", *who, "--confirm", stdin=the_list)
    assert run.code == 0, run.said
    assert [await host.sign_in(one, PASSWORD) for one in (stolen, phone)] == [401, 401]
    assert "access_token" in await host.sign_in(untouched, PASSWORD)

    # --- the roster, with the routes that there are
    send = await host.admin(admin)
    await send("PUT", f"/admin/clinicians/{dr_b.id}/on-call", {"on_call": True, "backup": False})
    await send("PUT", f"/admin/clinicians/{dr_a.id}/on-call", {"on_call": False, "backup": False})
    await send("POST", "/admin/assignments", {"clinician_id": str(dr_b.id), "user_id": str(patient.id)})
    assert [one["user_id"] for one in (await send("GET", "/users/on-call-clinicians"))["clinicians"]] == [str(dr_b.id)]

    # --- the erasure, which is not over before every service has confirmed it
    run = await host.command("erase_accounts", *who, "--confirm", stdin=the_list)
    assert run.code == 0 and " result=erased " in run.out[0], [*run.out, run.said]
    request_id = UUID(run.out[0].rsplit("erasure_request_id=", 1)[1])
    assert await host.sign_in(erased, PASSWORD) == 401
    event = await host.su.fetchrow("SELECT source_service, event_payload FROM event_outbox WHERE event_type = 'user.deleted'"
                                   " AND aggregate_id = $1", erased.id)
    assert event["source_service"] == "user-service" and event["event_payload"]["reason"] == "admin_request"
    assert await host.su.fetchval("SELECT count(*) FROM audit_events WHERE action = 'erase_account' AND actor_id = 'ops.jane'"
                                  " AND subject_user_id = $1", erased.id) == 1
    run = await host.command("restore_list", "--compare", "-", stdin=the_list)
    [line] = [line for line in run.out if line.startswith("todo=yes")]
    assert run.code == 4 and f"user_id={erased.id} state=waiting request_id={request_id} services=" in line
    for service in line.rsplit("=", 1)[1].split(","):
        await host.state.user_service.handle_erasure_completed(UserErasureCompletedKafkaEvent(
            user_id=erased.id, service_name=service, erasure_request_id=request_id, stores={"rows": 1},
            completed_at=datetime.now(UTC)))
    # an alert that somebody acknowledges now is dealt with; the restore did not close it
    await host.su.execute("UPDATE crisis_alerts SET status = 'acknowledged', acknowledged_at = now() WHERE alert_id = $1", still_open)
    run = await host.command("restore_list", "--compare", "-", "--target-time", target_time, stdin=the_list)
    assert run.code == 0 and run.said.startswith("restore_list: 0 left to do"), run.out
    assert str(still_open) in the_list and str(still_open) not in run.text

    # --- everybody can go on: a new password from the mailbox, and a new factor
    await host.forgotten(phone, "Third-Horse-11")
    assert "enrollment_token" in await host.sign_in(phone, "Third-Horse-11")
    run = await host.command("erase_accounts", *who, "--confirm", stdin=the_list)  # and a repeat harms nobody
    assert run.code == 0 and run.out == [f"user_id={erased.id} result=no_account"]
    assert (await host.command("restore_list", "--compare", "-", stdin=the_list)).code == 0
    assert before != host.database


async def test_ws03_f7_the_password_and_the_factor_go_together_or_not_at_all(host) -> None:
    doctor = await host.somebody(UserRole.CLINICIAN, enrolled=True)
    argv = ("--user-id", str(doctor.id), "--reason", "compromised", "--operator", "ops.jane", "--confirm")
    await host.su.execute("REVOKE DELETE ON user_mfa_factors FROM solace_app")
    try:
        assert (await host.command("reset_mfa", *argv)).code == 1
        assert "mfa_token" in await host.sign_in(doctor, PASSWORD)  # neither is gone
    finally:
        await host.su.execute("GRANT DELETE ON user_mfa_factors TO solace_app")
    assert (await host.command("reset_mfa", *argv)).code == 0
    assert await host.sign_in(doctor, PASSWORD) == 401
    assert await host.su.fetchval("SELECT count(*) FROM user_mfa_factors WHERE user_id = $1", doctor.id) == 0


async def test_ws03_f7_without_an_event_plane_the_command_erases_nobody(host) -> None:
    """In memory, ``user.deleted`` would be gone with the command, and seven services would keep the data."""
    person = await host.somebody(UserRole.USER)
    run = await host.command("erase_accounts", "--user-id", str(person.id), "--operator", "ops.jane", "--confirm",
                             EVENTS_ENABLED="false")
    assert run.code == 1 and run.out == [] and "access_token" in await host.sign_in(person, PASSWORD)


async def test_ws03_f7_the_crisis_queries_name_the_events_of_every_service(host) -> None:
    services = ("orchestrator-service", "safety-service", "therapy-service", "diagnosis-service")
    people = [uuid4() for _ in services]
    kinds = (CrisisDetectedEvent, EscalationTriggeredEvent)
    waiting = [(service, await host.crisis(one, service, status, kind=kind)) for kind in kinds for status in ("PENDING", "PUBLISHING")
               for one, service in zip(people, services, strict=True)]
    unhandled = [(service, await host.crisis(one, service, status, kind=kind)) for kind in kinds for status in ("PUBLISHED", "FAILED")
                 for one, service in zip(people, services, strict=True)]
    with_alert = await host.crisis(people[0], "safety-service", "PUBLISHED")
    alert_id = await host.alert(with_alert)
    digest = await host.crisis(people[1], "safety-service", "PUBLISHED")  # below HIGH: handled, and no alert
    await host.su.execute("INSERT INTO processed_events (event_id, consumer_group) VALUES ($1, $2)", digest.metadata.event_id, GROUP)
    dead = await host.crisis(people[2], "therapy-service", "PUBLISHED")
    await host.su.execute(
        "INSERT INTO event_dead_letter (id, consumer_group, original_topic, dlq_topic, event_type, event_id, user_id,"
        " error_message, error_type, is_retriable) VALUES ($1, $2, 'solace.safety', 'x', $3, $4, $5, 'x', 'X', false)",
        uuid4(), GROUP, dead.event_type, dead.metadata.event_id, people[2])
    unread, over = uuid4(), await host.crisis(people[3], "safety-service", "PUBLISHED", kind=EscalationTriggeredEvent)
    await host.su.execute(  # one that nobody could read, and one that a retry has dealt with
        "INSERT INTO event_dead_letter (id, consumer_group, original_topic, dlq_topic, event_type, event_id, user_id,"
        " error_message, error_type, is_retriable, resolved) VALUES ($1, $3, 'solace.safety', 'x', NULL, $1, NULL, 'x', 'X', true, false),"
        " ($2, $3, 'solace.safety', 'x', $4, $5, $6, 'x', 'X', true, true)",
        unread, uuid4(), GROUP, over.event_type, over.metadata.event_id, people[3])
    await host.su.execute("INSERT INTO processed_events (event_id, consumer_group) VALUES ($1, $2)", over.metadata.event_id, GROUP)
    # WS-04.F6: analytics-service reads the same events in a group of its own. Its dead letter pages nobody, and says nothing about
    # what notification-service did; the group of an outbox is the event itself.
    counted = await host.crisis(people[0], "orchestrator-service", "PUBLISHED")
    unhandled.append(("orchestrator-service", counted))
    unsent = await host.crisis(people[1], "therapy-service", "FAILED")
    for group, event, person in (("solace-group-analytics", counted, people[0]), ("outbox:therapy-service", unsent, people[1])):
        await host.su.execute(
            "INSERT INTO event_dead_letter (id, consumer_group, original_topic, dlq_topic, event_type, event_id, user_id,"
            " error_message, error_type, is_retriable) VALUES ($1, $2, 'solace.safety', 'x', $3, $4, $5, 'x', 'X', true)",
            uuid4(), group, event.event_type, event.metadata.event_id, person)
    statements = [part for part in SQL.read_text(encoding="utf-8").split(";\n") if "SELECT" in part]
    wait, nobody, alerts = [await host.su.fetch(one) for one in statements]
    assert {(row["service"], row["event_type"], row["event_id"]) for row in wait} == {
        *((service, event.event_type, event.metadata.event_id) for service, event in waiting),
        (GROUP, dead.event_type, dead.metadata.event_id), (GROUP, None, unread),
        ("outbox:therapy-service", unsent.event_type, unsent.metadata.event_id)}
    assert {(row["service"], row["event_type"], row["event_id"]) for row in nobody} == {
        (service, event.event_type, event.metadata.event_id) for service, event in unhandled}
    assert {row["event_id"] for row in nobody if row["crisis_event"] == "could not be sent"} == {
        event.metadata.event_id for number, (_, event) in enumerate(unhandled[:-1]) if number // 4 % 2}
    assert [(row["alert_id"], row["user_id"]) for row in alerts] == [(alert_id, people[0])]
    # they run in psql as the runbook gives them, and show no text of a person
    code, output = await asyncio.to_thread(host._server.container.exec, ["sh", "-c", (
        f"psql -v ON_ERROR_STOP=1 -U postgres -d {host.database} <<'END'\n{SQL.read_text(encoding='utf-8')}\nEND")])
    assert code == 0 and b"SI-ACTIVE" not in output and str(alert_id).encode() in output


async def test_ws03_f7_a_list_takes_in_what_was_committed_just_before_its_time(host) -> None:
    person = await host.somebody(UserRole.USER)
    await host.forgotten(person, NEW_PASSWORD)
    soon = (datetime.now(UTC) + timedelta(seconds=-1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    await asyncio.sleep(1.1)
    run = await host.command("restore_list", "--since", soon)
    assert [row["user_id"] for row in json.loads(run.text)["credentials"]] == [str(person.id)]


async def test_ws03_f7_the_test_page_goes_through_the_outbox_like_a_real_one(host) -> None:
    run = await host.command("send_test_page", "--operator", "ops.jane", "--confirm")
    assert run.code == 0, run.said
    user_id = UUID(run.out[0].removeprefix("user_id="))
    row = await host.su.fetchrow("SELECT source_service, topic, event_type, event_payload FROM event_outbox"
                                 " WHERE aggregate_id = $1", user_id)
    assert (row["source_service"], row["topic"], row["event_type"]) == ("user-service", "solace.safety", "safety.crisis.detected")
    assert row["event_payload"]["crisis_level"] == "CRITICAL"


async def test_ws03_f7_every_way_to_change_a_credential_is_in_the_list(host) -> None:
    """Each one alone: what the list does not name, ``end_credentials`` leaves alive, and ``--compare`` says that all is done."""
    async def challenge(who: SimpleNamespace) -> str:
        return (await host.post("/auth/login", {"email": who.email, "password": PASSWORD}))["mfa_token"]

    async def signed_in(who: SimpleNamespace) -> str:
        return (await host.sign_in(who, PASSWORD, who.secret))["access_token"]

    people = {name: await host.somebody(UserRole.CLINICIAN, enrolled=True) for name in (
        "nobody", "signs_in", "used_at_login", "used_at_reauth", "new_codes", "reset", "half_reset", "refused", "unanswered")}
    changed, forgot, enrolls = [await host.somebody(UserRole.USER) for _ in range(3)]
    sets_up = await host.somebody(UserRole.CLINICIAN)
    link = await PostgresAccountTokenRepository().issue(sets_up.id, "account_setup", timedelta(hours=1))
    since = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    await signed_in(people["signs_in"])  # that changes nothing
    await host.post("/users/me/password", {"current_password": PASSWORD, "new_password": NEW_PASSWORD}, await signed_in(changed))
    await host.forgotten(forgot, NEW_PASSWORD)
    await host.post("/users/account-setup", {"token": link, "new_password": NEW_PASSWORD})
    one = people["used_at_login"]
    await host.post("/auth/mfa/verify", {"mfa_token": await challenge(one), "recovery_code": one.codes[0]})
    one = people["used_at_reauth"]  # this leaves no audit row
    await host.post("/auth/reauth", {"code": one.codes[0], "purpose": "sensitive"}, await signed_in(one))
    one = people["new_codes"]
    token = await signed_in(one)
    await host.su.execute("UPDATE user_mfa_factors SET last_used_step = NULL WHERE user_id = $1", one.id)
    await host.post("/auth/mfa/recovery-codes", {"code": pyotp.TOTP(one.secret).now()}, token)
    await host.enroll(enrolls.id)
    run = await host.command("reset_mfa", "--user-id", str(people["reset"].id), "--reason", "lost_device", "--operator", "ops.jane",
                             "--confirm")
    assert run.code == 0, run.said

    async def row(who, event: AuditEventType, outcome: AuditOutcome, action: str = "synthetic") -> None:
        await audit_runtime.audit(event, actor_id="synthetic", actor_type="system", action=action, outcome=outcome,
                                  resource_type="user_account", resource_id=None, details={},
                                  subject_user_id=None if who is None else str(who.id))

    # An answer that was lost: it may have changed. A refusal changed nothing.
    await row(people["half_reset"], AuditEventType.ADMIN_ACTION, AuditOutcome.PARTIAL, "reset_mfa")
    await row(people["unanswered"], AuditEventType.AUTH_PASSWORD_CHANGED, AuditOutcome.ERROR)
    await row(None, AuditEventType.AUTH_PASSWORD_RESET, AuditOutcome.ERROR)
    for outcome in (AuditOutcome.DENIED, AuditOutcome.FAILURE):
        await row(people["refused"], AuditEventType.AUTH_PASSWORD_CHANGED, outcome)

    listed = await host.list_since(since)
    wanted = {"changed": changed.id, "forgot": forgot.id, "sets_up": sets_up.id, "enrolls": enrolls.id, **{
        name: people[name].id for name in ("used_at_login", "used_at_reauth", "new_codes", "reset", "half_reset", "unanswered")}}
    named = {row["user_id"] for row in listed["credentials"]}
    assert {name for name, user_id in wanted.items() if str(user_id) not in named} == set()
    assert len(named) == len(wanted) and listed["credentials_without_an_account"] == 1


async def test_ws03_f7_a_second_restore_of_one_incident_keeps_what_only_the_first_list_knows(host) -> None:
    """15:00: back to 11:00. That was too far, so back to 13:00 instead. The erasure of 14:00 is in the first list only."""
    erased, stolen, later = [await host.somebody(UserRole.USER) for _ in range(3)]
    dr_a = await host.somebody(UserRole.CLINICIAN, is_on_call=True)
    dr_b, dr_c = [await host.somebody(UserRole.CLINICIAN) for _ in range(2)]
    admin = await host.somebody(UserRole.ADMIN, enrolled=True)
    assert (await host.state.user_service.assign_patient(dr_a.id, later.id, admin.id, "admin")).success
    await host.dump()
    since = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    async with client_for(host.app) as c:
        r = await c.delete("/api/v1/users/me", headers=await reauth_headers(c, await host.sign_in(erased, PASSWORD)))
        assert r.status_code == 202, r.text
    await host.forgotten(stolen, NEW_PASSWORD)
    send = await host.admin(admin)
    await send("PUT", f"/admin/clinicians/{dr_b.id}/on-call", {"on_call": True, "backup": False})
    await send("PUT", f"/admin/clinicians/{dr_a.id}/on-call", {"on_call": False, "backup": False})
    first = (await host.command("restore_list", "--since", since)).text

    # the first restore; somebody corrects one part of the on-call list and of a care team, and then it has to be done again
    after = f"f7_{uuid4().hex[:8]}"
    await host.restore_into(after)
    await host.use(after)
    await host.forgotten(later, NEW_PASSWORD)
    await host.su.execute("UPDATE user_mfa_factors SET last_used_step = NULL WHERE user_id = $1", admin.id)
    send = await host.admin(admin)
    await send("PUT", f"/admin/clinicians/{dr_c.id}/on-call", {"on_call": True, "backup": True})
    await send("POST", "/admin/assignments", {"clinician_id": str(dr_c.id), "user_id": str(later.id)})
    await send("DELETE", f"/admin/assignments?clinician_id={dr_a.id}&user_id={later.id}")  # the first list still has it
    alone = await host.list_since(since)
    assert alone["erased"] == [] and str(stolen.id) not in {row["user_id"] for row in alone["credentials"]}  # the trap
    both = await host.list_since(since, "--also", "-", stdin=first)
    assert [row["user_id"] for row in both["erased"]] == [str(erased.id)]
    assert {row["user_id"] for row in both["credentials"]} == {str(stolen.id), str(later.id)}
    assert {one["user_id"]: one["duty"] for one in both["staff"]} == {
        str(dr_a.id): "off", str(dr_b.id): "primary", str(dr_c.id): "backup", str(admin.id): "off"}
    assert both["care_teams"] == [{"clinician_id": str(dr_c.id), "user_id": str(later.id)}]
    run = await host.command("restore_list", "--compare", "-", stdin=json.dumps(both))
    assert run.code == 4 and f"todo=yes check=erasure user_id={erased.id} state=live" in run.out


async def test_ws03_f7_a_restored_database_writes_no_list_of_its_own(host) -> None:
    """A real recovery to a new timeline: its list would lack all that only the list from before the restore knows."""
    moment = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert (await host.command("restore_list", "--since", moment)).code == 0  # never restored
    copy = f"/tmp/{host.database}"  # noqa: S108 - in the container
    settings = "-p 5433 -c restore_command=false -c recovery_target_timeline=current -c shared_buffers=16MB"
    await host._in_container(
        f"su postgres -c 'pg_basebackup -D {copy} -X stream -c fast && touch {copy}/recovery.signal && "
        f"pg_ctl -D {copy} -l {copy}.log -w -o \"{settings}\" start'")
    try:
        container = host._server.container.get_wrapped_container()
        container.reload()
        [network] = container.attrs["NetworkSettings"]["Networks"].values()
        there = {"POSTGRES_HOST": network["IPAddress"], "POSTGRES_PORT": "5433"}
        run = await host.command("restore_list", "--since", moment, **there)
        assert run.code == 2 and run.out == [] and "--also" in run.said and "restored" in run.said
        run = await host.command("restore_list", "--since", moment, "--first", **there)
        assert run.code == 0, run.said
        assert (await host.command("restore_list", "--since", moment, "--also", "-", stdin=run.text, **there)).code == 0
        await asyncio.sleep(1.1)  # an incident of later on: that restore has nothing to do with it
        later = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        assert (await host.command("restore_list", "--since", later, **there)).code == 0
    finally:
        await host._in_container(f"su postgres -c 'pg_ctl -D {copy} -m immediate -w stop'; rm -rf {copy} {copy}.log")


async def test_ws03_f7_without_a_list_the_command_still_waits_for_every_erasure(host) -> None:
    """The host was lost, and support names somebody who was erased in the last minutes."""
    person = await host.somebody(UserRole.USER)
    await host.somebody(UserRole.CLINICIAN, is_on_call=True)
    assert (await host.command("restore_list", "--no-list")).code == 0
    run = await host.command("erase_accounts", "--user-id", str(person.id), "--operator", "ops.jane", "--confirm")
    request_id = UUID(run.out[0].rsplit("erasure_request_id=", 1)[1])
    run = await host.command("restore_list", "--no-list")
    [line] = run.out
    assert run.code == 4 and f"user_id={person.id} state=waiting request_id={request_id} services=" in line
    for service in line.rsplit("=", 1)[1].split(","):
        await host.state.user_service.handle_erasure_completed(UserErasureCompletedKafkaEvent(
            user_id=person.id, service_name=service, erasure_request_id=request_id, stores={"rows": 1},
            completed_at=datetime.now(UTC)))
    assert (await host.command("restore_list", "--no-list")).code == 0
