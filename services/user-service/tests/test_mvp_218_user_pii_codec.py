"""MVP-218: user PII goes through the IF-13 codec; the misleading Fernet exemption is gone.

``tests/realinfra/accounts-roster-consent-erasure/test_mvp_218_pii_at_rest_pg.py`` checks the stored rows on Postgres.
"""
from __future__ import annotations

import asyncio
import pathlib
import secrets
import traceback
from collections.abc import Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from uuid import UUID, uuid4

import asyncpg
import pytest
import structlog
from fastapi import FastAPI
from fixtures import (
    InMemoryConsentRepository,
    InMemoryUserPreferencesRepository,
    InMemoryUserRepository,
)
from runtime_fakes import fake_runtime

from scripts import provision_clinician as cli
from solace_infrastructure.database import ConnectionPoolManager
from solace_security.phi_codec import (
    PHICodec,
    PHIConfigError,
    PHIDecryptError,
    get_phi_codec,
    reset_phi_codec,
)
from src.domain.entities import User, UserPreferences
from src.domain.service import UserService
from src.domain.value_objects import ClinicianContact

PII = {"email": "alice@example.test", "display_name": "Alice Example", "phone_number": "+15555550111",
       "bio": "free text about me"}


@pytest.fixture(autouse=True)
def _own_codec():
    """The codec is process-wide and a strict request sticks to it: no test here inherits one or leaves one behind."""
    reset_phi_codec()
    yield
    reset_phi_codec()


class _Conn:
    """A connection that records every statement and answers with the given rows, or raises the given error."""

    def __init__(self, rows=(), error: Exception | None = None) -> None:
        self.rows, self.error, self.calls = list(rows), error, []

    async def _run(self, query, *args):
        self.calls.append((query, args))
        if self.error is not None:
            raise self.error
        return self.rows

    async def fetch(self, query, *args):
        return await self._run(query, *args)

    async def fetchrow(self, query, *args):
        rows = await self._run(query, *args)
        return rows[0] if rows else None

    async def execute(self, query, *args):
        await self._run(query, *args)
        return "UPDATE 1"


@pytest.fixture
def connect(monkeypatch):
    def _connect(conn: _Conn) -> _Conn:
        @asynccontextmanager
        async def _connection(pool_name="default", *args, **kwargs):
            yield conn

        monkeypatch.setattr(ConnectionPoolManager, "acquire", _connection)
        monkeypatch.setattr(ConnectionPoolManager, "transaction", _connection)
        return conn

    return _connect


def _users():
    import src.infrastructure.postgres_repository as pg_repo
    return pg_repo.PostgresUserRepository()


def _sealed(user_id: UUID, *, bound_to: UUID | None = None, **values) -> dict:
    """The PII columns as they are stored for ``user_id``; ``bound_to`` makes them another row's ciphertext."""
    codec = get_phi_codec()
    return {name: codec.encrypt(value, field=f"users.{name}", owner_id=bound_to or user_id)
            for name, value in (PII | values).items()}


def _row(**columns) -> dict:
    uid, now = uuid4(), datetime.now(UTC)
    return {"id": uid, "password_hash": "argon2-synthetic", "role": "clinician", "status": "active", "is_on_call": True,
            "is_backup": False, "timezone": "UTC", "locale": "en-US", "avatar_url": None, "email_verified": True,
            "email_verification_token": None, "login_attempts": 0, "locked_until": None, "created_at": now,
            "updated_at": now, "last_login": None, "deleted_at": None,
            "encryption_key_id": get_phi_codec().active_key_id, **_sealed(uid), **columns}


def _unreadable_row() -> dict:
    row = _row()
    return row | _sealed(row["id"], bound_to=uuid4())


# --- The brief's block ---


def test_mvp_218_pii_fields_and_blind_index_normalisation() -> None:
    import src.infrastructure.postgres_repository as pg_repo

    codec = PHICodec(active_key_id="k1", keys={"k1": bytes(range(32))}, search_salt=b"s" * 32, allow_plaintext=False)
    assert pg_repo.USER_PII_FIELDS == ("email", "display_name", "phone_number", "bio")
    assert pg_repo.email_search_hash(" Alice@Example.TEST ", codec) == codec.search_hash(
        "alice@example.test", purpose="users.email")


def test_mvp_218_no_fernet_field_exemption_remains() -> None:
    import src.config as config
    import src.main as main

    text = pathlib.Path(main.__file__).read_text(encoding="utf-8")
    assert "FERNET_FIELD_KEY" not in text and "REV-12" not in text and "create_encryption_service" not in text
    assert "field_encryption_key" not in config.UserServiceSettings.model_fields


# --- Beyond the brief's block ---


@pytest.mark.asyncio
async def test_mvp_218_the_service_starts_without_the_two_fernet_field_names(monkeypatch) -> None:
    import src.main as main

    monkeypatch.delenv("FERNET_FIELD_KEY", raising=False)
    monkeypatch.delenv("USER_SERVICE_FIELD_ENCRYPTION_KEY", raising=False)
    state = await main.build_user_service_state(fake_runtime(redis=None), FastAPI())
    assert state.initialized and state.token_service is not None

    monkeypatch.delenv("FERNET_TOKEN_KEY")
    with pytest.raises(RuntimeError, match="FERNET_TOKEN_KEY"):
        await main.build_user_service_state(fake_runtime(redis=None), FastAPI())


@pytest.mark.asyncio
@pytest.mark.parametrize("write", ["save", "save_with_preferences", "update_profile", "anonymize"])
async def test_mvp_218_no_write_binds_or_spells_out_plain_pii(connect, write) -> None:
    row = _row()
    conn, users = connect(_Conn([row])), _users()
    if write == "update_profile":
        await users.update_profile(row["id"], display_name=PII["display_name"], bio=PII["bio"])
    elif write == "anonymize":
        assert await users.anonymize(row["id"]) is True
    else:
        user = User(user_id=row["id"], password_hash="argon2-synthetic", **PII)
        if write == "save":
            await users.save(user)
        else:
            await users.save_with_preferences(user, UserPreferences(user_id=user.user_id), preferences_repository=None)
    shown = repr(conn.calls)
    for private in (*PII.values(), "Deleted User", "@deleted.solace-ai.com"):
        assert private not in shown
    assert f"enc:v1:{get_phi_codec().active_key_id}:" in shown


@pytest.mark.asyncio
@pytest.mark.parametrize("write", ["save", "save_with_preferences", "update_profile", "anonymize"])
async def test_mvp_218_nothing_is_written_without_a_codec(connect, monkeypatch, write) -> None:
    """A dev start that could not build the codec keeps running (its /ready is 503); it must not store plain PII."""
    row = _row()
    conn, users, user = connect(_Conn([row])), _users(), User(password_hash="argon2-synthetic", **PII)
    monkeypatch.setenv("ENCRYPTION_MASTER_KEY", "")
    reset_phi_codec()
    with pytest.raises(PHIConfigError):
        if write == "save":
            await users.save(user)
        elif write == "save_with_preferences":
            await users.save_with_preferences(user, UserPreferences(user_id=user.user_id), preferences_repository=None)
        elif write == "update_profile":
            await users.update_profile(row["id"], bio="x")
        else:
            await users.anonymize(row["id"])
    assert conn.calls == []


@pytest.mark.asyncio
async def test_mvp_218_a_duplicate_address_is_not_quoted_by_the_exception_chain(connect) -> None:
    import src.infrastructure.postgres_repository as pg_repo

    connect(_Conn(error=asyncpg.UniqueViolationError(f"Key (email)=({PII['email']}) already exists.")))
    with pytest.raises(pg_repo.DuplicateEntityError) as refused:
        await _users().save(User(password_hash="argon2-synthetic", **PII))
    assert refused.value.__suppress_context__ is True


@pytest.mark.asyncio
async def test_mvp_218_an_error_that_only_mentions_unique_is_not_a_duplicate(connect) -> None:
    connect(_Conn(error=RuntimeError("a unique kind of failure")))
    with pytest.raises(RuntimeError):
        await _users().save(User(password_hash="argon2-synthetic", **PII))


ROSTERS = {
    "on_call": lambda users: users.list_on_call_roster(),
    "care_team": lambda users: users.list_care_team(uuid4()),
    "admin_view": lambda users: users.find_on_call_clinicians(),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("read", ROSTERS.values(), ids=ROSTERS)
async def test_mvp_218_one_unreadable_clinician_does_not_hide_the_others(connect, read) -> None:
    first, broken, last = _row(), _unreadable_row(), _row(is_backup=True)
    connect(_Conn([first, broken, last]))
    with structlog.testing.capture_logs() as logs:
        found = await read(_users())
    assert [c.user_id for c in found] == [first["id"], last["id"]]
    assert (found[0].email, found[0].display_name) == (PII["email"], PII["display_name"])
    assert [e for e in logs if e["log_level"] == "error"] == [
        {"event": "user_pii_unreadable", "log_level": "error", "user_id": str(broken["id"]), "field": "users.email"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("read", ROSTERS.values(), ids=ROSTERS)
async def test_mvp_218_a_roster_nobody_can_read_raises_and_an_empty_one_does_not(connect, read) -> None:
    connect(_Conn([_unreadable_row(), _unreadable_row()]))
    with pytest.raises(PHIDecryptError):
        await read(_users())
    connect(_Conn([]))
    assert await read(_users()) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("read", ["get_by_id", "get_by_email", "list_users", "find_by_role", "mark_email_verified"])
async def test_mvp_218_every_other_read_raises_and_names_the_user_and_the_field(connect, read) -> None:
    broken = _unreadable_row()
    connect(_Conn([_row(), broken] if read in ("list_users", "find_by_role") else [broken]))
    users = _users()
    calls = {"get_by_id": lambda: users.get_by_id(broken["id"]), "get_by_email": lambda: users.get_by_email("a@b.test"),
             "list_users": users.list_users, "find_by_role": lambda: users.find_by_role("clinician"),
             "mark_email_verified": lambda: users.mark_email_verified(broken["id"])}
    with structlog.testing.capture_logs() as logs, pytest.raises(PHIDecryptError) as raised:
        await calls[read]()
    assert [(e["user_id"], e["field"]) for e in logs if e["event"] == "user_pii_unreadable"] == [
        (str(broken["id"]), "users.email")]
    assert "enc:v1:" not in "".join(traceback.format_exception(raised.value)) + repr(logs)


CLINICIAN = ClinicianContact(user_id=uuid4(), display_name="Dr One", email="dr@example.test", phone_e164=None,
                             role="clinician", is_backup=False)


class _UnreadablePatient(InMemoryUserRepository):
    async def get_by_id(self, user_id):
        raise PHIDecryptError("ciphertext authentication failed for field users.email")

    async def list_care_team(self, patient_id):
        return [CLINICIAN]


def _service(users) -> UserService:
    return UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository(),
                       consent_repository=InMemoryConsentRepository())


@pytest.mark.asyncio
async def test_mvp_218_the_clinicians_of_an_unreadable_patient_are_still_returned() -> None:
    patient, svc = uuid4(), _service(_UnreadablePatient())

    async def granted(*args) -> bool:
        return True

    svc._consent_repo.has_active_consent = granted
    with structlog.testing.capture_logs() as logs:
        team = await svc.get_care_team(patient)
    assert team.clinicians == (CLINICIAN,)
    assert (team.user_id, team.display_name, team.contact_email, team.contact_phone_e164,
            team.crisis_contact_consent) == (patient, None, None, None, False)
    assert [(e["event"], e["user_id"]) for e in logs if e["log_level"] == "error"] == [
        ("care_team_patient_unreadable", str(patient))]


@pytest.mark.asyncio
async def test_mvp_218_unreadable_clinicians_and_a_missing_patient_are_not_an_empty_team() -> None:
    class _NoClinicians(_UnreadablePatient):
        async def list_care_team(self, patient_id):
            raise PHIDecryptError("no clinician could be read")

    with pytest.raises(PHIDecryptError):
        await _service(_NoClinicians()).get_care_team(uuid4())
    assert await _service(InMemoryUserRepository()).get_care_team(uuid4()) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [PHIDecryptError("unreadable"), PHIConfigError("no key")], ids=["row", "codec"])
async def test_mvp_218_the_admin_roster_does_not_show_an_unreadable_one_as_empty(error) -> None:
    class _Unreadable(InMemoryUserRepository):
        async def find_on_call_clinicians(self):
            raise error

    with pytest.raises(type(error)):
        await _service(_Unreadable()).get_on_call_clinicians()


# --- The provisioning CLI has no runtime, so it checks the codec itself ---


@pytest.fixture
def reached(monkeypatch) -> Iterator[list]:
    """Every pool the CLI asked for; the database itself is never reached.

    ``asyncio.run`` in the CLI leaves the policy without a loop, which other suites' tests still need: each run here
    has its own policy.
    """
    pools: list = []

    async def get_pool(*args, **kwargs):
        pools.append(args)
        raise RuntimeError("the database was reached")

    monkeypatch.setattr(ConnectionPoolManager, "get_pool", get_pool)
    monkeypatch.setenv("USER_SERVICE_FRONTEND_URL", "https://app.example.test")
    policy = asyncio.get_event_loop_policy()
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())
    yield pools
    asyncio.set_event_loop_policy(policy)


ARGS = ["--email", "clin-1@example.test", "--display-name", "Dr One", "--phone", "+15555550100"]


@pytest.mark.parametrize(("variable", "value"), [
    ("ENCRYPTION_MASTER_KEY", ""), ("ENCRYPTION_MASTER_KEY", "not-a-key-zq0451marker"), ("ENCRYPTION_RETIRED_KEYS_JSON", "{bad-zq0451marker"),
])
def test_mvp_218_the_cli_stops_on_a_bad_key_before_it_opens_the_database(
        monkeypatch, capsys, reached, variable, value) -> None:
    monkeypatch.setenv(variable, value)
    assert cli.main(list(ARGS)) == 1
    out, err = capsys.readouterr()
    assert (out, reached) == ("", [])
    last = err.splitlines()[-1]
    assert last.startswith("provision_clinician: ") and "PHIConfigError" not in last
    assert "ENCRYPTION_" in last and "zq0451marker" not in err


@pytest.mark.parametrize("strict_in", ["ENVIRONMENT", "USER_SERVICE_ENV"])
def test_mvp_218_the_cli_asks_for_a_strict_codec_when_either_environment_is_strict(
        monkeypatch, capsys, reached, strict_in) -> None:
    """Only the codec is under test: the start-up guard, which refuses a contradiction earlier, is out of the way."""
    monkeypatch.setattr(cli.ProductionGuards, "assert_startup", lambda *args, **kwargs: None)
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("USER_SERVICE_ENV", "development")
    monkeypatch.setenv(strict_in, "production")
    monkeypatch.setenv("ENCRYPTION_SEARCH_HASH_SALT", "too-short")
    assert cli.main(list(ARGS)) == 1
    assert reached == [] and "ENCRYPTION_SEARCH_HASH_SALT" in capsys.readouterr().err.splitlines()[-1]


@pytest.fixture
def strict_shell(monkeypatch) -> None:
    """A strict shell in which every setting the CLI reads is safe: random values that came from files (WS-04.11)."""
    for name in ("DEBUG", "TESTING", "MOCK_SERVICES", "USE_IN_MEMORY_DB", "ENCRYPTION_RETIRED_KEYS_JSON"):
        monkeypatch.delenv(name, raising=False)
    for name, value in {
        "ENVIRONMENT": "production", "USER_SERVICE_ENV": "production",
        "POSTGRES_USER": "solace_app", "POSTGRES_PASSWORD": secrets.token_urlsafe(32),
        "POSTGRES_SSL_MODE": "verify-full", "ENCRYPTION_MASTER_KEY": secrets.token_hex(32), "ENCRYPTION_KEY_ID": "k1",
        "ENCRYPTION_SEARCH_HASH_SALT": secrets.token_urlsafe(48), "AUDIT_HMAC_KEY": secrets.token_urlsafe(48),
    }.items():
        monkeypatch.setenv(name, value)
    for name in ("POSTGRES_PASSWORD", "ENCRYPTION_MASTER_KEY", "ENCRYPTION_SEARCH_HASH_SALT", "AUDIT_HMAC_KEY"):
        monkeypatch.setenv(f"{name}_FILE", f"/run/secrets/{name.lower()}")


def _unsafe_secrets() -> list[tuple[str, str]]:
    """Unset, and every public development value that the services refuse, for each secret the CLI reads."""
    names = ("POSTGRES_PASSWORD", "ENCRYPTION_MASTER_KEY", "ENCRYPTION_SEARCH_HASH_SALT", "AUDIT_HMAC_KEY")
    return [(name, value) for name in names for value in ("", *cli.ProductionGuards.FORBIDDEN_VALUES[name])]


@pytest.mark.parametrize("environment", ["staging", "production"])
@pytest.mark.parametrize(("variable", "value"), _unsafe_secrets())
def test_mvp_218_the_cli_refuses_a_secret_that_the_service_would_refuse_in_a_strict_shell(
        monkeypatch, capsys, reached, strict_shell, environment, variable, value) -> None:
    """A public salt would store an ``email_hash`` that the service never finds, and that anyone can guess."""
    monkeypatch.setenv("ENVIRONMENT", environment)
    monkeypatch.setenv("USER_SERVICE_ENV", environment)
    monkeypatch.setenv(variable, value)
    assert cli.main(list(ARGS)) == 1
    out, err = capsys.readouterr()
    assert (out, reached) == ("", [])
    last = err.splitlines()[-1]
    assert last.startswith("provision_clinician: ") and f"- {variable} is " in last


def test_mvp_218_the_cli_opens_the_database_from_a_safe_strict_shell(capsys, reached, strict_shell) -> None:
    assert cli.main(list(ARGS)) == 1
    assert len(reached) == 1 and capsys.readouterr().err.splitlines()[-1] == "provision_clinician: failed (RuntimeError)"


def test_mvp_218_the_cli_opens_the_database_with_a_good_key(capsys, reached) -> None:
    assert cli.main(list(ARGS)) == 1
    assert len(reached) == 1 and capsys.readouterr().err.splitlines()[-1] == "provision_clinician: failed (RuntimeError)"
