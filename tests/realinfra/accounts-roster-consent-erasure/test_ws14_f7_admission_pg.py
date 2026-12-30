"""WS-14.F7 on the migrated schema: the list of the pilot, the accounts that it lets in, and the operator command."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import uuid4

import asyncpg
import pytest

from solace_security.audit_runtime import AuditKeyring, verify_chain_on
from solace_security.phi_codec import get_phi_codec

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]
REPO = Path(__file__).resolve().parents[3]
SERVICE = REPO / "services" / "user-service"  # see test_mvp_105_provision_cli_pg.py
ENCRYPTION = ("ENCRYPTION_MASTER_KEY", "ENCRYPTION_SEARCH_HASH_SALT", "ENCRYPTION_KEY_ID")


def _address() -> str:
    return f"pat-{uuid4().hex[:10]}@example.com"


def _hash(email: str) -> str:
    return get_phi_codec().search_hash(email, purpose="users.email")


def _run(pg_migrated, *args: str, stdin: str = "", key: str = "k" * 40, **more: str) -> subprocess.CompletedProcess[str]:
    parts = urlsplit(pg_migrated.dsn_app)
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "PATH", "TEMP", "TMP") if k in os.environ}
    env.update(PYTHONPATH=os.pathsep.join([str(SERVICE), str(REPO), str(REPO / "src")]), ENVIRONMENT="test",
               POSTGRES_HOST=parts.hostname, POSTGRES_PORT=str(parts.port), POSTGRES_USER=unquote(parts.username),
               POSTGRES_PASSWORD=unquote(parts.password), POSTGRES_DATABASE=parts.path.lstrip("/"),
               POSTGRES_SSL_MODE="disable", AUDIT_HMAC_KEY=key, **{name: os.environ[name] for name in ENCRYPTION})
    return subprocess.run([sys.executable, "-m", "scripts.admissions", *args], cwd=SERVICE, env=env | more, input=stdin,
                          capture_output=True, text=True, timeout=120)


def _facts(line: str) -> dict[str, str]:
    return dict(part.split("=", 1) for part in line.split(" "))


def _admit(pg_migrated, *addresses: str, operator: str = "op.one") -> list[dict[str, str]]:
    out = _run(pg_migrated, "admit", "--addresses", "-", "--operator", operator, stdin="\n".join(addresses))
    assert out.returncode == 0, out.stderr[-800:]
    return [_facts(line) for line in out.stdout.splitlines()]


def _service(us, *, admitted_only: bool = True):
    repo, svc_mod = us.mod("infrastructure.postgres_repository"), us.mod("domain.service")
    links, factors = us.mod("infrastructure.oauth_account_repository"), us.mod("infrastructure.mfa_repository")
    return svc_mod.UserService(
        user_repository=repo.PostgresUserRepository(), preferences_repository=repo.PostgresUserPreferencesRepository(),
        account_token_repository=repo.PostgresAccountTokenRepository(),
        oauth_account_repository=links.PostgresOAuthAccountRepository(), mfa_repository=factors.PostgresMFARepository(),
        erasure_request_repository=repo.PostgresErasureRequestRepository(), admitted_only=admitted_only)


async def _register(svc, email: str, **more):
    return await svc.create_user(email=email, password_hash="argon2-synthetic", display_name="Pat",
                                 send_verification_email=False, **more)


# ----------------------------------------------------------------------------------------------------- the account


async def test_ws14_f7_only_an_admitted_address_gets_an_account(us, pg_migrated, cpm_default, superuser_conn) -> None:
    svc, admitted, stranger = _service(us), _address(), _address()
    _admit(pg_migrated, admitted.upper())  # as an operator may type it
    refused = await _register(svc, stranger)
    assert (refused.success, refused.error_code, refused.user, refused.user_id) == (False, "NOT_ADMITTED", None, None)
    assert (await _register(svc, admitted)).success
    assert [await superuser_conn.fetchval("SELECT count(*) FROM users WHERE email_hash = $1", _hash(email))
            for email in (admitted, stranger)] == [1, 0]
    assert (await _register(svc, admitted)).error_code == "EMAIL_EXISTS"


async def test_ws14_f7_a_known_address_that_is_not_admitted_answers_like_a_stranger(us, cpm_default, seed_user) -> None:
    email = _address()
    await seed_user(email=email, role="user", status="active", locale="en-US")
    assert (await _register(_service(us), email)).error_code == "NOT_ADMITTED"


async def test_ws14_f7_a_refused_sign_in_with_google_stores_nothing(us, cpm_default, superuser_conn) -> None:
    repo, subject = us.mod("infrastructure.repository"), f"sub-{uuid4().hex}"
    refused = await _register(_service(us), _address(), external_identity=repo.ExternalIdentity("google", subject))
    assert refused.error_code == "NOT_ADMITTED"
    assert await superuser_conn.fetchval("SELECT count(*) FROM oauth_accounts WHERE provider_user_id = $1", subject) == 0


async def test_ws14_f7_an_open_service_does_not_ask_the_list(us, cpm_default) -> None:
    assert (await _register(_service(us, admitted_only=False), _address())).success


async def test_ws14_f7_the_refusal_takes_the_statements_of_a_known_address(us, pg_migrated, cpm_default, monkeypatch) -> None:
    """The time of the answer must not tell who is on the list: as many trips to the database, and as much encryption."""
    postgres = us.mod("infrastructure.postgres_repository")
    svc, known = _service(us), _address()
    _admit(pg_migrated, known)
    assert (await _register(svc, known)).success
    trips: list[str] = []
    real = postgres.ConnectionPoolManager.transaction

    class _Counted:
        def __init__(self, conn):
            self._conn = conn

        def __getattr__(self, name):
            trips.append(name)
            return getattr(self._conn, name)

    import contextlib

    @contextlib.asynccontextmanager
    async def _transaction(name):
        async with real(name) as conn:
            yield _Counted(conn)

    monkeypatch.setattr(postgres.ConnectionPoolManager, "transaction", _transaction)
    counted = []
    for email in (known, _address()):
        trips.clear()
        await _register(svc, email)
        counted.append(list(trips))
    assert counted[0] == counted[1] != []


async def test_ws14_f7_withdrawing_keeps_the_account_and_says_so(us, pg_migrated, cpm_default, superuser_conn) -> None:
    svc, email, unused = _service(us), _address(), _address()
    first, second = _admit(pg_migrated, email, unused)
    account = (await _register(svc, email)).user
    out = _run(pg_migrated, "withdraw", "--number", first["number"], "--number", second["number"], "--operator", "op.two")
    assert out.returncode == 0, out.stderr[-500:]
    assert [_facts(line) for line in out.stdout.splitlines()] == [
        {"number": first["number"], "result": "withdrawn", "account": "exists"},
        {"number": second["number"], "result": "withdrawn", "account": "none"}]
    assert "1 of them has an account, which stays open" in out.stderr.splitlines()[-1]
    assert await svc.get_user(account.user_id) is not None
    assert (await _register(svc, unused)).error_code == "NOT_ADMITTED"
    again = _run(pg_migrated, "withdraw", "--number", first["number"], "--operator", "op.two")
    assert (again.returncode, _facts(again.stdout.strip())) == (0, {"number": first["number"], "result": "not_on_the_list"})


@pytest.mark.parametrize("by", ["number", "email"])
async def test_ws14_f7_a_registration_waits_for_an_open_withdrawal_and_is_refused(
        us, cpm_default, superuser_conn, by) -> None:
    """The withdrawal says that there is no account, so none may come out of a registration that ran beside it."""
    svc, email, started = _service(us), _address(), []
    admissions = us.mod("infrastructure.admission_repository").PostgresAdmissionRepository("op.one")

    async def written(_number) -> None:
        pass

    async def register_meanwhile(_number) -> None:  # the row is deleted, and the delete is not committed
        started.append(asyncio.create_task(_register(svc, email)))
        await asyncio.wait(started, timeout=1)

    number = (await admissions.admit(email, audit=written)).number
    withdrawn = await admissions.withdraw(**{by: {"number": number, "email": email}[by]}, audit=register_meanwhile)
    registered = await asyncio.wait_for(started[0], 30)
    accounts = await superuser_conn.fetchval("SELECT count(*) FROM users WHERE email_hash = $1", _hash(email))
    assert (withdrawn.changed, withdrawn.has_account, registered.error_code, accounts) == (True, False, "NOT_ADMITTED", 0)


@pytest.mark.parametrize("by", ["number", "email"])
async def test_ws14_f7_a_withdrawal_waits_for_an_open_registration_and_counts_its_account(us, cpm_default, by) -> None:
    repo, email = us.mod("infrastructure.repository"), _address()
    svc, stored, finish = _service(us), asyncio.Event(), asyncio.Event()
    admissions = us.mod("infrastructure.admission_repository").PostgresAdmissionRepository("op.one")
    link = svc._oauth_accounts.link

    async def slow_link(*args, **kwargs):  # the account is stored, and not committed
        stored.set()
        await finish.wait()
        return await link(*args, **kwargs)

    async def written(_number) -> None:
        pass

    svc._oauth_accounts.link = slow_link
    number = (await admissions.admit(email, audit=written)).number
    registration = asyncio.create_task(
        _register(svc, email, external_identity=repo.ExternalIdentity("google", f"sub-{uuid4().hex}")))
    await asyncio.wait_for(stored.wait(), 30)
    withdrawal = asyncio.create_task(admissions.withdraw(**{by: {"number": number, "email": email}[by]}, audit=written))
    await asyncio.wait([withdrawal], timeout=1)
    finish.set()
    registered, withdrawn = await asyncio.wait_for(asyncio.gather(registration, withdrawal), 30)
    assert (registered.success, withdrawn.changed, withdrawn.has_account) == (True, True, True)


async def test_ws14_f7_an_erased_account_takes_its_admission_with_it(us, pg_migrated, cpm_default, superuser_conn) -> None:
    """The blind index would keep the erased address linkable (as ``users.email_hash`` would)."""
    svc, email, other = _service(us), _address(), _address()
    _admit(pg_migrated, email, other)
    user = (await _register(svc, email)).user
    assert (await svc.delete_user(user.user_id)).success
    left = await superuser_conn.fetch("SELECT email_hash FROM registration_admissions WHERE email_hash = ANY($1::text[])",
                                      [_hash(email), _hash(other)])
    assert [row["email_hash"] for row in left] == [_hash(other)]
    assert (await _register(svc, email)).error_code == "NOT_ADMITTED"


async def test_ws14_f7_the_anonymisation_alone_takes_it_too(us, pg_migrated, cpm_default, superuser_conn) -> None:
    """Without a request of the user nobody has set who acts, and the row would be hidden from the delete."""
    svc, email = _service(us), _address()
    _admit(pg_migrated, email)
    user = (await _register(svc, email)).user
    assert await svc._user_repo.anonymize(user.user_id) is True
    assert await superuser_conn.fetchval(
        "SELECT count(*) FROM registration_admissions WHERE email_hash = $1", _hash(email)) == 0


async def test_ws14_f7_an_erasure_that_the_others_hear_of_takes_the_admission_too(
        us, pg_migrated, cpm_default, superuser_conn) -> None:
    class _Plane:
        async def publish(self, _event, *, conn=None):
            assert conn is not None

    svc, email = _service(us), _address()
    svc._event_plane = _Plane()
    _admit(pg_migrated, email)
    user = (await _register(svc, email)).user
    done = await svc.delete_user(user.user_id)
    assert done.success and done.erasure_request_id is not None
    assert await superuser_conn.fetchval(
        "SELECT count(*) FROM registration_admissions WHERE email_hash = $1", _hash(email)) == 0


# ------------------------------------------------------------------------------------------------------- the table


async def test_ws14_f7_the_service_cannot_read_the_list_or_admit_anybody(pg_migrated, cpm_default) -> None:
    """solace_app sees one address at a time, the one it names, and writes only for a named operator."""
    email, foreign = _address(), _hash(_address())
    _admit(pg_migrated, email, _address())
    async with cpm_default.acquire() as conn, conn.transaction():
        assert await conn.fetchval("SELECT count(*) FROM registration_admissions") == 0
        assert (await conn.execute("DELETE FROM registration_admissions")).endswith(" 0")
        await conn.execute("SELECT set_config('app.admission_email_hash', $1, true)", _hash(email))
        assert await conn.fetchval("SELECT count(*) FROM registration_admissions") == 1
    async with cpm_default.acquire() as conn:
        for operator, named, user in ((None, "op", ""), ("op", "somebody.else", ""), ("op", "op", str(uuid4()))):
            with pytest.raises(asyncpg.InsufficientPrivilegeError):
                async with conn.transaction():
                    await conn.execute("SELECT set_config('app.current_user_id', $1, true)", user)
                    if operator:
                        await conn.execute("SELECT set_config('app.admission_operator', $1, true)", operator)
                    await conn.execute(
                        "INSERT INTO registration_admissions (email_hash, admitted_by) VALUES ($1, $2)", foreign, named)
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await conn.execute("UPDATE registration_admissions SET admitted_by = 'x'")


async def test_ws14_f7_the_table_holds_blind_indexes_who_and_when_only(pg_migrated, superuser_conn) -> None:
    columns = {row["column_name"] for row in await superuser_conn.fetch(
        "SELECT column_name FROM information_schema.columns WHERE table_name = 'registration_admissions'")}
    assert columns == {"number", "email_hash", "admitted_by", "admitted_at"}
    flags = await superuser_conn.fetchrow(
        "SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE relname = 'registration_admissions'")
    assert tuple(flags) == (True, True)


# ----------------------------------------------------------------------------------------------------- the command


async def test_ws14_f7_the_command_names_numbers_and_never_an_address(pg_migrated, superuser_conn, tmp_path) -> None:
    one, two = _address(), _address()
    listed = tmp_path / "pilot.txt"
    listed.write_text(f"# the pilot\n{one}\n\n  {two.upper()}  \n{one}\n", encoding="utf-8")
    out = _run(pg_migrated, "admit", "--addresses", str(listed), "--operator", "op.one")
    assert out.returncode == 0, out.stderr[-500:]
    facts = [_facts(line) for line in out.stdout.splitlines()]
    assert [(one["line"], one["result"], one["account"]) for one in facts] == [
        ("2", "admitted", "none"), ("4", "admitted", "none"), ("5", "already_admitted", "none")]
    assert facts[0]["number"] == facts[2]["number"] != facts[1]["number"]
    rows = await superuser_conn.fetch(
        "SELECT number, email_hash, admitted_by FROM registration_admissions WHERE number = ANY($1::bigint[]) ORDER BY number",
        [int(one["number"]) for one in facts])
    assert [(row["email_hash"], row["admitted_by"]) for row in rows] == [(_hash(one), "op.one"), (_hash(two), "op.one")]
    shown = _run(pg_migrated, "list")
    assert shown.returncode == 0
    [line] = [_facts(line) for line in shown.stdout.splitlines() if _facts(line)["number"] == facts[0]["number"]]
    assert line["admitted_by"] == "op.one" and line["account"] == "none" and line["admitted_at"].endswith("Z")
    numbers = [int(_facts(line)["number"]) for line in shown.stdout.splitlines()]
    assert numbers == sorted(numbers)
    for run in (out, shown):
        text = (run.stdout + run.stderr).lower()
        assert one not in text and two not in text and _hash(one) not in text


async def test_ws14_f7_withdraw_takes_a_file_of_addresses_too(us, pg_migrated, cpm_default) -> None:
    email = _address()
    [admitted] = _admit(pg_migrated, email)
    out = _run(pg_migrated, "withdraw", "--addresses", "-", "--operator", "op.two", stdin=f"{email}\n{_address()}\n")
    assert [_facts(line) for line in out.stdout.splitlines()] == [
        {"line": "1", "number": admitted["number"], "result": "withdrawn", "account": "none"},
        {"line": "2", "result": "not_on_the_list", "account": "none"}]
    assert (await _register(_service(us), email)).error_code == "NOT_ADMITTED"


async def test_ws14_f7_withdrawing_an_address_again_still_says_that_it_has_an_account(us, pg_migrated, cpm_default) -> None:
    """The account outlives its admission, and ``list`` no longer has the row: this is the only place left to ask."""
    email = _address()
    _admit(pg_migrated, email)
    assert (await _register(_service(us), email)).success
    for result in ("withdrawn", "not_on_the_list"):
        out = _run(pg_migrated, "withdraw", "--addresses", "-", "--operator", "op.two", stdin=email)
        assert out.returncode == 0, out.stderr[-500:]
        facts = _facts(out.stdout.strip())
        assert (facts["result"], facts["account"]) == (result, "exists")
    assert out.stderr.splitlines()[-1] == (
        "admissions: 0 admissions are withdrawn; 1 of the addresses that are not on the list has an "
        "account, which stays open: a withdrawal closes none")


async def test_ws14_f7_a_file_with_one_bad_line_admits_nobody(pg_migrated, superuser_conn) -> None:
    good = _address()
    out = _run(pg_migrated, "admit", "--addresses", "-", "--operator", "op.one", stdin=f"{good}\nnot an address\n")
    assert (out.returncode, out.stdout) == (2, "")
    assert out.stderr.splitlines()[-1] == "admissions: line 2 is not an email address; nothing was changed"
    assert await superuser_conn.fetchval("SELECT count(*) FROM registration_admissions WHERE email_hash = $1", _hash(good)) == 0


async def test_ws14_f7_every_change_is_in_the_audit_chain_and_names_nobody(pg_migrated, superuser_conn, cpm_default) -> None:
    email, key = _address(), hashlib.sha256(uuid4().bytes).hexdigest()
    before = await superuser_conn.fetchval("SELECT coalesce(max(chain_seq), 0) FROM audit_events")
    out = _run(pg_migrated, "admit", "--addresses", "-", "--operator", "op.one", stdin=email, key=key)
    number = _facts(out.stdout.strip())["number"]
    assert _run(pg_migrated, "withdraw", "--number", number, "--operator", "op.two", key=key).returncode == 0
    rows = await superuser_conn.fetch(
        "SELECT chain_seq, event_type, actor_id, actor_type, action, outcome, resource_type, resource_id, subject_user_id,"
        " details::text AS details FROM audit_events WHERE chain_seq > $1 ORDER BY chain_seq", before)
    assert [(row["event_type"], row["actor_id"], row["actor_type"], row["action"], row["outcome"], row["resource_type"],
             row["resource_id"], row["subject_user_id"], json.loads(row["details"])) for row in rows] == [
        ("admin_action", operator, "system", action, "success", "registration_admission", number, None, {})
        for operator, action in (("op.one", "admit_registration"), ("op.two", "withdraw_registration"))]
    assert (await verify_chain_on(cpm_default, AuditKeyring.from_keys(key), start_seq=rows[0]["chain_seq"],
                                  end_seq=rows[-1]["chain_seq"])).ok


async def test_ws14_f7_without_an_audit_trail_nobody_is_admitted(pg_migrated, superuser_conn) -> None:
    email = _address()
    out = _run(pg_migrated, "admit", "--addresses", "-", "--operator", "op.one", stdin=email, key="")
    assert out.returncode == 1 and out.stdout == ""
    assert await superuser_conn.fetchval("SELECT count(*) FROM registration_admissions WHERE email_hash = $1", _hash(email)) == 0


@pytest.mark.parametrize("args", [
    ("admit", "--operator", "op"), ("admit", "pat@example.com", "--operator", "op"), ("admit", "--addresses", "-"),
    ("withdraw", "--operator", "op"), ("withdraw", "--number", "x", "--operator", "op"),
    ("withdraw", "--number", "1", "--addresses", "-", "--operator", "op"), ("admit", "--addresses", "-", "--operator", "a@b.example"),
    ("pat@example.com",), (),
])
async def test_ws14_f7_bad_arguments_are_refused_without_repeating_them(pg_migrated, args) -> None:
    out = _run(pg_migrated, *args)
    assert (out.returncode, out.stdout) == (2, "")
    assert "@" not in out.stderr and "Traceback" not in out.stderr


async def test_ws14_f7_reserved_domains_follow_the_setting_of_the_service(pg_migrated) -> None:
    email = f"pat-{uuid4().hex[:8]}@test.invalid"
    assert _run(pg_migrated, "admit", "--addresses", "-", "--operator", "op", stdin=email).returncode == 2
    allowed = _run(pg_migrated, "admit", "--addresses", "-", "--operator", "op", stdin=email,
                   USER_EMAIL_ALLOW_SPECIAL_USE_TLDS="invalid")
    assert allowed.returncode == 0, allowed.stderr[-500:]
