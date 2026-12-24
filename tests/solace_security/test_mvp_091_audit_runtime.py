"""MVP-091 / MVP-345: audit() details allow-list, full-field hash, never-raise and strict retry policy."""
from __future__ import annotations

import asyncio
import contextlib
import enum
import gc
import importlib
import json
import math
import subprocess
import sys
import time
import uuid
import weakref

import pytest
from prometheus_client import REGISTRY
from structlog.contextvars import bound_contextvars
from structlog.testing import capture_logs

import solace_security.audit_runtime as ar
from solace_security.audit import AuditEventType, AuditOutcome, AuditSettings

KEY = "audit-key-A-" + "a" * 32
OLD_KEY = "audit-key-B-" + "b" * 32


def _failures(service):
    return REGISTRY.get_sample_value("solace_audit_write_failures_total", {"service": service}) or 0.0


async def _audit(**overrides):
    kwargs = {"actor_id": "u", "actor_type": "user", "action": "GET /x", "outcome": AuditOutcome.SUCCESS,
              "resource_type": "t", **overrides}
    return await ar.audit(AuditEventType.PHI_READ, **kwargs)


@pytest.fixture(autouse=True)
def _clean_runtime(monkeypatch):
    monkeypatch.setenv("AUDIT_HMAC_KEY", KEY)
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "[]")
    ar.reset_audit_runtime()
    yield
    ar.reset_audit_runtime()


class _BrokenPool:
    def __init__(self):
        self.calls = 0
        self.at = []

    def acquire(self, **_kw):
        self.calls += 1
        self.at.append(time.monotonic())
        raise ConnectionError("db down at 10.0.0.1")


class _HungPool:
    """acquire() ignores its timeout and never gives a connection."""

    def __init__(self):
        self.calls = 0

    def acquire(self, **_kw):
        self.calls += 1
        return self

    async def __aenter__(self):
        await asyncio.Event().wait()

    async def __aexit__(self, *exc):
        return None


# --- details -------------------------------------------------------------------------------------------------------


def test_mvp_091_details_allow_list_drops_and_redacts():
    details = {"route": "/api/v1/x/{id}", "status_code": 200, "mfa": True,
               "message": "I want to die", "reason_code": "has a space"}
    assert ar.sanitize_details(details) == {
        "route": "/api/v1/x/{id}", "status_code": 200, "mfa": True, "reason_code": "[REDACTED]",
    }


def test_mvp_091_the_allowed_detail_keys_are_the_agreed_ones():
    """A lost key drops evidence without a trace; a new one can let free text in. Both need a decision."""
    assert ar.ALLOWED_DETAIL_KEYS == {
        "route", "method", "status_code", "reason_code", "count", "stores", "service", "channel", "template_id",
        "level", "categories", "attempt", "mfa", "amr", "erasure_request_id", "alert_id", "kid", "role", "on_call",
        "backup", "consent_type", "consent_version", "granted", "via_service", "sid",
        "on_behalf_of",
    }


class _Level(str, enum.Enum):
    HIGH = "HIGH"


@pytest.mark.parametrize(("value", "stored"), [
    ("ok\n", "[REDACTED]"),  # "$" would accept the newline
    ("a" * 128, "a" * 128),
    ("a" * 129, "[REDACTED]"),
    ("caf\u00e9", "[REDACTED]"),
    ("\ud800", "[REDACTED]"),
    ("", ""),
    (_Level.HIGH, "HIGH"),
    (2**63 - 1, 2**63 - 1),
    pytest.param(10**5000, "[REDACTED]", id="huge"),  # json.dumps refuses it, which would lose the row
])
def test_mvp_091_detail_values_are_codes_and_bounded_numbers(value, stored):
    result = ar.sanitize_details({"level": value})
    assert result == {"level": stored}
    assert type(result["level"]) is type(stored)


@pytest.mark.parametrize("value", [None, 1.5, float("nan"), ["a"], {"a": 1}, b"a"])
def test_mvp_091_other_types_are_dropped_and_only_the_key_is_logged(value):
    with capture_logs() as logs:
        assert ar.sanitize_details({"route": "/x", "count": value, "I want to die": "secret-value"}) == {"route": "/x"}
    [line] = [entry for entry in logs if entry["event"] == "audit_details_key_dropped"]
    assert line["log_level"] == "warning"
    assert "count" in line["keys"]
    assert "secret-value" not in repr(line) and "want to die" not in repr(line)


@pytest.mark.parametrize("details", [None, {}, "text", 3])
def test_mvp_091_no_details_is_an_empty_object(details):
    assert ar.sanitize_details(details) == {}


# --- hash and keys -------------------------------------------------------------------------------------------------


def test_mvp_345_event_hash_covers_every_field():
    key = b"k" * 32
    base = {
        "chain_seq": 1, "event_id": "e", "occurred_at": "2026-10-18T00:00:00.000000+00:00",
        "writer_service": "s", "event_type": "phi_read", "actor_id": "a", "actor_type": "user",
        "action": "GET /x", "outcome": "success", "resource_type": "r", "resource_id": None,
        "subject_user_id": None, "request_id": None, "correlation_id": None,
        "details_sha256": "0" * 64, "hmac_key_id": "kid",
    }
    digest = ar.compute_event_hash(base, None, key)
    for field in base:
        changed = dict(base, **{field: 2 if field == "chain_seq" else "changed"})
        assert ar.compute_event_hash(changed, None, key) != digest, field
    assert ar.compute_event_hash(base, "f" * 64, key) != digest
    assert ar.compute_event_hash(base, None, b"x" * 32) != digest


def test_mvp_345_the_stored_format_is_fixed():
    """Literal values, computed outside this module: with another format, no row already stored would verify."""
    fields = {
        "chain_seq": 1, "event_id": "00000000-0000-4000-8000-000000000001",
        "occurred_at": "2026-10-18T09:08:07.000600+00:00", "writer_service": "svc-0", "event_type": "phi_read",
        "actor_id": "u-1", "actor_type": "user", "action": "GET /api/v1/x/{id}", "outcome": "success",
        "resource_type": "memory_context", "resource_id": None, "subject_user_id": None, "request_id": None,
        "correlation_id": None, "hmac_key_id": "aa6e9dbf9175",
        "details_sha256": "afcf42a8b26a217650edbed32c1bc0df2bc39c9efae846972cf8786925871a81",
    }
    first = "60677f074d1b7011abdc7944efe32f066b5644bb40fd59786ea82ec85af33a37"
    assert ar.AuditKeyring.key_id_for(KEY) == "aa6e9dbf9175"
    assert ar.compute_event_hash(fields, None, KEY.encode()) == first
    second = {**fields, "chain_seq": 2, "event_id": "00000000-0000-4000-8000-000000000002",
              "request_id": "r-\u00e9", "subject_user_id": "11111111-2222-4333-8444-555555555555"}
    assert ar.compute_event_hash(second, first, KEY.encode()) == (
        "cd4e99b692923e3d69924b194da48f2309f516497c6705176ebf9521e58f0e3a")


async def test_mvp_345_the_details_are_stored_in_the_fixed_format():
    writer = ar.AuditWriter("svc-0", _BrokenPool(), ar.AuditKeyring.from_keys(KEY))
    record = writer._prepare(AuditEventType.PHI_READ, actor_id="u-1", actor_type="user", action="GET /x",
                             outcome=AuditOutcome.SUCCESS, resource_type="t",
                             details={"status_code": 200, "route": "/api/v1/x/{id}", "mfa": True})
    assert record["details"] == '{"mfa":true,"route":"/api/v1/x/{id}","status_code":200}'
    assert record["details_sha256"] == "afcf42a8b26a217650edbed32c1bc0df2bc39c9efae846972cf8786925871a81"


@pytest.mark.parametrize("key", ["k" * 32, "\u00e9" * 16, " " + "k" * 32])
def test_mvp_091_a_key_of_32_bytes_is_long_enough(key):
    """The limit counts UTF-8 bytes, not characters, for the active key and for a retired one."""
    keyring = ar.AuditKeyring.from_keys(key, retired=[OLD_KEY])
    assert keyring.active_key == key.encode()
    assert ar.AuditKeyring.from_keys(OLD_KEY, retired=[key]).key_for(ar.AuditKeyring.key_id_for(key)) == key.encode()


@pytest.mark.parametrize("key", ["k" * 31, "\u00e9" * 15 + "k"])
def test_mvp_091_a_key_of_31_bytes_is_too_short(key):
    with pytest.raises(ar.AuditConfigError):
        ar.AuditKeyring.from_keys(key)
    with pytest.raises(ar.AuditConfigError):
        ar.AuditKeyring.from_keys(OLD_KEY, retired=[key])


def test_mvp_351_keyring_names_keys_without_showing_them():
    keyring = ar.AuditKeyring.from_keys(KEY, retired=[OLD_KEY])
    assert keyring.active_key_id == keyring.key_id_for(KEY)
    assert len(keyring.active_key_id) == 12
    assert keyring.key_for(keyring.key_id_for(OLD_KEY)) == OLD_KEY.encode()
    assert keyring.key_for("0" * 12) is None
    for text in (repr(keyring), str(keyring), repr(ar.AuditWriter("svc-x", None, keyring))):
        assert KEY not in text and OLD_KEY not in text


def test_mvp_351_settings_read_the_retired_keys_and_do_not_show_keys(monkeypatch):
    assert AuditSettings.model_fields["hmac_retired_keys_json"].default == "[]"
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", f'["{OLD_KEY}"]')
    settings = AuditSettings()
    assert settings.hmac_retired_keys_json == f'["{OLD_KEY}"]'
    assert KEY not in repr(settings) and OLD_KEY not in repr(settings)


# --- configuration -------------------------------------------------------------------------------------------------


def _assert_no_secret(exc: BaseException, *secrets: str) -> None:
    text = str(exc) + repr(exc) + repr(exc.__cause__) + repr(exc.__context__)
    for secret in secrets:
        assert secret not in text


async def test_mvp_091_short_hmac_key_is_a_config_error(monkeypatch):
    monkeypatch.setenv("AUDIT_HMAC_KEY", "short")
    with pytest.raises(ar.AuditConfigError) as exc:
        await ar.configure_service_audit("svc-x", _BrokenPool())
    assert "short" not in str(exc.value)


@pytest.mark.parametrize("environment", ["production", "staging", "development", "test"])
@pytest.mark.parametrize("key", [None, "", " " * 40, "Zq" * 15 + "Z", "Zq" * 15 + "Z" + " " * 9])
async def test_mvp_091_no_environment_starts_audit_without_a_real_key(monkeypatch, tmp_path, environment, key):
    """C-4: this task's half. The runtime refuses to start on this error (WS-04.10)."""
    monkeypatch.chdir(tmp_path)  # AuditSettings also reads ./.env
    monkeypatch.setenv("ENVIRONMENT", environment)
    if key is None:
        monkeypatch.delenv("AUDIT_HMAC_KEY")
    else:
        monkeypatch.setenv("AUDIT_HMAC_KEY", key)
    with pytest.raises(ar.AuditConfigError, match="AUDIT_HMAC_KEY") as exc:
        await ar.configure_service_audit("svc-x", _BrokenPool())
    _assert_no_secret(exc.value, "ZqZq")
    assert (await ar.verify_chain()).reason == "not_configured"


@pytest.mark.parametrize("value", ["", "  ", "[]"])
async def test_mvp_351_blank_retired_keys_mean_none(monkeypatch, value):
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", value)
    pool = _BrokenPool()
    await ar.configure_service_audit("svc-x", pool)
    assert pool.calls == 0  # it runs no query


@pytest.mark.parametrize("value", [
    "[\"ZqZqZq", "{\"a\": \"ZqZqZq\"}", "\"ZqZqZq\"", "[\"ZqZqZq\"]", "[1]", "[null]", "null",
    pytest.param("[" * 100_000, id="nested"),
    '["' + "Zq" * 20 + '\\ud800"]',
])
async def test_mvp_351_invalid_retired_keys_are_a_config_error(monkeypatch, value):
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", value)
    with pytest.raises(ar.AuditConfigError, match="AUDIT_HMAC_RETIRED_KEYS_JSON") as exc:
        await ar.configure_service_audit("svc-x", _BrokenPool())
    _assert_no_secret(exc.value, "ZqZq")


async def test_mvp_091_a_bad_audit_setting_does_not_echo_the_key(monkeypatch):
    """The settings error quotes its input, which holds the key."""
    monkeypatch.setenv("AUDIT_RETENTION_DAYS", "ZqZqZq")
    with pytest.raises(ar.AuditConfigError) as exc:
        await ar.configure_service_audit("svc-x", _BrokenPool())
    _assert_no_secret(exc.value, KEY, "ZqZq")


@pytest.mark.parametrize(("name", "pool"), [("svc-x", None), ("", _BrokenPool()), ("  ", _BrokenPool())])
async def test_mvp_091_audit_needs_a_service_name_and_a_pool(name, pool):
    with pytest.raises(ar.AuditConfigError):
        await ar.configure_service_audit(name, pool)


async def test_mvp_091_the_trail_cannot_be_switched_off_by_the_legacy_flag(monkeypatch):
    monkeypatch.setenv("AUDIT_ENABLED", "false")
    pool = _BrokenPool()
    await ar.configure_service_audit("svc-x", pool)
    await _audit()
    assert pool.calls == 1


async def test_mvp_353_failure_series_exists_before_the_first_failure():
    """increase() misses the first failure of a series that is born at 1."""
    await ar.configure_service_audit("svc-born-at-zero", _BrokenPool())
    assert REGISTRY.get_sample_value("solace_audit_write_failures_total", {"service": "svc-born-at-zero"}) == 0.0


# --- audit() never raises ------------------------------------------------------------------------------------------


async def test_mvp_091_audit_never_raises_when_unconfigured():
    ar.reset_audit_runtime()
    before = _failures("unconfigured")
    result = await ar.audit(AuditEventType.PHI_READ, actor_id="u", actor_type="user", action="GET /x",
                            outcome=AuditOutcome.SUCCESS, resource_type="t")
    assert result is None
    assert _failures("unconfigured") == before + 1


async def test_mvp_091_unconfigured_is_counted_every_time_and_logged_once():
    before = _failures("unconfigured")
    with capture_logs() as logs:
        for _ in range(3):
            await _audit()
    assert _failures("unconfigured") == before + 3
    assert [entry["event"] for entry in logs] == ["audit_unconfigured"]


@pytest.mark.parametrize(("env", "attempts"), [("production", 4), ("test", 1)])
async def test_mvp_091_failure_policy_by_environment(monkeypatch, env, attempts):
    monkeypatch.setenv("ENVIRONMENT", env)
    monkeypatch.setenv("AUDIT_HMAC_KEY", "k" * 40)
    monkeypatch.setenv("AUDIT_HMAC_RETIRED_KEYS_JSON", "[]")
    pool = _BrokenPool()
    ar.reset_audit_runtime()
    await ar.configure_service_audit("svc-x", pool)
    before = _failures("svc-x")
    await ar.audit(AuditEventType.PHI_READ, actor_id="u", actor_type="user", action="GET /x",
                   outcome=AuditOutcome.SUCCESS, resource_type="t")
    assert pool.calls == attempts
    assert _failures("svc-x") == before + 1
    ar.reset_audit_runtime()


@pytest.mark.parametrize(("env", "strict", "attempts"), [
    ("test", True, 4),  # the service's own environment is strict
    ("staging", False, 4),  # the bare one is: an argument cannot relax it
    ("staging", None, 4),
    ("test", False, 1),
])
async def test_mvp_091_strict_is_the_argument_or_the_environment(monkeypatch, env, strict, attempts):
    monkeypatch.setenv("ENVIRONMENT", env)
    pool = _BrokenPool()
    await ar.configure_service_audit("svc-x", pool, strict=strict)
    await _audit()
    assert pool.calls == attempts


async def test_mvp_091_strict_backs_off_between_attempts():
    pool = _BrokenPool()
    await ar.configure_service_audit("svc-x", pool, strict=True)
    await _audit()
    gaps = [later - earlier for earlier, later in zip(pool.at, pool.at[1:], strict=False)]
    assert len(gaps) == 3
    for gap, wanted in zip(gaps, (0.05, 0.1, 0.2), strict=True):
        assert gap >= wanted - 0.005


@pytest.mark.parametrize(("strict", "level"), [(True, "critical"), (False, "warning")])
async def test_mvp_091_a_lost_row_is_logged_without_the_error_text_or_the_ids(strict, level):
    await ar.configure_service_audit("svc-x", _BrokenPool(), strict=strict)
    with capture_logs() as logs:
        await _audit(actor_id="actor-7", resource_id="resource-7")
    [line] = logs
    assert (line["event"], line["log_level"], line["service"]) == ("audit_write_failed", level, "svc-x")
    assert (line["error_type"], line["event_type"]) == ("ConnectionError", "phi_read")
    for text in ("10.0.0.1", "actor-7", "resource-7"):
        assert text not in repr(line)


class _Unprintable:
    def __str__(self):
        raise ValueError("no text")


async def test_mvp_091_input_that_cannot_be_read_is_counted_not_raised():
    await ar.configure_service_audit("svc-x", _BrokenPool())
    before = _failures("svc-x")
    assert await _audit(actor_id=_Unprintable()) is None
    assert _failures("svc-x") == before + 1


async def test_mvp_091_a_hung_database_does_not_hold_the_caller():
    await ar.configure_service_audit("svc-x", _HungPool(), strict=True)
    before = _failures("svc-x")
    started = time.monotonic()
    await _audit()
    assert time.monotonic() - started < 5.0
    assert _failures("svc-x") == before + 1


class _NotesTheTimeout:
    def __init__(self):
        self.timeouts = []

    def acquire(self, *, timeout=None):
        self.timeouts.append(timeout)
        raise ConnectionError("exhausted")


async def test_mvp_091_no_acquire_waits_without_a_limit():
    """An exhausted pool must not hold a direct AuditWriter.write or a check of the chain for ever."""
    pool, keyring = _NotesTheTimeout(), ar.AuditKeyring.from_keys(KEY)
    with pytest.raises(ConnectionError):
        await ar.AuditWriter("svc-x", pool, keyring).write(
            AuditEventType.PHI_READ, actor_id="u", actor_type="user", action="GET /x", outcome=AuditOutcome.SUCCESS,
            resource_type="t")
    with pytest.raises(ConnectionError):
        await ar.verify_chain_on(pool, keyring)
    assert pool.timeouts == [2.0, 10.0]


class _FailsAt:
    """A pool with one connection that notes its calls; the call named ``step`` fails."""

    def __init__(self, step, error):
        self._step, self._error, self.calls = step, error, []

    def _note(self, name):
        self.calls.append(name)
        if name == self._step:
            raise self._error

    @contextlib.asynccontextmanager
    async def acquire(self, **_kw):
        try:
            yield self
        finally:
            self.calls.append("release")

    def transaction(self, **_kw):
        return self

    async def start(self):
        self._note("start")

    async def commit(self):
        self._note("commit")

    async def rollback(self):
        self._note("rollback")

    async def execute(self, *_args):
        self._note("execute")

    async def fetchval(self, *_args):
        self._note("fetchval")
        return 1

    async def fetchrow(self, *_args):
        return None

    def terminate(self):
        self.calls.append("terminate")


@pytest.mark.parametrize("error", [asyncio.CancelledError, TimeoutError, ConnectionError, ValueError])
@pytest.mark.parametrize("step", ["start", "execute", "fetchval", "commit"])
async def test_mvp_346_a_write_that_fails_gives_its_connection_up_at_once(step, error):
    """No ROLLBACK, whose answer may never come, and no reset by the pool, which waits up to 2 s for one."""
    pool = _FailsAt(step, error())
    writer = ar.AuditWriter("svc-x", pool, ar.AuditKeyring.from_keys(KEY))
    with pytest.raises(error):
        await writer.write(AuditEventType.PHI_READ, actor_id="u", actor_type="user", action="GET /x",
                           outcome=AuditOutcome.SUCCESS, resource_type="t")
    assert pool.calls[-3:] == [step, "terminate", "release"]


async def test_mvp_346_a_write_that_lands_keeps_its_connection():
    pool = _FailsAt(None, None)
    writer = ar.AuditWriter("svc-x", pool, ar.AuditKeyring.from_keys(KEY))
    assert await writer.write(AuditEventType.PHI_READ, actor_id="u", actor_type="user", action="GET /x",
                              outcome=AuditOutcome.SUCCESS, resource_type="t") == 1
    assert pool.calls[-2:] == ["commit", "release"]


async def test_mvp_091_a_cancelled_caller_does_not_cancel_the_write():
    pool = _BrokenPool()
    await ar.configure_service_audit("svc-x", pool, strict=True)
    before = _failures("svc-x")
    caller = asyncio.create_task(_audit())
    while not pool.calls:
        await asyncio.sleep(0)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    async with asyncio.timeout(5):
        while _failures("svc-x") == before:
            await asyncio.sleep(0.01)
    assert pool.calls == 4  # the retries went on without the caller


def test_mvp_091_a_write_cut_off_by_the_loop_closing_is_counted():
    before = _failures("svc-x")

    async def serve():
        await ar.configure_service_audit("svc-x", _HungPool())
        caller = asyncio.create_task(_audit())
        await asyncio.sleep(0.05)
        caller.cancel()

    asyncio.run(serve())  # cancels what is still running
    assert _failures("svc-x") == before + 1


# --- record --------------------------------------------------------------------------------------------------------


async def test_mvp_091_ids_come_from_the_log_context(monkeypatch):
    seen = {}

    async def append(self, record):
        seen.update(record)
        return 1

    monkeypatch.setattr(ar.AuditWriter, "_append", append)
    await ar.configure_service_audit("svc-x", _BrokenPool())
    with bound_contextvars(request_id="req-1", correlation_id="cor-1"):
        await _audit()
    assert (seen["request_id"], seen["correlation_id"]) == ("req-1", "cor-1")


@pytest.mark.parametrize(("overrides", "field", "stored"), [
    ({"action": "a" * 200}, "action", "a" * 128),
    ({"actor_id": "a" * 200}, "actor_id", "a" * 128),
    ({"resource_type": "a" * 200}, "resource_type", "a" * 64),
    ({"resource_id": "a" * 200}, "resource_id", "a" * 128),
    ({"request_id": "a" * 200}, "request_id", "a" * 128),
    ({"correlation_id": "a" * 200}, "correlation_id", "a" * 128),
    ({"outcome": "a" * 200}, "outcome", "a" * 16),
    ({"resource_id": "a\x00b\ud800c"}, "resource_id", "a\ufffdb\ufffdc"),
    ({"actor_id": uuid.UUID(int=5)}, "actor_id", str(uuid.UUID(int=5))),
    ({"actor_id": None}, "actor_id", "unknown"),
    ({"resource_id": None}, "resource_id", None),
    ({"actor_type": "robot"}, "actor_type", "system"),
    ({"outcome": AuditOutcome.DENIED}, "outcome", "denied"),
])
async def test_mvp_091_every_text_fits_its_column(overrides, field, stored):
    writer = ar.AuditWriter("svc-x", _BrokenPool(), ar.AuditKeyring.from_keys(KEY))
    kwargs = {"actor_id": "u", "actor_type": "user", "action": "GET /x", "outcome": AuditOutcome.SUCCESS,
              "resource_type": "t", **overrides}
    assert writer._prepare(AuditEventType.PHI_READ, **kwargs)[field] == stored


@pytest.mark.parametrize(("subject", "details", "stored", "reason"), [
    ("11111111-2222-4333-8444-555555555555", None, "11111111-2222-4333-8444-555555555555", None),
    (uuid.UUID(int=5), None, str(uuid.UUID(int=5)), None),
    (None, None, None, None),
    ("ana@example.test", None, None, "subject_not_a_uuid"),
    ("", None, None, "subject_not_a_uuid"),
    # int() accepts the underscore, so uuid.UUID() alone would name another person.
    ("1_111111-2222-4333-8444-555555555555", None, None, "subject_not_a_uuid"),
    ("x", {"reason_code": "bad_password"}, None, "bad_password,subject_not_a_uuid"),
    ("x", {"reason_code": "r" * 128}, None, "r" * 109 + ",subject_not_a_uuid"),
])
async def test_mvp_091_a_subject_that_is_no_uuid_does_not_lose_the_row(subject, details, stored, reason):
    writer = ar.AuditWriter("svc-x", _BrokenPool(), ar.AuditKeyring.from_keys(KEY))
    record = writer._prepare(AuditEventType.PHI_READ, actor_id="u", actor_type="user", action="GET /x",
                             outcome=AuditOutcome.SUCCESS, resource_type="t", subject_user_id=subject,
                             details=details)
    assert record["subject_user_id"] == stored
    assert json.loads(record["details"]).get("reason_code") == reason
    assert "ana@example.test" not in repr(record)


# --- verify_chain, gauges, module ----------------------------------------------------------------------------------


async def test_mvp_091_verify_chain_unconfigured_is_not_ok():
    assert await ar.verify_chain() == ar.ChainVerification(
        ok=False, checked=0, first_bad_seq=None, reason="not_configured", tip_seq=None, tip_hash=None)


def test_mvp_091_gauges_start_as_unknown_and_survive_a_second_import():
    """0 means "chain broken": the services that import this module and never verify must not export it."""
    code = (
        "import importlib, math, sys\n"
        "from prometheus_client import REGISTRY\n"
        "import solace_security\n"
        "assert 'solace_security.audit_runtime' not in sys.modules, 'python -m would load it twice'\n"
        "import solace_security.audit_runtime as ar\n"
        "names = ('solace_audit_chain_verify_ok', 'solace_audit_chain_tip_seq')\n"
        "assert all(math.isnan(REGISTRY.get_sample_value(n)) for n in names)\n"
        "ar.AUDIT_CHAIN_VERIFY_OK.set(1)\n"
        "importlib.reload(ar)\n"
        "assert REGISTRY.get_sample_value(names[0]) == 1.0\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)  # noqa: S603
    assert done.returncode == 0, done.stderr


async def test_mvp_091_a_failing_counter_does_not_reach_the_caller(monkeypatch):
    metrics = importlib.import_module("solace_infrastructure.runtime.metrics")
    await ar.configure_service_audit("svc-x", _BrokenPool())
    monkeypatch.setattr(metrics, "AUDIT_WRITE_FAILURES", None)
    assert await _audit() is None
    ar.reset_audit_runtime()
    assert await _audit() is None
    assert math.isfinite(_failures("svc-x"))


# --- bounded() -----------------------------------------------------------------------------------------------------


async def test_bounded_returns_in_time_and_lets_the_work_finish():
    finished = asyncio.Event()

    async def slow():
        await asyncio.sleep(0.3)
        finished.set()

    started = time.monotonic()
    assert await ar.bounded(slow(), seconds=0.05) is None
    assert time.monotonic() - started < 0.25
    assert not finished.is_set()
    await asyncio.wait_for(finished.wait(), 5)


async def test_bounded_keeps_the_work_alive():
    """The event loop itself keeps only weak references to its tasks."""
    task = None

    async def parked():
        nonlocal task
        task = weakref.ref(asyncio.current_task())
        await asyncio.get_running_loop().create_future()

    await ar.bounded(parked(), seconds=0.01)
    gc.collect()
    assert task() is not None
    task().cancel()


async def test_bounded_returns_as_soon_as_the_work_is_done():
    started = time.monotonic()
    await ar.bounded(asyncio.sleep(0), seconds=5)
    assert time.monotonic() - started < 1


async def test_bounded_lets_a_cancellation_out_and_keeps_the_work():
    release, finished = asyncio.Event(), asyncio.Event()

    async def work():
        await release.wait()
        finished.set()

    caller = asyncio.create_task(ar.bounded(work(), seconds=5))
    await asyncio.sleep(0.01)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    release.set()
    await asyncio.wait_for(finished.wait(), 5)


async def test_bounded_swallows_and_logs_an_error_by_type_only():
    async def broken():
        raise ValueError("patient text")

    with capture_logs() as logs:
        await ar.bounded(broken())
        await asyncio.sleep(0)
    [line] = logs
    assert (line["event"], line["log_level"], line["error_type"]) == ("bounded_task_failed", "warning", "ValueError")
    assert "patient text" not in repr(line)
