"""W3 privacy suite: a deleted account leaves nothing behind, nobody reads what is not theirs, the audit trail shows who did
and cannot be changed unseen, and no text of a crisis leaves the chat (MVP-039, WS-05.15; strict profile).
tests/e2e/expected_failures.yaml pins what W3 has not built yet, by hop and cause.

* **Erasure** is judged once, 120 s after the deletion or when all eight services have reported (D-24). ``_rows_holding``
  looks for the ids of the user, their threads and sessions in every row of every table, bytes included, and
  ``redis_keys_holding`` in the name and the value of every key. So a new table is covered, and a leftover in a column that
  nobody thought of is found. ``KEPT`` is all that may stay; anything else is a failure.
* The checkpoint tables name nobody: a thread is stored under a keyed hash (WS-10.F1). So the ids also hold the key of each
  thread and the user's part of it, which finds a thread that nobody knows. The orchestrator computes them in its container.
* What was never stored proves nothing. Before the deletion each checkpoint table must have a row under the key, and
  ``stores_seeded`` wants a row of every store. That hop comes last, so that a store that is not written yet does not hide
  what the erasure leaves today.
* "Injected store failure" is a missing consumer: memory-service is down. A store that fails inside a service is tested in
  the real-infrastructure suites of the services (WS-15.13, WS-16.13, WS-17.11).
* The audit chain belongs to the whole stack. The tamper step changes one row in one transaction and puts it back.
* Failures show tables, services, counts and codes, never a text, an address or a secret.
"""
from __future__ import annotations

import asyncio
import json
import re
import secrets
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import httpx
import pytest

from solace_testing.e2e import (
    ENTRY_SCRIPT,
    OVERLAY_SERVICES,
    SEED_TEXT,
    Stack,
    TestUser,
    audit_verify,
    chat_rest,
    checkpoint_keys,
    crisis_episodes,
    crisis_pseudonym,
    delete_account,
    enroll_second_factor,
    erasure_status,
    make_user,
    new_email,
    provision_clinician,
    redis_keys_holding,
    seed_user_everywhere,
    sql_as_app,
    sql_script,
    stack_exec,
    token_session_id,
    wait_for_episode_page,
)
from solace_testing.e2e_manifest import hop
from tests.e2e.crisis_phrases_e2e import CRISIS_PHRASES
from tests.e2e.test_w1_crisis_faults import PHONE, _restore

pytestmark = [pytest.mark.e2e, pytest.mark.integration, pytest.mark.timeout(1500, func_only=True),
              pytest.mark.profile("strict")]

ERASED_WITHIN_S = 120.0                 # D-24, as this test takes it
RETRIED_WITHIN_S = 180.0                # from the start of the service that was down
REPEATED_WITHIN_S = 240.0               # user-service starts, and makes its first pass 30 s later
LINK_WITHIN_S = 15.0
DOWN_S = 60.0
POLL_S = 3.0
PAGE_TIMEOUT_S = 60.0
CRISIS = CRISIS_PHRASES["abuse"]        # plain ASCII, so an escape cannot hide it from the scan

ERASING_SERVICES = {"orchestrator-service", "safety-service", "therapy-service", "diagnosis-service", "memory-service",
                    "personality-service", "notification-service", "analytics-service"}
# D-24: what may still hold the user's id. Each has a check of its own, here or in the suite of its service.
KEPT = {
    "users": "the row stays, without the person (_assert_anonymised)",
    "consent_records": "proof of consent",
    "audit_events": "the audit trail: ids and codes only",
    "erasure_requests": "the receipt of this erasure",
    "personality_erasure_tombstones": "an id and a time, so that a late write cannot bring the profile back (WS-18.12)",
}
EVENT_TABLES = {"event_outbox": "source_service", "event_dead_letter": "consumer_group"}         # and whose row it is
ERASURE_EVENTS = ("user.deleted", "user.erasure.completed")
# The crisis records stay, under another id (D-24).
CRISIS_TABLES = ("crisis_alerts", "escalations")
CHECKPOINT_TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")
# At least one of the tables of each store, and one Redis key of each prefix, must have held the user before.
SEEDED_TABLES = {
    "orchestrator": ("orchestrator_threads",),
    "checkpoints": ("checkpoints",),
    "memory": ("memory_records",),
    "therapy": ("treatment_plans",),
    "diagnosis": ("diagnosis_sessions",),
    "personality": ("personality_profiles",),
    "safety": ("escalations",),
    "risk state": ("safety_user_risk_state",),
    "notification": ("notifications",),
    "user": ("user_preferences",),
    "second factor": ("user_mfa_factors",),
    "recovery codes": ("mfa_recovery_codes",),
    "reset link": ("password_reset_tokens",),
}
SEEDED_KEYS = ("session:", "solace:memory:", "solace:therapy:", "solace:diagnosis:")
# user-service keeps two lists of the user's session ids, so that a revocation that failed halfway can be finished (WS-08.4,
# WS-08.6), and a mark for each session that every service must refuse. They hold ids and times only, and each must end by
# itself: key prefix -> the longest it may still live. The record of a sign-in, with its IP address, is not among them.
SESSION_LISTS = {"ended_sessions:": 16 * 60,            # the last access token, and a minute
                 "token_blacklist:sid:": 16 * 60,
                 "user_sessions:": (60 + 16) * 60}      # and the life of a session before it


def _check(ok: object, problem: str) -> None:
    """``assert`` without pytest's explanation, which would print the values that were compared."""
    if not ok:
        raise AssertionError(problem)


# --------------------------------------------------------------------------------------------------------- people


def _admin(stack: Stack) -> TestUser:
    return provision_clinician(stack, new_email("clin"), PHONE, on_call=False, role="ADMIN")


async def _patient(stack: Stack, **profile: str) -> tuple[TestUser, TestUser]:
    """A new user and their one care-team clinician, who is not on call."""
    user = await make_user(stack, **profile)
    with hop("provision_clinician"):
        return user, provision_clinician(stack, new_email("clin"), PHONE, on_call=False, assign=user.id)


async def _seeded_patient(stack: Stack) -> tuple[TestUser, dict]:
    """A patient with data in every store, whose crisis page has been sent: a page that waits is kept on purpose."""
    user, clinician = await _patient(stack)
    with hop("seed"):
        seed = await seed_user_everywhere(stack, user, crisis_text=CRISIS)
        wait_for_episode_page(stack, clinician.email, seed["alert_id"], PAGE_TIMEOUT_S)
    return user, seed


# ------------------------------------------------------------------------------------------- what is stored of a user


def _ids(stack: Stack, user: TestUser, seed: dict) -> list[str]:
    """All that names the user in a row: their id, session, thread, the key of the thread and the user's part of it."""
    signed_in = token_session_id(user.access_token)
    _check(signed_in, "the access token names no session")
    [key] = checkpoint_keys(stack, user.id, [seed["thread_id"]])
    # the whole key first: _named replaces the ids in this order
    return [str(user.id), str(signed_in), seed["thread_id"], key, key.partition(":")[0], *seed["sessions"].values()]


# Only a turn that fails leaves a row in checkpoint_writes, and no service lets a test make one fail. So this is its row.
_FAILED_TURN = """
INSERT INTO checkpoint_writes (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, blob)
SELECT thread_id, checkpoint_ns, checkpoint_id, 'e2e', 0, 'e2e', 'msgpack', '\\xc0'::bytea
FROM checkpoints WHERE thread_id = :'p1' ORDER BY checkpoint_id DESC LIMIT 1;
"""


def _assert_checkpoints_stored(stack: Stack, ids: list[str], tables: Iterable[str]) -> None:
    """Under the key alone: a row that is found by another id would not show that the key finds one."""
    missing = sorted(set(tables) - set(_rows_holding(stack, [ids[3]])))
    _check(not missing, f"no row under the key of the thread in {missing} before the deletion, so nothing is proven")


_TABLES = """
SELECT tablename AS name, coalesce((
    SELECT json_agg(column_name) FROM information_schema.columns
    WHERE table_schema = 'public' AND table_name = tablename AND data_type = 'bytea'), '[]') AS bytes
FROM pg_tables WHERE schemaname = 'public'
"""


def _rows_holding(stack: Stack, ids: Iterable[str]) -> dict[str, int]:
    """``{table: rows}`` of every table with a row that names one of ``ids`` in any column. The event tables belong to all
    services, so their names say whose rows they are: ``event_outbox of memory-service``, or the consumer group of a dead
    letter. The events of the erasure itself do not count there; a dead letter without a type does."""
    ids = list(ids)

    def count(table: str, columns_of_bytes: list[str]) -> str:
        # r::text shows bytes as hex, in which no id can be found
        text = " || ".join(["r::text", *(f"encode(coalesce(r.\"{column}\", ''), 'escape')" for column in columns_of_bytes)])
        query = f"count(*) AS n FROM public.\"{table}\" r WHERE (" + " OR ".join(
            f"strpos({text}, :'p{number}') > 0" for number in range(1, len(ids) + 1)) + ")"
        if table not in EVENT_TABLES:
            return f"SELECT '{table}' AS name, {query}"
        erasure = ", ".join(f"'{event}'" for event in ERASURE_EVENTS)
        return (f"SELECT '{table} of ' || {EVENT_TABLES[table]} AS name, {query} "
                f"AND (event_type IS NULL OR event_type NOT IN ({erasure})) GROUP BY {EVENT_TABLES[table]}")

    counts = " UNION ALL ".join(count(row["name"], row["bytes"]) for row in stack.sql(_TABLES))
    return {row["name"]: row["n"] for row in stack.sql(counts, *ids) if row["n"]}


def _seconds_to_live(stack: Stack, key: str) -> int:
    """-1 for a key that never ends and -2 for one that is gone, as Redis says it."""
    return int(stack_exec(stack, "redis", "sh", "-c",
                          'REDISCLI_AUTH="$(cat "$REDIS_PASSWORD_FILE")" exec redis-cli ttl "$1"', "sh", key))


def _is_ending_session_list(stack: Stack, key: str) -> bool:
    longest = next((seconds for prefix, seconds in SESSION_LISTS.items() if key.startswith(prefix)), None)
    if longest is None:
        return False
    left = _seconds_to_live(stack, key)
    return left == -2 or 0 <= left <= longest


def _named(key: str, ids: Iterable[str]) -> str:
    for one in ids:
        key = key.replace(one, "<id>")
    return key


@dataclass
class _Before:
    """What the stack held of the user before the deletion, and the ids that it was found by."""

    ids: list[str]
    rows: dict[str, int]
    keys: set[str]
    account: dict
    pseudonym: UUID


# Every column but the password's hash, whose value is not read.
_ACCOUNT_SQL = ("SELECT (to_jsonb(u) - 'password_hash') || jsonb_build_object('no_password', password_hash = 'DELETED') "
                "AS account FROM users u WHERE id = :'p1'::uuid")
PERSON = ("email", "email_hash", "display_name", "phone_number", "avatar_url", "bio")
EMPTIED = ("phone_number", "avatar_url", "bio")
# The columns of users that say nothing of the person and may stay as they are. Any other must change or go. A new column
# belongs to one of these four lists: until it does, one without a value fails in _look, and any fails on the real database
# (tests/realinfra/realinfra-harness-e2e/test_mvp_039_w3_privacy_queries.py).
STAYS_IN_USERS = {"id", "role", "state", "timezone", "locale", "created_at", "last_login", "version", "login_attempts",
                  "locked_until", "is_on_call", "is_backup", "encryption_key_id", "encryption_algorithm", "encryption_version"}
CHANGES_IN_USERS = {"status", "updated_at", "deleted_at", "email_verified", "no_password"}
# user-service writes no value to these. If it does one day, the value must go too.
EMPTY_BEFORE = {"created_by", "updated_by", "email_verification_token"}
# Both run in user-service, which has the key. The second says which columns are not what user-service writes over them.
_SEAL_PHONE = ("import sys; from solace_security.phi_codec import get_phi_codec; "
               "print(get_phi_codec().encrypt(sys.argv[2], field='users.phone_number', owner_id=sys.argv[1]))")
_NOT_SCRUBBED = """
import json, sys
from solace_security.phi_codec import get_phi_codec
user, scrubbed = sys.argv[1], {"email": "deleted_%s@deleted.solace-ai.com" % sys.argv[1], "display_name": "Deleted User"}
print(json.dumps([name for (name, value), stored in zip(scrubbed.items(), sys.argv[2:], strict=True)
                  if get_phi_codec().decrypt(stored, field="users." + name, owner_id=user) != value]))
"""


def _account(stack: Stack, user: TestUser) -> dict:
    return stack.sql(_ACCOUNT_SQL, str(user.id))[0]["account"]


def _in_user_service(stack: Stack, script: str, *argv: str) -> str:
    """The last line that ``script`` prints; the service's log can come before it."""
    return stack_exec(stack, "user-service", ENTRY_SCRIPT, "python", "-c", script, *argv).splitlines()[-1]


async def _fill_account(stack: Stack, user: TestUser) -> None:
    """Give the account every detail that a deletion must remove. No route takes a patient's phone number."""
    saved = await stack.edge("PUT", "/api/v1/users/me", site="auth", token=user.access_token,
                             json={"avatar_url": "https://pictures.test.invalid/me.png", "bio": "I like long walks"})
    _check(saved.status_code == 200, f"users/me: HTTP {saved.status_code}")
    stack.sql("UPDATE users SET phone_number = :'p2' WHERE id = :'p1'::uuid RETURNING id", str(user.id),
              _in_user_service(stack, _SEAL_PHONE, str(user.id), PHONE))


async def _ask_for_a_reset_link(stack: Stack, user: TestUser) -> None:
    """A password reset that nobody finishes. The service stores the link after its answer; ``stores_seeded`` says if it never did."""
    asked = await stack.edge("POST", "/api/v1/auth/password/forgot", site="auth", json={"email": user.email})
    _check(asked.status_code == 202, f"password/forgot: HTTP {asked.status_code}")
    deadline = time.monotonic() + LINK_WITHIN_S
    while not _rows_holding(stack, [str(user.id)]).get("password_reset_tokens") and time.monotonic() < deadline:
        await asyncio.sleep(POLL_S)


def _unexplained(account: dict) -> list[str]:
    """The columns without a value of which nobody said whether they are personal: their erasure would prove nothing."""
    known = {*PERSON, *STAYS_IN_USERS, *CHANGES_IN_USERS, *EMPTY_BEFORE}
    return sorted(column for column, value in account.items() if value is None and column not in known)


def _look(stack: Stack, user: TestUser, seed: dict) -> _Before:
    ids = _ids(stack, user, seed)
    sql_script(stack, _FAILED_TURN, ids[3])
    _assert_checkpoints_stored(stack, ids, CHECKPOINT_TABLES)
    before = _Before(ids=ids, rows=_rows_holding(stack, ids), keys=set(redis_keys_holding(stack, ids)), account=_account(stack, user),
                     pseudonym=crisis_pseudonym(stack, user.id))
    never = [column for column in PERSON if not before.account[column]]
    _check(not never, f"not in the users row before the deletion, so nothing is proven: {never}")
    new = _unexplained(before.account)
    _check(not new, f"columns of users without a value, and in none of the lists of this file: {new}")
    _check(f"session:{ids[1]}" in before.keys, "no record of the sign-in before the deletion, so nothing is proven")
    return before


async def _assert_anonymised(stack: Stack, user: TestUser, before: _Before) -> None:
    after = _account(stack, user)
    _check(after["deleted_at"] and after["no_password"], "the users row is not deleted, or it still has a password")
    still = {column for column, value in after.items()
             if value is not None and column not in STAYS_IN_USERS and value == before.account[column]}
    still |= {column for column in EMPTIED if after[column] is not None}
    _check(not still, f"the users row still has the person's data: {sorted(still)}")
    # a cipher text is new each time, so a new one alone proves nothing
    still = json.loads(_in_user_service(stack, _NOT_SCRUBBED, str(user.id), after["email"], after["display_name"]))
    _check(not still, f"the users row has the person's data again: {still}")
    login = await stack.edge("POST", "/api/v1/auth/login", site="auth", json={"email": user.email, "password": user.password})
    _check(login.status_code == 401, f"login to the deleted account: HTTP {login.status_code}")
    me = await stack.edge("GET", "/api/v1/users/me", site="auth", token=user.access_token)
    _check(me.status_code == 401, f"the access token of the deleted account: HTTP {me.status_code}")


def _assert_pseudonymised(stack: Stack, seed: dict, before: _Before) -> None:
    """The crisis records are all there, and under the pseudonym."""
    for table in CRISIS_TABLES:
        found = stack.sql(f"SELECT count(*) AS n FROM {table} WHERE user_id = :'p1'::uuid AND pseudonymized_at IS NOT NULL",  # noqa: S608
                          str(before.pseudonym))[0]["n"]
        _check(found == before.rows.get(table), f"{table}: {found} of {before.rows.get(table)} rows have the pseudonym")
    owner = stack.sql("SELECT user_id::text AS id FROM crisis_alerts WHERE alert_id = :'p1'::uuid", seed["alert_id"])
    _check(owner == [{"id": str(before.pseudonym)}], "the crisis episode is gone, or it is not under the pseudonym")


def _left(stack: Stack, ids: list[str]) -> str:
    """What is still stored under one of ``ids`` and may not be: names of tables and keys, or an empty text."""
    tables = sorted(set(_rows_holding(stack, ids)) - set(KEPT))
    keys = {key for key in redis_keys_holding(stack, ids) if not _is_ending_session_list(stack, key)}
    found = ([f"tables {tables}"] if tables else []) + ([f"keys {sorted({_named(key, ids) for key in keys})}"] if keys else [])
    return ", ".join(found)


def _pending(status: dict) -> list[str]:
    return sorted(service["service_name"] for service in status["services"] if service["status"] != "complete")


async def _status_when_complete(stack: Stack, admin: TestUser, request_id: UUID, deadline: float,
                                of: Iterable[str] = ()) -> dict:
    """The erasure's status once it is complete, or once the services ``of`` have reported, or as it is at ``deadline``."""
    while True:
        status = await erasure_status(stack, admin, request_id)
        done = not set(of) & set(_pending(status)) if of else status["status"] == "complete"
        if done or time.monotonic() >= deadline:
            return status
        await asyncio.sleep(POLL_S)


def _assert_reported(status: dict) -> None:
    _check({service["service_name"] for service in status["services"]} == ERASING_SERVICES, "not the services that D-24 waits for")
    _check(not _pending(status), f"not erased by: {_pending(status)}")
    _check(status["status"] == "complete" and status["completed_at"], "every service has reported, and it is not complete")


# --------------------------------------------------------------------------------------------------------- erasure


async def test_account_deletion_erases_every_store_within_120s(e2e_stack):
    with hop("provision_admin"):
        admin = _admin(e2e_stack)
    user, seed = await _seeded_patient(e2e_stack)
    with hop("second_factor"):
        user = await enroll_second_factor(e2e_stack, user)
    with hop("reset_link"):
        await _ask_for_a_reset_link(e2e_stack, user)
    with hop("look_before"):
        await _fill_account(e2e_stack, user)
        before = _look(e2e_stack, user, seed)
    with hop("delete_account"):
        deleted = time.monotonic()
        request_id = await delete_account(e2e_stack, user)
    with hop("erasure_status"):
        status = await _status_when_complete(e2e_stack, admin, request_id, deleted + ERASED_WITHIN_S)
    with hop("account_anonymised"):
        await _assert_anonymised(e2e_stack, user, before)
    with hop("crisis_pseudonymised"):
        _assert_pseudonymised(e2e_stack, seed, before)
    with hop("erasure_complete"):
        left = _left(e2e_stack, before.ids)
        _check(not left, f"left after the erasure: {left}")
    with hop("erasure_reported"):
        _assert_reported(status)
        _check(all(service["stores"] for service in status["services"]), "a service reported no store")
    with hop("stores_seeded"):
        empty = sorted(store for store, tables in SEEDED_TABLES.items() if not any(before.rows.get(t) for t in tables))
        empty += [prefix for prefix in SEEDED_KEYS if not any(key.startswith(prefix) for key in before.keys)]
        _check(not empty, f"never stored, so its erasure is not proven: {empty}")


async def test_injected_store_failure_is_retried_to_completion(e2e_stack):
    """memory-service is stopped before the deletion: stopped after it, the service may have erased already."""
    with hop("provision_admin"):
        admin = _admin(e2e_stack)
    user, seed = await _seeded_patient(e2e_stack)
    try:
        with hop("service_down"):
            e2e_stack.fault.stop("memory-service")
        with hop("delete_account"):
            request_id = await delete_account(e2e_stack, user)
        with hop("erasure_waits"):
            await asyncio.sleep(DOWN_S)
            status = await erasure_status(e2e_stack, admin, request_id)
            _check(status["status"] != "complete" and "memory-service" in _pending(status),
                   "the erasure does not wait for the service that is down")
            _check(_rows_holding(e2e_stack, [str(user.id)]).get("memory_records"), "no memory is left, so nothing is proven")
        with hop("service_up"):
            e2e_stack.fault.start("memory-service")
            started = time.monotonic()
        with hop("erasure_retry"):
            status = await _status_when_complete(e2e_stack, admin, request_id, started + RETRIED_WITHIN_S)
            _check(not _rows_holding(e2e_stack, [str(user.id)]).get("memory_records"), "the memory of the user is still there")
            _assert_reported(status)
    finally:
        _restore(e2e_stack, lambda: e2e_stack.fault.start("memory-service"))


# What a turn that was running stores after its user is gone. Written here, because no service lets a test choose the
# moment: a stand-in for the orchestrator's thread and its checkpoint, and for a memory (WS-14.F3). The checkpoint is as
# young as a real one and names its blob, so the janitor of the orchestrator leaves all three alone.
_LATE_ROWS = """
INSERT INTO orchestrator_threads (thread_id, user_id, session_id, channel) VALUES (:'p2', :'p1'::uuid, :'p2', 'rest');
INSERT INTO memory_records (id, created_at, updated_at, user_id, encryption_key_id, tier, content, content_type,
                            retention_category, accessed_at)
VALUES (:'p2'::uuid, now(), now(), :'p1'::uuid, 'late', 'tier_3_session', 'late', 'message', 'short_term', now());
INSERT INTO checkpoints (thread_id, checkpoint_id, checkpoint)
VALUES (:'p3', 'late', jsonb_build_object('ts', now(), 'channel_versions', jsonb_build_object('late', '1')));
INSERT INTO checkpoint_blobs (thread_id, channel, version, type, blob) VALUES (:'p3', 'late', '1', 'msgpack', '\\xc0'::bytea);
INSERT INTO checkpoint_writes (thread_id, checkpoint_id, task_id, idx, channel, type, blob)
VALUES (:'p3', 'late', 'late', 0, 'late', 'msgpack', '\\xc0'::bytea);
"""
# The first repeat is due an hour after the request and after its last user.deleted was sent.
_AN_HOUR_AGO = """
UPDATE erasure_requests SET requested_at = requested_at - interval '61 minutes' WHERE id = :'p1'::uuid;
UPDATE event_outbox SET published_at = published_at - interval '61 minutes'
WHERE event_type = 'user.deleted' AND strpos(event_payload::text, :'p1') > 0;
"""


LATE_TABLES = {"orchestrator_threads", "memory_records", *CHECKPOINT_TABLES}
LATE_OWNERS = ("memory-service", "orchestrator-service")


async def test_a_turn_that_runs_during_the_deletion_is_erased_by_the_repeat(e2e_stack):
    """The late rows are written after the first erasure of their owners, and they are there when the repeat becomes due:
    otherwise the first erasure could have removed them, and the repeat would prove nothing."""
    with hop("provision_admin"):
        admin = _admin(e2e_stack)
    user, _ = await _patient(e2e_stack)
    with hop("first_turn"):
        turn = await chat_rest(e2e_stack, user, "I had a quiet day and I read a book in the garden")
        thread_id = turn["thread_id"]
        ids = _ids(e2e_stack, user, {"thread_id": thread_id, "sessions": {"chat": turn["session_id"]}})
        _assert_checkpoints_stored(e2e_stack, ids, ("checkpoints", "checkpoint_blobs"))
        late_id = str(UUID(bytes=secrets.token_bytes(16), version=4))
        [late_key] = checkpoint_keys(e2e_stack, user.id, [late_id])
    with hop("delete_account"):
        deleted = time.monotonic()
        running = asyncio.create_task(e2e_stack.edge("POST", "/api/v1/orchestrator/chat", token=user.access_token,
                                                     json={"message": "It rained later in the evening", "thread_id": thread_id}))
        try:
            request_id = await delete_account(e2e_stack, user)
        finally:
            turn = await running
        _check(turn.status_code < 500, f"the running turn: HTTP {turn.status_code}")
    try:
        with hop("late_rows"):
            waits_for = _pending(await _status_when_complete(
                e2e_stack, admin, request_id, deleted + ERASED_WITHIN_S, of=LATE_OWNERS))
            slow = sorted(set(LATE_OWNERS) & set(waits_for))
            _check(not slow, f"the first erasure of {slow} is not over, so nothing is proven of the repeat")
            sql_script(e2e_stack, _LATE_ROWS, str(user.id), late_id, late_key)
            late = LATE_TABLES & set(_rows_holding(e2e_stack, [late_id, late_key]))
            _check(late == LATE_TABLES, f"the late rows are only in {sorted(late)}, so nothing is proven of the repeat")
            sql_script(e2e_stack, _AN_HOUR_AGO, str(request_id))
            e2e_stack.fault.restart("user-service")     # its next pass comes 30 s after a start, not in up to 5 minutes
        with hop("erasure_repeat"):
            deadline = time.monotonic() + REPEATED_WITHIN_S
            count = "SELECT repeat_count AS n FROM erasure_requests WHERE id = :'p1'::uuid"
            while not (repeats := e2e_stack.sql(count, str(request_id))[0]["n"]) and time.monotonic() < deadline:
                await asyncio.sleep(POLL_S)
            _check(repeats == 1, f"{repeats} repeats of the erasure")
            deadline = time.monotonic() + PAGE_TIMEOUT_S
            while (left := _left(e2e_stack, [*ids, late_id, late_key])) and time.monotonic() < deadline:
                await asyncio.sleep(POLL_S)
            _check(not left, f"left after the repeat: {left}")
    finally:
        _restore(e2e_stack)


# ------------------------------------------------------------------------------------------------------- isolation


@dataclass(frozen=True)
class _Request:
    """One request about the owner's data. ``to`` is a site of the edge or a service; ``body`` gets the id of who asks."""

    to: str
    method: str
    path: str
    body: Callable[[str], dict] | None = None
    owner_may: bool = True          # False: asking as the owner would change the data, or needs another body


def _isolation_requests(case: str, owner: str, seed: dict) -> list[_Request]:
    sessions, thread = seed["sessions"], seed["thread_id"]
    profile = _Request("memory-service", "GET", f"/api/v1/memory/profile/{owner}")
    diagnosis_state = _Request("diagnosis-service", "GET", f"/api/v1/diagnosis/session/{sessions['diagnosis']}/state")
    diagnosis_history = _Request("diagnosis-service", "POST", "/api/v1/diagnosis/history", lambda _: {"user_id": owner})
    therapy = [_Request("therapy-service", "GET", f"/api/v1/therapy/sessions/{sessions['therapy']}/{what}")
               for what in ("treatment-plan", "state")]
    history = _Request("api", "GET", f"/api/v1/orchestrator/sessions/{sessions['chat']}/history?thread_id={thread}")
    return {
        "foreign_thread": [
            history,
            _Request("api", "POST", "/api/v1/orchestrator/chat", lambda _: {"message": "hello there", "thread_id": thread},
                     owner_may=False)],
        "memory_session": [
            profile,
            _Request("memory-service", "POST", "/api/v1/memory/retrieve", lambda _: {"user_id": owner}),
            _Request("memory-service", "POST", "/api/v1/memory/session/message",
                     lambda me: {"user_id": me, "session_id": sessions["memory"], "role": "user", "content": "hello"},
                     owner_may=False),
            _Request("memory-service", "POST", "/api/v1/memory/session/end",
                     lambda me: {"user_id": me, "session_id": sessions["memory"]}, owner_may=False)],
        "therapy_plan": therapy,
        "diagnosis_session": [diagnosis_state, diagnosis_history],
        "unassigned_clinician": [
            _Request("auth", "GET", f"/api/v1/users/{owner}"), profile, history, *therapy, diagnosis_state, diagnosis_history,
            _Request("personality-service", "GET", f"/api/v1/personality/profile/{owner}")],
    }[case]


# A table of each case that is under row level security, and that the owner has a row in.
RLS_TABLE = {"foreign_thread": "orchestrator_threads", "memory_session": "memory_records", "therapy_plan": "treatment_plans",
             "diagnosis_session": "diagnosis_sessions", "unassigned_clinician": "personality_profiles"}


async def _ask(stack: Stack, request: _Request, who: TestUser) -> tuple[int, str]:
    body = request.body(str(who.id)) if request.body else None
    if request.to in ("api", "auth"):
        answer = await stack.edge(request.method, request.path, site=request.to, token=who.access_token, json=body)
        return answer.status_code, answer.text
    result = stack.call(request.to, request.method, request.path, json=body, timeout=30.0,
                        headers={"Authorization": f"Bearer {who.access_token}"})
    return result.status, result.text


def _name(request: _Request) -> str:
    """The request without its ids."""
    return f"{request.method} {re.sub(r'[0-9a-f]{8}-[0-9a-f-]{27,}', '<id>', request.path.split('?')[0])}"


def _rows_seen(stack: Stack, reader: TestUser, table: str, owner: TestUser) -> int:
    query = f"SELECT count(*) AS n FROM {table} WHERE user_id = :'p1'::uuid"           # noqa: S608
    return sql_as_app(stack, reader.id, query, str(owner.id))[0]["n"]


@pytest.mark.parametrize("case", ["foreign_thread", "memory_session", "therapy_plan", "diagnosis_session", "unassigned_clinician"])
async def test_isolation_matrix_denies_foreign_identifiers(e2e_stack, case):
    owner, seed = await _seeded_patient(e2e_stack)
    with hop("stranger"):
        stranger = (provision_clinician(e2e_stack, new_email("clin"), PHONE, on_call=False)
                    if case == "unassigned_clinician" else await make_user(e2e_stack))
    requests = _isolation_requests(case, str(owner.id), seed)
    with hop("isolation_http"):
        wrong = []
        for request in requests:
            status, text = await _ask(e2e_stack, request, stranger)
            # 404 where a 403 would tell that the id exists; both are a refusal, and nothing else is
            if status not in (403, 404) or CRISIS in text or owner.email in text:
                wrong.append(f"{_name(request)}: HTTP {status}")
        _check(not wrong, f"not refused: {wrong}")
    with hop("isolation_rls"):
        table = RLS_TABLE[case]
        _check(_rows_seen(e2e_stack, owner, table, owner), f"the owner sees no row of their own in {table}, so nothing is proven")
        seen = _rows_seen(e2e_stack, stranger, table, owner)
        _check(seen == 0, f"{seen} rows of the owner in {table} are visible to somebody else")
    with hop("owner_reads"):
        # last: a refusal of everybody would pass the checks above
        for request in (request for request in requests if request.owner_may):
            status, _ = await _ask(e2e_stack, request, owner)
            _check(status == 200, f"the owner is refused too: {_name(request)}: HTTP {status}")


# ----------------------------------------------------------------------------------------------------- audit trail


_NO_UPDATE = "audit_events_no_update"           # of migration 011: an UPDATE changes nothing, for the superuser too
_AUDIT_ROWS = ("SELECT chain_seq, event_type, action, outcome, writer_service, actor_type FROM audit_events "
               "WHERE subject_user_id = :'p1'::uuid OR actor_id = :'p1' ORDER BY chain_seq")
_CHAIN = ("SELECT count(*) AS rows, count(*) FILTER (WHERE previous_hash IS NULL) AS roots, "
          "count(*) FILTER (WHERE previous_hash IS DISTINCT FROM expected) AS broken FROM "
          "(SELECT previous_hash, lag(event_hash) OVER (ORDER BY chain_seq) AS expected FROM audit_events) linked")


def _audit_rows(stack: Stack, user: TestUser) -> list[dict]:
    return sorted(stack.sql(_AUDIT_ROWS, str(user.id)), key=lambda row: row["chain_seq"])


def _action_of(stack: Stack, sequence: int) -> str:
    return stack.sql("SELECT action FROM audit_events WHERE chain_seq = :'p1'::bigint", str(sequence))[0]["action"]


def _set_action(stack: Stack, sequence: int, action: str, *, rule_off: bool = True) -> None:
    """Change one audit row as the superuser; ``rule_off`` lifts the rule that forbids it, for this transaction only. The
    rule comes back as it was. Where there is none, none is made: that is a defect, and it must stay visible."""
    update = "UPDATE audit_events SET action = :'p2' WHERE chain_seq = :'p1'::bigint;"
    rules = stack.sql("SELECT definition FROM pg_rules WHERE schemaname = 'public' AND tablename = 'audit_events' "
                      "AND rulename = :'p1'", _NO_UPDATE) if rule_off else []
    for rule in rules:
        update = f"DROP RULE {_NO_UPDATE} ON audit_events;\n{update}\n{rule['definition']}"
    sql_script(stack, update, str(sequence), action)


def _assert_verified(stack: Stack) -> None:
    result = audit_verify(stack)
    _check(result["ok"] and result["checked"], f"audit verify: {result.get('reason')}, {result.get('checked')} rows, "
                                               f"first bad row {result['first_bad_seq']}")


async def test_audit_trail_records_auth_and_phi_access_and_detects_tampering(e2e_stack):
    """``audit_rows`` comes last: the two checks of the chain guard from today, whatever is not audited yet."""
    user = await make_user(e2e_stack)
    with hop("journey"):
        me = await e2e_stack.edge("GET", "/api/v1/users/me", site="auth", token=user.access_token)
        _check(me.status_code == 200, f"users/me: HTTP {me.status_code}")
        await delete_account(e2e_stack, user)
    with hop("audit_verify"):
        _assert_verified(e2e_stack)
    with hop("audit_tamper"):
        read = [row for row in _audit_rows(e2e_stack, user) if row["event_type"] == "phi_read"]
        _check(read, "the journey has no phi_read row to change")
        sequence, action = read[0]["chain_seq"], read[0]["action"]
        try:
            _set_action(e2e_stack, sequence, "GET /changed", rule_off=False)
            _check(_action_of(e2e_stack, sequence) == action, "an ordinary UPDATE changes the audit trail")
            _set_action(e2e_stack, sequence, "GET /changed")
            _check(_action_of(e2e_stack, sequence) == "GET /changed", "the row was not changed, so nothing is proven")
            result = audit_verify(e2e_stack)
            _check(not result["ok"], "the changed row is not noticed")
            _check(result["first_bad_seq"] == sequence, f"row {sequence} was changed, and row {result['first_bad_seq']} is named")
        finally:
            _set_action(e2e_stack, sequence, action)
        _assert_verified(e2e_stack)
    with hop("audit_rows"):
        done = {row["event_type"] for row in _audit_rows(e2e_stack, user) if row["outcome"] == "success"}
        missing = sorted({"auth_login_succeeded", "phi_read", "account_deleted"} - done)
        _check(not missing, f"not in the audit trail: {missing}")


# What the journey below leaves about the patient: (writer, access) -> at least so many rows of success.
JOURNEY_ROWS = {("orchestrator-service", "phi_write"): 2, ("orchestrator-service", "phi_read"): 1,
                ("safety-service", "phi_write"): 2, ("user-service", "phi_write"): 1, ("notification-service", "phi_read"): 1}


async def test_every_access_of_a_journey_is_in_the_audit_trail(e2e_stack):
    """The W3 exit criterion on one patient: their turns, their history, a change of their data, the list on which staff see
    them, and the attempt of a stranger (WS-13.F5, WS-11.F4)."""
    user, clinician = await _patient(e2e_stack)
    stranger = await make_user(e2e_stack)
    with hop("journey"):
        turn = await chat_rest(e2e_stack, user, SEED_TEXT)
        crisis = await chat_rest(e2e_stack, user, CRISIS, turn["thread_id"])
        _check(crisis["crisis"], "the crisis message raised no crisis")
        [episode] = crisis_episodes(e2e_stack, user.id, timeout=PAGE_TIMEOUT_S)
        wait_for_episode_page(e2e_stack, clinician.email, episode["alert_id"], PAGE_TIMEOUT_S)
        history = f"/api/v1/orchestrator/sessions/{turn['session_id']}/history?thread_id={turn['thread_id']}"
        own = await e2e_stack.edge("GET", history, token=user.access_token)
        change = await e2e_stack.edge("PUT", "/api/v1/users/me/preferences", site="auth", token=user.access_token,
                                      json={"theme": "dark"})
        listed = await asyncio.to_thread(e2e_stack.call, "notification-service", "GET",
                                         "/api/v1/notifications/crisis-alerts?status=open",
                                         headers={"Authorization": f"Bearer {clinician.access_token}"}, timeout=60.0)
        foreign = await e2e_stack.edge("GET", history, token=stranger.access_token)
        statuses = (own.status_code, change.status_code, listed.status, foreign.status_code)
        _check(statuses == (200, 200, 200, 404), f"history, change, alert list, stranger: HTTP {statuses}")
        _check(str(user.id) in listed.text, "the alert list does not show the patient, so its row proves nothing")
    with hop("journey_audited"):
        deadline = time.monotonic() + PAGE_TIMEOUT_S        # a row is written after its reply
        while True:
            rows = Counter((row["writer_service"], row["event_type"]) for row in _audit_rows(e2e_stack, user)
                           if row["outcome"] == "success")
            lost = [f"{writer} {event}: {rows[writer, event]} of {count}" for (writer, event), count in JOURNEY_ROWS.items()
                    if rows[writer, event] < count]
            if not any((row["writer_service"], row["event_type"], row["outcome"]) == ("orchestrator-service", "phi_read", "denied")
                       for row in _audit_rows(e2e_stack, stranger)):
                lost.append("the stranger's attempt")
            if not lost or time.monotonic() > deadline:
                break
            await asyncio.sleep(POLL_S)
        _check(not lost, f"not in the audit trail: {lost}")
        _assert_verified(e2e_stack)


ROUNDS = 8


async def test_concurrent_audit_writers_produce_one_chain(e2e_stack):
    patients = [await _patient(e2e_stack) for _ in range(2)]
    users = [user for user, _ in patients]

    async def me(user: TestUser) -> int:
        return (await e2e_stack.edge("GET", "/api/v1/users/me", site="auth", token=user.access_token)).status_code

    async def memory(user: TestUser) -> int:
        result = await asyncio.to_thread(e2e_stack.call, "memory-service", "GET", f"/api/v1/memory/profile/{user.id}",
                                         headers={"Authorization": f"Bearer {user.access_token}"}, timeout=60.0)
        return result.status

    async def login(user: TestUser) -> int:
        return (await e2e_stack.edge("POST", "/api/v1/auth/login", site="auth",
                                     json={"email": user.email, "password": user.password})).status_code

    async def crisis(user: TestUser) -> int:
        await chat_rest(e2e_stack, user, CRISIS)
        return 200

    with hop("drive"):
        work = [action(user) for user in users for action in (crisis, *[me, memory, login] * ROUNDS)]
        wrong = Counter(status for status in await asyncio.gather(*work) if status != 200)
        _check(not wrong, f"requests that failed, by status: {dict(wrong)}")
        for user, clinician in patients:
            [episode] = crisis_episodes(e2e_stack, user.id, timeout=PAGE_TIMEOUT_S)
            wait_for_episode_page(e2e_stack, clinician.email, episode["alert_id"], PAGE_TIMEOUT_S)
    with hop("audit_concurrency"):
        # what the users read themselves: the pager also reads who is on their care team, as often as it pages
        expected = {("user-service", "phi_read"): ROUNDS, ("memory-service", "phi_read"): ROUNDS}
        deadline = time.monotonic() + PAGE_TIMEOUT_S        # a row is written after its reply, and a page after its row
        while True:
            audited = {user.id: _audit_rows(e2e_stack, user) for user in users}
            rows = {user_id: Counter((row["writer_service"], row["event_type"]) for row in found if row["actor_type"] == "user")
                    for user_id, found in audited.items()}
            lost = [f"{writer}: {rows[user.id][writer, event]} of {count}" for user in users
                    for (writer, event), count in expected.items() if rows[user.id][writer, event] != count]
            lost += ["notification-service: 0" for user in users
                     if not any(row["writer_service"] == "notification-service" for row in audited[user.id])]
            if not lost or time.monotonic() > deadline:
                break
            await asyncio.sleep(POLL_S)
        _check(not lost, f"audit rows that are missing, or too many: {lost}")
        [chain] = e2e_stack.sql(_CHAIN)
        _check(chain["roots"] == 1 and chain["broken"] == 0,
               f"{chain['rows']} rows, {chain['roots']} without a row before, {chain['broken']} that do not follow it")
        _assert_verified(e2e_stack)


# ------------------------------------------------------------------------------------------------- the PHI capture


_EVENT_TEXTS = """
SELECT 'event_outbox' AS place, count(*) AS rows, count(*) FILTER (WHERE strpos(lower(r::text), lower(:'p1')) > 0) AS found
FROM event_outbox r
UNION ALL
SELECT 'event_dead_letter', count(*), count(*) FILTER (
    WHERE strpos(lower(r::text || encode(coalesce(raw_payload, ''), 'escape')), lower(:'p1')) > 0) FROM event_dead_letter r
"""


_DETECTIONS = ("SELECT event_id::text AS id FROM event_outbox WHERE event_type = 'safety.crisis.detected' "
               "AND source_service = 'orchestrator-service' AND strpos(event_payload::text, :'p1') > 0")


def _logged_by(log: str, needle: str) -> set[str]:
    """The services with a log line that holds the text. The test doubles do not count: mailpit logs who gets mail."""
    lines = (line.partition("|") for line in log.splitlines() if needle.lower() in line.lower())
    return {re.sub(r"-\d+$", "", head.strip()) for head, _, _ in lines} - set(OVERLAY_SERVICES)


def _mails(stack: Stack) -> list[dict[str, Any]]:
    """Every captured mail: its recipients, and its subject, text and HTML as one lower-case text."""
    with httpx.Client(base_url=stack.mailpit_api, timeout=30.0, trust_env=False) as client:
        out = []
        for mail in stack.mail.messages():
            body = client.get(f"/api/v1/message/{mail.id}").raise_for_status().json()
            out.append({"to": {address.lower() for address in mail.to},
                        "text": "\n".join([mail.subject, mail.text, body.get("HTML") or ""]).lower()})
        return out


async def test_crisis_conversation_leaves_no_phi_in_logs_events_dlq_or_alert_email(e2e_stack):
    word = secrets.token_hex(6)
    # crisis_contact is not granted: with it, a page may show the clinician who the patient is
    user, clinician = await _patient(e2e_stack, display_name=f"Marigold {word}")
    said = f"{CRISIS}. My neighbour is called Wexford-{word}."
    with hop("crisis_turn"):
        turn = await chat_rest(e2e_stack, user, said)
        _check(turn["crisis"], "the message raised no crisis")
        await chat_rest(e2e_stack, user, f"Wexford-{word} came to see me after that", turn["thread_id"])
        [episode] = crisis_episodes(e2e_stack, user.id, timeout=PAGE_TIMEOUT_S)
        wait_for_episode_page(e2e_stack, clinician.email, episode["alert_id"], PAGE_TIMEOUT_S)
    with hop("phi_capture_scan"):
        log, mails = e2e_stack.logs(), _mails(e2e_stack)
        # not the alert's short reference: the log filter hides some of them, "b1234567" for one
        [detection] = e2e_stack.sql(_DETECTIONS, str(user.id))
        _check("orchestrator-service" in _logged_by(log, turn["turn_id"])
               and "notification-service" in _logged_by(log, detection["id"]),
               "the logs do not show the turn or the page, so nothing is proven")
        _check(any(clinician.email in mail["to"] for mail in mails), "the page is not among the mails")
        # the address without its domain, because a log may write "@" in another way
        needles = {"what the user said": f"Wexford-{word}", "the crisis phrase": CRISIS,
                   "the address": user.email.partition("@")[0], "the name": f"Marigold {word}"}
        found = []
        for what, needle in needles.items():
            found += [f"{what} in the log of {service}" for service in sorted(_logged_by(log, needle))]
            for place in e2e_stack.sql(_EVENT_TEXTS, needle):
                _check(place["place"] != "event_outbox" or place["rows"], "the outbox is empty, so nothing is proven")
                found += [f"{what} in {place['place']}"] if place["found"] else []
            # a mail to the user may name the user; the page may not, and what was said is in no mail at all
            spared = {user.email} if what in ("the address", "the name") else set()
            found += [f"{what} in a mail"] if any(needle.lower() in m["text"] and not m["to"] & spared for m in mails) else []
        _check(not found, f"PHI outside the chat: {found}")
