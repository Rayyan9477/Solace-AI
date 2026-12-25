"""MVP-039 (WS-05.15): what the W3 privacy suite asks PostgreSQL and Redis is right on the real ones.

tests/solace_testing/test_mvp_039_w3_privacy_suite.py only recognises these queries. Here the helpers of the harness run them
with the psql and redis-cli of the containers, against a migrated database.
"""
from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit
from uuid import uuid4

import pytest
import redis

from services.orchestrator_service.src.langgraph.checkpointer import checkpoint_key
from solace_security.phi_codec import PHICodec
from solace_testing import e2e
from tests.e2e import test_w2_chat_journey as journey
from tests.e2e import test_w3_privacy as suite

pytestmark = [pytest.mark.timeout(300)]
PASSWORD_FILE = "/tmp/redis-password"        # noqa: S108 - a path in the test's own container


def _container(port: int) -> str:
    """The container that publishes ``port``."""
    argv = ["docker", "ps", "-q", "--filter", f"publish={port}"]
    out = subprocess.run(argv, capture_output=True, text=True, check=True)          # noqa: S603
    [name] = out.stdout.split()
    return name


@pytest.fixture
def stack(monkeypatch):
    """Runs the helpers' compose commands with ``docker exec``; ``at`` says in which container."""
    at: dict[str, str] = {}

    def compose(_config, args, *, check=True, timeout=60.0, input=None):
        _, _, service, *argv = args
        argv = ["docker", "exec", "-i", "-e", f"REDIS_PASSWORD_FILE={PASSWORD_FILE}", at[service], *argv]
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, input=input, check=False)    # noqa: S603
        if check and done.returncode:
            raise e2e.ComposeError(done.stderr[-500:] or done.stdout[-500:])
        return done

    monkeypatch.setattr(e2e, "_compose", compose)
    config = SimpleNamespace(env_file=Path("no-such-e2e.env"))
    stack = SimpleNamespace(at=at, config=config)
    stack.sql = lambda query, *params: e2e.Stack.sql(stack, query, *params)
    return stack


@pytest.fixture
async def database(stack, pg_migrated, monkeypatch):
    """A database of the test's own: the audit trail cannot be cleaned."""
    private = await pg_migrated.create_database(f"w3p_{uuid4().hex[:8]}")
    stack.at["postgres"] = await asyncio.to_thread(_container, urlsplit(private.dsn_superuser).port)
    monkeypatch.setattr(e2e, "APP_DATABASE", private.database)
    return stack


_DEAD_LETTER = """
INSERT INTO event_dead_letter (id, consumer_group, original_topic, dlq_topic, event_type, user_id, raw_payload,
                               error_message, error_type)
VALUES (gen_random_uuid(), 'outbox:memory-service', 't', 't', nullif(:'p1', ''), nullif(:'p2', '')::uuid,
        convert_to(:'p3', 'UTF8') || '\\x00ff'::bytea, 'e', 'E');
"""


@pytest.mark.parametrize("event_type", ["", "session.started"])
@pytest.mark.parametrize("held_by", ["user_id", "raw_payload"])
async def test_a_dead_letter_of_the_user_is_found_without_a_type_and_in_its_bytes(database, event_type, held_by):
    user = str(uuid4())
    e2e.sql_script(database, _DEAD_LETTER, event_type, user if held_by == "user_id" else "",
                   f'{{"user_id": "{user}", broken' if held_by == "raw_payload" else "")
    assert suite._rows_holding(database, ["no-such-id", user]) == {"event_dead_letter of outbox:memory-service": 1}
    assert suite._rows_holding(database, [str(uuid4())]) == {}


async def test_the_rows_of_the_event_tables_have_their_owner_and_the_erasure_does_not_count(database):
    user = str(uuid4())
    for service, event_type in (("memory-service", "session.started"), ("safety-service", "session.started"),
                                ("safety-service", "session.started"), ("user-service", "user.deleted"),
                                ("memory-service", "user.erasure.completed")):
        e2e.sql_script(database, """
            INSERT INTO event_outbox (id, source_service, event_id, event_type, event_payload, aggregate_id, topic, partition_key)
            VALUES (gen_random_uuid(), :'p1', gen_random_uuid(), :'p2', '{}', :'p3'::uuid, 't', 'k');""", service, event_type, user)
    e2e.sql_script(database, _DEAD_LETTER, "user.deleted", user, "")
    assert suite._rows_holding(database, [user]) == {"event_outbox of memory-service": 1, "event_outbox of safety-service": 2}


async def test_an_id_in_the_bytes_of_any_table_is_found(database):
    user = str(uuid4())
    e2e.sql_script(database, """
        INSERT INTO checkpoint_blobs (thread_id, channel, version, type, blob)
        VALUES ('th', 'c', '1', 'msgpack', '\\xdc00'::bytea || convert_to(:'p1', 'UTF8'));
        INSERT INTO checkpoint_blobs (thread_id, channel, version, type, blob) VALUES ('th', 'c', '2', 'empty', NULL);""", user)
    assert suite._rows_holding(database, [user]) == {"checkpoint_blobs": 1}


_USER = ("INSERT INTO users (id, email, password_hash, display_name, encryption_key_id, created_at, updated_at) VALUES "
         "(:'p1'::uuid, 'e', 'h', 'n', 'k1', now(), now());")
_TURN = """
INSERT INTO checkpoints (thread_id, checkpoint_id, checkpoint) VALUES (:'p1', '1', '{}'), (:'p1', '2', '{}');
INSERT INTO checkpoint_blobs (thread_id, channel, version, type, blob)
VALUES (:'p1', 'messages', '1', 'msgpack', convert_to('enc:v1:k:' || :'p2', 'UTF8'));
"""


def _keys(user: str, *thread_ids: str) -> list[str]:
    codec = PHICodec(active_key_id="t1", keys={"t1": b"k" * 32}, search_salt=b"s" * 32, allow_plaintext=False)
    return [checkpoint_key(codec, user, thread_id) for thread_id in thread_ids]


async def test_a_checkpoint_is_found_by_its_key_and_by_the_part_of_its_user_only(database):
    """WS-05.F4: the raw ids of the user and the thread, with which the suite looked before, find nothing."""
    user, thread, unknown = (str(uuid4()) for _ in range(3))
    key, other = _keys(user, thread, unknown)
    for one in (key, other, *_keys(str(uuid4()), thread)):                  # the same thread id of somebody else
        e2e.sql_script(database, _TURN, one, "sealed")
    e2e.sql_script(database, suite._FAILED_TURN, key)
    assert suite._rows_holding(database, [user, thread]) == {}
    assert suite._rows_holding(database, [key]) == {"checkpoints": 2, "checkpoint_blobs": 1, "checkpoint_writes": 1}
    assert suite._rows_holding(database, [key.partition(":")[0]]) == {
        "checkpoints": 4, "checkpoint_blobs": 2, "checkpoint_writes": 1}
    assert database.sql("SELECT checkpoint_id AS id FROM checkpoint_writes") == [{"id": "2"}]       # of the newest one
    suite._assert_checkpoints_stored(database, ["", "", "", key], suite.CHECKPOINT_TABLES)
    with pytest.raises(AssertionError, match=r"\['checkpoint_writes'\] before the deletion"):
        suite._assert_checkpoints_stored(database, ["", "", "", other], suite.CHECKPOINT_TABLES)


async def test_a_failed_turn_needs_a_checkpoint(database):
    e2e.sql_script(database, suite._FAILED_TURN, _keys(str(uuid4()), "th")[0])
    assert database.sql("SELECT count(*) AS n FROM checkpoint_writes") == [{"n": 0}]


async def test_the_late_rows_are_found_by_their_ids(database):
    user, late = str(uuid4()), str(uuid4())
    [key] = _keys(user, late)
    e2e.sql_script(database, _USER, user)
    e2e.sql_script(database, suite._LATE_ROWS, user, late, key)
    assert suite._rows_holding(database, [late, key]) == dict.fromkeys(suite.LATE_TABLES, 1)
    # what the janitor of the orchestrator would delete
    assert database.sql("SELECT count(*) AS n FROM checkpoints WHERE (checkpoint->>'ts')::timestamptz < now() - interval '1 day'"
                        " OR checkpoint->'channel_versions'->>'late' <> '1'") == [{"n": 0}]


@pytest.mark.parametrize("blob,sealed,leaks", [("nothing", True, False), (journey.MARKER, True, True)])
async def test_the_cells_of_a_checkpoint_are_read_by_its_key(database, blob, sealed, leaks):
    [key] = _keys(str(uuid4()), "th")
    e2e.sql_script(database, _TURN, key, blob)
    cells = database.sql(journey._CHECKPOINT_CELLS, key, journey.MARKER)
    assert sorted(cell["source"] for cell in cells) == ["checkpoint_blobs", "checkpoints", "checkpoints"]
    assert [(cell["sealed"], cell["leaks"]) for cell in cells if cell["source"] == "checkpoint_blobs"] == [(sealed, leaks)]
    assert database.sql(journey._CHECKPOINT_CELLS, "th", journey.MARKER) == []


async def test_the_account_is_read_with_every_column_but_the_hash_of_the_password(database):
    user = SimpleNamespace(id=uuid4())
    e2e.sql_script(database, """
        INSERT INTO users (id, email, password_hash, display_name, encryption_key_id, email_hash, bio, created_at, updated_at)
        VALUES (:'p1'::uuid, 'sealed-email', 'secret-hash', 'sealed-name', 'k1', 'h', 'sealed-bio', now(), now());""", str(user.id))
    account = suite._account(database, user)
    assert account["no_password"] is False and "password_hash" not in account and "secret-hash" not in str(account)
    assert [account[column] for column in suite.PERSON] == ["sealed-email", "h", "sealed-name", None, None, "sealed-bio"]


async def test_somebody_said_of_every_column_of_the_account_whether_it_is_personal(database):
    """A new column fails here. Is it personal? Then it goes to PERSON, and _fill_account must fill it. If not: STAYS_IN_USERS."""
    user = SimpleNamespace(id=uuid4())
    e2e.sql_script(database, """
        INSERT INTO users (id, email, password_hash, display_name, encryption_key_id, created_at, updated_at)
        VALUES (:'p1'::uuid, 'e', 'h', 'n', 'k1', now(), now());""", str(user.id))
    account = suite._account(database, user)
    assert set(account) == {*suite.PERSON, *suite.STAYS_IN_USERS, *suite.EMPTY_BEFORE, *suite.CHANGES_IN_USERS}
    assert suite._unexplained(account) == []
    e2e.sql_script(database, "ALTER TABLE users ADD COLUMN legal_name text;")
    assert suite._unexplained(suite._account(database, user)) == ["legal_name"]


async def _audit_row(stack) -> int:
    stack.sql("""INSERT INTO audit_events (event_id, occurred_at, writer_service, event_type, actor_id, actor_type, action, outcome,
        resource_type, details_sha256, hmac_key_id, event_hash) VALUES (gen_random_uuid(), now(), 'user-service', 'phi_read', 'a',
        'user', 'GET /me', 'success', 'user', repeat('0', 64), 'k', repeat('0', 64)) RETURNING chain_seq""")
    [row] = stack.sql("SELECT max(chain_seq) AS n FROM audit_events")
    return row["n"]


async def test_a_changed_audit_row_is_put_back_and_so_is_its_rule(database):
    rule = "SELECT definition FROM pg_rules WHERE rulename = 'audit_events_no_update'"
    before, sequence = database.sql(rule), await _audit_row(database)
    suite._set_action(database, sequence, "GET /changed", rule_off=False)
    assert suite._action_of(database, sequence) == "GET /me"
    suite._set_action(database, sequence, "GET /changed")
    assert suite._action_of(database, sequence) == "GET /changed"
    suite._set_action(database, sequence, "GET /me")
    assert suite._action_of(database, sequence) == "GET /me"
    assert before and database.sql(rule) == before


async def test_a_changed_audit_row_is_put_back_where_the_rule_is_missing(database):
    sequence = await _audit_row(database)
    e2e.sql_script(database, "DROP RULE audit_events_no_update ON audit_events;")
    suite._set_action(database, sequence, "GET /changed", rule_off=False)
    assert suite._action_of(database, sequence) == "GET /changed"
    suite._set_action(database, sequence, "GET /me")
    assert suite._action_of(database, sequence) == "GET /me"
    assert database.sql("SELECT 1 AS n FROM pg_rules WHERE rulename = 'audit_events_no_update'") == []


async def test_a_key_is_found_by_its_name_and_by_a_value_of_every_type(stack, redis_url):
    stack.at["redis"] = await asyncio.to_thread(_container, urlsplit(redis_url).port)
    e2e.stack_exec(stack, "redis", "sh", "-c", f'printf %s "$REDIS_PASSWORD" > {PASSWORD_FILE}')
    user, other = str(uuid4()), str(uuid4())
    with redis.Redis.from_url(redis_url) as client:
        client.set(f"in the name:{user}", "1", ex=60)
        client.set("string", f'\x00\xff{{"user_id": "{user}"}}\n')
        client.hset("hash", mapping={"a": "b", "c": user})
        client.hset("hash field", mapping={user: "1"})
        client.rpush("list", "a", user)
        client.sadd("set", user)
        client.zadd("sorted set", {"a": 1.0, user: 2.0})
        client.xadd("stream", {"a": "b", "id": user})
        client.set("nobody", "7")
        client.set("somebody else", other)
        for number in range(3000):                      # more than one page of SCAN
            client.set(f"filler:{number}", number)
        found = {f"in the name:{user}", "string", "hash", "hash field", "list", "set", "sorted set", "stream"}
        assert set(e2e.redis_keys_holding(stack, ["no-such-id", user])) == found
        assert e2e.redis_keys_holding(stack, [user, other]) == sorted({*found, "somebody else"})
        assert e2e.redis_keys_holding(stack, [str(uuid4())]) == []
