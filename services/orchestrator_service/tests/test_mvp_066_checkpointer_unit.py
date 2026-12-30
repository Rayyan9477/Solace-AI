"""MVP-066: strict environments never fall back to memory; dev does with a warning; history is bounded and owner-bound."""
from __future__ import annotations

import asyncio
import dataclasses
import warnings
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.conninfo import conninfo_to_dict
from pydantic import SecretStr
from structlog.testing import capture_logs

from services.orchestrator_service.src.langgraph import checkpointer as cp
from services.orchestrator_service.src.langgraph import graph_builder as gb
from services.orchestrator_service.src.langgraph.checkpointer import (
    CheckpointAccessError,
    CheckpointerHandle,
    CheckpointJanitor,
    OwnerBoundEncryptedSerializer,
    OwnerBoundPostgresSaver,
    PHICodecCipher,
    build_conninfo,
    checkpoint_config,
    create_checkpointer,
)
from services.orchestrator_service.src.langgraph.graph_builder import (
    GraphBuilderSettings,
    OrchestratorGraphBuilder,
    TurnSettings,
)
from services.orchestrator_service.src.langgraph.state_schema import (
    MAX_THREAD_MESSAGES,
    AgentResult,
    AgentType,
    add_messages,
    create_initial_state,
)
from solace_common.request_context import acting_as_user
from solace_infrastructure.postgres import DatabaseConfigError, PostgresSettings
from solace_infrastructure.runtime import (
    ServiceRuntime,
    ServiceRuntimeSpec,
    StartupDependencyError,
    stop_service_runtime,
)
from solace_security.phi_codec import PHICodec

USER, OTHER = str(uuid4()), str(uuid4())
SECRET_TEXT = "XYZZY-PHI-1234"
UNREACHABLE = "host=127.0.0.1 port=9 dbname=x user=x password=pw-canary connect_timeout=1"


def _codec(key: bytes = b"\x11" * 32) -> PHICodec:
    return PHICodec(active_key_id="test-k1", keys={"test-k1": key}, search_salt=b"2" * 16, allow_plaintext=False)


def _serializer(*, strict: bool = True, codec: PHICodec | None = None) -> OwnerBoundEncryptedSerializer:
    return OwnerBoundEncryptedSerializer(PHICodecCipher(codec or _codec(), strict=strict), strict=strict)


# --- create_checkpointer ----------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("env", ["production", "staging"])
async def test_mvp_066_strict_without_postgres_is_fatal(env):
    with pytest.raises(StartupDependencyError):
        await create_checkpointer(environment=env, conninfo=None, codec=_codec())


@pytest.mark.asyncio
async def test_mvp_066_strict_without_a_codec_is_fatal():
    with pytest.raises(StartupDependencyError, match="codec"):
        await create_checkpointer(environment="production", conninfo=UNREACHABLE, codec=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("own,bare", [("production", "test"), ("development", "staging")])
async def test_mvp_066_strict_unreachable_postgres_is_fatal(monkeypatch, own, bare):
    monkeypatch.setenv("ENVIRONMENT", bare)
    with capture_logs() as logs, pytest.raises(StartupDependencyError) as refused:
        await create_checkpointer(environment=own, conninfo=UNREACHABLE, codec=_codec(), open_timeout_seconds=0.5)
    assert refused.value.component == "checkpointer"
    assert "pw-canary" not in f"{refused.value} {logs}" and refused.value.__cause__ is None
    assert not [t for t in asyncio.all_tasks() if t.get_name().startswith(cp.POOL_NAME)]  # the failed pool is closed


@pytest.mark.asyncio
async def test_mvp_066_development_falls_back_with_warning():
    with capture_logs() as logs:
        h = await create_checkpointer(environment="development", conninfo=None, codec=None)
    assert isinstance(h.saver, InMemorySaver) and h.durable is False and h.pool is None
    assert [entry for entry in logs if entry["log_level"] == "warning"]
    await h.aclose()


@pytest.mark.asyncio
async def test_mvp_066_development_with_postgres_down_falls_back_with_warning():
    with capture_logs() as logs:
        h = await create_checkpointer(environment="development", conninfo=UNREACHABLE, codec=_codec(),
                                      open_timeout_seconds=0.5)
    assert isinstance(h.saver, InMemorySaver) and h.durable is False
    assert [entry for entry in logs if entry["log_level"] == "warning"] and "pw-canary" not in str(logs)


@pytest.mark.asyncio
async def test_mvp_066_without_a_codec_development_never_opens_postgres(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the pool must not be opened: it would hold plaintext")
    monkeypatch.setattr(cp, "_CheckpointPool", refuse)
    with capture_logs() as logs:
        h = await create_checkpointer(environment="development", conninfo=UNREACHABLE, codec=None)
    assert isinstance(h.saver, InMemorySaver)
    [entry] = [entry for entry in logs if entry["log_level"] == "warning"]
    assert "codec" in entry["reason"]


# --- the serializer ---------------------------------------------------------------------------------------------------


def test_mvp_066_a_value_is_ciphertext_and_reads_back_for_its_owner_only():
    serializer = _serializer()
    with acting_as_user(USER):
        tag, blob = serializer.dumps_typed({"content": SECRET_TEXT})
        assert tag.endswith("+solace-phi-v1") and blob.startswith(b"enc:v1:test-k1:")
        assert serializer.loads_typed((tag, blob)) == {"content": SECRET_TEXT}
    with acting_as_user(OTHER), pytest.raises(CheckpointAccessError) as refused:
        serializer.loads_typed((tag, blob))
    assert SECRET_TEXT not in str(refused.value) and refused.value.__cause__ is None
    with acting_as_user(USER), pytest.raises(CheckpointAccessError):  # the key is gone
        _serializer(codec=_codec(b"\x12" * 32)).loads_typed((tag, blob))


def test_mvp_066_strict_needs_an_owner_and_development_does_not():
    with acting_as_user(None):
        with pytest.raises(CheckpointAccessError):
            _serializer().dumps_typed({"a": 1})
        lax = _serializer(strict=False)
        assert lax.loads_typed(lax.dumps_typed({"a": 1})) == {"a": 1}
        written = lax.dumps_typed({"a": 1})
        with pytest.raises(CheckpointAccessError):
            _serializer().loads_typed(written)


@pytest.mark.parametrize("tag", ["msgpack", "msgpack+aes", "msgpack+solace-phi-v1+aes", "null", "empty"])
def test_mvp_066_strict_refuses_a_payload_that_is_not_encrypted(tag):
    _, blob = JsonPlusSerializer().dumps_typed({"a": 1})
    with acting_as_user(USER), pytest.raises(CheckpointAccessError):
        _serializer().loads_typed((tag, blob))


def test_mvp_066_a_damaged_payload_is_an_access_error():
    with acting_as_user(USER):
        for blob in (b"\xff\xfe", b"not an envelope", b"enc:v1:test-k1:AAAA"):
            for strict in (True, False):
                with pytest.raises(CheckpointAccessError):
                    _serializer(strict=strict).loads_typed(("msgpack+solace-phi-v1", blob))


@dataclasses.dataclass
class NotAllowed:
    value: int = 1


def test_mvp_066_a_stored_blob_that_names_another_type_is_not_rebuilt():
    """PYSEC-2026-83: also when LANGGRAPH_STRICT_MSGPACK is not set."""
    serializer = _serializer()
    permissive = EncryptedSerializer(serializer.cipher, JsonPlusSerializer(allowed_msgpack_modules=True))
    with acting_as_user(USER):
        stored = permissive.dumps_typed(NotAllowed())
        assert isinstance(permissive.loads_typed(stored), NotAllowed)  # the blob does name the type
        assert not isinstance(serializer.loads_typed(stored), NotAllowed)


@pytest.mark.asyncio
async def test_mvp_066_the_allowlist_clone_of_the_library_keeps_the_refusal():
    """langgraph clones the saver when LANGGRAPH_STRICT_MSGPACK is set, and rebuilds a plain EncryptedSerializer."""
    saver = OwnerBoundPostgresSaver(object(), serde=_serializer())
    clone = saver.with_allowlist({(NotAllowed.__module__, "NotAllowed")})
    assert type(clone) is OwnerBoundPostgresSaver and clone is not saver and clone.lock is saver.lock
    with acting_as_user(USER):
        stored = clone.serde.dumps_typed(NotAllowed())
        assert clone.serde.loads_typed(stored) == NotAllowed()  # the allowlist does apply
        assert not isinstance(saver.serde.loads_typed(stored), NotAllowed)
        for blob in (JsonPlusSerializer().dumps_typed({"a": 1}),):
            with pytest.raises(CheckpointAccessError):
                clone.serde.loads_typed(blob)


# --- build_conninfo ---------------------------------------------------------------------------------------------------


def _pg(**values) -> PostgresSettings:
    return PostgresSettings(_env_file=None, **{"host": "pg.internal", "port": 5433, "database": "solace", "user": "solace_app",
                                               "password": SecretStr("p@ss w'rd/#"), "ssl_mode": "prefer",
                                               "ssl_root_cert": None, **values})


@pytest.fixture
def root_cert(tmp_path):
    from datetime import UTC, datetime, timedelta

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    key, name = ec.generate_private_key(ec.SECP256R1()), x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "test-ca")])
    now = datetime.now(UTC)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(1).not_valid_before(now).not_valid_after(now + timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True).sign(key, hashes.SHA256()))
    path = tmp_path / "root ca.pem"
    path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return str(path)


@pytest.mark.parametrize("own,bare", [("production", "test"), ("staging", "test"), ("test", "production"), (None, "staging")])
def test_mvp_066_conninfo_in_strict_verifies_the_server(monkeypatch, root_cert, own, bare):
    monkeypatch.setenv("ENVIRONMENT", bare)
    found = conninfo_to_dict(build_conninfo(_pg(ssl_mode="disable", ssl_root_cert=root_cert), environment=own))
    assert (found["sslmode"], found["sslrootcert"]) == ("verify-full", root_cert)
    assert (found["host"], str(found["port"]), found["dbname"], found["user"]) == ("pg.internal", "5433", "solace", "solace_app")
    assert found["password"] == "p@ss w'rd/#"


@pytest.mark.parametrize("wrong", [{"ssl_root_cert": None}, {"ssl_root_cert": "/nowhere/ca.pem"}, {"host": "localhost"},
                                   {"password": SecretStr("")}])
def test_mvp_066_conninfo_in_strict_refuses_unsafe_settings(root_cert, wrong):
    with pytest.raises(DatabaseConfigError):
        build_conninfo(_pg(**{"ssl_root_cert": root_cert, **wrong}), environment="production")


def test_mvp_066_conninfo_in_development_uses_the_configured_mode(root_cert):
    found = conninfo_to_dict(build_conninfo(_pg(host="[::1]")))
    assert found["sslmode"] == "prefer" and "sslrootcert" not in found and found["host"] == "::1"
    found = conninfo_to_dict(build_conninfo(_pg(ssl_mode="verify-ca", ssl_root_cert=root_cert)))
    assert (found["sslmode"], found["sslrootcert"]) == ("verify-ca", root_cert)


# --- the history ------------------------------------------------------------------------------------------------------


def test_mvp_066_history_is_bounded():
    big = [{"role": "user", "content": str(i)} for i in range(MAX_THREAD_MESSAGES)]
    out = add_messages(big, [{"role": "user", "content": "new"}])
    assert len(out) == MAX_THREAD_MESSAGES == 200 and out[-1]["content"] == "new" and out[0]["content"] == "1"


def _stub_nodes(monkeypatch, chat=None):
    async def answer(state):
        return {"agent_results": [AgentResult(agent_type=AgentType.CHAT, success=True, response_content="Tell me more.",
                                              confidence=0.7).to_dict()]}

    async def noop(state):
        return {}

    async def memory(state):
        return {"conversation_context": "", "assembled_context": "", "memory_context": {}}

    nodes = {k: noop for k in ("diagnosis", "therapy", "personality", "safety", "assessment", "emotion")}
    nodes["chat"] = chat or answer
    monkeypatch.setattr(gb, "_import_agent_nodes", lambda: nodes)
    monkeypatch.setattr(gb, "memory_retrieval_node", memory)
    monkeypatch.setattr(gb, "get_supervisor_llm_client", lambda: None)


def _builder(monkeypatch, *, chat=None, checkpointing=True):
    _stub_nodes(monkeypatch, chat)
    b = OrchestratorGraphBuilder(GraphBuilderSettings(enable_checkpointing=checkpointing), turn_settings=TurnSettings())
    b.compile()
    return b


async def _turn(b, message="hello there friend", *, user=USER, thread="t-066"):
    return await b.run_turn(user_id=user, thread_id=thread, session_id="s1", message=message, turn_id=uuid4(), channel="rest")


@pytest.mark.asyncio
async def test_mvp_066_messages_are_returned_to_their_user_only(monkeypatch):
    b = _builder(monkeypatch)
    await _turn(b, "first")
    await _turn(b, "second")
    with acting_as_user(USER.upper()):
        found = await b.get_thread_messages("t-066")
        assert [m["role"] for m in found] == ["user", "assistant"] * 2
        assert all(set(m) == {"message_id", "role", "content", "timestamp"} for m in found)
        assert [m["content"] for m in await b.get_thread_messages("t-066", limit=2)] == ["second", found[-1]["content"]]
        assert await b.get_thread_messages("t-066", limit=0) == []
        assert await b.get_thread_messages("another thread") == []
    # Stored under the other user's key, where only an error or an attack can put it: still not theirs.
    storage, blobs = b.get_checkpointer().storage, b.get_checkpointer().blobs
    mine, theirs = b._key(USER, "t-066"), b._key(OTHER, "t-066")
    storage[theirs] = storage[mine]
    blobs.update({(theirs, *place[1:]): value for place, value in list(blobs.items()) if place[0] == mine})
    for caller in (OTHER, None):
        with acting_as_user(caller), pytest.raises(CheckpointAccessError):
            await b.get_thread_messages("t-066")
    with acting_as_user(None), pytest.raises(CheckpointAccessError):
        await b.get_thread_messages("another thread")


@pytest.mark.asyncio
async def test_mvp_066_messages_without_an_owner_belong_to_nobody(monkeypatch):
    b = _builder(monkeypatch)
    config = checkpoint_config(b._key(USER, "t-066"))
    await b.get_compiled_graph().aupdate_state(config, {"messages": [{"role": "user", "content": "x"}]}, as_node="safety_postcheck")
    with acting_as_user(USER), pytest.raises(CheckpointAccessError):
        await b.get_thread_messages("t-066")


@pytest.mark.asyncio
async def test_mvp_066_without_a_checkpointer_there_are_no_messages_and_nothing_to_delete(monkeypatch):
    b = _builder(monkeypatch, checkpointing=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # langgraph warns about a durability that has no effect
        assert (await _turn(b)).degraded == []
        await b.invoke(create_initial_state(USER, "s1", "hello"), "t-066")
    with acting_as_user(USER):
        assert await b.get_thread_messages("t-066") == []
    assert await b.delete_threads(["t-066"], user_id=USER) == 0


# --- one checkpoint for a turn, and deletion --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mvp_066_a_run_writes_one_checkpoint(monkeypatch):
    b = _builder(monkeypatch)
    config = checkpoint_config(b._key(USER, "t-066"))
    await _turn(b)
    assert len([c async for c in b.get_checkpointer().alist(config)]) == 1
    await b.invoke(create_initial_state(USER, "s1", "hello"), "t-066")
    assert len([c async for c in b.get_checkpointer().alist(config)]) == 2


@pytest.mark.asyncio
async def test_mvp_066_delete_threads_counts_the_threads_that_existed(monkeypatch):
    b = _builder(monkeypatch)
    for thread in ("a", "b", "kept"):
        await _turn(b, thread=thread)
    assert await b.delete_threads(["a", "b", "a", "missing"], user_id=USER) == 2
    assert await b.delete_threads(["a"], user_id=USER) == 0 and b._thread_locks == {}
    with acting_as_user(USER):
        assert await b.get_thread_messages("a") == [] and len(await b.get_thread_messages("kept")) == 2
    with pytest.raises(TypeError):  # each character would be a thread that does not exist: nothing deleted, no error
        await b.delete_threads("kept", user_id=USER)


@pytest.mark.asyncio
async def test_mvp_066_delete_waits_for_the_running_turn_and_leaves_nothing_of_it(monkeypatch):
    started, go_on = asyncio.Event(), asyncio.Event()

    async def chat(state):
        started.set()
        await go_on.wait()
        return {}

    b = _builder(monkeypatch, chat=chat)
    turn = asyncio.create_task(_turn(b))
    await started.wait()
    deletion = asyncio.create_task(b.delete_threads(["t-066"], user_id=USER))
    await asyncio.sleep(0.05)
    assert not deletion.done()
    go_on.set()
    await turn
    assert await deletion == 1
    assert b.get_checkpointer().storage.get(b._key(USER, "t-066")) in (None, {})


@pytest.mark.asyncio
async def test_mvp_066_a_deleted_thread_does_not_come_back_with_an_unsaved_watch(monkeypatch):
    b = _builder(monkeypatch)
    await _turn(b)
    b._unsaved_watches[b._key(USER, "t-066")] = {"started_at": "x"}
    assert await b.delete_threads(["t-066"], user_id=USER) == 1
    assert b._unsaved_watches == {}


@pytest.mark.asyncio
async def test_mvp_066_a_deletion_that_fails_is_raised_and_keeps_the_watch(monkeypatch):
    b = _builder(monkeypatch)
    await _turn(b)
    b._unsaved_watches[b._key(USER, "t-066")] = watch = {"started_at": "x"}

    async def broken(thread_id):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(b.get_checkpointer(), "adelete_thread", broken)
    with pytest.raises(RuntimeError, match="synthetic"):
        await b.delete_threads(["t-066"], user_id=USER)
    assert b._unsaved_watches == {b._key(USER, "t-066"): watch} and b._thread_locks == {}


# --- from_runtime -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("checkpointing", [True, False])
def test_mvp_066_a_strict_builder_has_no_memory_of_its_own(monkeypatch, checkpointing):
    monkeypatch.setenv("ENVIRONMENT", "production")
    with pytest.raises(StartupDependencyError) as refused:
        OrchestratorGraphBuilder(GraphBuilderSettings(enable_checkpointing=checkpointing))
    assert refused.value.component == "checkpointer"
    given = InMemorySaver()
    assert OrchestratorGraphBuilder(checkpointer=given).get_checkpointer() is given


class _Plane:
    async def publish(self, event, *, conn=None):
        return event.metadata.event_id


def _runtime(*, environment="test", codec=None, uses_postgres=True, pool=True):
    runtime = ServiceRuntime(ServiceRuntimeSpec(service_name="orchestrator-service", environment=environment,
                                                uses_postgres=uses_postgres, event_plane="publish_consume"))
    runtime.event_plane, runtime.phi_codec = _Plane(), codec
    runtime.pg_pool = object() if pool else None
    return runtime


@pytest.fixture
def pg_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env file
    for name in ("HOST", "PORT", "DATABASE", "USER", "PASSWORD", "SSL_MODE", "SSL_ROOT_CERT"):
        monkeypatch.delenv(f"POSTGRES_{name}", raising=False)
    monkeypatch.setenv("POSTGRES_HOST", "pg.internal")
    monkeypatch.setenv("POSTGRES_PASSWORD", "pw-canary")


@pytest.fixture
def created(monkeypatch):
    """A stand-in for create_checkpointer: what it was asked for, and the pool that it "opened"."""
    seen = {"closed": False}

    class Handle(CheckpointerHandle):
        async def aclose(self):
            seen["closed"] = True

    class Pool:
        def connection(self):
            raise RuntimeError("synthetic")

    async def create(**asked):
        seen.update(asked)
        return Handle(saver=InMemorySaver(), pool=Pool(), durable=True)

    monkeypatch.setattr(gb, "create_checkpointer", create)
    return seen


@pytest.mark.asyncio
async def test_mvp_066_from_runtime_opens_the_durable_checkpointer_and_its_janitor(monkeypatch, pg_env, created):
    _stub_nodes(monkeypatch)
    monkeypatch.setenv("ORCHESTRATOR_CHECKPOINT_TTL_DAYS", "7")  # a shorter time than the default (D-24)
    kept_for, janitor = [], gb.CheckpointJanitor
    monkeypatch.setattr(gb, "CheckpointJanitor",
                        lambda *args, **kwargs: kept_for.append(kwargs["ttl_days"]) or janitor(*args, **kwargs))
    codec, runtime = _codec(), _runtime()
    runtime.phi_codec = codec
    b = await OrchestratorGraphBuilder.from_runtime(runtime)
    try:
        assert created["codec"] is codec and created["environment"] == "test"
        assert conninfo_to_dict(created["conninfo"])["host"] == "pg.internal"
        assert kept_for == [7]
        names = [name for name, _ in runtime._shutdown_closers]
        assert names[0] == "checkpointer" and names[-1] == "checkpoint_janitor"  # they run in reverse order
        await asyncio.sleep(0.05)
        assert runtime.dead_background_task() is None  # a janitor whose run fails goes on
        assert b._compiled is not None and not created["closed"]
    finally:
        await stop_service_runtime(runtime)
    assert created["closed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("own,bare", [("production", "test"), ("test", "staging")])
async def test_mvp_066_from_runtime_in_strict_verifies_the_server(monkeypatch, pg_env, created, root_cert, own, bare):
    """D-15, also for a service that is strict only by its own environment."""
    monkeypatch.setenv("ENVIRONMENT", bare)
    monkeypatch.setenv("POSTGRES_SSL_ROOT_CERT", root_cert)
    _stub_nodes(monkeypatch)
    runtime = _runtime(environment=own, codec=_codec())
    await OrchestratorGraphBuilder.from_runtime(runtime)
    await stop_service_runtime(runtime)
    asked = conninfo_to_dict(created["conninfo"])
    assert (asked["sslmode"], asked["sslrootcert"]) == ("verify-full", root_cert)


@pytest.mark.asyncio
@pytest.mark.parametrize("own,bare", [("production", "test"), ("test", "staging")])
@pytest.mark.parametrize("missing,reason", [("pool", "there is no database"), ("spec", "there is no database"),
                                            ("codec", "no PHI codec"), ("root_cert", "POSTGRES_"), ("password", "POSTGRES_"),
                                            (None, None)])
async def test_mvp_066_from_runtime_in_strict_needs_everything(monkeypatch, pg_env, root_cert, own, bare, missing, reason):
    """The database can be opened, so only what is missing refuses the start."""
    async def opened(*args, **kwargs):
        return CheckpointerHandle(saver=InMemorySaver(), pool=None, durable=False)

    monkeypatch.setattr(cp, "_open", opened)
    monkeypatch.setenv("ENVIRONMENT", bare)
    if missing == "password":
        monkeypatch.delenv("POSTGRES_PASSWORD")
    if missing != "root_cert":
        monkeypatch.setenv("POSTGRES_SSL_ROOT_CERT", root_cert)
    _stub_nodes(monkeypatch)
    runtime = _runtime(environment=own, codec=None if missing == "codec" else _codec(), pool=missing != "pool",
                       uses_postgres=missing != "spec")
    try:
        if missing is None:
            await OrchestratorGraphBuilder.from_runtime(runtime)
            return
        with pytest.raises(StartupDependencyError, match=reason) as refused:
            await OrchestratorGraphBuilder.from_runtime(runtime)
        assert refused.value.component == "checkpointer" and "pw-canary" not in str(refused.value)
    finally:
        await stop_service_runtime(runtime)


@pytest.mark.asyncio
@pytest.mark.parametrize("own,bare", [("production", "test"), ("test", "staging")])
async def test_mvp_066_from_runtime_in_strict_refuses_checkpointing_switched_off(monkeypatch, created, own, bare):
    monkeypatch.setenv("ENVIRONMENT", bare)
    with pytest.raises(StartupDependencyError) as refused:
        await OrchestratorGraphBuilder.from_runtime(_runtime(environment=own, codec=_codec()),
                                                    GraphBuilderSettings(enable_checkpointing=False))
    assert refused.value.component == "checkpointer" and "conninfo" not in created


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["codec", "pool", "password"])
async def test_mvp_066_from_runtime_in_development_keeps_threads_in_memory_with_a_warning(monkeypatch, pg_env, missing):
    if missing == "password":
        monkeypatch.delenv("POSTGRES_PASSWORD")
    runtime = _runtime(codec=None if missing == "codec" else _codec(), pool=missing != "pool")
    with capture_logs() as logs:
        b = await OrchestratorGraphBuilder.from_runtime(runtime)
    try:
        assert isinstance(b.get_checkpointer(), InMemorySaver) and "checkpoint_janitor" not in runtime._background_tasks
        assert [e for e in logs if e["event"] == "orchestrator_checkpoints_in_memory" and e["log_level"] == "warning"]
    finally:
        await stop_service_runtime(runtime)


@pytest.mark.asyncio
async def test_mvp_066_from_runtime_in_development_can_switch_checkpointing_off(created):
    runtime = _runtime(codec=_codec())
    b = await OrchestratorGraphBuilder.from_runtime(runtime, GraphBuilderSettings(enable_checkpointing=False))
    try:
        assert b.get_checkpointer() is None and "conninfo" not in created
    finally:
        await stop_service_runtime(runtime)


# --- the janitor ------------------------------------------------------------------------------------------------------


def test_mvp_066_checkpoint_settings_have_their_defaults(monkeypatch):
    settings = TurnSettings(_env_file=None)
    assert (settings.checkpoint_ttl_days, settings.checkpoint_janitor_interval_seconds) == (30, 3600)
    monkeypatch.setenv("ORCHESTRATOR_CHECKPOINT_TTL_DAYS", "0")
    with pytest.raises(ValueError, match="checkpoint_ttl_days"):
        TurnSettings(_env_file=None)


@pytest.mark.parametrize("wrong", [{"ttl_days": 0}, {"ttl_days": 30, "keep_last": 0}])
def test_mvp_066_a_janitor_that_would_delete_every_thread_is_refused(wrong):
    with pytest.raises(ValueError):
        CheckpointJanitor(object(), **wrong)


@pytest.mark.asyncio
async def test_mvp_066_the_janitor_gets_only_the_lock_of_a_thread_on_which_nothing_runs(monkeypatch):
    b = _builder(monkeypatch)
    async with b._thread_lock("t-066"):
        assert b._free_thread_lock("t-066") is None
        async with b._free_thread_lock("another thread"):
            assert set(b._thread_locks) == {"t-066", "another thread"}
    assert b._thread_locks == {}


@pytest.mark.asyncio
async def test_mvp_066_the_janitor_goes_on_after_a_failed_run(monkeypatch):
    janitor, runs = CheckpointJanitor(object(), ttl_days=30), []

    async def run_once():
        runs.append(1)
        raise RuntimeError("synthetic detail")

    monkeypatch.setattr(janitor, "run_once", run_once)
    with capture_logs() as logs:
        task = asyncio.create_task(janitor.run(interval_seconds=0.01))
        await asyncio.sleep(0.1)
        assert not task.done()
        task.cancel()
    assert len(runs) > 1 and logs[0]["error_type"] == "RuntimeError" and "synthetic detail" not in str(logs)
