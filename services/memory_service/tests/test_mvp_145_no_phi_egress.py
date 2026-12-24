"""MVP-145/277/279: no direct embedding egress, honest settings, no query or stored text in logs (WS-17.13)."""
from __future__ import annotations

import ast
import logging
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
import structlog
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from structlog.testing import capture_logs

from services.memory_service.src import api as memory_api_module
from services.memory_service.src import events as events_module
from services.memory_service.src import main as memory_main
from services.memory_service.src.domain import consolidation, knowledge_graph
from services.memory_service.src.domain.models import MemoryServiceSettings
from services.memory_service.src.domain.service import MemoryService
from services.memory_service.src.infrastructure import rag_pipeline, redis_cache, weaviate_repo
from services.memory_service.src.main import MemoryServiceAppSettings
from solace_clinical.lexicon import load_lexicon
from solace_infrastructure.runtime import StartupDependencyError

MARKER = "SYNTHETIC-PHI-MARKER"
SRC = Path(memory_main.__file__).parent
# Clients that could send text to a vendor from inside the service; the LLM gateway lives in src/
HTTP_CLIENTS = {"httpx", "requests", "aiohttp", "openai", "anthropic", "urllib3", "urllib.request", "http.client"}
# Names that hold a user's own words, or a whole object that does
TEXT_NAMES = {
    "content", "text", "query", "message", "messages", "summary", "subject", "predicate", "object", "object_value",
    "topic", "topics", "key_topics", "title", "description", "entity_name", "document", "documents", "facts", "triple",
    "record", "records", "request", "metadata", "current_message", "initial_context", "assembled_context",
    # the other free-text fields of the API; the client or the model fills them, so a "type" is no fixed word either
    "content_type", "session_type", "emotion_detected", "retrieval_query", "priority_topics", "summary_generated",
    "previous_session_summary", "profile_facts", "knowledge_graph", "recent_sessions", "therapeutic_context",
    # the same texts under the names the modules give them
    "obj", "payload", "event_data", "fact", "fact_data", "extracted_facts", "new_content",
    "query_text", "query_tokens", "rephrased_queries", "keyword", "existing_context", "user_messages", "memory_records",
    "summary_text", "summary_data", "previous_summary", "key_insights", "progress_notes", "final_context", "profile",
    "user_profile", "personal_facts", "safety_information", "support_network", "triggers", "trigger", "strategy",
    "coping_strategies", "diagnosed_conditions", "current_treatments", "topics_detected", "emotional_arc", "emotion",
    "alias", "aliases", "attributes", "related_entities", "entities_affected", "triples_created", "session_memory",
    "working_memory", "priority_content",
}
# Fields of the API that are text by type only: a role is one of two words, the others name sections of the context
NOT_TEXT = {"role", "sources_used", "token_breakdown"}


class RecordingLogger:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __getattr__(self, level):
        def _log(event, **kwargs):
            self.calls.append((level, event, kwargs))
        return _log


class _Down:
    """A client whose every use fails with an error that quotes the user's text, as real clients do."""

    def __getattr__(self, name):
        raise ConnectionError(MARKER)


@pytest.fixture(scope="module", autouse=True)
def _lexicon() -> None:
    """The first load takes many seconds of CPU: here, once, not inside a test."""
    load_lexicon()


@pytest.fixture
def lifespan_app() -> Iterator[FastAPI]:
    """The app of the service. Its lifespan replaces the process's logging set-up; later tests get theirs back."""
    root, configured, config = logging.getLogger(), structlog.is_configured(), structlog.get_config()
    handlers, level = list(root.handlers), root.level
    yield memory_main.app
    root.handlers[:] = handlers
    root.setLevel(level)
    structlog.reset_defaults()
    if configured:
        structlog.configure(**config)


def _modules() -> list[tuple[str, ast.Module]]:
    found = [(str(path.relative_to(SRC)), ast.parse(path.read_text(encoding="utf-8")))
             for path in sorted(SRC.rglob("*.py"))]
    assert len(found) > 20
    return found


# --- MVP-145: no embedding egress ----------------------------------------------------------------------------------


async def test_mvp_145_store_never_calls_an_external_embedding_api(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-synthetic-not-a-key")
    urls: list[str] = []
    vectors: list = []

    class _RecordingClient:
        def __init__(self, *args, **kwargs) -> None: ...
        async def __aenter__(self): return self
        async def __aexit__(self, *exc): return False

        async def post(self, url, **kwargs):
            urls.append(url)
            raise AssertionError("no network in tests")

    class _Weaviate:
        def is_initialized(self) -> bool: return True

        async def store_vector(self, record):
            vectors.append(record)
            return record.record_id

    monkeypatch.setattr(httpx, "AsyncClient", _RecordingClient)
    service = MemoryService(settings=MemoryServiceSettings(enable_auto_consolidation=False, enable_decay=False),
                            weaviate_repo=_Weaviate())
    await service.store_memory(user_id=uuid4(), session_id=None, content="synthetic diary entry",
                               content_type="message", tier="tier_3_session", retention_category="medium_term",
                               importance_score=Decimal("0.5"), metadata={})
    assert urls == []
    assert [(record.content, record.embedding) for record in vectors] == [("synthetic diary entry", [])]


def test_mvp_145_no_module_of_the_service_imports_an_http_client() -> None:
    offenders = []
    for name, tree in _modules():
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported = {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                imported = {node.module} | {f"{node.module}.{alias.name}" for alias in node.names}
            else:
                continue
            if imported & HTTP_CLIENTS or {each.split(".")[0] for each in imported} & HTTP_CLIENTS:
                offenders.append((name, node.lineno))
    assert offenders == []


@pytest.mark.parametrize(("own", "bare"), [
    ("staging", "test"), ("production", "test"), ("development", "staging"), ("development", "production"),
])
def test_mvp_145_strict_refuses_an_enabled_weaviate(monkeypatch, fake_codec, own, bare) -> None:
    """D-04: Weaviate writes are off. It would hold the text in clear, and nothing reads it (WS-17.10)."""
    monkeypatch.setenv("WEAVIATE_ENABLED", "true")
    monkeypatch.setenv("ENVIRONMENT", bare)
    with pytest.raises(StartupDependencyError) as exc_info:
        _build(own, fake_codec)
    assert exc_info.value.component == "weaviate"


@pytest.mark.parametrize(("own", "bare", "enabled"), [("staging", "staging", "false"), ("test", "test", "true")])
def test_mvp_145_weaviate_off_in_strict_or_on_outside_it_still_starts(
        monkeypatch, fake_codec, own, bare, enabled) -> None:
    monkeypatch.setenv("WEAVIATE_ENABLED", enabled)
    monkeypatch.setenv("ENVIRONMENT", bare)
    assert (_build(own, fake_codec)._weaviate_repo is not None) is (enabled == "true")


def _build(environment: str, codec) -> MemoryService:
    runtime = SimpleNamespace(pg_pool=object(), redis=None, phi_codec=codec, event_plane=None)
    return memory_main.build_memory_service(
        runtime, memory_main.SETTINGS.model_copy(update={"environment": environment}))


# --- MVP-277: the configuration says that there is no semantic retrieval --------------------------------------------


def test_mvp_277_only_the_none_embeddings_provider_is_accepted(monkeypatch) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDINGS_PROVIDER", "openai")
    with pytest.raises(ValidationError):
        MemoryServiceAppSettings()
    monkeypatch.setenv("MEMORY_EMBEDDINGS_PROVIDER", "none")
    assert MemoryServiceAppSettings().embeddings_provider == "none"
    monkeypatch.delenv("MEMORY_EMBEDDINGS_PROVIDER")
    assert MemoryServiceAppSettings().embeddings_provider == "none"


def test_mvp_277_the_start_says_once_that_semantic_retrieval_is_off(monkeypatch, lifespan_app) -> None:
    monkeypatch.delenv("WEAVIATE_ENABLED", raising=False)
    recorder = RecordingLogger()
    monkeypatch.setattr(memory_main, "logger", recorder)
    with TestClient(lifespan_app):
        pass
    said = [call for call in recorder.calls if call[1] == "memory_semantic_retrieval_disabled"]
    assert said == [("info", "memory_semantic_retrieval_disabled", {"embeddings_provider": "none"})]


# --- MVP-279: neither the query nor stored text in the logs ---------------------------------------------------------


def test_mvp_279_retrieve_does_not_log_the_query_text(memory_api, monkeypatch) -> None:
    recorder = RecordingLogger()
    monkeypatch.setattr(memory_api_module, "logger", recorder)
    user_id = str(uuid4())
    memory_api(user_id).post("/api/v1/memory/retrieve",
                             json={"user_id": user_id, "query": "Dr. Moreno put me on lithium"})
    assert recorder.calls
    assert "lithium" not in repr(recorder.calls)


@pytest.mark.parametrize(("route", "body"), [
    ("store", {"content": MARKER, "tier": "tier_3_session", "metadata": {"note": MARKER}}),
    ("session/message", {"session_id": str(uuid4()), "role": "user", "content": MARKER}),
    ("context", {"current_message": MARKER, "retrieval_query": MARKER}),
    ("retrieve", {"query": MARKER}),
], ids=["store", "session-message", "context", "retrieve"])
def test_mvp_279_no_module_logs_the_request_text(memory_api, memory_service_inmem, route, body) -> None:
    """Every logger of the service, with a vector store that fails and quotes what it was sent."""
    vectors = _vectors()
    memory_service_inmem._weaviate_repo = vectors
    user_id = str(uuid4())
    with capture_logs() as logs:
        response = memory_api(user_id).post(f"/api/v1/memory/{route}", json={"user_id": user_id, **body})
    assert response.status_code in (200, 201), response.text
    assert logs and MARKER not in repr(logs)


def _vectors() -> weaviate_repo.WeaviateRepository:
    repo = weaviate_repo.WeaviateRepository(weaviate_repo.WeaviateSettings(enabled=True, _env_file=None))
    repo._client, repo._initialized = _Down(), True
    repo._collections = {name.value: _Down() for name in weaviate_repo.CollectionName}
    return repo


def _cache(codec) -> redis_cache.RedisCache:
    cache = redis_cache.RedisCache(redis_cache.RedisSettings(_env_file=None), client=_Down(), codec=codec)
    cache._initialized = True
    return cache


def _assert_only_the_type(recorder: RecordingLogger, event: str, error_type: str = "ConnectionError") -> None:
    assert MARKER not in repr(recorder.calls)
    failures = [kwargs for _, name, kwargs in recorder.calls if name == event]
    assert failures and all(kwargs["error_type"] == error_type for kwargs in failures)


def _event(value) -> str:
    return value if isinstance(value, str) else "call"


@pytest.mark.parametrize(("event", "call"), [
    ("vector_store_failed", lambda repo: repo.store_vector(weaviate_repo.VectorRecord(content=MARKER))),
    ("batch_store_failed", lambda repo: repo.store_batch([weaviate_repo.VectorRecord(content=MARKER)])),
    ("vector_search_failed", lambda repo: repo.search_similar([0.1], uuid4())),
    ("keyword_search_failed", lambda repo: repo.search_by_keyword(MARKER, uuid4())),
    ("hybrid_search_failed", lambda repo: repo.hybrid_search(MARKER, [0.1], uuid4())),
    ("session_fetch_failed", lambda repo: repo.get_by_session(uuid4(), uuid4())),
    ("vector_delete_failed", lambda repo: repo.delete_record(uuid4(), "ConversationMemory")),
    ("count_failed", lambda repo: repo.get_collection_count("ConversationMemory")),
], ids=_event)
async def test_mvp_279_a_vector_store_error_is_logged_by_type(monkeypatch, event, call) -> None:
    recorder = RecordingLogger()
    monkeypatch.setattr(weaviate_repo, "logger", recorder)
    await call(_vectors())
    _assert_only_the_type(recorder, event)


@pytest.mark.parametrize(("event", "call"), [
    ("working_memory_delete_failed", lambda cache: cache.delete_working_memory(uuid4(), uuid4())),
    ("session_state_delete_failed", lambda cache: cache.delete_session_state(uuid4(), uuid4())),
    ("embedding_cache_failed", lambda cache: cache.cache_embedding("hash", [0.1])),
    ("embedding_get_failed", lambda cache: cache.get_cached_embedding("hash")),
    ("session_count_get_failed", lambda cache: cache.get_user_session_count(uuid4())),
    ("session_count_incr_failed", lambda cache: cache.increment_user_session_count(uuid4())),
    ("redis_health_check_failed", lambda cache: cache.health_check()),
], ids=_event)
async def test_mvp_279_a_cache_error_is_logged_by_type(monkeypatch, fake_codec, event, call) -> None:
    recorder = RecordingLogger()
    monkeypatch.setattr(redis_cache, "logger", recorder)
    await call(_cache(fake_codec))
    _assert_only_the_type(recorder, event)


async def test_mvp_279_a_failed_redis_connection_is_logged_by_type(monkeypatch, fake_codec) -> None:
    import asyncio

    import redis.asyncio

    async def _no_wait(delay) -> None: ...

    recorder = RecordingLogger()
    monkeypatch.setattr(redis_cache, "logger", recorder)
    monkeypatch.setattr(redis.asyncio, "Redis", lambda **kwargs: _Down())
    monkeypatch.setattr(asyncio, "sleep", _no_wait)
    cache = redis_cache.RedisCache(redis_cache.RedisSettings(_env_file=None), codec=fake_codec)
    await cache.initialize(max_retries=1)
    assert cache.is_initialized() is False
    _assert_only_the_type(recorder, "redis_connect_retry")
    _assert_only_the_type(recorder, "redis_init_failed")


async def test_mvp_279_a_failed_event_is_logged_by_type(monkeypatch) -> None:
    async def _fail(*args) -> None:
        raise ConnectionError(MARKER)

    recorder = RecordingLogger()
    monkeypatch.setattr(events_module, "logger", recorder)
    event = events_module.MemoryEventFactory.safety_memory_created(uuid4(), uuid4(), uuid4(), "synthetic", "HIGH")
    assert await events_module.MemoryEventPublisher(SimpleNamespace(publish=_fail)).publish(event) is False
    _assert_only_the_type(recorder, "event_publish_failed")
    consumer = events_module.MemoryEventConsumer()
    consumer.register_handler(event.event_type, _fail)
    assert await consumer.process_event(event.model_dump()) is False
    _assert_only_the_type(recorder, "event_processing_failed")


async def test_mvp_279_a_retrieval_pipeline_error_is_logged_by_type(monkeypatch) -> None:
    async def _fail(**kwargs):
        raise ConnectionError(MARKER)

    recorder = RecordingLogger()
    monkeypatch.setattr(rag_pipeline, "logger", recorder)
    await rag_pipeline.LLMGrader(SimpleNamespace(is_available=True, generate=_fail)).grade(MARKER, MARKER)
    _assert_only_the_type(recorder, "llm_grader_fallback")
    await rag_pipeline.RAGPipeline(retriever=SimpleNamespace(retrieve=_fail)).retrieve_and_grade(MARKER, uuid4())
    _assert_only_the_type(recorder, "retrieval_failed")


async def test_mvp_279_a_failed_consolidation_keeps_only_the_type(monkeypatch) -> None:
    async def _fail(*args):
        raise RuntimeError(MARKER)

    recorder = RecordingLogger()
    monkeypatch.setattr(consolidation, "logger", recorder)
    pipeline = consolidation.ConsolidationPipeline()
    monkeypatch.setattr(pipeline, "_extract_facts", _fail)
    output = await pipeline.consolidate(uuid4(), uuid4(), [], True, False, False, False)
    assert (output.phase, output.error) == (consolidation.ConsolidationPhase.FAILED, "RuntimeError")
    _assert_only_the_type(recorder, "consolidation_failed", "RuntimeError")


def test_mvp_279_the_knowledge_graph_logs_neither_the_error_text_nor_the_entities(monkeypatch) -> None:
    def _fail(match):
        raise ValueError(MARKER)

    recorder = RecordingLogger()
    monkeypatch.setattr(knowledge_graph, "logger", recorder)
    entity, relation = knowledge_graph.EntityType, knowledge_graph.RelationType
    monkeypatch.setattr(knowledge_graph.TripleExtractor, "PATTERNS",
                        [("synthetic", entity.USER, relation.IS, entity.PERSON, _fail)])
    user_id = uuid4()
    knowledge_graph.TripleExtractor(user_id).extract("synthetic")
    _assert_only_the_type(recorder, "triple_extraction_error", "ValueError")
    knowledge_graph.KnowledgeGraph(user_id).add_triple(knowledge_graph.KnowledgeTriple(
        user_id=user_id, subject=MARKER, subject_type=entity.PERSON, predicate=relation.FEELS,
        object=MARKER, object_type=entity.EMOTION))
    assert recorder.calls[-1][1] == "triple_added" and MARKER not in repr(recorder.calls)


def test_mvp_279_no_log_call_can_carry_the_text_of_an_exception() -> None:
    """In a log call a caught exception appears only as ``type(e)``, and nothing prints a traceback."""
    offenders = []
    for name, tree in _modules():
        offenders += [(name, node.lineno) for node in _log_calls(tree)
                      if node.func.attr == "exception" or any(kw.arg in ("exc_info", "error") for kw in node.keywords)]
        for handler in ast.walk(tree):
            if isinstance(handler, ast.ExceptHandler) and handler.name:
                offenders += [(name, call.lineno) for call in _log_calls(handler) if _names_the_error(call, handler.name)]
    assert sorted(set(offenders)) == []


def test_mvp_279_no_log_call_carries_a_field_of_user_text() -> None:
    """A log call may count, compare or name the type of a text, but never carry the text itself."""
    offenders = [(name, ast.unparse(node.args[0]), text) for name, tree in _modules() for node in _log_calls(tree)
                 for value in (*node.args, *(kw.value for kw in node.keywords)) for text in sorted(_text_in(value))]
    assert offenders == []


@pytest.mark.parametrize("expression", [
    'item["content"]', 'item.get("content", "")', 'item.pop("content")', 'getattr(item, "content")',
    'item.get(key="content")', 'itemgetter("content")(item)', 'str(item.get("content"))[:20]',
    'f"{item.get(\'content\')}"', '{"first": item.get("content")}', '[each.get("content") for each in found]',
    'request.retrieval_query', 'retrieval_query or ""',
])
def test_mvp_279_the_guard_sees_a_text_however_it_is_read(expression) -> None:
    assert _text_in(ast.parse(expression, mode="eval").body) in ({"content"}, {"retrieval_query"})


@pytest.mark.parametrize("expression", [
    'len(item.get("content", ""))', 'bool(item.get("content"))', 'item.get("content") is None',
    'str(item.get("id"))', 'len(request.retrieval_query or "")', '"content"',
])
def test_mvp_279_the_guard_allows_a_length_a_test_or_another_key(expression) -> None:
    assert _text_in(ast.parse(expression, mode="eval").body) == set()


def test_mvp_279_the_guard_knows_every_free_text_field_of_the_api() -> None:
    """A new ``str`` or ``Any`` field of a request or response is a text, or is listed as not one."""
    fields = {node.target.id for cls in ast.walk(dict(_modules())["schemas.py"]) if isinstance(cls, ast.ClassDef)
              for node in cls.body if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
              and {each.id for each in ast.walk(node.annotation) if isinstance(each, ast.Name)} & {"str", "Any"}}
    assert {"content", "retrieval_query"} <= fields
    assert sorted(fields - TEXT_NAMES - NOT_TEXT) == []


def _text_in(node: ast.AST) -> set[str]:
    """The ``TEXT_NAMES`` whose value reaches the log through this expression."""
    if isinstance(node, ast.Compare):
        return set()
    if isinstance(node, ast.Name | ast.Attribute):
        return {node.id if isinstance(node, ast.Name) else node.attr} & TEXT_NAMES
    parts = list(ast.iter_child_nodes(node))
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in ("len", "bool", "type"):
            return set()
        parts = [*node.args, *(kw.value for kw in node.keywords)]
        # Read by key: item.get("content"), getattr(item, "content"), itemgetter("content")(item)
        keys = parts
        parts = parts + ([] if isinstance(node.func, ast.Name) else [getattr(node.func, "value", node.func)])
    else:
        keys = [node.slice] if isinstance(node, ast.Subscript) else []
    found = {key.value for key in keys if isinstance(key, ast.Constant)} & TEXT_NAMES
    return found.union(*(_text_in(part) for part in parts))


def _log_calls(tree: ast.AST) -> list[ast.Call]:
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "logger"]


def _names_the_error(call: ast.Call, error: str) -> bool:
    typed = {id(arg) for node in ast.walk(call) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
             and node.func.id == "type" for arg in node.args}
    return any(isinstance(node, ast.Name) and node.id == error and id(node) not in typed for node in ast.walk(call))
