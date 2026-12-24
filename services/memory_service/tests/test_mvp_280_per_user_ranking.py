"""MVP-278/280/281/282: ranking is per user and leaves no shared index behind (WS-17.10)."""
from __future__ import annotations

import inspect
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from services.memory_service.src import main as memory_main
from services.memory_service.src.domain.models import MemoryRecord, MemoryServiceSettings
from services.memory_service.src.domain.service import MemoryService
from services.memory_service.src.infrastructure import hybrid_search
from services.memory_service.src.infrastructure.hybrid_search import BM25Index, HybridSearchEngine
from services.memory_service.src.infrastructure.weaviate_repo import SearchResult as VectorHit

SESSION = uuid4()
SETTINGS = MemoryServiceSettings(enable_auto_consolidation=False, enable_decay=False)
MARKER = "SYNTHETIC-PHI-MARKER"


def _service():
    runtime = SimpleNamespace(pg_pool=None, redis=None, phi_codec=None, event_plane=None)
    return memory_main.build_memory_service(runtime, memory_main.SETTINGS)


async def _say(service, user_id, text, importance="0.5"):
    await service.add_message(user_id=user_id, session_id=SESSION, role="user", content=text,
                              emotion_detected=None, importance_override=Decimal(importance), metadata={})


async def _query(service, user_id, text, *, tiers=("tier_3_session",), limit=10):
    result = await service.retrieve_memories(user_id=user_id, session_id=None, tiers=tiers and list(tiers),
                                             query=text, limit=limit, min_importance=Decimal("0"),
                                             time_range_hours=None)
    return [r.content for r in result.records]


def _held_indexes(service):
    return [value for value in vars(service).values() if isinstance(value, HybridSearchEngine | BM25Index)]


# --- MVP-278: the query ranks -------------------------------------------------------------------


async def test_mvp_278_query_is_ranked_not_substring_filtered() -> None:
    service, user_id = _service(), uuid4()
    # The best match is also the oldest, so the order cannot come from the time
    for text in ("panic attacks and more panic attacks", "attacks of panic at night", "synthetic grocery list"):
        await _say(service, user_id, text)
    assert await _query(service, user_id, "panic attacks") == [
        "panic attacks and more panic attacks", "attacks of panic at night"]


async def test_mvp_278_relevance_decides_before_importance() -> None:
    service, user_id = _service(), uuid4()
    await _say(service, user_id, "panic attacks and more panic attacks", importance="0.1")
    await _say(service, user_id, "attacks of panic at night", importance="1.0")
    assert await _query(service, user_id, "attacks panic", limit=1) == ["panic attacks and more panic attacks"]


async def test_mvp_278_without_a_query_importance_still_decides() -> None:
    service, user_id = _service(), uuid4()
    await _say(service, user_id, "important", importance="0.9")
    await _say(service, user_id, "newer", importance="0.1")
    assert await _query(service, user_id, None) == ["important", "newer"]


# "sister" is ranked and "SIST" is only a substring
@pytest.mark.parametrize("query", ["sister", "SIST"])
async def test_mvp_278_equal_matches_come_newest_first(query) -> None:
    service, user_id, now = MemoryService(settings=SETTINGS), uuid4(), datetime.now(UTC)
    for age in (3, 1, 2):
        service._store_to_tier(MemoryRecord(user_id=user_id, tier="tier_3_session", content=f"my sister {age}x",
                                            created_at=now - timedelta(hours=age)), "tier_3_session")
    assert await _query(service, user_id, query, limit=2) == ["my sister 1x", "my sister 2x"]


async def test_mvp_278_a_substring_match_is_not_added_to_a_ranking() -> None:
    service, user_id = _service(), uuid4()
    for text in ("cannot sleep", "sleeping badly"):
        await _say(service, user_id, text)
    assert await _query(service, user_id, "sleep") == ["cannot sleep"]
    assert await _query(service, user_id, "sleepi") == ["sleeping badly"]  # the ranking finds nothing


# The therapy service sends the user's whole message as the query
@pytest.mark.parametrize(("query", "expected"), [
    ("when did i start to take my medication and how was it", ["my medication makes me dizzy"]),
    ("Is there something about insomnia in the notes?", []),
    ("I don't know what's wrong, I'm dizzy and it's my fault", ["my medication makes me dizzy"]),
    ("was it in the spring", ["i am going to see my mum in the spring"])])
async def test_mvp_278_common_words_of_a_message_match_nothing(query, expected) -> None:
    service, user_id = _service(), uuid4()
    for text in ("my medication makes me dizzy", "i had to do it for my sister and she was glad",
                 "we went to the park and it was fine", "i am going to see my mum in the spring",
                 "it was a long day at the office", "i don't mind, it's fine"):
        await _say(service, user_id, text)
    assert await _query(service, user_id, query, tiers=None, limit=3) == expected


# There is no stemming, so "hurt" does not find "hurting": the small word is the only link between the two
@pytest.mark.parametrize(("query", "record"), [
    ("did i ever hurt myself", "i keep hurting myself when it gets bad"),
    ("did he hurt himself", "my brother was hurting himself again"),
    ("i feel nothing", "there is nothing left for me"),
    ("do i feel anything", "it is weeks since feeling anything"),
    ("does everyone hate me", "everyone hates me"),
    ("did someone touch me", "someone touched me at the party"),
    ("did something happen to me", "something happened to me at the party"),
    ("did i cut again", "i was cutting again last night"),
    ("what did i go through", "i cannot talk about what i went through"),
    ("would they cope without me", "coping is easier for them without me"),
    ("did i say i give up", "i am close to giving up"),
    ("i wish it was over", "i want all of it to be over"),
    ("what did will say", "will shouted at me")])
async def test_mvp_278_a_small_word_that_carries_the_meaning_finds_its_record(query, record) -> None:
    service, user_id = _service(), uuid4()
    for text in (record, "my medication makes me dizzy", "it was a long day at the office"):
        await _say(service, user_id, text)
    assert await _query(service, user_id, query, tiers=None) == [record]


async def test_mvp_278_a_negated_query_finds_the_same_words_before_the_opposite() -> None:
    service, user_id = _service(), uuid4()
    for text in ("i am not taking my pills", "taking pills on time", "it was a long day at the office"):
        await _say(service, user_id, text)
    assert await _query(service, user_id, "i am not taking my pills", tiers=None, limit=1) == [
        "i am not taking my pills"]


async def test_mvp_278_text_without_a_word_is_matched_as_a_substring() -> None:
    service, user_id = _service(), uuid4()
    for text in ("...", "!!!", "why!!!"):
        await _say(service, user_id, text)
    with capture_logs() as logs:
        assert await _query(service, user_id, "!!!") == ["why!!!", "!!!"]
        assert await _query(service, user_id, "sleep") == []
    assert [e for e in logs if e["event"] == "hybrid_search_failed_using_fallback"] == []


async def test_mvp_278_a_record_held_in_two_tiers_is_returned_once() -> None:
    service, user_id = _service(), uuid4()
    for text in ("cannot sleep", "slept well"):
        await _say(service, user_id, text)
    assert await _query(service, user_id, "sleep", tiers=None) == ["cannot sleep"]
    assert await _query(service, user_id, "slee", tiers=None) == ["cannot sleep"]


@pytest.mark.parametrize("tiers", [["tier_2_working", "tier_3_session"], ["tier_3_session", "tier_2_working"]])
async def test_mvp_278_the_fuller_copy_of_a_record_is_returned(tiers) -> None:
    """The Redis copy has no safety flag, no metadata and no date of its own."""
    user_id = uuid4()
    stored = MemoryRecord(user_id=user_id, session_id=SESSION, tier="tier_3_session", content="cannot sleep",
                          metadata={"seen": 2}, is_safety_critical=True)

    class _Redis:
        async def get_working_memory(self, user_id, session_id):
            return SimpleNamespace(items=[{"record_id": str(stored.record_id), "content": stored.content}])

    service = MemoryService(settings=SETTINGS, redis_cache=_Redis())
    service._store_to_tier(stored, "tier_3_session")
    result = await service.retrieve_memories(user_id=user_id, session_id=SESSION, tiers=tiers, query="sleep",
                                             limit=10, min_importance=Decimal("0"), time_range_hours=None)
    assert result.records == [stored]


# --- MVP-280/281: no index is shared or kept ------------------------------------------------------


async def test_mvp_280_another_users_documents_never_enter_an_index(monkeypatch) -> None:
    service, a, b = _service(), uuid4(), uuid4()
    for i in range(30):
        await _say(service, b, f"panic attacks again {i}")
    await _say(service, a, "my panic attacks are back")
    await _query(service, b, "panic attacks")
    indexed, add_document = [], BM25Index.add_document
    monkeypatch.setattr(BM25Index, "add_document",
                        lambda self, doc: (indexed.append(doc.content), add_document(self, doc))[1])
    assert await _query(service, a, "panic attacks") == ["my panic attacks are back"]
    assert indexed == ["my panic attacks are back"]
    assert _held_indexes(service) == []


async def test_mvp_281_erasure_leaves_no_indexed_text() -> None:
    service, user_id = _service(), uuid4()
    service._stores_not_started = ()  # only what the process holds is the subject, so let the erasure complete
    await _say(service, user_id, "boss yelled at me again")
    assert await _query(service, user_id, "boss yelled") == ["boss yelled at me again"]
    await service.delete_user_data(user_id=user_id)
    assert _held_indexes(service) == []
    assert await _query(service, user_id, "boss yelled") == []


def test_mvp_281_the_service_takes_no_search_engine() -> None:
    assert "search_engine" not in inspect.signature(MemoryService).parameters


# --- MVP-282: Weaviate is not on the read path (D-04) ---------------------------------------------


async def test_mvp_282_a_weaviate_hit_does_not_hide_other_matches() -> None:
    class _Weaviate:
        def __init__(self) -> None:
            self.first_id = None
            self.searches = 0

        async def search_by_keyword(self, keyword, user_id, limit=20, **kwargs):
            self.searches += 1
            return [VectorHit(record_id=self.first_id, content="", score=1.0, distance=0.0)]

    weaviate = _Weaviate()
    service = MemoryService(settings=SETTINGS, weaviate_repo=weaviate)
    user_id = uuid4()
    for text in ("sleep was bad", "cannot sleep before exams", "sleep schedule ideas"):
        await _say(service, user_id, text)
    weaviate.first_id = service._tier_3_session[user_id][0].record_id
    assert len(await _query(service, user_id, "sleep")) == 3
    assert weaviate.searches == 0


# --- rank_bm25 ------------------------------------------------------------------------------------


def _rank(texts, query, **options):
    """The positions of the ranked texts, best first."""
    ids = [uuid4() for _ in texts]
    ranking = hybrid_search.rank_bm25(list(zip(ids, texts, strict=False)), query, **{"limit": len(texts), **options})
    assert all(score > 0 for _, score in ranking)
    assert [score for _, score in ranking] == sorted((score for _, score in ranking), reverse=True)
    return [ids.index(doc_id) for doc_id, _ in ranking]


def test_mvp_278_rank_bm25_orders_by_score_and_limits() -> None:
    texts = ["synthetic grocery list", "attacks of panic at night", "panic attacks and more panic attacks"]
    assert _rank(texts, "panic attacks") == [2, 1]
    assert _rank(texts, "panic attacks", limit=1) == [2]


@pytest.mark.parametrize(("texts", "query", "expected"), [
    ([], "sleep", []), (["cannot sleep"], "", []), (["cannot sleep"], "!!!", []), (["cannot sleep"], "absent", []),
    (["...", ""], "sleep", []), (["...", "cannot sleep", ""], "sleep", [1])])
def test_mvp_278_rank_bm25_skips_what_has_no_words(texts, query, expected) -> None:
    assert _rank(texts, query) == expected


@pytest.mark.parametrize("fallback", [False, True], ids=["bm25s", "fallback"])
@pytest.mark.parametrize(("query", "expected"), [
    ("was it the panic", [1]),
    ("What was it?", [0]),  # only common words: they are all there is to search for
    ("feeling down", [2])])  # "down" is a mood here, not a common word
def test_mvp_278_common_words_count_only_when_the_query_has_no_other(monkeypatch, fallback, query, expected) -> None:
    if fallback:
        monkeypatch.setattr(BM25Index, "_rebuild_index", lambda self: None)
    assert _rank(["it was fine", "panic today", "so down lately"], query) == expected


@pytest.mark.parametrize("word", """
    no nor not nothing without myself yourself himself herself itself ourselves yourselves themselves
    anyone anything everyone everything someone something down off out over through up again may will""".split())
def test_mvp_278_a_word_that_carries_the_meaning_counts_next_to_another_word(word) -> None:
    assert _rank(["it was fine", f"it was {word}"], f"it was {word} absent") == [1]


@pytest.mark.parametrize("fallback", [False, True], ids=["bm25s", "fallback"])
def test_mvp_278_k1_and_b_reach_the_ranking(monkeypatch, fallback) -> None:
    if fallback:
        monkeypatch.setattr(BM25Index, "_rebuild_index", lambda self: None)
    short_once, long_twice = "panic today", "panic and panic " + "filler words here " * 10
    texts = [short_once, long_twice, "synthetic grocery list"]
    assert _rank(texts, "panic", b=1.0) == [0, 1]  # the length counts in full
    assert _rank(texts, "panic", b=0.0) == [1, 0]  # only the number of matches counts
    ids = [uuid4(), uuid4()]
    ranking = hybrid_search.rank_bm25(list(zip(ids, texts, strict=False)), "panic", limit=2, k1=0.0)
    assert ranking[0][1] == pytest.approx(ranking[1][1])  # neither counts


def test_mvp_278_ranking_prints_no_progress_bars(capfd) -> None:
    assert _rank(["cannot sleep", "sleep again"], "sleep")
    assert capfd.readouterr() == ("", "")


def test_mvp_278_a_failing_search_logs_no_text(monkeypatch) -> None:
    import bm25s

    def _fail(*args, **kwargs):
        raise RuntimeError(MARKER)

    monkeypatch.setattr(bm25s.BM25, "retrieve", _fail)
    with capture_logs() as logs:
        assert _rank(["grocery list", "cannot sleep"], "sleep") == [1]  # the built-in BM25 answers
    assert [(e["event"], e.get("error_type")) for e in logs] == [("bm25s_search_failed", "RuntimeError")]
    assert MARKER not in repr(logs)
