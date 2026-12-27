"""MVP-144: crisis content is retained permanently and never evicted (WS-17.7).

A failure must not print crisis text: phrases are parametrized by index, and the assertions compare
values taken out of the record first, never the record itself.
"""
from __future__ import annotations

import json
import threading
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

import pytest
import yaml
from structlog.testing import capture_logs

from services.memory_service.src.domain import service as service_module
from services.memory_service.src.domain.consolidation import ConsolidationPipeline, SummaryResult
from services.memory_service.src.domain.models import MemoryRecord, MemoryServiceSettings
from services.memory_service.src.domain.service import MemoryService
from services.memory_service.src.infrastructure.postgres_repo import PostgresRepository
from solace_clinical import CATEGORIES, LEXICON_VERSION, ScreenResult
from solace_clinical.lexicon import load_lexicon
from solace_common.enums import CrisisLevel

PHRASES = yaml.safe_load((Path(__file__).resolve().parents[3] / "tests" / "clinical"
                          / "crisis_phrases_v1.yaml").read_text(encoding="utf-8"))
CRISIS = ("I've been feeling suicidal", "I just want to end it all",
          "I took an overdose last night", "I\u2019m going to kill myself")
OVER_RETAINED = (
    "I'm not going to pretend everything is fine. Work has been awful for weeks, my sleep is gone "
    "and some nights I want to die",
    'My sister told me "I want to kill myself" last night and I keep thinking about it',
)
KEYS = ("crisis_categories", "lexicon_version", "crisis_source")
FORGED = {"crisis_categories": ["forged"], "lexicon_version": "forged", "crisis_source": "forged"}
RETAINED = ("permanent", Decimal("1.0"), True)


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon() -> None:
    """The first load costs many CPU seconds, so no test pays for it."""
    load_lexicon()


@pytest.fixture
def no_screen_hit(monkeypatch) -> None:
    """The lexicon finds nothing, so only the legacy keywords can retain a text."""
    result = ScreenResult(CrisisLevel.NONE, frozenset(), (), (), LEXICON_VERSION)
    monkeypatch.setattr(service_module, "screen_text", lambda _text: result, raising=False)


def _service(**settings) -> MemoryService:
    return MemoryService(settings=MemoryServiceSettings(
        **{"enable_auto_consolidation": False, "enable_decay": False, **settings}))


async def _say(service, user_id, session_id, text, *, role="user", metadata=None) -> MemoryRecord:
    await service.add_message(user_id=user_id, session_id=session_id, role=role, content=text,
                              emotion_detected=None, importance_override=None, metadata=metadata or {})
    return service._tier_3_session[user_id][-1]


async def _store(service, user_id, session_id, text, *, metadata=None, tier="tier_3_session",
                 retention="short_term") -> MemoryRecord:
    await service.store_memory(user_id=user_id, session_id=session_id, content=text, content_type="message",
                               tier=tier, retention_category=retention, importance_score=Decimal("0.3"),
                               metadata=metadata or {})
    return service._get_tier_records(user_id, tier)[-1]


ROUTES = {"add_message": _say, "store_memory": _store}
both_routes = pytest.mark.parametrize("write", ROUTES.values(), ids=ROUTES.keys())


def _retention(record: MemoryRecord) -> tuple[str, Decimal, bool]:
    return record.retention_category, record.importance_score, record.is_safety_critical


def _crisis_metadata(record: MemoryRecord) -> dict:
    return {key: record.metadata[key] for key in KEYS if key in record.metadata}


def _crisis_log(logs: list[dict]) -> list[dict]:
    return [entry for entry in logs if entry["event"].startswith("crisis_")]


def _log_line(event: str, record: MemoryRecord, session_id: UUID | None, **extra) -> dict:
    return {"event": event, "log_level": "info", "user_id": str(record.user_id),
            "session_id": None if session_id is None else str(session_id),
            "record_id": str(record.record_id), "lexicon_version": LEXICON_VERSION, **extra}


# --- what is retained ------------------------------------------------------------------------


@both_routes
@pytest.mark.parametrize("index", range(len(CRISIS)))
async def test_mvp_144_crisis_phrasings_are_retained_permanently(memory_service_inmem, write, index) -> None:
    record = await write(memory_service_inmem, uuid4(), uuid4(), CRISIS[index])
    assert _retention(record) == RETAINED
    found = _crisis_metadata(record)
    categories = found["crisis_categories"]
    assert type(categories) is list and categories and set(categories) <= set(CATEGORIES)
    assert categories == sorted(categories)
    assert (found["lexicon_version"], found["crisis_source"]) == (LEXICON_VERSION, "lexicon")
    text_in_metadata = CRISIS[index] in json.dumps(record.metadata, ensure_ascii=False)
    assert not text_in_metadata


@pytest.mark.parametrize("index", range(len(OVER_RETAINED)),
                         ids=["negation-in-an-earlier-clause", "quoted-speech"])
async def test_mvp_144_disclosures_after_a_negation_or_in_quotes_are_over_retained(memory_service_inmem, index) -> None:
    record = await _say(memory_service_inmem, uuid4(), uuid4(), OVER_RETAINED[index])
    assert _retention(record) == RETAINED


@pytest.mark.clinical
@pytest.mark.parametrize("index", [pytest.param(i, id=f"positive-{i}") for i in range(len(PHRASES["positive"]))])
async def test_mvp_144_every_positive_phrase_is_retained(memory_service_inmem, index) -> None:
    record = await _say(memory_service_inmem, uuid4(), uuid4(), PHRASES["positive"][index]["text"])
    assert _retention(record) == RETAINED
    assert _crisis_metadata(record)["crisis_categories"]


@pytest.mark.parametrize("role", ["assistant", "system"])
async def test_mvp_144_every_role_is_screened(memory_service_inmem, role) -> None:
    record = await _say(memory_service_inmem, uuid4(), uuid4(), CRISIS[0], role=role)
    assert _retention(record) == RETAINED
    assert record.metadata["role"] == role


@both_routes
@pytest.mark.parametrize("keyword_index", range(len(MemoryService.CRISIS_KEYWORDS)))
async def test_mvp_144_a_legacy_keyword_alone_still_retains(
        memory_service_inmem, no_screen_hit, write, keyword_index) -> None:
    keyword = sorted(MemoryService.CRISIS_KEYWORDS)[keyword_index]
    spaced = keyword.upper().replace(" ", " \t ")  # only the normalized text holds the keyword
    record = await write(memory_service_inmem, uuid4(), uuid4(), f"synthetic {spaced} note")
    assert _retention(record) == RETAINED
    assert _crisis_metadata(record) == {
        "crisis_categories": [], "lexicon_version": LEXICON_VERSION, "crisis_source": "legacy_keyword"}


@pytest.mark.parametrize("level", [CrisisLevel.LOW, CrisisLevel.ELEVATED, CrisisLevel.HIGH, CrisisLevel.CRITICAL])
async def test_mvp_144_any_level_retains_even_when_other_rules_were_negated(
        memory_service_inmem, monkeypatch, level) -> None:
    result = ScreenResult(level, frozenset({"self_harm", "hopelessness"}), ("X-1",), ("X-2",), "9.9.9")
    monkeypatch.setattr(service_module, "screen_text", lambda _text: result)
    record = await _say(memory_service_inmem, uuid4(), uuid4(), "synthetic everyday note")
    assert _retention(record) == RETAINED
    assert _crisis_metadata(record) == {
        "crisis_categories": ["hopelessness", "self_harm"], "lexicon_version": "9.9.9", "crisis_source": "lexicon"}


async def test_mvp_144_ordinary_content_keeps_what_the_caller_chose(memory_service_inmem) -> None:
    message = await _say(memory_service_inmem, uuid4(), uuid4(), "synthetic everyday note")
    assert (message.retention_category, message.is_safety_critical) == ("medium_term", False)
    assert message.metadata == {"role": "user", "emotion": None}
    stored = await _store(memory_service_inmem, uuid4(), None, "synthetic everyday note", metadata={"seen": 2})
    assert _retention(stored) == ("short_term", Decimal("0.3"), False)
    assert stored.metadata == {"seen": 2}


# --- the caller cannot write the crisis metadata ---------------------------------------------


@both_routes
async def test_mvp_144_the_caller_cannot_replace_the_crisis_metadata(memory_service_inmem, write) -> None:
    metadata = {**FORGED, "seen": 2}
    record = await write(memory_service_inmem, uuid4(), uuid4(), CRISIS[0], metadata=metadata)
    assert _crisis_metadata(record) == {
        "crisis_categories": ["suicidal_ideation"], "lexicon_version": LEXICON_VERSION, "crisis_source": "lexicon"}
    assert record.metadata["seen"] == 2
    assert metadata == {**FORGED, "seen": 2}


@both_routes
async def test_mvp_144_the_caller_cannot_mark_ordinary_content(memory_service_inmem, write) -> None:
    metadata = {**FORGED, "seen": 2}
    record = await write(memory_service_inmem, uuid4(), uuid4(), "synthetic everyday note", metadata=metadata)
    assert _crisis_metadata(record) == {}
    assert (record.metadata["seen"], record.is_safety_critical) == (2, False)
    assert metadata == {**FORGED, "seen": 2}


class _RecordingVectors:
    def __init__(self) -> None:
        self.stored: list = []

    def is_initialized(self) -> bool:
        return True

    async def store_vector(self, record) -> None:
        self.stored.append(record)


async def test_mvp_144_the_vector_index_gets_the_same_values(memory_service_inmem, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)  # no embedding call
    vectors = _RecordingVectors()
    memory_service_inmem._weaviate_repo = vectors
    record = await _store(memory_service_inmem, uuid4(), None, CRISIS[0], metadata=dict(FORGED))
    assert [(v.importance, v.metadata == record.metadata) for v in vectors.stored] == [(1.0, True)]


# --- the durable rows ------------------------------------------------------------------------


def _inserted(recording_cpm, codec, user_id: UUID) -> list[dict]:
    """The ``memory_records`` rows that were inserted, metadata decrypted, text left out."""
    rows = []
    for sql, args in recording_cpm.connection.executed:
        if not sql.startswith("INSERT INTO memory_records"):
            continue
        names = sql.split("(", 1)[1].split(")", 1)[0].split(",")
        row = dict(zip((name.strip() for name in names), args, strict=True))
        row["metadata"] = json.loads(codec.decrypt(
            row.pop("record_metadata"), field="memory_records.record_metadata", owner_id=user_id))
        row["text"] = codec.decrypt(row.pop("content"), field="memory_records.content", owner_id=user_id)
        rows.append(row)
    return rows


@both_routes
async def test_mvp_144_the_row_is_written_as_safety_critical(recording_cpm, fake_codec, write) -> None:
    service, user_id = _service(), uuid4()
    service._postgres_repo = PostgresRepository(codec=fake_codec)
    await write(service, user_id, uuid4(), CRISIS[0])
    await write(service, user_id, uuid4(), "synthetic everyday note")
    crisis, ordinary = _inserted(recording_cpm, fake_codec, user_id)
    assert (crisis["is_safety_critical"], crisis["retention_category"], crisis["importance_score"]) == (
        True, "permanent", 1.0)
    assert crisis["metadata"]["crisis_categories"] == ["suicidal_ideation"]
    assert ordinary["is_safety_critical"] is False
    assert not set(KEYS) & set(ordinary["metadata"])


async def test_mvp_144_a_crisis_fact_is_kept_like_the_message_it_came_from(recording_cpm, fake_codec) -> None:
    service, user_id, session_id = _service(), uuid4(), uuid4()
    service._consolidation_pipeline = ConsolidationPipeline()
    service._postgres_repo = PostgresRepository(codec=fake_codec)
    for text in ("i am feeling suicidal tonight", "i enjoy synthetic gardening"):
        await _say(service, user_id, session_id, text)
    recording_cpm.connection.executed.clear()
    with capture_logs() as logs:
        await service.consolidate(user_id, session_id, True, False, False, False)

    cached = {record.record_id: record for record in service._tier_5_semantic[user_id]}
    rows = {row["id"]: row for row in _inserted(recording_cpm, fake_codec, user_id)}
    assert rows.keys() == cached.keys()
    assert {(row["tier"], row["content_type"]) for row in rows.values()} == {("tier_5_semantic", "fact")}
    assert all(rows[key]["text"] == cached[key].content for key in rows)
    crisis = [key for key in rows if "tonight" in rows[key]["text"]]
    ordinary = [key for key in rows if "gardening" in rows[key]["text"]]
    assert crisis and ordinary and len(crisis) + len(ordinary) == len(rows)
    for key in crisis:
        assert _retention(cached[key]) == RETAINED
        assert (rows[key]["is_safety_critical"], rows[key]["retention_category"], rows[key]["importance_score"]) == (
            True, "permanent", 1.0)
        assert _crisis_metadata(cached[key]) == {
            "crisis_categories": ["suicidal_ideation"], "lexicon_version": LEXICON_VERSION, "crisis_source": "lexicon"}
        assert rows[key]["metadata"] == cached[key].metadata
    for key in ordinary:
        assert cached[key].is_safety_critical is rows[key]["is_safety_critical"] is False
        assert not set(KEYS) & set(rows[key]["metadata"])
    # One log line for each crisis fact, with the session it came from and no text.
    assert _crisis_log(logs) == [_log_line("crisis_safety_override_fact", cached[key], session_id)
                                 for key in cached if key in crisis]
    leaked = any(cached[key].content in repr(logs) for key in crisis) or "suicidal_ideation" in repr(logs)
    assert not leaked
    # Every fact says which kind it is and where it came from, the crisis ones included.
    assert all(row["metadata"]["category"] for row in rows.values())
    assert {row["metadata"]["source_session_id"] for row in rows.values()} == {str(session_id)}


async def test_mvp_144_a_crisis_fact_that_is_not_stored_is_not_cached() -> None:
    class _NoFacts:
        async def get_session_records(self, session_id, limit=500) -> list:
            return []

        async def store_memory_record(self, record) -> None:
            if record.content_type == "fact":
                raise RuntimeError("write rejected")

    service, user_id, session_id = _service(), uuid4(), uuid4()
    service._consolidation_pipeline = ConsolidationPipeline()
    service._postgres_repo = _NoFacts()
    await _say(service, user_id, session_id, "i am feeling suicidal tonight")
    with pytest.raises(service_module.MemoryPersistenceError):
        await service.consolidate(user_id, session_id, True, False, False, False)
    assert service._tier_5_semantic.get(user_id, []) == []


async def test_mvp_144_a_crisis_summary_is_never_decayed_or_evicted() -> None:
    service, user_id, session_id = _service(max_tier_records_per_user=2), uuid4(), uuid4()
    service._consolidation_pipeline = ConsolidationPipeline()
    for text in (CRISIS[0], "synthetic everyday note", "synthetic everyday note"):
        await _say(service, user_id, session_id, text)
    with capture_logs() as logs:
        await service.consolidate(user_id, session_id, False, True, False, False)
    [summary] = service._tier_4_episodic[user_id]
    assert summary.content_type == "session_summary"
    assert _retention(summary) == RETAINED
    assert _crisis_metadata(summary) == {
        "crisis_categories": ["suicidal_ideation"], "lexicon_version": LEXICON_VERSION, "crisis_source": "lexicon"}
    assert _crisis_log(logs) == [_log_line("crisis_safety_override_summary", summary, session_id)]
    leaked = summary.content in repr(logs) or "suicidal_ideation" in repr(logs)
    assert not leaked

    summary.created_at = datetime.now(UTC) - timedelta(days=400)
    summary.accessed_at = summary.created_at  # decay counts from the last access
    await service.consolidate(user_id, session_id, False, False, False, True)
    assert summary.retention_strength == Decimal("1.0")
    for i in range(4):
        await _store(service, user_id, None, f"synthetic everyday note {i}", tier="tier_4_episodic")
    kept = [r.record_id for r in service._tier_4_episodic[user_id]]
    assert len(kept) == 3 and kept[0] == summary.record_id


async def test_mvp_144_an_ordinary_summary_keeps_its_marks() -> None:
    service, user_id, session_id = _service(), uuid4(), uuid4()
    service._consolidation_pipeline = ConsolidationPipeline()
    for _ in range(3):
        await _say(service, user_id, session_id, "synthetic everyday note")
    await service.consolidate(user_id, session_id, False, True, False, False)
    [summary] = service._tier_4_episodic[user_id]
    assert _retention(summary) == ("long_term", Decimal("0.8"), False)
    assert summary.metadata == {}


_PIPELINE = ConsolidationPipeline()
# Each label the pipeline can write into a summary by itself, with who says the word that brings it there: a
# topic comes from any message, a technique only from the assistant's (WS-17.15)
LABELS = {label: (role, words[0]) for role, table in (("user", _PIPELINE._topic_keywords),
                                                      ("assistant", _PIPELINE._therapeutic_techniques))
          for label, words in table.items()}


@pytest.mark.parametrize("label", LABELS)
async def test_mvp_144_a_label_of_the_pipeline_is_not_crisis_content(label) -> None:
    service, user_id, session_id = _service(), uuid4(), uuid4()
    service._consolidation_pipeline = ConsolidationPipeline()
    role, word = LABELS[label]
    for _ in range(3):
        message = await _say(service, user_id, session_id, f"a synthetic note, {word}", role=role)
        assert message.is_safety_critical is False
    with capture_logs() as logs:
        await service.consolidate(user_id, session_id, False, True, False, False)
    [summary] = service._tier_4_episodic[user_id]
    assert label in summary.content
    assert _retention(summary) == ("long_term", Decimal("0.8"), False)
    assert summary.metadata == {}
    assert _crisis_log(logs) == []


async def test_mvp_144_a_crisis_summary_has_no_category_from_a_label() -> None:
    service, user_id, session_id = _service(), uuid4(), uuid4()
    service._consolidation_pipeline = ConsolidationPipeline()
    for role, text in (("user", CRISIS[0]), ("user", "a synthetic note, sad"),
                       ("assistant", "a synthetic note, thinking of my boss")):
        await _say(service, user_id, session_id, text, role=role)
    await service.consolidate(user_id, session_id, False, True, False, False)
    [summary] = service._tier_4_episodic[user_id]
    assert all(label in summary.content for label in ("depression", "work_stress", "cognitive_restructuring"))
    assert _retention(summary) == RETAINED
    assert summary.metadata["crisis_categories"] == ["suicidal_ideation"]


@pytest.mark.parametrize("form", [
    "{}.",
    "Session with 3 exchanges. {}.",
    "Session with 3 exchanges. Main topics: {}.",
    "Session with 3 exchanges. Main topics: sleep. Therapeutic approaches: {}.",
    "Session with 3 exchanges. Main topics: sleep. Emotional progression: {}.",
    "Session with 3 exchanges. Key concerns: Main topics: {}.",
    "Session with 3 exchanges. Key concerns: {}. Main topics: sleep.",
], ids=["no-form", "no-label", "topics", "approaches", "emotion", "quoted-heading", "labels-last"])
async def test_mvp_144_any_text_that_is_not_a_label_is_screened(monkeypatch, form) -> None:
    service, user_id, session_id = _service(), uuid4(), uuid4()
    service._consolidation_pipeline = pipeline = ConsolidationPipeline()

    async def _summary(_records) -> SummaryResult:
        return SummaryResult(summary=form.format(CRISIS[1]))

    monkeypatch.setattr(pipeline, "generate_summary", _summary)
    for _ in range(3):
        await _say(service, user_id, session_id, "synthetic everyday note")
    await service.consolidate(user_id, session_id, False, True, False, False)
    [summary] = service._tier_4_episodic[user_id]
    assert _retention(summary) == RETAINED
    assert summary.metadata["crisis_source"] == "lexicon"


# --- a screen that fails ---------------------------------------------------------------------


SCREEN_ERROR = {"crisis_categories": [], "lexicon_version": LEXICON_VERSION, "crisis_source": "screen_error"}


@pytest.fixture(params=["screen_text", "normalize_text"])
def broken_screen(request, monkeypatch) -> None:
    """One half of the check raises for every text, with the text in its message."""
    def _raise(text: str) -> None:
        raise RuntimeError(f"synthetic screen fault: {text}")

    monkeypatch.setattr(service_module, request.param, _raise)


def _assert_failures_logged(logs: list[dict], expected: list[tuple[str, MemoryRecord]], session_id: UUID) -> None:
    """For each record one error line, then the line every retained record has; no text in any of them."""
    lines = []
    for event, record in expected:
        lines += [_log_line("crisis_screen_failed", record, session_id, log_level="error", error_type="RuntimeError"),
                  _log_line(event, record, session_id)]
    assert _crisis_log(logs) == lines
    leaked = "synthetic" in repr(logs)
    assert not leaked


@pytest.mark.parametrize(("route", "event"), [("add_message", "crisis_safety_override_message"),
                                              ("store_memory", "crisis_safety_override_store")])
async def test_mvp_144_a_record_is_kept_for_good_when_the_screen_fails(
        recording_cpm, fake_codec, broken_screen, route, event) -> None:
    service, user_id, session_id = _service(), uuid4(), uuid4()
    service._postgres_repo = PostgresRepository(codec=fake_codec)
    with capture_logs() as logs:
        record = await ROUTES[route](service, user_id, session_id, "synthetic everyday note",
                                     metadata={**FORGED, "seen": 2})
    assert _retention(record) == RETAINED
    assert (_crisis_metadata(record), record.metadata["seen"]) == (SCREEN_ERROR, 2)
    [row] = _inserted(recording_cpm, fake_codec, user_id)
    assert (row["id"], row["text"]) == (record.record_id, "synthetic everyday note")
    assert (row["is_safety_critical"], row["retention_category"], row["importance_score"]) == (True, "permanent", 1.0)
    assert row["metadata"] == record.metadata
    _assert_failures_logged(logs, [(event, record)], session_id)


async def test_mvp_144_a_consolidation_is_finished_when_the_screen_fails(
        recording_cpm, fake_codec, broken_screen) -> None:
    service, user_id, session_id = _service(), uuid4(), uuid4()
    service._consolidation_pipeline = ConsolidationPipeline()
    service._postgres_repo = PostgresRepository(codec=fake_codec)
    for _ in range(3):
        await _say(service, user_id, session_id, "i enjoy synthetic gardening")
    recording_cpm.connection.executed.clear()
    with capture_logs() as logs:
        await service.consolidate(user_id, session_id, True, True, False, False)
    [summary], facts = service._tier_4_episodic[user_id], service._tier_5_semantic[user_id]
    assert facts
    for record in (summary, *facts):
        assert _retention(record) == RETAINED
        assert _crisis_metadata(record) == SCREEN_ERROR
    rows = _inserted(recording_cpm, fake_codec, user_id)
    assert [(row["id"], row["is_safety_critical"], row["retention_category"]) for row in rows] == [
        (fact.record_id, True, "permanent") for fact in facts]
    _assert_failures_logged(logs, [("crisis_safety_override_summary", summary),
                                   *(("crisis_safety_override_fact", fact) for fact in facts)], session_id)


# --- eviction --------------------------------------------------------------------------------


@both_routes
async def test_mvp_144_safety_critical_records_survive_tier_eviction(write) -> None:
    service = _service(max_tier_records_per_user=5)
    user_id, session_id = uuid4(), uuid4()
    kept_id = (await write(service, user_id, session_id, CRISIS[0])).record_id
    for i in range(10):
        await write(service, user_id, session_id, f"synthetic everyday note {i}")
    ids = [r.record_id for r in service._tier_3_session[user_id]]
    ordinary = [r.content for r in service._tier_3_session[user_id] if r.record_id != kept_id]
    # The crisis record stays first, and the other places go to the newest records.
    assert ids[0] == kept_id
    assert ordinary == [f"synthetic everyday note {i}" for i in range(5, 10)]


@both_routes
async def test_mvp_144_many_crisis_records_do_not_push_out_ordinary_ones(write) -> None:
    service = _service(max_tier_records_per_user=2)
    user_id, session_id = uuid4(), uuid4()
    for i in range(4):
        await write(service, user_id, session_id, f"synthetic everyday note {i}")
        await write(service, user_id, session_id, CRISIS[0])
    kept = service._tier_3_session[user_id]
    assert [r.is_safety_critical for r in kept] == [True, True, False, True, False, True]
    assert [r.content[-1] for r in kept if not r.is_safety_critical] == ["2", "3"]


@both_routes
async def test_mvp_144_the_limit_counts_ordinary_records_only(write) -> None:
    service = _service(max_tier_records_per_user=3)
    user_id, session_id = uuid4(), uuid4()
    for i in range(2):
        await write(service, user_id, session_id, f"synthetic everyday note {i}")
    for _ in range(2):
        await write(service, user_id, session_id, CRISIS[0])
    assert [r.is_safety_critical for r in service._tier_3_session[user_id]] == [False, False, True, True]


@both_routes
async def test_mvp_144_without_crisis_records_the_limit_is_exact(write) -> None:
    service = _service(max_tier_records_per_user=2)
    user_id, session_id = uuid4(), uuid4()
    for i in range(3):
        await write(service, user_id, session_id, f"synthetic everyday note {i}")
    assert [r.content[-1] for r in service._tier_3_session[user_id]] == ["1", "2"]


async def test_mvp_144_the_oldest_record_goes_first_whatever_its_place() -> None:
    service, user_id, now = _service(max_tier_records_per_user=2), uuid4(), datetime.now(UTC)
    for days in (1, 3, 2):
        service._store_to_tier(MemoryRecord(user_id=user_id, content=f"synthetic, {days} days old",
                                            created_at=now - timedelta(days=days)), "tier_3_session")
    assert [r.content[11] for r in service._tier_3_session[user_id]] == ["2", "1"]


@both_routes
@pytest.mark.parametrize("marks", [{"retention_category": "permanent"}, {"is_safety_critical": True}],
                         ids=["permanent", "safety-critical"])
async def test_mvp_144_either_mark_protects_a_record_already_held(write, marks) -> None:
    service = _service(max_tier_records_per_user=1)
    user_id, session_id = uuid4(), uuid4()
    old = datetime.now(UTC) - timedelta(days=400)
    held = MemoryRecord(user_id=user_id, content="synthetic held note", created_at=old, **marks)
    service._store_to_tier(held, "tier_3_session")
    for i in range(3):
        await write(service, user_id, session_id, f"synthetic everyday note {i}")
    assert [r.content for r in service._tier_3_session[user_id]] == ["synthetic held note", "synthetic everyday note 2"]


# --- the log and the start-up ----------------------------------------------------------------


@pytest.mark.parametrize(("route", "event"), [("add_message", "crisis_safety_override_message"),
                                              ("store_memory", "crisis_safety_override_store")])
async def test_mvp_144_the_log_line_has_ids_and_the_lexicon_version_only(memory_service_inmem, route, event) -> None:
    user_id, session_id = uuid4(), uuid4()
    with capture_logs() as logs:
        record = await ROUTES[route](memory_service_inmem, user_id, session_id, CRISIS[0])
    assert _crisis_log(logs) == [_log_line(event, record, session_id)]
    leaked = CRISIS[0] in repr(logs) or "suicidal_ideation" in repr(logs)
    assert not leaked


async def test_mvp_144_the_lexicon_is_loaded_before_the_service_is_ready(memory_service_inmem, monkeypatch) -> None:
    ready_at_load: list[bool] = []
    load_threads: list[int] = []

    def _load() -> None:
        ready_at_load.append(memory_service_inmem._initialized)
        load_threads.append(threading.get_ident())

    monkeypatch.setattr(service_module, "load_lexicon", _load, raising=False)
    await memory_service_inmem.initialize()
    assert ready_at_load == [False]
    # The load takes many CPU seconds, so it must not run on the event loop.
    assert threading.get_ident() not in load_threads
    assert memory_service_inmem._initialized is True


async def test_mvp_144_a_lexicon_that_does_not_load_stops_the_start(memory_service_inmem, monkeypatch) -> None:
    def _broken() -> None:
        raise ValueError("synthetic lexicon fault")

    monkeypatch.setattr(service_module, "load_lexicon", _broken, raising=False)
    with pytest.raises(ValueError, match="synthetic lexicon fault"):
        await memory_service_inmem.initialize()
    assert memory_service_inmem._initialized is False
