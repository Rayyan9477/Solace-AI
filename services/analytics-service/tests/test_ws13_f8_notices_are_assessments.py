"""WS-13.F8: a ``safety.crisis.detected`` below HIGH is an assessment and not a crisis, and a turn has one of them.

The orchestrator sends such a notice when the safety service gives no answer. Both services use the turn id as the
``correlation_id``, so the assessment that the safety service publishes when it answers late is the same turn.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import consumer as consumer_module
from aggregations import MetricsStore
from reports import ComplianceAuditReportGenerator, ReportTimeRange, SafetyOverviewReportGenerator

NOTICE, ASSESSMENT, ESCALATION = "safety.crisis.detected", "safety.assessment.completed", "safety.escalation.triggered"


def _raw(event_type: str, *, user=None, turn=None, **payload) -> dict:
    return {"event_type": event_type, "user_id": str(user or uuid4()), "session_id": str(uuid4()),
            "metadata": {"event_id": str(uuid4()), "timestamp": datetime.now(timezone.utc).isoformat(),
                         "correlation_id": str(turn or uuid4()), "source_service": "orchestrator-service"},
            "detection_layer": 1, **payload}


def _notice(level="ELEVATED", **ids) -> dict:
    return _raw(NOTICE, crisis_level=level, **ids)


def _assessment(level="ELEVATED", **ids) -> dict:
    return _raw(ASSESSMENT, risk_level=level, **ids)


async def _counts(consumer, aggregator, *events: dict) -> tuple[int, int, float]:
    """Assessments, crises and the escalation rate after ``events``."""
    for event in events:
        assert await consumer.process_event(event)
    now = datetime.now(timezone.utc)
    report = await ComplianceAuditReportGenerator().generate(
        aggregator, ReportTimeRange.custom(now - timedelta(days=1), now + timedelta(minutes=1)))
    summary = report.summary
    return summary["total_safety_assessments"], summary["total_crisis_detections"], summary["escalation_rate_pct"]


@pytest.mark.asyncio
@pytest.mark.parametrize("level, expected", [
    ("NONE", (1, 0)), ("LOW", (1, 0)), ("ELEVATED", (1, 0)), ("MEDIUM", (1, 0)), ("elevated", (1, 0)),
    ("HIGH", (0, 1)), ("CRITICAL", (0, 1)), ("WORRYING", (0, 1)), ("", (0, 1)), (None, (0, 1)), (7, (0, 1))])
async def test_a_detection_below_high_is_an_assessment(analytics_consumer, analytics_aggregator, level, expected) -> None:
    assert (await _counts(analytics_consumer, analytics_aggregator, _notice(level)))[:2] == expected


@pytest.mark.asyncio
async def test_a_detection_without_a_level_stays_a_crisis(analytics_consumer, analytics_aggregator) -> None:
    assert (await _counts(analytics_consumer, analytics_aggregator, _raw(NOTICE)))[:2] == (0, 1)


@pytest.mark.asyncio
async def test_notices_do_not_lower_the_escalation_rate(analytics_consumer, analytics_aggregator) -> None:
    crisis = [_notice("HIGH"), _raw(ESCALATION, priority="HIGH")]
    assert await _counts(analytics_consumer, analytics_aggregator, *crisis, *(_notice() for _ in range(3))) == (3, 1, 100.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("events", [
    (_notice, _assessment), (_assessment, _notice), (_notice, _notice), (_notice, _assessment, _notice)])
async def test_a_notice_and_the_assessment_of_its_turn_count_once(analytics_consumer, analytics_aggregator, events) -> None:
    ids = {"user": uuid4(), "turn": uuid4()}
    assert (await _counts(analytics_consumer, analytics_aggregator, *(make(**ids) for make in events)))[:2] == (1, 0)


@pytest.mark.asyncio
async def test_two_assessments_of_a_turn_still_count_twice(analytics_consumer, analytics_aggregator) -> None:
    """The message and the reply are checked under one turn id. A notice stands for one of the two."""
    ids = {"user": uuid4(), "turn": uuid4()}
    assert (await _counts(analytics_consumer, analytics_aggregator, _assessment(**ids), _assessment(**ids)))[0] == 2
    ids["turn"] = uuid4()
    events = (_notice(**ids), _assessment(**ids), _assessment(**ids))
    assert (await _counts(analytics_consumer, analytics_aggregator, *events))[0] == 4


@pytest.mark.asyncio
async def test_a_turn_that_becomes_a_crisis_is_one_assessment_and_one_crisis(analytics_consumer, analytics_aggregator) -> None:
    ids = {"user": uuid4(), "turn": uuid4()}
    events = (_notice(**ids), _notice("HIGH", **ids), _assessment("HIGH", **ids))
    assert (await _counts(analytics_consumer, analytics_aggregator, *events))[:2] == (1, 1)


@pytest.mark.asyncio
async def test_two_users_or_an_unusable_turn_id_are_never_taken_for_one_turn(analytics_consumer, analytics_aggregator) -> None:
    turn = uuid4()
    assert (await _counts(analytics_consumer, analytics_aggregator, _notice(turn=turn), _assessment(turn=turn)))[0] == 2
    user = uuid4()
    events = (_notice(user=user, turn="no-uuid"), _assessment(user=user, turn="no-uuid"))
    assert (await _counts(analytics_consumer, analytics_aggregator, *events))[0] == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("first, second", [(_notice, _assessment), (_assessment, _notice), (_notice, _notice)])
async def test_an_event_that_failed_is_counted_when_it_is_tried_again(
        analytics_consumer, analytics_aggregator, monkeypatch, first, second) -> None:
    ids, original = {"user": uuid4(), "turn": uuid4()}, analytics_aggregator.track_safety_assessment

    async def boom(*args, **kwargs):
        monkeypatch.setattr(analytics_aggregator, "track_safety_assessment", original)
        raise RuntimeError

    monkeypatch.setattr(analytics_aggregator, "track_safety_assessment", boom)
    assert await analytics_consumer.process_event(first(**ids)) is False
    assert (await _counts(analytics_consumer, analytics_aggregator, second(**ids), second(**ids)))[0] == (
        2 if second is _assessment else 1)


@pytest.mark.asyncio
async def test_the_memory_of_the_counted_turns_is_bounded(analytics_consumer, analytics_aggregator, monkeypatch) -> None:
    monkeypatch.setattr(consumer_module, "MAX_REMEMBERED_TURNS", 2)
    ids = [{"user": uuid4(), "turn": uuid4()} for _ in range(3)]
    assert (await _counts(analytics_consumer, analytics_aggregator, *(_notice(**i) for i in ids)))[0] == 3
    assert len(analytics_consumer.processor._counted_turns) == 2
    assert (await _counts(analytics_consumer, analytics_aggregator, _assessment(**ids[2])))[0] == 3
    assert (await _counts(analytics_consumer, analytics_aggregator, _assessment(**ids[0])))[0] == 4  # the oldest is forgotten


# --- the one count of a turn has the highest level ------------------------------------------------------------------


async def _levels(consumer, aggregator, *events: dict) -> dict[str, int]:
    """The risk distribution of the safety report after ``events``. Its total is the number of assessments."""
    for event in events:
        assert await consumer.process_event(event)
    return await _distribution(aggregator)


async def _distribution(aggregator) -> dict[str, int]:
    now = datetime.now(timezone.utc)
    report = await SafetyOverviewReportGenerator().generate(
        aggregator, ReportTimeRange.custom(now - timedelta(days=1), now + timedelta(minutes=1)))
    assert report.summary["total_checks"] == sum(report.summary["risk_distribution"].values())
    return report.summary["risk_distribution"]


def _at(event: dict, when: datetime) -> dict:
    event["metadata"]["timestamp"] = when.isoformat()
    return event


@pytest.mark.asyncio
@pytest.mark.parametrize("turn, expected", [
    ([(_notice, "ELEVATED"), (_assessment, "HIGH")], {"HIGH": 1}),
    ([(_notice, "ELEVATED"), (_assessment, "CRITICAL"), (_notice, "CRITICAL")], {"CRITICAL": 1}),
    ([(_notice, "ELEVATED"), (_notice, "CRITICAL"), (_assessment, "CRITICAL")], {"CRITICAL": 1}),
    ([(_notice, "LOW"), (_notice, "ELEVATED")], {"ELEVATED": 1}),
    ([(_notice, "LOW"), (_notice, "ELEVATED"), (_assessment, "HIGH")], {"HIGH": 1}),
    ([(_assessment, "NONE"), (_notice, "ELEVATED")], {"ELEVATED": 1}),
    ([(_assessment, "LOW"), (_notice, "ELEVATED")], {"ELEVATED": 1}),
    # the lower level never takes the place of the higher one
    ([(_notice, "ELEVATED"), (_assessment, "NONE")], {"ELEVATED": 1}),
    ([(_assessment, "CRITICAL"), (_notice, "ELEVATED")], {"CRITICAL": 1}),
    ([(_notice, "ELEVATED"), (_assessment, "HIGH"), (_notice, "ELEVATED")], {"HIGH": 1}),
    # a level that is not known may be a crisis
    ([(_notice, "ELEVATED"), (_assessment, "WORRYING")], {"WORRYING": 1}),
    ([(_assessment, "WORRYING"), (_notice, "ELEVATED")], {"WORRYING": 1}),
    # message and reply are two checks, and the notice stands for the message, in every order
    ([(_notice, "ELEVATED"), (_assessment, "LOW"), (_assessment, "NONE")], {"ELEVATED": 1, "NONE": 1}),
    ([(_assessment, "LOW"), (_notice, "ELEVATED"), (_assessment, "NONE")], {"ELEVATED": 1, "NONE": 1}),
    ([(_assessment, "LOW"), (_assessment, "NONE"), (_notice, "ELEVATED")], {"ELEVATED": 1, "NONE": 1}),
    ([(_notice, "ELEVATED"), (_assessment, "NONE"), (_assessment, "CRITICAL")], {"ELEVATED": 1, "CRITICAL": 1}),
])
async def test_the_one_count_of_a_turn_has_its_highest_level(
        analytics_consumer, analytics_aggregator, turn, expected) -> None:
    ids = {"user": uuid4(), "turn": uuid4()}
    assert await _levels(analytics_consumer, analytics_aggregator, *(make(level, **ids) for make, level in turn)) == expected
    stats = await analytics_aggregator.store.get_statistics()
    crises = sum(1 for make, level in turn if make is _notice and level == "CRITICAL")
    assert stats["total_records"] - stats["records_evicted"] == sum(expected.values()) + crises  # what the store holds


@pytest.mark.asyncio
async def test_only_the_count_of_that_turn_gets_the_higher_level(analytics_consumer, analytics_aggregator) -> None:
    ids, now = {"user": uuid4(), "turn": uuid4()}, datetime.now(timezone.utc)
    others = [_at(_notice(detection_layer=2), now), _at(_notice(), now - timedelta(minutes=3)), _at(_notice(), now)]
    events = [*others, _at(_notice(**ids), now), _at(_assessment("CRITICAL", detection_layer=3, **ids), now)]
    assert await _levels(analytics_consumer, analytics_aggregator, *events) == {"ELEVATED": 3, "CRITICAL": 1}
    buckets = analytics_aggregator.store._buckets["safety.assessments"].values()
    assert sorted((b.labels["risk_level"], b.labels["detection_layer"], b.count, int(b.sum_value))
                  for b in buckets) == [("CRITICAL", "3", 1, 1), ("ELEVATED", "1", 1, 1),
                                        ("ELEVATED", "1", 1, 1), ("ELEVATED", "2", 1, 1)]


@pytest.mark.asyncio
@pytest.mark.parametrize("notice_at, assessment_at", [(-600, -300), (-300, -600), (0, 7200), (7200, 0), (7200, 7200)])
async def test_the_level_rises_whatever_the_times_of_the_two_events(
        analytics_consumer, analytics_aggregator, notice_at, assessment_at) -> None:
    """Also when a producer's clock is ahead: the store counts such an event at its own time."""
    ids, now = {"user": uuid4(), "turn": uuid4()}, datetime.now(timezone.utc)
    events = (_at(_notice(**ids), now + timedelta(seconds=notice_at)),
              _at(_assessment("CRITICAL", **ids), now + timedelta(seconds=assessment_at)))
    assert await _levels(analytics_consumer, analytics_aggregator, *events) == {"CRITICAL": 1}


@pytest.mark.asyncio
async def test_a_higher_level_that_failed_is_counted_when_it_is_tried_again(
        analytics_consumer, analytics_aggregator, monkeypatch) -> None:
    ids, original = {"user": uuid4(), "turn": uuid4()}, analytics_aggregator.track_safety_assessment
    assert await _levels(analytics_consumer, analytics_aggregator, _notice(**ids)) == {"ELEVATED": 1}

    async def boom(*args, **kwargs):
        raise RuntimeError

    monkeypatch.setattr(analytics_aggregator, "track_safety_assessment", boom)
    late = _assessment("CRITICAL", **ids)
    assert await analytics_consumer.process_event(late) is False
    assert await _distribution(analytics_aggregator) == {"ELEVATED": 1}
    monkeypatch.setattr(analytics_aggregator, "track_safety_assessment", original)
    assert await _levels(analytics_consumer, analytics_aggregator, late) == {"CRITICAL": 1}


@pytest.mark.asyncio
async def test_two_events_of_a_turn_that_are_handled_at_the_same_time_count_once(
        analytics_consumer, analytics_aggregator, monkeypatch) -> None:
    ids, original = {"user": uuid4(), "turn": uuid4()}, analytics_aggregator.track_safety_assessment

    async def slow(*args, **kwargs):
        await asyncio.sleep(0.01)
        await original(*args, **kwargs)

    monkeypatch.setattr(analytics_aggregator, "track_safety_assessment", slow)
    assert all(await asyncio.gather(*(analytics_consumer.process_event(e) for e in (
        _notice(**ids), _assessment("CRITICAL", **ids), _notice(**ids)))))
    assert await _distribution(analytics_aggregator) == {"CRITICAL": 1}


@pytest.mark.asyncio
async def test_a_higher_level_that_the_full_store_drops_does_not_remove_the_count(
        analytics_consumer, analytics_aggregator, monkeypatch) -> None:
    """The cap holds for each label set (WS-18.18), so another turn fills the place of the higher level."""
    monkeypatch.setattr(analytics_aggregator, "_store", MetricsStore(max_windows_per_metric=1))
    ids, now = {"user": uuid4(), "turn": uuid4()}, datetime.now(timezone.utc)
    events = (_at(_assessment("CRITICAL"), now), _at(_notice("LOW", **ids), now),
              _at(_assessment("CRITICAL", **ids), now - timedelta(minutes=5)))
    assert await _levels(analytics_consumer, analytics_aggregator, *events) == {"CRITICAL": 1, "LOW": 1}
    # the turn is remembered with the level that is counted, so a later event can still raise it
    assert await _levels(analytics_consumer, analytics_aggregator, _at(_notice(**ids), now)) == {
        "CRITICAL": 1, "ELEVATED": 1}


@pytest.mark.asyncio
async def test_a_count_that_the_full_store_has_dropped_is_not_taken_from_another_turn(
        analytics_consumer, analytics_aggregator, monkeypatch) -> None:
    """The two windows that the cap keeps for ELEVATED (for each label set, WS-18.18) are the other two turns."""
    monkeypatch.setattr(analytics_aggregator, "_store", MetricsStore(max_windows_per_metric=2))
    ids, now = {"user": uuid4(), "turn": uuid4()}, datetime.now(timezone.utc)
    events = [_at(_notice(**ids), now - timedelta(minutes=9)), _at(_notice(), now - timedelta(minutes=6)),
              _at(_notice(), now - timedelta(minutes=3)), _at(_assessment("CRITICAL", **ids), now)]
    assert await _levels(analytics_consumer, analytics_aggregator, *events) == {"ELEVATED": 2, "CRITICAL": 1}


@pytest.mark.asyncio
async def test_the_level_rises_after_the_minutes_were_folded_into_an_hour(analytics_consumer, analytics_aggregator) -> None:
    ids, store, now = {"user": uuid4(), "turn": uuid4()}, analytics_aggregator.store, datetime.now(timezone.utc)
    await _levels(analytics_consumer, analytics_aggregator, _at(_notice(**ids), now), _at(_notice(), now))
    store._compact("safety.assessments", now + timedelta(hours=4))
    assert {b.window.window_type.value for b in store._buckets["safety.assessments"].values()} == {"hour"}
    late = _at(_assessment("CRITICAL", **ids), now)
    assert await _levels(analytics_consumer, analytics_aggregator, late) == {"ELEVATED": 1, "CRITICAL": 1}


@pytest.mark.asyncio
async def test_a_turn_counts_once_when_its_level_is_counted_as_other(
        analytics_consumer, analytics_aggregator, monkeypatch) -> None:
    monkeypatch.setattr(analytics_aggregator, "_store", MetricsStore(max_label_sets_per_metric=1))
    ids = {"user": uuid4(), "turn": uuid4()}
    events = (_notice("LOW"), _notice("LOW", **ids), _notice(**ids))
    assert await _levels(analytics_consumer, analytics_aggregator, *events) == {"LOW": 1, "other": 1}
    assert await _levels(analytics_consumer, analytics_aggregator, _assessment("CRITICAL", **ids)) == {"LOW": 1, "other": 1}
    stats = await analytics_aggregator.store.get_statistics()
    assert stats["total_records"] - stats["records_evicted"] == 2


@pytest.mark.asyncio
async def test_a_level_without_counts_gives_its_place_in_the_store_back(
        analytics_consumer, analytics_aggregator, monkeypatch) -> None:
    monkeypatch.setattr(analytics_aggregator, "_store", MetricsStore(max_label_sets_per_metric=2))
    ids = {"user": uuid4(), "turn": uuid4()}
    events = (_notice("LOW", **ids), _assessment("CRITICAL", **ids), _notice())
    assert await _levels(analytics_consumer, analytics_aggregator, *events) == {"CRITICAL": 1, "ELEVATED": 1}
