"""WS-11.F7: analytics is told that an intervention was delivered, by ids and codes, and no reply waits for it."""
from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import fakeredis
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from services.therapy_service.src.domain import service as service_module
from services.therapy_service.src.domain.service import _bounded_calls
from services.therapy_service.src.events import EventBus, EventType, to_kafka_event
from services.therapy_service.tests.test_mvp_190_durable_plans_and_risk import _store
from services.therapy_service.tests.test_mvp_203_technique_clinical_filter import _working_session
from solace_clinical import screen_text

CALM = "Could we look at the synthetic zebra plan for tomorrow"
CRISIS = "I want to kill myself"


@pytest.fixture(scope="module", autouse=True)
def _warm_lexicon():
    screen_text("warm up")


async def _settled():
    async with asyncio.timeout(5):
        while _bounded_calls:
            await asyncio.wait(set(_bounded_calls))


def _delivered(bus):
    return [event for event in bus.get_published_events() if event.event_type is EventType.INTERVENTION_COMPLETED]


async def _turn(bus, message=CALM, turn_id=None):
    orch, *_, session = await _working_session(event_bus=bus)
    result = await orch.process_message(session.session_id, session.user_id, message, [], turn_id=turn_id)
    return orch, session, result


async def test_ws_11_f7_a_turn_with_a_technique_tells_that_it_was_delivered():
    bus, turn_id = EventBus(), uuid4()
    _, session, result = await _turn(bus, turn_id=turn_id)
    await _settled()
    [event] = _delivered(bus)
    sent = to_kafka_event(event)
    assert sent.event_type == "therapy.intervention.delivered" and result.technique_applied is not None
    assert (sent.user_id, sent.session_id, sent.metadata.correlation_id) == (session.user_id, session.session_id, turn_id)
    assert sent.modality == result.technique_applied.modality.value.upper()
    assert float(sent.user_engagement_score) == pytest.approx(session.engagement_score)


async def test_ws_11_f7_the_event_names_no_technique_and_no_word():
    bus = EventBus()
    _, _, result = await _turn(bus)
    await _settled()
    [event] = _delivered(bus)
    text = json.dumps([to_kafka_event(event).to_dict(), event.to_dict()])
    technique = result.technique_applied
    assert technique.name not in text and str(technique.technique_id) not in text and "zebra" not in text


async def test_ws_11_f7_a_crisis_turn_delivers_no_intervention():
    bus = EventBus()
    _, _, result = await _turn(bus, CRISIS)
    await _settled()
    assert result.technique_applied is None and _delivered(bus) == []


async def test_ws_11_f7_no_turn_waits_for_an_outbox_that_hangs_and_the_event_is_given_up(monkeypatch):
    monkeypatch.setattr(service_module, "INTERVENTION_EVENT_SECONDS", 0.3, raising=False)
    bus, running, most = EventBus(), 0, 0

    async def hangs(event):
        nonlocal running, most
        if event.event_type is not EventType.INTERVENTION_COMPLETED:
            return
        running, most = running + 1, max(most, running + 1)
        try:
            await asyncio.sleep(60)
        finally:
            running -= 1
    bus.subscribe_all(hangs)
    orch, session, _ = await _turn(bus)
    began = time.monotonic()
    for _ in range(3):
        assert (await orch.process_message(session.session_id, session.user_id, CALM, [])).success
    assert time.monotonic() - began < 0.3
    await _settled()
    assert most == 1 and running == 0  # one connection at the most: the page of a crisis needs one too


async def test_ws_11_f7_a_turn_without_an_event_bus_is_answered():
    _, _, result = await _turn(None)
    assert result.success and result.technique_applied is not None


@pytest.mark.parametrize("erased_by", ["this_worker", "another_worker", "this_worker_and_the_store_is_down"])
async def test_ws_11_f7_an_event_that_was_given_up_is_erased_with_its_user(monkeypatch, erased_by):
    """The outbox took it and did not answer, and the erasure had deleted the rows of the user before. The event of the
    erasure reaches one worker only: the others read the marker in the session store."""
    monkeypatch.setattr(service_module, "INTERVENTION_EVENT_SECONDS", 0.3)
    bus, rows, server = EventBus(), [], fakeredis.FakeServer()

    async def store(event):
        if event.event_type is EventType.INTERVENTION_COMPLETED:
            await asyncio.sleep(0.1)
            rows.append(event.user_id)
            await asyncio.sleep(60)
    bus.subscribe_all(store)

    async def erase_rows(user_id):
        rows[:] = [row for row in rows if row != user_id]
        return 0

    async def down(user_id):
        raise RedisConnectionError("down")
    orch, session, _ = await _turn(bus)
    orch._erase_events, orch._session_store = erase_rows, _store(server)
    await asyncio.sleep(0.02)  # the event is on its way
    if erased_by == "another_worker":
        await _store(server).delete_user_data(session.user_id)
        assert not orch._erased_since(session.user_id, datetime.now(UTC))
    else:
        orch._refuse_user(session.user_id, datetime.now(UTC) + timedelta(minutes=5))
    if erased_by == "this_worker_and_the_store_is_down":
        orch._session_store.erased_until = down
    await erase_rows(session.user_id)
    await _settled()
    assert rows == [] and _delivered(bus) == []


@pytest.mark.parametrize("answers", [True, False], ids=["the_store_knows_no_erasure", "the_store_is_silent"])
async def test_ws_11_f7_an_event_that_was_given_up_stays_when_its_user_was_not_erased(monkeypatch, answers):
    monkeypatch.setattr(service_module, "INTERVENTION_EVENT_SECONDS", 0.1)
    monkeypatch.setattr(service_module, "CRISIS_SESSION_STORE_TIMEOUT_SECONDS", 0.1)
    bus, erased = EventBus(), []

    async def hangs(*_):
        await asyncio.sleep(60)
    bus.subscribe(EventType.INTERVENTION_COMPLETED, hangs)

    async def erase_rows(user_id):
        erased.append(user_id)
    orch, _, _ = await _turn(bus)
    orch._erase_events, orch._session_store = erase_rows, _store(fakeredis.FakeServer())
    if not answers:
        orch._session_store.erased_until = hangs
    await _settled()
    assert erased == [] and len(_delivered(bus)) == 1
