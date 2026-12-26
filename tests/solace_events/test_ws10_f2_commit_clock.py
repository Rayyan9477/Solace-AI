"""WS-10.F2: a step of the system clock does not stop the periodic commit of the event consumer."""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from solace_events import consumer as consumer_module
from solace_events.consumer import EventConsumer, MockKafkaConsumerAdapter


@pytest.mark.asyncio
async def test_a_clock_that_is_set_back_does_not_hold_up_the_unconfirmed_offsets(monkeypatch):
    class Stepped(datetime):
        ahead = timedelta(hours=1)

        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + cls.ahead

    monkeypatch.setattr(consumer_module, "datetime", Stepped)
    consumer = EventConsumer(MockKafkaConsumerAdapter(), commit_interval_ms=0)
    Stepped.ahead = timedelta()
    consumer._unconfirmed[("solace.safety", 0)] = 7
    await consumer._maybe_commit_periodic()
    assert consumer._unconfirmed == {}


@pytest.mark.asyncio
async def test_a_clock_that_is_set_forward_does_not_commit_early(monkeypatch):
    class Stepped(datetime):
        ahead = timedelta()

        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + cls.ahead

    monkeypatch.setattr(consumer_module, "datetime", Stepped)
    consumer = EventConsumer(MockKafkaConsumerAdapter(), commit_interval_ms=60_000)
    Stepped.ahead = timedelta(hours=1)
    consumer._unconfirmed[("solace.safety", 0)] = 7
    await consumer._maybe_commit_periodic()
    assert consumer._unconfirmed == {("solace.safety", 0): 7}
