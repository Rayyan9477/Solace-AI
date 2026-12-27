"""MVP-357 (producer side, WS-05.14): user-service's ``user.deleted`` matches every ``user__<svc>`` contract."""
from __future__ import annotations

from pathlib import Path

import pytest
from fixtures import (
    InMemoryErasureRequestRepository,
    InMemoryUserPreferencesRepository,
    InMemoryUserRepository,
)

from solace_testing.contracts import load_event_contracts, verify_event_producer
from src.domain.entities import User
from src.domain.erasure import EXPECTED_ERASURE_SERVICES
from src.domain.service import UserService

EVENTS = Path(__file__).resolve().parents[3] / "tests" / "contracts" / "events"
# Written out: the coverage guard (tests/contracts/test_contract_coverage.py) looks for each pair by name.
PAIRS = ("user__orchestrator", "user__safety", "user__therapy", "user__diagnosis", "user__memory",
         "user__personality", "user__notification", "user__analytics")


class _Plane:
    def __init__(self) -> None:
        self.published: list = []

    async def publish(self, event, *, conn=None):
        self.published.append(event)
        return event.metadata.event_id


@pytest.mark.asyncio
@pytest.mark.parametrize("pair", PAIRS)
async def test_mvp_357_the_published_user_deleted_matches_the_consumer_contract(pair) -> None:
    [contract] = load_event_contracts(EVENTS / pair)
    users, plane = InMemoryUserRepository(), _Plane()
    user = await users.save(User(email="gone@example.com", password_hash="h", display_name="Gone"))
    service = UserService(user_repository=users, preferences_repository=InMemoryUserPreferencesRepository(),
                          erasure_request_repository=InMemoryErasureRequestRepository(), event_plane=plane)
    result = await service.delete_user(user.user_id, reason="user_request")
    [event] = plane.published
    assert verify_event_producer(contract, event) == []
    assert event.metadata.correlation_id == result.erasure_request_id


def test_mvp_357_the_contracts_are_those_of_the_services_the_tracker_waits_for() -> None:
    consumers = [c.consumer for pair in PAIRS for c in load_event_contracts(EVENTS / pair)]
    assert sorted(consumers) == sorted(EXPECTED_ERASURE_SERVICES)
