"""MVP-150/151, MVP-082: the in-memory repositories keep the shared contract (Postgres twin: tests/realinfra)."""
from __future__ import annotations

import sys
from pathlib import Path
from uuid import UUID, uuid4

import pytest

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

import notification_repo_contract as contract
from notification_fakes import FixedClock
from src.domain.episodes import CrisisEpisode
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository
from src.infrastructure.delivery_repository import InMemoryDeliveryRepository, safe_error_code, safe_message_id


@pytest.mark.parametrize("check", contract.CHECKS, ids=lambda f: f.__name__)
async def test_in_memory_repositories_honour_the_contract(check) -> None:
    await check(InMemoryCrisisAlertRepository(), InMemoryDeliveryRepository(), FixedClock())


async def test_in_memory_records_expose_what_the_later_tests_inspect() -> None:
    episodes, deliveries, clock = InMemoryCrisisAlertRepository(), InMemoryDeliveryRepository(), FixedClock()
    ep = await contract.open_episode(episodes, clock)
    claim = await deliveries.claim(**dict(contract.KEY, alert_id=ep.alert_id, page_seq=1, subject_user_id=ep.user_id), now=clock())
    await deliveries.record_attempt(claim, delivered=False, error_code="SMTPServerDisconnected", duration_ms=7, now=clock())
    [record] = deliveries.records()
    assert (record.kind, record.template_id, record.alert_id, record.page_seq, record.recipient_hash, record.recipient_role,
            record.subject_user_id, record.status) == ("crisis_page", "crisis_alert", ep.alert_id, 1, "a" * 64, "on_call",
                                                       ep.user_id, "FAILED")


@pytest.mark.parametrize("given,stored", [
    (None, None), ("SMTPRecipientsRefused", "SMTPRecipientsRefused"), ("550", "550"), ("5.1.1", "5.1.1"), ("E" * 80, "E" * 50),
    ("550 no such user clin-a@test.invalid", "unclassified"), ("clin-a@test.invalid", "unclassified"), ("", None)])
def test_error_codes_are_never_free_text(given: str | None, stored: str | None) -> None:
    assert safe_error_code(given) == stored


@pytest.mark.parametrize("given,stored", [
    (None, None), ("", None), ("SM" + "0f" * 16, "SM" + "0f" * 16), ("4XyZ_1-ab", "4XyZ_1-ab"), ("m" * 400, "m" * 256),
    ("2.0.0 OK accepted for clin-a@test.invalid", None), ("clin-a@test.invalid", None), ("<clin-a@test.invalid>", None),
    ("clin-a=test.invalid", None), ("+15550100", None), ("2.0.0 Ok: queued as 4XyZ", None), ("4XyZ\n", None),
    ("m" * 300 + " clin-a@test.invalid", None)])
def test_message_ids_are_never_free_text(given: str | None, stored: str | None) -> None:
    assert safe_message_id(given) == stored


def test_ref_is_the_first_eight_characters_of_the_alert_id() -> None:
    now = FixedClock()()
    ep = CrisisEpisode(alert_id=UUID("12345678-0000-4000-8000-000000000000"), user_id=uuid4(), opened_at=now, last_event_at=now,
                       max_level="HIGH")
    assert (ep.ref, ep.status, ep.correlation_ids, ep.first_detected_at) == ("12345678", "open", [], None)
