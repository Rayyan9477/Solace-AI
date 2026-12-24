"""
Solace-AI Notification Service - What an erased user leaves behind (D-24, IF-16, MVP-029).

Delivery records and the monitoring window are deleted. Crisis episodes are kept for the duty of care, with a salted
pseudonym in place of the user id. An open episode stays open and is paged again until a clinician takes it over; the
roster does not know the pseudonym, so the clinicians on call get those pages.

Every part is safe to repeat and beside a second run. A page, digest or event in hand at that moment can still store the
old id afterwards; the next erasure of the user (WS-14.F3 repeats it) finds it.

Architecture Layer: Domain
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import UUID

from solace_infrastructure.gdpr.erasure import UserDataErasure

if TYPE_CHECKING:
    from ..infrastructure.crisis_alert_repository import CrisisAlertRepository
    from ..infrastructure.delivery_repository import DeliveryRepository


def build_notification_erasure(
    *,
    deliveries: DeliveryRepository,
    episodes: CrisisAlertRepository,
    pseudonym: Callable[[UUID], UUID],
    clock: Callable[[], datetime] | None = None,
) -> UserDataErasure:
    """The erasure of one user in this service. ``pseudonym`` must give the same id for a user every time."""
    now = clock or (lambda: datetime.now(UTC))

    async def delivery_records(user_id: str) -> int:
        return await deliveries.erase_subject(UUID(user_id))

    async def risk_windows(user_id: str) -> int:
        return await episodes.delete_risk_window(UUID(user_id))

    async def crisis_episodes(user_id: str) -> int:
        user = UUID(user_id)
        return await episodes.pseudonymize_user(user, pseudonym=pseudonym(user), now=now())

    erasure = UserDataErasure()
    erasure.register("notification_delivery_records", delivery_records)
    erasure.register("notification_risk_windows", risk_windows)
    erasure.register("crisis_episodes_pseudonymized", crisis_episodes)
    return erasure
