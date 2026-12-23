"""Test doubles shared by the notification-service unit tests and tests/realinfra/notification-alert-delivery."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta


class FixedClock:
    """A clock that moves only when the test says so: ``clock()`` reads it, ``advance(seconds)`` moves it."""

    def __init__(self, start: datetime = datetime(2026, 10, 19, 8, 0, tzinfo=UTC)) -> None:
        self._now = start

    def __call__(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)
