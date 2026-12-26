"""WS-10.F2: a cached service token that was minted before the clock was set back is not used again."""
from __future__ import annotations

import time
from datetime import datetime, timedelta

import pytest

from solace_security import auth, service_auth
from solace_security.auth import AuthSettings
from solace_security.service_auth import ServiceAuthSettings, ServiceIdentity, ServiceTokenManager


@pytest.fixture
def manager(monkeypatch) -> ServiceTokenManager:
    monkeypatch.setenv("AUTH_SECRET_KEY", "ws10-f2-synthetic-service-secret-0123456789")
    return ServiceTokenManager(
        auth_settings=AuthSettings(),
        service_settings=ServiceAuthSettings(service_name="notification-service",
                                             allowed_services=[service.value for service in ServiceIdentity]))


def _minted_with_the_clock(ahead: timedelta, manager: ServiceTokenManager):
    """The token that the cache holds after it was minted while the system clock was ``ahead``."""
    class Stepped(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + ahead

    class SteppedTime:
        @staticmethod
        def time() -> float:
            return time.time() + ahead.total_seconds()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(service_auth, "datetime", Stepped)
        patch.setattr(auth, "time", SteppedTime)
        return manager.get_or_create_token("notification-service", "user-service")


def test_a_token_from_the_future_is_replaced_by_one_that_the_peers_accept(manager):
    ahead = _minted_with_the_clock(timedelta(hours=1), manager)
    assert not manager.validate_service_token(ahead.token).authenticated  # why it must not be sent
    now = manager.get_or_create_token("notification-service", "user-service")
    assert manager.validate_service_token(now.token).authenticated


def test_a_token_is_still_cached_while_the_clock_is_steady(manager):
    first = _minted_with_the_clock(timedelta(), manager)
    assert manager.get_or_create_token("notification-service", "user-service") is first
