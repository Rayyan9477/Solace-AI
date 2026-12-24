"""Shared test fixtures for safety service tests."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest


@pytest.fixture(autouse=True)
def _mock_notification_http(monkeypatch):
    """Network guard: no test posts over HTTP, and a test can check that the service tried nothing (D-28)."""
    guard = SimpleNamespace(post=AsyncMock())
    monkeypatch.setattr(httpx.AsyncClient, "post", guard.post)
    return guard
