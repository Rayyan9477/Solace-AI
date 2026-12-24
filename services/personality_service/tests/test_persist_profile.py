"""Phase B / B-2 (P1): personality _persist_profile must not silently swallow a
save failure and return 200 (REV-36/44 class).

Other services (crisis/therapy adaptation) rely on the persisted profile, so a
silent write-loss leaves them reading a stale/missing profile. MVP-304 (WS-18.5): the
failure is raised as ProfilePersistenceError in every environment, not only in production.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from services.personality_service.src.domain.errors import ProfilePersistenceError
from services.personality_service.src.domain.service import PersonalityOrchestrator


def _orch_with_failing_repo() -> PersonalityOrchestrator:
    repo = MagicMock()
    repo.save_profile = AsyncMock(side_effect=RuntimeError("DB connection lost"))
    orch = PersonalityOrchestrator(repository=repo)
    # Bypass full entity conversion — we only exercise the persist + failure path.
    orch._profile_to_entity = lambda profile: object()
    return orch


@pytest.mark.asyncio
async def test_persist_reraises_in_production(monkeypatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "production")
    orch = _orch_with_failing_repo()
    with pytest.raises(Exception):
        await orch._persist_profile(SimpleNamespace(user_id=uuid4()))


@pytest.mark.asyncio
async def test_persist_raises_in_every_environment(monkeypatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "development")
    orch = _orch_with_failing_repo()
    with pytest.raises(ProfilePersistenceError):
        await orch._persist_profile(SimpleNamespace(user_id=uuid4()))
