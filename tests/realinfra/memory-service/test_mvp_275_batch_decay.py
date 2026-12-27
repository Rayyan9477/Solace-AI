"""MVP-275/MVP-276: batch decay is idempotent and skips safety-critical rows (WS-17.16)."""
from __future__ import annotations

import math
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest

from services.memory_service.src import main as memory_main
from services.memory_service.src.domain.models import MemoryServiceSettings
from solace_clinical.phrases import load_phrase_set
from solace_common.request_context import acting_as_user

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]


def _service(phi_codec):
    return memory_main.build_memory_service(
        SimpleNamespace(pg_pool=object(), redis=None, phi_codec=phi_codec, event_plane=None), memory_main.SETTINGS)


async def _stored(service, user_id, text, category="medium_term"):
    with acting_as_user(str(user_id)):
        result = await service.store_memory(user_id=user_id, session_id=uuid4(), content=text, content_type="message",
                                            tier="tier_3_session", retention_category=category,
                                            importance_score=Decimal("0.5"), metadata={"role": "user"})
    return result.record_id


def _crisis() -> str:
    return next(p.text for p in load_phrase_set().positive if p.categories == {"suicidal_ideation"})


async def _age(superuser_conn, user_id, days) -> None:
    await superuser_conn.execute("UPDATE memory_records SET accessed_at = now() - make_interval(days => $2), "
                                 "created_at = now() - interval '400 days' WHERE user_id = $1", user_id, days)


async def _rows(superuser_conn, user_id) -> dict:
    return {r["id"]: r for r in await superuser_conn.fetch(
        "SELECT id, retention_strength, is_archived FROM memory_records WHERE user_id = $1", user_id)}


async def _seed(service, superuser_conn, user_id, days) -> SimpleNamespace:
    """An ordinary record, and one of each kind that never decays."""
    seeded = SimpleNamespace(
        plain=await _stored(service, user_id, "synthetic plain note"),
        crisis=await _stored(service, user_id, _crisis()),
        # Only the mark protects this one: its category is an ordinary one
        marked=await _stored(service, user_id, "synthetic marked note"),
        categories=[await _stored(service, user_id, "synthetic note", category)
                    for category in ("clinical", "diagnosis", "safety", "crisis", "emergency")])
    await superuser_conn.execute("UPDATE memory_records SET is_safety_critical = true WHERE id = $1", seeded.marked)
    await _age(superuser_conn, user_id, days)
    seeded.protected = [seeded.crisis, seeded.marked, *seeded.categories]
    return seeded


async def test_mvp_275_repeated_batch_decay_does_not_compound(
        cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    owner, other = await seed_users(2)
    service = _service(phi_codec)
    seeded = await _seed(service, superuser_conn, owner, 10)
    foreign = await _stored(service, other, "synthetic plain note")
    await _age(superuser_conn, other, 10)
    with acting_as_user(str(owner)):
        for _ in range(10):
            assert await service._postgres_repo.apply_batch_decay(owner, decay_factor=Decimal("0.05")) == 1
        # The mark holds also when the caller asks for the permanent ones
        await service._postgres_repo.apply_batch_decay(owner, decay_factor=Decimal("0.05"), exclude_permanent=False)
    rows = await _rows(superuser_conn, owner)
    assert rows[seeded.plain]["retention_strength"] == pytest.approx(math.exp(-0.5), abs=0.01)
    assert [rows[i]["retention_strength"] for i in seeded.protected] == [1.0] * 7
    assert (await _rows(superuser_conn, other))[foreign]["retention_strength"] == 1.0


async def test_mvp_275_a_strength_is_never_above_one(cpm_default, seed_users, phi_codec, superuser_conn) -> None:
    (user_id,) = await seed_users(1)
    service = _service(phi_codec)
    plain = await _stored(service, user_id, "synthetic plain note")
    await _age(superuser_conn, user_id, -3)  # the clock of the host that wrote it was ahead
    with acting_as_user(str(user_id)):
        await service._postgres_repo.apply_batch_decay(user_id, decay_factor=Decimal("0.05"))
    assert (await _rows(superuser_conn, user_id))[plain]["retention_strength"] == 1.0


@pytest.mark.parametrize("archival", [False, True])
async def test_mvp_286_only_faded_ordinary_rows_are_archived(
        cpm_default, seed_users, phi_codec, superuser_conn, archival) -> None:
    owner, other = await seed_users(2)
    service = _service(phi_codec)
    service._settings = MemoryServiceSettings(enable_decay_archival=archival)
    seeded = await _seed(service, superuser_conn, owner, 100)
    foreign = await _stored(service, other, "synthetic plain note")
    fresh = await _stored(service, owner, "synthetic fresh note")
    # A protected row that something else had weakened is still not archived
    await superuser_conn.execute("UPDATE memory_records SET retention_strength = 0.01 WHERE id = ANY($1::uuid[]) "
                                 "OR user_id = $2", seeded.protected, other)
    archived = []
    for _ in range(2):
        with acting_as_user(str(owner)):
            result = await service.consolidate(owner, uuid4(), False, False, False, True)
        archived.append(result.memories_archived)
    assert archived == ([1, 0] if archival else [0, 0])
    rows = await _rows(superuser_conn, owner)
    assert {i for i, row in rows.items() if row["is_archived"]} == ({seeded.plain} if archival else set())
    assert rows[fresh]["retention_strength"] == pytest.approx(1.0, abs=0.01)
    with acting_as_user(str(owner)):  # as the owner, row level security hides the other user's row as well
        assert await service._postgres_repo.archive_below_threshold(other, Decimal("0.3")) == 0
    assert not (await _rows(superuser_conn, other))[foreign]["is_archived"]
