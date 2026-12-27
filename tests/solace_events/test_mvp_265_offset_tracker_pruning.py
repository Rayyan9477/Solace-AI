"""MVP-265: ``OffsetTracker`` keeps only the offsets it still needs, and pruning never moves a commit too far."""
from __future__ import annotations

import random

from solace_events.consumer import OffsetTracker


async def _commit_first_ten(tracker: OffsetTracker) -> None:
    for off in range(10):
        await tracker.track_received("t", 0, off)
        await tracker.mark_processed("t", 0, off)
    assert await tracker.get_committed("t", 0) == 10


async def test_mvp_265_processed_offsets_are_pruned() -> None:
    tracker = OffsetTracker()
    for off in range(10_000):
        await tracker.track_received("solace.assessments", 0, off)
        await tracker.mark_processed("solace.assessments", 0, off)
    assert len(tracker._processed[("solace.assessments", 0)]) <= 1
    assert await tracker.get_committed("solace.assessments", 0) == 10_000


async def test_mvp_265_out_of_order_commit_still_correct_after_pruning() -> None:
    tracker = OffsetTracker()
    for off in (1, 2, 3):
        await tracker.track_received("t", 0, off)
    assert await tracker.mark_processed("t", 0, 2) is None
    assert await tracker.mark_processed("t", 0, 1) == 3
    assert await tracker.mark_processed("t", 0, 3) == 4
    assert len(tracker._processed[("t", 0)]) <= 1


async def test_mvp_265_pruned_while_messages_stay_in_flight() -> None:
    """A busy partition never drains: the walk itself must prune, not only the drained case."""
    tracker = OffsetTracker()
    await tracker.track_received("t", 0, 0)
    for off in range(1, 1_000):
        await tracker.track_received("t", 0, off)
        assert await tracker.mark_processed("t", 0, off - 1) == off
        assert len(tracker._processed[("t", 0)]) == 0


async def test_mvp_265_redelivery_below_pruned_point_is_not_committed_past() -> None:
    tracker = OffsetTracker()
    await _commit_first_ten(tracker)
    for off in (10, 11):
        await tracker.track_received("t", 0, off)
    await tracker.track_received("t", 0, 5)  # redelivered, not processed yet
    assert await tracker.mark_processed("t", 0, 10) is None  # 5 is still unprocessed
    assert await tracker.get_committed("t", 0) == 10
    assert await tracker.mark_processed("t", 0, 5) == 11


async def test_mvp_265_redelivery_below_pruned_point_does_not_pin_the_commit() -> None:
    tracker = OffsetTracker()
    await _commit_first_ten(tracker)
    for off in (10, 11):
        await tracker.track_received("t", 0, off)
    await tracker.track_received("t", 0, 5)
    assert await tracker.mark_processed("t", 0, 5) is None
    assert await tracker.mark_processed("t", 0, 10) == 11
    assert len(tracker._processed[("t", 0)]) == 0


async def test_mvp_265_commit_never_passes_an_unprocessed_offset() -> None:
    """Random receive, finish and redeliver order. The commit only rises and never passes work in flight."""
    rng = random.Random(265)  # noqa: S311 (a fixed seed, not a secret)
    tracker = OffsetTracker()
    pending: set[int] = set()
    next_offset = 0
    committed = 0
    for _ in range(20_000):
        roll = rng.random()
        if roll < 0.45 or not pending:
            offset, next_offset = next_offset, next_offset + 1
            pending.add(offset)
            await tracker.track_received("t", 0, offset)
        elif roll < 0.50:
            offset = rng.randrange(max(0, next_offset - 30), next_offset)
            pending.add(offset)
            await tracker.track_received("t", 0, offset)
        else:
            offset = rng.choice(sorted(pending))
            pending.discard(offset)
            result = await tracker.mark_processed("t", 0, offset)
            if result is not None:
                assert result >= committed
                # A redelivery of an offset that was already committed does not take the commit back.
                assert all(result <= off or off < committed for off in pending)
                committed = result
            assert len(tracker._processed[("t", 0)]) <= next_offset - committed
    for offset in sorted(pending):
        await tracker.mark_processed("t", 0, offset)
    assert await tracker.get_committed("t", 0) == next_offset
    assert not tracker._processed[("t", 0)]
