"""C.2 / REV-17: shared GDPR right-to-erasure orchestrator.

The orchestrator runs a set of store-scoped deleters for a single user and
guarantees the fail-loud contract the codebase adopted for REV-36/44:
  - EVERY registered deleter is attempted, even if an earlier one raises;
  - per-store counts and per-store failures are both collected;
  - if ANY deleter failed the caller gets an ``ErasureIncomplete`` carrying the
    partial report — a partial erasure is NEVER reported as complete;
  - the completion audit event fires only on FULL success (injectable, so the
    core has no hard dependency on the audit service).
"""
from __future__ import annotations

import asyncio
import gc
import time
from types import SimpleNamespace

import pytest
from structlog.testing import capture_logs

from solace_infrastructure.gdpr import (
    ErasureIncomplete,
    ErasureReport,
    UserDataErasure,
)
from solace_infrastructure.gdpr.erasure import ErasureBudget


def _deleter(count: int):
    """A StoreDeleter that reports it deleted ``count`` rows."""

    async def _run(user_id: str) -> int:
        return count

    return _run


def _raising_deleter(exc: Exception):
    """A StoreDeleter that fails."""

    async def _run(user_id: str) -> int:
        raise exc

    return _run


class TestAllDeletersSucceed:
    async def test_report_complete_counts_and_audit_emitted_once(self) -> None:
        erasure = UserDataErasure()
        erasure.register("postgres_users", _deleter(3))
        erasure.register("weaviate_vectors", _deleter(7))

        emitted: list[ErasureReport] = []

        async def audit_emit(report: ErasureReport) -> None:
            emitted.append(report)

        report = await erasure.erase("user-123", audit_emit=audit_emit)

        assert report.complete is True
        assert report.deleted == {"postgres_users": 3, "weaviate_vectors": 7}
        assert report.failed == {}
        # audit fires exactly once, with the very report that was returned.
        assert emitted == [report]
        assert report.audit_emitted is True


class TestOneDeleterRaises:
    async def test_incomplete_raised_but_other_deleters_still_ran(self) -> None:
        erasure = UserDataErasure()
        erasure.register("postgres_users", _deleter(3))
        # The failing store is registered BETWEEN two good ones, so a passing
        # test proves the deleter AFTER it still ran (no short-circuit).
        erasure.register("safety_assessments", _raising_deleter(RuntimeError("boom")))
        erasure.register("weaviate_vectors", _deleter(7))

        audit_calls: list[ErasureReport] = []

        async def audit_emit(report: ErasureReport) -> None:
            audit_calls.append(report)

        with capture_logs() as logs, pytest.raises(ErasureIncomplete) as excinfo:
            await erasure.erase("user-123", audit_emit=audit_emit)

        report = excinfo.value.report
        # The failing store is recorded as a failure, by error type: the text of a
        # database error can quote a row (PHI), so it is in no report and in no log.
        assert "safety_assessments" in report.failed
        assert report.failed["safety_assessments"] == "RuntimeError"
        assert "boom" not in repr(report.to_dict()) and "boom" not in str(excinfo.value)
        assert "boom" not in repr(logs)
        [line] = [entry for entry in logs if entry["event"] == "erasure_store_failed"]
        assert line["error_type"] == "RuntimeError"
        # The OTHER two deleters STILL ran and recorded their counts.
        assert report.deleted == {"postgres_users": 3, "weaviate_vectors": 7}
        # A partial erasure is NEVER complete...
        assert report.complete is False
        # ...and NEVER emits the completion audit event.
        assert audit_calls == []
        # The exception also surfaces the per-store failures directly.
        assert "safety_assessments" in excinfo.value.failed


class TestEmptyRegistry:
    async def test_empty_registry_refuses_to_attest(self) -> None:
        # A GDPR run with NO stores registered is a misconfiguration, not a success —
        # it must NOT return complete=True (which would be a false erasure attestation).
        erasure = UserDataErasure()
        with pytest.raises(RuntimeError):
            await erasure.erase("user-123")


class TestAuditEmitFailure:
    async def test_audit_sink_failure_does_not_fail_a_successful_erasure(self) -> None:
        # Data is erased; a broken audit sink is logged distinctly, NOT raised as an
        # erasure failure (re-driving would be wrong — the data is already gone).
        erasure = UserDataErasure()
        erasure.register("postgres_users", _deleter(3))

        async def audit_emit(report: ErasureReport) -> None:
            raise RuntimeError("audit sink down")

        with capture_logs() as logs:
            report = await erasure.erase("user-123", audit_emit=audit_emit)

        assert report.complete is True
        assert report.deleted == {"postgres_users": 3}
        assert report.audit_emitted is False  # caller can see the audit didn't land
        [line] = [entry for entry in logs if entry["event"] == "erasure_audit_emit_failed"]
        assert line["error_type"] == "RuntimeError" and "sink down" not in repr(logs)


class TestBadDeleterReturn:
    async def test_non_int_return_is_not_marked_failed(self) -> None:
        # A deleter that succeeded but returned a non-int (contract slip) must not be
        # marked failed (its rows are gone) — record 0 and keep the erasure complete.
        erasure = UserDataErasure()

        async def none_returning(user_id: str):
            return None  # forgot to return the count

        erasure.register("sloppy_store", none_returning)
        erasure.register("good_store", _deleter(5))

        report = await erasure.erase("user-123")

        assert report.complete is True
        assert report.failed == {}
        assert report.deleted == {"sloppy_store": 0, "good_store": 5}


class TestBudget:
    async def _hang(self, user_id: str) -> int:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    async def test_a_store_that_hangs_fails_by_name_and_the_others_still_run(self) -> None:
        erasure = UserDataErasure()
        erasure.register("hanging", self._hang)
        erasure.register("good_store", _deleter(5))

        with pytest.raises(ErasureIncomplete) as excinfo:
            async with asyncio.timeout(2):
                await erasure.erase("user-123", budget=ErasureBudget(0.2, parts=2))

        assert excinfo.value.failed == {"hanging": "TimeoutError"}
        assert excinfo.value.report.deleted == {"good_store": 5}

    async def test_a_slow_store_gets_all_but_the_reserve_of_the_others(self) -> None:
        # An equal share would be 10 s; the last part keeps what the first one leaves, at least the reserve.
        budget = ErasureBudget(20.0, parts=2)
        assert budget.next_limit() == pytest.approx(17.0, abs=0.1)
        assert budget.next_limit() == pytest.approx(20.0, abs=0.1)

    def test_after_a_part_that_hangs_each_later_part_still_has_three_seconds(self, monkeypatch) -> None:
        now = 0.0
        monkeypatch.setattr("solace_infrastructure.gdpr.erasure.time", SimpleNamespace(monotonic=lambda: now))
        budget, limits = ErasureBudget(20.0, parts=5), []
        for _ in range(5):
            limits.append(budget.next_limit())
            now += limits[-1]
        assert limits == pytest.approx([8.0, 3.0, 3.0, 3.0, 3.0])

    async def test_with_many_parts_the_reserve_is_an_equal_share(self) -> None:
        assert ErasureBudget(20.0, parts=40).next_limit() == pytest.approx(0.5, abs=0.1)

    async def test_every_part_gets_its_turn_when_all_hang(self) -> None:
        budget, seen, started = ErasureBudget(0.4, parts=20), [], time.monotonic()

        async def _part(n: int) -> None:
            seen.append(n)
            await asyncio.Event().wait()

        async with asyncio.timeout(2):  # outside ``raises``, which would take its TimeoutError for the limit's
            for n in range(20):
                with pytest.raises(TimeoutError):
                    await budget.run(_part(n))
        assert seen == list(range(20))
        assert time.monotonic() - started < 1.5

    async def test_a_part_that_ends_after_its_limit_is_still_a_failure(self) -> None:
        async def _swallows_the_cancel() -> int:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                pass
            return 7

        async with asyncio.timeout(2):
            with pytest.raises(TimeoutError):
                await ErasureBudget(0.05, parts=1).run(_swallows_the_cancel())

    async def test_a_late_error_of_a_cut_off_part_is_not_logged_with_its_text(self) -> None:
        reported: list = []
        asyncio.get_running_loop().set_exception_handler(lambda _loop, context: reported.append(context))

        async def _fails_late() -> int:
            try:
                await asyncio.Event().wait()
            finally:
                raise RuntimeError("row of alice@example.test")

        async with asyncio.timeout(2):
            with pytest.raises(TimeoutError):
                await ErasureBudget(0.05, parts=1).run(_fails_late())
        await asyncio.sleep(0.05)
        gc.collect()
        assert reported == []

    async def test_cancelling_the_erasure_cancels_the_part_in_hand(self) -> None:
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def _part() -> int:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return 0

        run = asyncio.create_task(ErasureBudget(5.0, parts=1).run(_part()))
        await asyncio.wait_for(started.wait(), 1)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        await asyncio.wait_for(cancelled.wait(), 1)
