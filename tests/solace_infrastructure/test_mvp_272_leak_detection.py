"""MVP-272: no stack walk per acquire when leak detection is off; when on, the checker runs and warns."""
from __future__ import annotations

import asyncio

import pytest
from structlog.testing import capture_logs

from solace_common.request_context import reset_current_user_id, set_current_user_id
from solace_infrastructure.database.connection_manager import ConnectionPoolManager as CPM

UID = "27200000-0000-4000-8000-000000000272"


class _Conn:
    """execute() raises ``set_error`` / ``reset_error`` on the RLS statements and notes if it was tracked then."""

    def __init__(self, set_error: BaseException | None = None, reset_error: BaseException | None = None) -> None:
        self.set_error, self.reset_error = set_error, reset_error
        self.tracked: list[bool] = []

    async def execute(self, sql, *args):
        self.tracked.append(id(self) in CPM._active_connections)
        error = self.set_error if args else self.reset_error
        if error is not None:
            raise error
        return "OK"

    def terminate(self) -> None:
        pass


class _CM:
    def __init__(self, conn: _Conn) -> None:
        self._conn = conn

    async def __aenter__(self):
        return self._conn

    async def __aexit__(self, *exc):
        return False


class _Pool:
    def __init__(self, conn: _Conn | None = None) -> None:
        self._conn = conn or _Conn()

    def acquire(self, timeout=None):
        return _CM(self._conn)

    def get_size(self):
        return 1

    def get_idle_size(self):
        return 0


@pytest.fixture
def fake_pool(monkeypatch):
    async def _get_pool(name="default"):
        return _Pool()

    monkeypatch.setattr(CPM, "get_pool", _get_pool)
    yield
    CPM.disable_leak_detection()


@pytest.fixture
def tracked_pool(fake_pool, monkeypatch):
    """Serve one given connection for user ``UID``, with a tracking table of the test's own."""
    monkeypatch.setattr(CPM, "_active_connections", {})
    CPM.reset_metrics("default")

    def _serve(conn: _Conn) -> _Conn:
        async def _get_pool(name="default"):
            return _Pool(conn)

        monkeypatch.setattr(CPM, "get_pool", _get_pool)
        return conn

    token = set_current_user_id(UID)
    yield _serve
    reset_current_user_id(token)


def _assert_released(conn: _Conn) -> None:
    assert conn.tracked[0], "never tracked: the untracking check would be empty"
    assert CPM._active_connections == {}
    assert CPM.get_metrics("default").active_connections == 0


@pytest.fixture
def stale_checker():
    """A checker left sleeping on an event loop that has since been closed."""
    loop = asyncio.new_event_loop()
    task = loop.create_task(asyncio.sleep(3600))
    loop.run_until_complete(asyncio.sleep(0))
    loop.close()
    task._log_destroy_pending = False  # it can never finish; keep the interpreter quiet about it
    CPM._leak_check_task = task
    yield task
    CPM._leak_check_task = None
    CPM._leak_detection_enabled = False


async def test_mvp_272_acquire_skips_stack_capture_when_detection_is_off(fake_pool, monkeypatch) -> None:
    def _boom():
        raise AssertionError("stack captured on the hot path")

    monkeypatch.setattr(CPM, "_get_stack_trace", classmethod(lambda cls: _boom()))
    async with CPM.acquire():
        pass


async def test_mvp_272_enabled_checker_warns_about_a_held_connection(fake_pool, monkeypatch) -> None:
    monkeypatch.setattr(CPM, "CONNECTION_LEAK_THRESHOLD_SECONDS", 0.05)
    monkeypatch.setattr(CPM, "LEAK_CHECK_INTERVAL_SECONDS", 0.02, raising=False)
    CPM.enable_leak_detection()
    assert CPM._leak_check_task is not None and not CPM._leak_check_task.done()
    with capture_logs() as logs:
        async with CPM.acquire():
            await asyncio.sleep(0.3)
    assert any(e["event"] == "potential_connection_leak" for e in logs)


async def test_mvp_272_disable_stops_the_checker(fake_pool) -> None:
    CPM.enable_leak_detection()
    task = CPM._leak_check_task
    CPM.disable_leak_detection()
    assert task is not None
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)  # a checker still alive gives TimeoutError, not a hang
    assert CPM._leak_check_task is None and CPM._leak_detection_enabled is False


async def test_mvp_272_enable_keeps_a_live_checker_and_replaces_an_ended_one(fake_pool) -> None:
    CPM.enable_leak_detection()
    first = CPM._leak_check_task
    CPM.enable_leak_detection()
    assert first is not None and CPM._leak_check_task is first
    await asyncio.sleep(0)
    assert not first.done() and first.cancelling() == 0

    first.cancel()
    await asyncio.wait({first}, timeout=1)
    assert first.done() and CPM._leak_detection_enabled is True
    CPM.enable_leak_detection()
    second = CPM._leak_check_task
    assert second is not None and second is not first and not second.done()


async def test_mvp_272_released_connection_is_untracked(tracked_pool) -> None:
    conn = tracked_pool(_Conn())
    CPM.enable_leak_detection()
    async with CPM.acquire() as held:
        assert held is conn
        assert CPM._active_connections[id(conn)].pool_name == "default"
    _assert_released(conn)


async def test_mvp_272_connection_is_untracked_after_a_body_exception(tracked_pool) -> None:
    conn = tracked_pool(_Conn())
    CPM.enable_leak_detection()
    with pytest.raises(LookupError):
        async with CPM.acquire():
            assert id(conn) in CPM._active_connections
            raise LookupError
    _assert_released(conn)


async def test_mvp_272_connection_is_untracked_after_the_holder_is_cancelled(tracked_pool) -> None:
    conn = tracked_pool(_Conn())
    CPM.enable_leak_detection()
    held = asyncio.Event()

    async def _hold() -> None:
        async with CPM.acquire():
            held.set()
            await asyncio.sleep(3600)

    holder = asyncio.create_task(_hold())
    await asyncio.wait_for(held.wait(), 1)
    assert id(conn) in CPM._active_connections
    holder.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(holder, 1)
    _assert_released(conn)


@pytest.mark.parametrize("statement", ["set_error", "reset_error"])
@pytest.mark.parametrize("error", [OSError, asyncio.CancelledError])
async def test_mvp_272_connection_is_untracked_when_an_rls_statement_fails(tracked_pool, statement, error) -> None:
    conn = tracked_pool(_Conn(**{statement: error()}))
    CPM.enable_leak_detection()
    if statement == "reset_error" and error is OSError:  # a failed reset never fails the request (MVP-058)
        async with CPM.acquire():
            pass
    else:
        with pytest.raises(error):
            async with CPM.acquire():
                assert statement == "reset_error", "the body must not run when the user could not be set"
    _assert_released(conn)


async def test_mvp_272_connection_held_across_disable_is_still_untracked(tracked_pool) -> None:
    conn = tracked_pool(_Conn())
    CPM.enable_leak_detection()
    async with CPM.acquire():
        assert id(conn) in CPM._active_connections
        CPM.disable_leak_detection()
    assert CPM._active_connections == {}
    assert CPM.get_metrics("default").active_connections == 0


def test_mvp_272_enable_without_a_running_loop_leaves_detection_off() -> None:
    CPM.disable_leak_detection()
    with pytest.raises(RuntimeError):
        CPM.enable_leak_detection()
    assert CPM._leak_detection_enabled is False and CPM._leak_check_task is None


def test_mvp_272_enable_replaces_a_checker_left_on_another_loop(stale_checker) -> None:
    async def _run() -> None:
        CPM.enable_leak_detection()
        task = CPM._leak_check_task
        assert task is not None and task is not stale_checker
        assert task.get_loop() is asyncio.get_running_loop() and not task.done()
        CPM.disable_leak_detection()

    asyncio.run(_run())


def test_mvp_272_disable_tolerates_a_checker_on_a_closed_loop(stale_checker) -> None:
    CPM.disable_leak_detection()
    assert CPM._leak_check_task is None and CPM._leak_detection_enabled is False
