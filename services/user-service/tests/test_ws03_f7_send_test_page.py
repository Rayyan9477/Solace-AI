"""WS-03.F7: one page to whoever is on call, over the whole way of a real one, with nobody behind it."""
from __future__ import annotations

import asyncio
import contextlib
import io

import pytest

from scripts import send_test_page
from solace_events.errors import EventPublishError
from solace_events.schemas import CrisisDetectedEvent
from solace_security.audit import AuditEventType as E


@pytest.fixture(autouse=True)
def _own_event_loop_policy():
    policy = asyncio.get_event_loop_policy()
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())
    yield
    asyncio.set_event_loop_policy(policy)


class _World:
    def __init__(self, *, plane_down: bool = False, audit_down: bool = False) -> None:
        self.events, self.rows, self.closed = [], [], 0
        self.plane_down, self.audit_down = plane_down, audit_down

    async def factory(self):
        async def publish(event):
            if self.plane_down:
                raise EventPublishError("synthetic-secret")
            self.events.append(event)

        async def write_audit(event_type, **fields):
            if self.audit_down:
                raise ConnectionError("synthetic-secret")
            self.rows.append((event_type, fields))

        async def close():
            self.closed += 1

        return send_test_page.PageTools(publish=publish, write_audit=write_audit), close

    def run(self, *argv: str) -> tuple[int, dict[str, str], str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = send_test_page.main(list(argv), service_factory=self.factory)
        assert "synthetic-secret" not in out.getvalue() + err.getvalue()
        return code, dict(line.split("=", 1) for line in out.getvalue().splitlines()), err.getvalue().splitlines()[-1]


def test_the_page_is_a_critical_detection_about_nobody() -> None:
    world, other = _World(), _World()
    code, out, said = world.run("--operator", "ops.jane", "--confirm")
    [event] = world.events
    assert code == 0 and isinstance(event, CrisisDetectedEvent) and event.crisis_level == "CRITICAL"
    assert event.trigger_indicators == [] and event.metadata.source_service == "user-service"
    assert out == {"user_id": str(event.user_id), "result": "sent"} and "acknowledge" in said
    [(kind, row)] = world.rows
    assert (kind, row["action"], row["actor_id"], row["resource_id"]) == (
        E.ADMIN_ACTION, "send_test_page", "ops.jane", str(event.user_id))
    other.run("--operator", "ops.jane", "--confirm")
    assert other.events[0].user_id != event.user_id  # a second one within the window would be folded into the first


def test_without_confirm_nobody_is_paged() -> None:
    world = _World()
    code, out, said = world.run("--operator", "ops.jane")
    assert (code, out) == (0, {"result": "dry_run"}) and "--confirm" in said and (world.events, world.rows, world.closed) == ([], [], 0)


@pytest.mark.parametrize("down", ["plane_down", "audit_down"])
def test_a_page_that_did_not_go_is_told(down) -> None:
    world = _World(**{down: True})
    code, out, _said = world.run("--operator", "ops.jane", "--confirm")
    assert (code, out) == (1, {"result": "failed"}) and world.events == [] and world.closed == 1


def test_an_operator_has_to_be_named() -> None:
    assert _World().run("--confirm")[0] == 2
