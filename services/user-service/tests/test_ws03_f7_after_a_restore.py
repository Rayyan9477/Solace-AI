"""WS-03.F7: the commands of an operator after a restore: erase again, close old credentials, compare with the list."""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import re
import signal
from uuid import UUID, uuid4

import pytest
from fixtures import InMemoryErasureRequestRepository
from identity_testkit import (
    PASSWORD,
    build_identity_app,
    build_identity_state,
    client_for,
    install_audit_spy,
    login,
    seed_totp,
    seed_user,
)

from scripts import end_credentials, erase_accounts, reset_mfa, restore_list
from solace_events.errors import EventPublishError
from solace_security.audit import AuditEventType as E
from solace_security.audit import AuditOutcome as O
from solace_security.phi_codec import PHIDecryptError
from src.domain.service import UserService
from src.domain.value_objects import UserRole

WHO = ("--operator", "ops.jane")


@pytest.fixture(autouse=True)
def _own_event_loop_policy():
    """``asyncio.run`` (here and in the commands) leaves the policy without a loop; other suites' tests still need theirs."""
    policy = asyncio.get_event_loop_policy()
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())
    yield
    asyncio.set_event_loop_policy(policy)


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch) -> None:
    async def go_on(second: int) -> None:
        return None

    monkeypatch.setattr(reset_mfa, "_wait_until_after", go_on)


class _Plane:
    def __init__(self) -> None:
        self.published: list = []
        self.down = False

    async def publish(self, event, *, conn=None):
        if self.down:
            raise EventPublishError("synthetic-secret")
        self.published.append(event)
        return event.metadata.event_id


class World:
    """Two accounts with sessions, and the commands on the same stores."""

    def __init__(self) -> None:
        self.app, self.state = build_identity_app(build_identity_state())
        self.plane, self.requests = _Plane(), InMemoryErasureRequestRepository()
        self.rows: list[tuple] = []
        self.audit_down = False
        self.closed = 0
        self.users = [asyncio.run(seed_user(self.state, email=email, role=role)) for email, role in (
            ("one@example.com", UserRole.USER), ("doc@example.com", UserRole.CLINICIAN))]
        self.ids = [str(user.user_id) for user in self.users]
        for user in self.users:
            asyncio.run(self.state.session_manager.create_session(user=user))
        asyncio.run(seed_totp(self.state, self.users[1]))

    async def _write_audit(self, event_type, **fields) -> None:
        if self.audit_down:
            raise ConnectionError("synthetic-secret")
        self.rows.append((event_type, fields))

    async def _close(self) -> None:
        self.closed += 1

    async def credentials(self):
        return reset_mfa.ResetTools(
            users=self.state.user_repository, factors=self.state.mfa_repository,
            external_accounts=self.state.oauth_account_repository, reset_links=self.state.password_reset_store,
            account_links=self.state.account_token_repository, blacklist=self.state.token_blacklist,
            sessions=self.state.session_manager, revoker=self.state.session_revoker, write_audit=self._write_audit), self._close

    async def erasure(self):
        service = UserService(
            user_repository=self.state.user_repository, preferences_repository=self.state.preferences_repository,
            erasure_request_repository=self.requests, event_plane=self.plane, mfa_repository=self.state.mfa_repository,
            oauth_account_repository=self.state.oauth_account_repository, strict=True)
        return erase_accounts.EraseTools(users=self.state.user_repository, service=service,
                                         revoker=self.state.session_revoker, write_audit=self._write_audit), self._close

    def run(self, module, *argv: str) -> tuple[int, list[dict[str, str]], str]:
        out, err = io.StringIO(), io.StringIO()
        factory = self.erasure if module is erase_accounts else self.credentials
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = module.main([*argv, *WHO], service_factory=factory)
        text = out.getvalue() + err.getvalue()
        assert not [x for x in ("@example.com", "Test User", "synthetic-secret", "Traceback") if x in text], text
        return code, [dict(part.split("=", 1) for part in line.split()) for line in out.getvalue().splitlines()], \
            err.getvalue().splitlines()[-1]

    def opens(self, index: int) -> bool:
        async def talk() -> int:
            async with client_for(self.app) as c:
                return (await c.post("/api/v1/auth/login", json={
                    "email": self.users[index].email, "password": PASSWORD})).status_code

        return asyncio.run(talk()) == 200

    def sessions(self, index: int) -> int:
        return len(asyncio.run(self.state.session_manager.get_user_sessions(self.users[index].user_id)))


def _ids(*ids: str) -> list[str]:
    return [part for one in ids for part in ("--user-id", one)]


def _list(**changes) -> dict:
    return {"kind": "solace-restore-list", "format": 1, "since": "2026-12-25T09:30:00+00:00",
            "written_at": "2026-12-25T15:00:00+00:00", "erased": [], "credentials": [], "credentials_without_an_account": 0,
            "staff": [], "care_teams": [], "consents": [], "alerts": [], "events": [], **changes}


def _file(tmp_path, **changes) -> str:
    path = tmp_path / "list.json"
    path.write_text(json.dumps(_list(**changes)), encoding="utf-8")
    return str(path)


# --- erase_accounts ---


def test_without_confirm_nothing_is_erased() -> None:
    world, stranger = World(), str(uuid4())
    code, out, said = world.run(erase_accounts, *_ids(*world.ids, stranger))
    assert code == 0 and [(o["user_id"], o["result"]) for o in out] == [
        (world.ids[0], "would_erase"), (world.ids[1], "would_erase"), (stranger, "no_account")]
    assert out[1]["role"] == "clinician" and "--confirm" in said and "nothing was changed" in said
    assert world.opens(0) and world.rows == [] and world.plane.published == [] and world.closed == 1


def test_each_account_is_erased_with_the_event_an_operators_row_and_its_sessions(monkeypatch) -> None:
    world, stranger, spy = World(), str(uuid4()), install_audit_spy(monkeypatch)
    code, out, said = world.run(erase_accounts, *_ids(*world.ids, stranger), "--confirm")
    assert code == 0 and [o["result"] for o in out] == ["erased", "erased", "no_account"]
    assert [(str(e.user_id), e.event_type, e.reason) for e in world.plane.published] == [
        (one, "user.deleted", "admin_request") for one in world.ids]
    assert [o["erasure_request_id"] for o in out[:2]] == [str(e.metadata.correlation_id) for e in world.plane.published]
    assert not world.opens(0) and world.sessions(0) == world.sessions(1) == 0
    who = {"actor_id": "ops.jane", "actor_type": "system", "action": "erase_account", "resource_type": "user_account"}
    assert world.rows == [(E.ADMIN_ACTION, {**who, "outcome": O.PARTIAL, "resource_id": one, "subject_user_id": one,
                                            "details": {"reason_code": "admin_request"}}) for one in world.ids]
    assert [c["outcome"] for c in spy.calls if c["event_type"] is E.ACCOUNT_DELETED] == [O.SUCCESS, O.SUCCESS]
    assert "restore_list --compare" in said  # the other services erase later, and somebody has to look


def test_a_second_run_finds_no_account_and_is_no_error() -> None:
    world = World()
    assert world.run(erase_accounts, *_ids(world.ids[0]), "--confirm")[0] == 0
    code, [out], _said = world.run(erase_accounts, *_ids(world.ids[0]), "--confirm")
    assert (code, out["result"]) == (0, "no_account") and len(world.plane.published) == 1


def test_an_account_that_cannot_be_erased_is_told_and_the_next_one_still_goes() -> None:
    world = World()
    world.plane.down = True
    code, out, said = world.run(erase_accounts, *_ids(*world.ids), "--confirm")
    assert code == 1 and [o["result"] for o in out] == ["failed", "failed"] and "again" in said and world.opens(0)
    world.plane.down = False
    assert world.run(erase_accounts, *_ids(*world.ids), "--confirm")[0] == 0 and not world.opens(0)


def test_without_the_operators_row_nothing_is_erased() -> None:
    world = World()
    world.audit_down = True
    code, [out], _said = world.run(erase_accounts, *_ids(world.ids[0]), "--confirm")
    assert (code, out["result"]) == (1, "failed") and world.opens(0) and world.plane.published == []


def test_sessions_that_could_not_be_ended_are_ended_by_the_next_run(monkeypatch) -> None:
    """The account is gone by then, so a run that did nothing for an unknown account would never end them."""
    world = World()

    async def down(*args, **kwargs):
        raise ConnectionError("synthetic-secret")

    with monkeypatch.context() as outage:
        outage.setattr(world.state.session_manager, "revoke_all_user_sessions", down)
        code, [out], said = world.run(erase_accounts, *_ids(world.ids[0]), "--confirm")
    assert (code, out["result"]) == (1, "erased_sessions_left") and "again" in said and world.sessions(0) == 1
    assert world.run(erase_accounts, *_ids(world.ids[0]), "--confirm")[0] == 0 and world.sessions(0) == 0


def test_an_account_whose_details_cannot_be_read_is_erased_like_any_other(monkeypatch) -> None:
    world = World()

    async def unreadable(user_id):
        raise PHIDecryptError("synthetic-secret")

    monkeypatch.setattr(world.state.user_repository, "get_by_id", unreadable)
    code, [out], _said = world.run(erase_accounts, *_ids(world.ids[0]), "--confirm")
    assert (code, out["result"], out["role"]) == (0, "erased", "unreadable")


def test_ctrl_c_lets_the_account_in_hand_finish_and_starts_no_other(monkeypatch) -> None:
    world = World()
    original = world.requests.finalize

    async def interrupted(*args, **kwargs):
        asyncio.get_running_loop().call_soon(signal.raise_signal, signal.SIGINT)
        await asyncio.sleep(0.05)
        return await original(*args, **kwargs)

    monkeypatch.setattr(world.requests, "finalize", interrupted)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        code, out, said = world.run(erase_accounts, *_ids(*world.ids), "--confirm")
    finally:
        signal.signal(signal.SIGINT, previous)
    assert code == 1 and [o["result"] for o in out] == ["erased"] and "1 of 2" in said and "again" in said
    assert world.opens(1)


# --- end_credentials ---


def test_restored_credentials_open_nothing_afterwards_and_a_mailed_link_does() -> None:
    world, stranger = World(), str(uuid4())
    code, out, said = world.run(end_credentials, *_ids(*world.ids, stranger))
    assert code == 0 and [o["result"] for o in out] == ["dry_run", "dry_run", "no_account"] and "--confirm" in said
    assert world.opens(0) and world.rows == []

    code, out, said = world.run(end_credentials, *_ids(*world.ids, stranger), "--confirm")
    assert code == 0 and [o["result"] for o in out] == ["sessions_ended", "reset", "no_account"]
    assert "Forgot password" in said and not world.opens(0) and not world.opens(1)
    assert asyncio.run(world.state.mfa_repository.get_factor(world.users[1].user_id)) is None
    assert world.sessions(0) == world.sessions(1) == 0
    assert {(f["action"], f["actor_id"], f["details"]["reason_code"]) for _t, f in world.rows} == {
        ("reset_mfa", "ops.jane", "restored")}

    async def forgotten() -> dict:
        await world.state.password_reset.request_reset("doc@example.com")
        async with client_for(world.app) as c:
            assert (await c.post("/api/v1/auth/password/reset", json={
                "token": world.state.reset_mailer.sent[-1][1], "new_password": "Another-Horse-10"})).status_code == 200
            return await login(c, email="doc@example.com", password="Another-Horse-10")

    assert "enrollment_token" in asyncio.run(forgotten())


def test_an_account_whose_credentials_stay_makes_the_run_fail() -> None:
    world = World()
    world.audit_down = True
    code, out, said = world.run(end_credentials, *_ids(*world.ids), "--confirm")
    assert code == 1 and [o["result"] for o in out] == ["failed", "failed"] and "again" in said and world.opens(0)


# --- the accounts, from the command line or the list ---


def test_the_list_names_the_accounts_of_each_command(tmp_path) -> None:
    world = World()
    path = _file(tmp_path, erased=[{"user_id": world.ids[0], "requested_at": "2026-12-25T12:00:00+00:00"}],
                 credentials=[{"user_id": one, "changed_at": "2026-12-25T12:00:00+00:00"} for one in world.ids])
    assert [o["user_id"] for o in world.run(erase_accounts, "--list", path)[1]] == [world.ids[0]]
    # one that is erased needs no other password
    assert [o["user_id"] for o in world.run(end_credentials, "--list", path)[1]] == [world.ids[1]]


def test_the_list_can_come_through_stdin(monkeypatch) -> None:
    """The file is on the host, and the command runs in a container."""
    world = World()
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(_list(erased=[{"user_id": world.ids[0]}]))))
    assert [o["user_id"] for o in world.run(erase_accounts, "--list", "-")[1]] == [world.ids[0]]


def test_an_empty_list_is_done_at_once(tmp_path) -> None:
    code, out, said = World().run(erase_accounts, "--list", _file(tmp_path), "--confirm")
    assert (code, out) == (0, []) and "no account" in said


@pytest.mark.parametrize("text", ["", "{", "[]", "{}", json.dumps(_list(format=2)), json.dumps(_list())[:-20],
                                  json.dumps(_list(erased=[{"user_id": "one@example.com"}])),
                                  json.dumps({k: v for k, v in _list().items() if k != "erased"})])
def test_a_list_that_is_cut_off_or_no_list_is_refused(tmp_path, text) -> None:
    """An empty one is what a failed run leaves behind: it must not read as "nobody was erased"."""
    world, path = World(), tmp_path / "list.json"
    path.write_text(text, encoding="utf-8")
    code, out, said = world.run(erase_accounts, "--list", str(path), "--confirm")
    assert (code, out) == (2, []) and "list" in said and world.closed == 0


@pytest.mark.parametrize("argv", [(), ("--user-id", "one@example.com"), ("--user-id", str(uuid4()), "--list", "x"),
                                  ("--list", "/nowhere/list.json"), ("--user-id", str(uuid4()), "leftover@example.com")])
@pytest.mark.parametrize("module", [erase_accounts, end_credentials])
def test_bad_arguments_reach_no_store(module, argv) -> None:
    world = World()
    code, out, said = world.run(module, *argv, "--confirm")
    assert (code, out, world.closed) == (2, [], 0) and "leftover" not in said


def test_an_operator_has_to_be_named() -> None:
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert erase_accounts.main(["--user-id", str(uuid4()), "--confirm"]) == 2
    assert "--operator" in err.getvalue()


# --- restore_list: what is left to do ---

A, B, C, P = (str(UUID(int=n)) for n in range(1, 5))


def _staff(user_id: str, duty: str = "off", *, role: str = "clinician", status: str = "active") -> dict:
    return {"user_id": user_id, "role": role, "status": status, "duty": duty}


def _state(**changes) -> restore_list.State:
    return restore_list.State(**{"live": frozenset(), "requests": {}, "closed": frozenset(), "staff": [], "care_teams": set(),
                                 "consents": {}, "alerts": {}, "events": frozenset(), **changes})


def _found(listed: dict, state: restore_list.State) -> list[str]:
    return [finding.line() for finding in restore_list.compare(listed, state)]


def test_an_erased_account_is_open_until_every_service_has_confirmed() -> None:
    listed = _list(erased=[{"user_id": one} for one in (A, B, C)])
    state = _state(live=frozenset({A}), requests={B: (P, ("memory-service", "safety-service")), C: (P, ())})
    assert _found(listed, state) == [
        f"todo=yes check=erasure user_id={A} state=live",
        f"todo=yes check=erasure user_id={B} state=waiting request_id={P} services=memory-service,safety-service"]


def test_an_erasure_that_the_restored_time_caught_half_way_is_waited_for_too() -> None:
    assert _found(_list(), _state(requests={B: (P, ("memory-service",))})) == [
        f"todo=yes check=erasure user_id={B} state=waiting request_id={P} services=memory-service"]


def test_credentials_are_open_until_they_are_closed_after_the_list() -> None:
    listed = _list(erased=[{"user_id": C}], credentials=[{"user_id": one} for one in (A, B, C, P)])
    state = _state(live=frozenset({A, B}), closed=frozenset({B}))
    assert _found(listed, state) == [f"todo=yes check=credentials user_id={A} state=open"]


def test_the_roster_is_compared_both_ways() -> None:
    listed = _list(staff=[_staff(A), _staff(B, "primary"), _staff(C, "backup"), _staff(P, "backup")])
    state = _state(live=frozenset({A, B, C}), staff=[_staff(A, "primary"), _staff(B), _staff(C, "backup")])
    assert _found(listed, state) == [
        f"todo=yes check=roster user_id={A} state=differs has=primary wants=off",
        f"todo=yes check=roster user_id={B} state=differs has=off wants=primary",
        f"todo=no check=roster user_id={P} state=account_missing role=clinician wants=backup"]


def test_nobody_on_call_is_open_also_when_the_accounts_are_missing() -> None:
    listed = _list(staff=[_staff(A, "primary")])
    assert _found(listed, _state())[-1] == "todo=yes check=roster state=no_primary_on_call"
    assert not _found(_list(), _state())


def test_a_suspended_account_that_the_restore_made_active_again_is_open() -> None:
    listed = _list(staff=[_staff(A, status="suspended"), _staff(B)])
    state = _state(live=frozenset({A, B}), staff=[_staff(A), _staff(B, status="suspended")])
    assert _found(listed, state) == [f"todo=yes check=account user_id={A} state=active_again wants=suspended",
                                     f"todo=no check=account user_id={B} state=suspended_again wants=active"]


def test_the_care_teams_are_compared() -> None:
    listed = _list(care_teams=[{"clinician_id": A, "user_id": P}, {"clinician_id": B, "user_id": P}])
    state = _state(live=frozenset({A, P}), care_teams={(C, P)})
    assert _found(listed, state) == [
        f"todo=yes check=care_team clinician_id={A} user_id={P} state=missing",
        f"todo=no check=care_team clinician_id={B} user_id={P} state=account_missing",
        f"todo=no check=care_team clinician_id={C} user_id={P} state=not_in_the_list"]


def _alert(alert_id: str, status: str, level: str = "CRITICAL", *, at: str = "2026-12-25T12:00:00+00:00") -> dict:
    return {"alert_id": alert_id, "user_id": P, "level": level, "status": status, "opened_at": at, "last_event_at": at,
            "acknowledged_at": None, "resolved_at": None}


def test_the_crises_that_the_restore_lost_or_opened_again_are_named() -> None:
    listed = _list(alerts=[_alert(A, "acknowledged"), _alert(B, "resolved"), _alert(C, "open")],
                   events=[{"event_id": A, "user_id": P, "paged": False}, {"event_id": B, "user_id": P, "paged": True}])
    assert _found(listed, _state(alerts={A: ("open", "CRITICAL"), C: ("open", "CRITICAL")})) == [
        f"todo=no check=crisis alert_id={A} user_id={P} level=CRITICAL state=open_again was=acknowledged",
        f"todo=no check=crisis alert_id={B} user_id={P} level=CRITICAL state=lost was=resolved",
        f"todo=no check=crisis event_id={A} user_id={P} state=lost was=not_paged"]


@pytest.mark.parametrize(("there", "says"), [
    (("acknowledged", "HIGH"), "state=closed_again was=open has_level=HIGH"),  # a rise reopened it after the restored time
    (("resolved", "CRITICAL"), "state=closed_again was=open"),
    (("open", "HIGH"), "state=lower_again was=open has_level=HIGH"),
    (("handled", "HIGH"), "state=lower_again was=open has_level=HIGH"),  # they acknowledged it without knowing of the rise
    (("handled", "CRITICAL"), None), (("open", "CRITICAL"), None)])
def test_an_open_alert_that_the_restore_closed_or_made_smaller_is_named(there, says) -> None:
    """Nothing pages it again, and its events count as paged, because the alert held them."""
    listed = _list(alerts=[_alert(A, "open")], events=[{"event_id": B, "user_id": P, "paged": True}])
    assert _found(listed, _state(alerts={A: there})) == (
        [f"todo=no check=crisis alert_id={A} user_id={P} level=CRITICAL {says}"] if says else [])


def test_an_acknowledged_alert_that_was_higher_is_named_too() -> None:
    listed = _list(alerts=[_alert(A, "acknowledged"), _alert(B, "resolved", "HIGH")])
    assert _found(listed, _state(alerts={A: ("acknowledged", "HIGH"), B: ("acknowledged", "HIGH")})) == [
        f"todo=no check=crisis alert_id={A} user_id={P} level=CRITICAL state=lower_again was=acknowledged has_level=HIGH"]


def _consent(user_id: str, granted: bool, *, kind: str = "crisis_contact", at: str = "2026-12-25T12:00:00+00:00") -> dict:
    return {"user_id": user_id, "consent_type": kind, "granted": granted, "changed_at": at}


def test_a_decision_about_a_consent_that_the_restore_took_back_is_named() -> None:
    listed = _list(consents=[_consent(A, False), _consent(B, True), _consent(C, False), _consent(P, False)],
                   erased=[{"user_id": C}])
    state = _state(live=frozenset({A, B, P}), consents={(A, "crisis_contact"): True, (P, "crisis_contact"): False})
    assert _found(listed, state) == [
        f"todo=no check=consent user_id={A} consent_type=crisis_contact state=granted_again wants=withdrawn",
        f"todo=no check=consent user_id={B} consent_type=crisis_contact state=missing wants=granted"]


# --- restore_list: two restores of one incident, and none that has a list ---

FIRST, LATER = "2026-12-25T15:00:00+00:00", "2026-12-25T17:00:00+00:00"  # the first list, and something after its restore


def _merged(old: dict, new: dict, *, duties=(), pairs=()) -> dict:
    return restore_list.merge(old, new, duties=frozenset(duties), pairs=frozenset(pairs))


def test_a_list_of_a_restored_database_keeps_what_only_the_first_one_knows() -> None:
    """Without the first list the person is live again, the stolen password works, and every check is green."""
    old = _list(erased=[{"user_id": A}], credentials=[{"user_id": B, "changed_at": FIRST}, {"user_id": C, "changed_at": FIRST}],
                staff=[_staff(P, "primary")], care_teams=[{"clinician_id": P, "user_id": B}, {"clinician_id": P, "user_id": C}],
                consents=[_consent(B, False)], alerts=[_alert(A, "open")], events=[{"event_id": A, "user_id": P, "paged": False}],
                credentials_without_an_account=1)
    new = _list(since="2026-12-25T10:00:00+00:00", written_at="2026-12-25T18:00:00+00:00", erased=[{"user_id": C}],
                staff=[_staff(P)], events=[{"event_id": B, "user_id": P, "paged": True}], credentials_without_an_account=2)
    both = _merged(old, new)
    assert (both["since"], both["written_at"]) == ("2026-12-25T09:30:00+00:00", new["written_at"])
    assert [row["user_id"] for row in both["erased"]] == [A, C] and both["credentials_without_an_account"] == 3
    assert [row["user_id"] for row in both["credentials"]] == [B]  # C is erased since
    assert both["staff"] == old["staff"] and both["care_teams"] == [{"clinician_id": P, "user_id": B}]
    assert both["consents"] == old["consents"] and both["alerts"] == old["alerts"]
    assert [row["event_id"] for row in both["events"]] == [A, B]
    assert _found(both, _state(live=frozenset({A, B})))[:2] == [
        f"todo=yes check=erasure user_id={A} state=live", f"todo=yes check=credentials user_id={B} state=open"]


def test_what_was_changed_after_the_first_restore_wins() -> None:
    old = _list(staff=[_staff(A, "primary"), _staff(B)], consents=[_consent(P, False)],
                alerts=[_alert(A, "open"), _alert(B, "acknowledged"), _alert(C, "open")])
    new = _list(written_at="2026-12-25T18:00:00+00:00", staff=[_staff(A), _staff(B, "primary"), _staff(C, "backup")],
                care_teams=[{"clinician_id": B, "user_id": P}, {"clinician_id": C, "user_id": P}],
                consents=[_consent(P, True, at=LATER)],
                alerts=[_alert(A, "open", "HIGH") | {"status": "acknowledged", "acknowledged_at": LATER}, _alert(B, "open"),
                        _alert(C, "acknowledged", "HIGH")])
    both = _merged(old, new, duties={B}, pairs={(B, P)})
    assert {one["user_id"]: one["duty"] for one in both["staff"]} == {A: "primary", B: "primary", C: "backup"}
    assert both["care_teams"] == [{"clinician_id": B, "user_id": P}]
    assert [row["granted"] for row in both["consents"]] == [True]
    # the level is the highest that anybody saw; the status is that of the last decision
    assert {row["alert_id"]: (row["status"], row["level"]) for row in both["alerts"]} == {
        A: ("acknowledged", "CRITICAL"), B: ("acknowledged", "CRITICAL"), C: ("open", "CRITICAL")}


def test_an_assignment_that_was_ended_after_the_first_restore_stays_ended() -> None:
    """WS-14.F7: the first list still has it, and would have somebody give the patient's data back to that clinician."""
    old = _list(care_teams=[{"clinician_id": A, "user_id": P}, {"clinician_id": B, "user_id": P}])
    new = _list(written_at="2026-12-25T18:00:00+00:00", care_teams=[{"clinician_id": B, "user_id": P}])
    assert _merged(old, new, pairs={(A, P)})["care_teams"] == [{"clinician_id": B, "user_id": P}]


def test_an_event_that_was_paged_in_either_list_was_paged() -> None:
    def event(paged: bool) -> list[dict]:
        return [{"event_id": A, "user_id": P, "paged": paged}]

    assert [_merged(_list(events=event(one)), _list(events=event(other)))["events"][0]["paged"]
            for one, other in ((True, False), (False, True), (False, False))] == [True, True, False]


@pytest.mark.parametrize(("target", "todo"), [("2026-12-25T09:29:59Z", True), ("2026-12-25T09:30:00Z", False), (None, False)])
def test_a_list_that_begins_after_the_restored_time_is_not_enough(target, todo) -> None:
    """What was changed between the two is in no list."""
    found = restore_list.begins_too_late(_list(), target and restore_list._time(target))
    assert [one.line() for one in found] == ([
        "todo=yes check=list state=begins_too_late since=2026-12-25T09:30:00Z target_time=2026-12-25T09:29:59Z"]
        if todo else [])


@pytest.mark.parametrize("since", ["2026-12-25T09:30:00+00:00", "2026-12-25T10:30:00+01:00", "2026-12-25T09:30:00.900000+00:00"])
def test_a_time_that_is_printed_can_be_given_to_the_restore_as_it_is(since, monkeypatch, capsys, tmp_path) -> None:
    """solace-restore, --since and --target-time take one form only, and the runbook says to use the printed time."""
    async def nothing_to_do(work):
        return _state(staff=[_staff(A, "primary")])

    monkeypatch.setattr(restore_list, "_read", nothing_to_do)
    path = tmp_path / "list.json"
    path.write_text(json.dumps(_list(since=since, written_at="2026-12-25T15:00:00.123456+00:00")), encoding="utf-8")
    assert restore_list.main(["--compare", str(path), "--target-time", "2026-12-25T09:00:00Z"]) == 4
    out, err = capsys.readouterr()
    assert "since=2026-12-25T09:30:00Z target_time=2026-12-25T09:00:00Z" in out
    printed = re.findall(r"\d{4}-\d\d-\d\dT[^\s,;]*", out + err.splitlines()[-1])
    assert len(printed) >= 4 and [one for one in printed if not restore_list._TIME.fullmatch(one)] == []


def test_the_last_line_says_that_the_restored_time_was_only_typed(monkeypatch, capsys, tmp_path) -> None:
    """A restore along the wrong timeline ends much earlier, and this command cannot see it."""
    async def nothing_to_do(work):
        return _state()

    monkeypatch.setattr(restore_list, "_read", nothing_to_do)
    assert restore_list.main(["--compare", _file(tmp_path), "--target-time", "2026-12-25T09:30:00Z"]) == 0
    assert "recovered_to" in capsys.readouterr().err.splitlines()[-1]
    assert restore_list.main(["--compare", _file(tmp_path)]) == 0
    assert "recovered_to" not in capsys.readouterr().err


def test_without_a_list_the_erasures_and_the_on_call_list_can_still_be_checked() -> None:
    state = _state(requests={B: (P, ("memory-service",))}, staff=[_staff(A)])
    assert [one.line() for one in restore_list.unfinished(state)] == [
        f"todo=yes check=erasure user_id={B} state=waiting request_id={P} services=memory-service",
        "todo=yes check=roster state=no_primary_on_call"]
    assert restore_list.unfinished(_state(requests={B: (P, ())}, staff=[_staff(A, "primary")])) == []


def test_the_last_line_says_which_list_was_compared(monkeypatch, capsys, tmp_path) -> None:
    async def nothing_to_do(work):
        return _state()

    monkeypatch.setattr(restore_list, "_read", nothing_to_do)
    assert restore_list.main(["--compare", _file(tmp_path), "--target-time", "2026-12-25T09:30:00Z"]) == 0
    said = capsys.readouterr().err.splitlines()[-1]
    assert "since 2026-12-25T09:30:00Z" in said and "written at 2026-12-25T15:00:00Z" in said
    assert restore_list.main(["--compare", _file(tmp_path), "--target-time", "2026-12-25T09:00:00Z"]) == 4
    assert restore_list.main(["--no-list"]) == 4 and "without a list" in capsys.readouterr().err  # nobody is on call


@pytest.mark.parametrize("argv", [(), ("--since", "yesterday"), ("--since", "2026-12-25 09:30"), ("--since", "2999-01-01T00:00:00Z"),
                                  ("--since", "2026-12-25T09:30:00Z", "--compare", "-"), ("--compare", "/nowhere"),
                                  ("--since", "2026-12-25T09:30:00Z", "--also", "/nowhere"),
                                  ("--since", "2026-12-25T09:30:00Z", "--also", "-", "--first"), ("--also", "-"), ("--first",),
                                  ("--no-list", "--compare", "-"), ("--no-list", "--target-time", "2026-12-25T09:30:00Z"),
                                  ("--since", "2026-12-25T09:30:00Z", "--target-time", "2026-12-25T09:30:00Z"),
                                  ("--compare", "-", "--target-time", "yesterday")])
def test_restore_list_refuses_bad_arguments(argv, capsys) -> None:
    assert restore_list.main(list(argv)) == 2
    out, err = capsys.readouterr()
    assert out == "" and err.splitlines()[-1].startswith("restore_list: ")
