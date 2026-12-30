"""What a restore of the database would lose or bring back: write it down before, compare with it afterwards (WS-03.F7).

    python -m scripts.restore_list --since 2026-12-25T09:30:00Z [--also FILE | --first] > restore-list.json    before the restore
    python -m scripts.restore_list --compare - [--target-time TIME] < restore-list.json    after it, as often as you like
    python -m scripts.restore_list --no-list                                               after it, when there is no list

An operator runs it inside the user-service container; see docs/runbooks/backup-restore.md. It only reads. Every query of
one run sees the same moment. It needs Postgres alone, so ``docker compose run --no-deps`` works while nothing else runs.

``--since`` is the ``--target-time`` of the restore. The list on stdout (JSON) has

    erased       the accounts whose erasure was asked for since then. The restore brings them back: ``erase_accounts``
    credentials  the accounts whose password, second factor or recovery codes changed since then, a used recovery code
                 included. The restore brings the old ones back: ``end_credentials``. ``credentials_without_an_account`` counts
                 the changes whose answer was lost, for which the audit trail names nobody
    staff        every clinician and admin, with status and on-call duty; ``care_teams`` who is assigned to whom
    consents     the last decision about each consent that was given or withdrawn since then
    alerts       the crisis alerts that are open or changed since then, and ``events`` the crisis events published since then

It takes in five minutes more than asked: a change can have begun before the target time and be committed after it. **It holds
ids, times and flags only**, never a hash, a secret, a name, an address or a text. Ids of people in a crisis are health data
all the same: keep the file readable for root only, and delete it when the runbook says so. ``kind`` and ``format`` are checked
when it is read, and one that is cut off is refused.

**A database that was restored itself does not know what that restore lost.** Only the list from before it does. So ``--since``
refuses such a database, unless ``--also`` gives it that list, which it then joins with what it finds, or ``--first`` says that there
was none. It tells by the timeline of Postgres, and by its statistics, which begin anew at a recovery. After a crash of a database
that was restored at some earlier time it can ask without need.

``--compare`` prints one line for each difference: ``todo=yes`` is work that a command or a route of the runbook does, and
``todo=no`` is something that a person has to know. The last line of stderr counts both, and says which list it was.
``--target-time`` is the time that the database was restored to: a list that begins later does not have everything. It is only
compared with the list. How far the restore really went is in its own last line, ``recovered_to``.
``--no-list`` tells what the database alone can tell: erasures that are not confirmed, and that nobody is on call.

Exit codes: 0 written, or nothing left to do; 1 failed; 2 bad arguments, no list, or a restored database without ``--also``;
4 something is left to do.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import re
import sys
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar
from uuid import UUID

import structlog

from scripts.provision_clinician import (
    _SAFE_ERRORS,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_USAGE,
    SERVICE_NAME,
    _configure_stderr_logging,
)
from scripts.reset_mfa import _COMPROMISED, RESTORED, ResetCliError, _Parser
from solace_clinical.fusion import level_rank
from solace_common.enums import CrisisLevel
from solace_events.retention import CRISIS_PAGE_EVENT_TYPES
from solace_infrastructure.database import ConnectionPoolManager
from solace_security.production_guards import ProductionGuards
from src.config import ServiceConfig

logger = structlog.get_logger(__name__)

EXIT_LEFT_TO_DO = 4
KIND, FORMAT = "solace-restore-list", 1
MARGIN = timedelta(minutes=5)
_TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")  # as solace-restore takes it
# The lists, and which of their fields name an account.
_LISTS = {"erased": ("user_id",), "credentials": ("user_id",), "staff": ("user_id",), "care_teams": ("clinician_id", "user_id"),
          "consents": ("user_id",), "alerts": ("alert_id", "user_id"), "events": ("event_id", "user_id")}
_NO_LIST: Mapping[str, Any] = {"written_at": datetime.now(UTC).isoformat(), **{name: () for name in _LISTS}}

# What an outcome of 'error' or 'partial' says is unknown: it may have changed. 'denied' and 'failure' changed nothing.
_CREDENTIALS_SQL = """
    SELECT subject_user_id AS user_id, max(occurred_at) AS changed_at, count(*) AS changes FROM audit_events
    WHERE occurred_at >= $1 AND outcome IN ('success', 'partial', 'error')
      AND (event_type IN ('auth_password_reset', 'auth_password_changed')
           OR (event_type = 'admin_action' AND action = 'reset_mfa'))
    GROUP BY 1 ORDER BY 2
"""
# The tables tell the rest better than the audit trail, which has no row for a recovery code that was used at a reauth. One that
# was used since works again after the restore. FORCE row level security shows them one user at a time.
_USERS_SQL = "SELECT id FROM users WHERE deleted_at IS NULL ORDER BY created_at, id"
_ACT_AS_SQL = "SELECT set_config('app.current_user_id', $1, true)"
_FACTOR_SQL = """
    SELECT greatest((SELECT max(confirmed_at) FROM user_mfa_factors WHERE user_id = $1),
                    (SELECT max(greatest(created_at, used_at)) FROM mfa_recovery_codes WHERE user_id = $1))
"""
_CONSENTS_SQL = """
    SELECT DISTINCT ON (consent_type) user_id, consent_type, granted AND (expires_at IS NULL OR expires_at > now()) AS granted,
           granted_at AS changed_at
    FROM consent_records WHERE user_id = $1 ORDER BY consent_type, granted_at DESC, granted
"""
_CLOSED_SQL = """
    SELECT DISTINCT subject_user_id AS user_id FROM audit_events
    WHERE occurred_at >= $1 AND event_type = 'admin_action' AND action = 'reset_mfa' AND outcome = 'success'
      AND details->>'reason_code' = ANY($2::text[])
"""
_ERASED_SQL = ("SELECT user_id, max(requested_at) AS requested_at FROM erasure_requests WHERE requested_at >= $1 "
               "GROUP BY 1 ORDER BY 2")
_STAFF_SQL = """
    SELECT id AS user_id, role, status, CASE WHEN NOT is_on_call THEN 'off' WHEN is_backup THEN 'backup' ELSE 'primary' END AS duty
    FROM users WHERE role IN ('clinician', 'admin') AND deleted_at IS NULL ORDER BY created_at, id
"""
_CARE_TEAMS_SQL = ("SELECT clinician_id, patient_id AS user_id FROM clinician_patient_assignments "
                   "ORDER BY assigned_at, clinician_id, patient_id")
_ALERTS_SQL = """
    SELECT alert_id, user_id, max_level AS level, status, opened_at, last_event_at, acknowledged_at, resolved_at FROM crisis_alerts
    WHERE status = 'open' OR greatest(opened_at, last_event_at, acknowledged_at, resolved_at) >= $1 ORDER BY opened_at
"""
_EVENTS_SQL = """
    SELECT e.event_id, e.aggregate_id AS user_id, e.source_service AS service, e.event_type AS type, e.created_at,
           EXISTS (SELECT 1 FROM crisis_alerts a WHERE a.user_id = e.aggregate_id
                   AND a.correlation_ids @> ARRAY[(e.event_payload->'metadata'->>'correlation_id')::uuid]) AS paged
    FROM event_outbox e WHERE e.event_type = ANY($2::text[]) AND e.created_at >= $1 ORDER BY e.created_at
"""
# 'handled': somebody acknowledged or resolved it since the list was written.
_ALERTS_NOW_SQL = """
    SELECT alert_id, max_level AS level, CASE WHEN status <> 'open' AND greatest(acknowledged_at, resolved_at) >= $2
                                              THEN 'handled' ELSE status END AS status
    FROM crisis_alerts WHERE alert_id = ANY($1::uuid[])
"""
# What was decided since a list was written, in the database that was restored after it.
_DUTIES_SQL = "SELECT DISTINCT subject_user_id AS user_id FROM audit_events WHERE occurred_at >= $1 AND event_type = 'admin_oncall_changed'"
# An assignment that was ended has no row any more; the audit trail names it (WS-14.F7).
_CHANGED_PAIRS_SQL = """
    SELECT clinician_id::text AS clinician_id, patient_id AS user_id FROM clinician_patient_assignments WHERE assigned_at >= $1
    UNION SELECT resource_id, subject_user_id FROM audit_events
    WHERE occurred_at >= $1 AND event_type = 'admin_assignment_changed' AND action = 'DELETE /api/v1/admin/assignments'
"""
# A recovery ends on a timeline of its own, and the statistics begin anew with it.
_RESTORED_SQL = """
    SELECT timeline_id > 1 AND (SELECT stats_reset FROM pg_stat_archiver) >= $1 FROM pg_control_checkpoint()
"""
# For each user the newest request, with the services that have not reported.
_REQUESTS_SQL = """
    SELECT DISTINCT ON (r.user_id) r.user_id, r.id, CASE WHEN r.status = 'complete' THEN '{}'::text[] ELSE ARRAY(
        SELECT unnest(r.expected_services) EXCEPT
        SELECT c.service_name FROM erasure_service_completions c WHERE c.request_id = r.id ORDER BY 1) END AS waiting
    FROM erasure_requests r WHERE r.status = 'fanout' OR r.user_id = ANY($1::uuid[]) ORDER BY r.user_id, r.requested_at DESC
"""


# --- The list ---


def load_list(source: str) -> dict[str, Any]:
    """The list of a file, or of stdin for ``-``.

    Raises:
        ResetCliError: It cannot be read, or it is no complete list. The message quotes nothing of it.
    """
    try:
        listed = json.loads(sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8"))
        if listed["kind"] != KIND or listed["format"] != FORMAT:
            raise ValueError
        for name in ("since", "written_at"):
            if datetime.fromisoformat(listed[name]).tzinfo is None:
                raise ValueError
        for name, ids in _LISTS.items():
            for row in listed[name]:
                for field in ids:
                    row[field] = str(UUID(row[field]))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise ResetCliError(EXIT_USAGE, f"the list cannot be read, or it is not a complete one of scripts.restore_list "
                                        f"({type(e).__name__}); nothing was changed") from None
    return listed


def _plain(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{name: value.isoformat() if isinstance(value, datetime) else str(value) if isinstance(value, UUID) else value
             for name, value in row.items()} for row in rows]


async def write_list(conn: Any, since: datetime) -> dict[str, Any]:
    """What changed since a moment, read in the caller's transaction."""
    start = since - MARGIN
    erased = _plain(await conn.fetch(_ERASED_SQL, start))
    gone = {row["user_id"] for row in erased}
    unnamed, changed, consents = 0, {}, []
    for row in _plain(await conn.fetch(_CREDENTIALS_SQL, start)):
        if row["user_id"] is None:
            unnamed = row["changes"]
        else:
            changed[row["user_id"]] = row["changed_at"]
    for user_id in [row["id"] for row in await conn.fetch(_USERS_SQL)]:
        await conn.execute(_ACT_AS_SQL, str(user_id))
        factor = await conn.fetchval(_FACTOR_SQL, user_id)
        if factor is not None and factor >= start:
            changed[str(user_id)] = max(changed.get(str(user_id), ""), factor.isoformat())
        consents += [row for row in await conn.fetch(_CONSENTS_SQL, user_id) if row["changed_at"] >= start]
    return {
        "kind": KIND, "format": FORMAT, "since": since.isoformat(),
        "written_at": (await conn.fetchval("SELECT now()")).isoformat(),
        "erased": erased,
        "credentials": [{"user_id": user_id, "changed_at": at} for user_id, at in changed.items() if user_id not in gone],
        "credentials_without_an_account": unnamed,
        "staff": _plain(await conn.fetch(_STAFF_SQL)), "care_teams": _plain(await conn.fetch(_CARE_TEAMS_SQL)),
        "consents": _plain(consents), "alerts": _plain(await conn.fetch(_ALERTS_SQL, start)),
        "events": _plain(await conn.fetch(_EVENTS_SQL, start, sorted(CRISIS_PAGE_EVENT_TYPES))),
    }


def _by(rows: Iterable[Mapping[str, Any]], *names: str) -> dict[tuple[str, ...], dict[str, Any]]:
    return {tuple(row[name] for name in names): dict(row) for row in rows}


def _last_change(alert: Mapping[str, Any]) -> datetime:
    return max(datetime.fromisoformat(alert[name]) for name in ("opened_at", "last_event_at", "acknowledged_at", "resolved_at")
               if alert[name])


def merge(old: Mapping[str, Any], new: Mapping[str, Any], *, duties: Collection[str],
          pairs: Collection[tuple[str, str]]) -> dict[str, Any]:
    """One list out of ``old``, from before a restore, and ``new``, from the database that this restore made.

    What either one knows is kept. Where both know something, ``new`` counts when it was decided after ``old`` was written, and
    ``old`` otherwise: the restore had put it back. ``duties`` are the people whose on-call duty, and ``pairs`` the assignments of a
    patient to a clinician, that were made or ended since ``old`` was written.
    """
    written = datetime.fromisoformat(old["written_at"])
    erased = _by(old["erased"], "user_id") | _by(new["erased"], "user_id")
    gone = {user_id for user_id, in erased}

    def kept(rows: dict[tuple[str, ...], dict[str, Any]]) -> list[dict[str, Any]]:
        return [row for ids, row in rows.items() if not gone & set(ids)]

    staff = _by(new["staff"], "user_id") | _by(old["staff"], "user_id")
    staff |= {ids: row for ids, row in _by(new["staff"], "user_id").items() if ids[0] in duties}
    teams = {ids: row for ids, row in _by(old["care_teams"], "clinician_id", "user_id").items() if ids not in pairs}
    teams |= {ids: row for ids, row in _by(new["care_teams"], "clinician_id", "user_id").items() if ids in pairs}
    consents = _by(new["consents"], "user_id", "consent_type") | _by(old["consents"], "user_id", "consent_type")
    consents |= {ids: row for ids, row in _by(new["consents"], "user_id", "consent_type").items()
                 if datetime.fromisoformat(row["changed_at"]) >= written}
    before = _by(old["alerts"], "alert_id")
    alerts = _by(new["alerts"], "alert_id") | before
    for ids, alert in _by(new["alerts"], "alert_id").items():
        if ids in before and _last_change(alert) >= written:
            alerts[ids] = alert | {"level": max(alert["level"], before[ids]["level"], key=_rank)}
    paged = {event["event_id"] for one in (old, new) for event in one["events"] if event["paged"]}
    events = _by(old["events"], "event_id") | _by(new["events"], "event_id")
    return {
        **new, "since": min(old["since"], new["since"], key=datetime.fromisoformat), "erased": list(erased.values()),
        "credentials": kept(_by(old["credentials"], "user_id") | _by(new["credentials"], "user_id")),
        "credentials_without_an_account": old["credentials_without_an_account"] + new["credentials_without_an_account"],
        "staff": kept(staff), "care_teams": kept(teams), "consents": kept(consents), "alerts": list(alerts.values()),
        "events": [event | {"paged": event["event_id"] in paged} for event in events.values()],
    }


async def _joined(conn: Any, old: Mapping[str, Any], new: Mapping[str, Any]) -> dict[str, Any]:
    written = datetime.fromisoformat(old["written_at"])
    return merge(old, new, duties={str(row["user_id"]) for row in await conn.fetch(_DUTIES_SQL, written)},
                 pairs={(str(row["clinician_id"]), str(row["user_id"])) for row in await conn.fetch(_CHANGED_PAIRS_SQL, written)})


# --- The comparison ---


@dataclass(frozen=True)
class State:
    """The restored database, as far as the list needs it. Ids are text."""

    live: Collection[str]  # the accounts of the list that exist and are not erased
    requests: Mapping[str, tuple[str, Sequence[str]]]  # user: the newest erasure request, and who has not confirmed it
    closed: Collection[str]  # whose credentials were ended since the list was written
    staff: Sequence[Mapping[str, str]]
    care_teams: Collection[tuple[str, str]]
    consents: Mapping[tuple[str, str], bool]  # user and type: whether it is given
    alerts: Mapping[str, tuple[str, str]]  # alert: status ('handled': closed since the list was written) and level
    events: Collection[str]


@dataclass(frozen=True)
class Finding:
    """One difference. ``todo``: a command or a route of the runbook corrects it."""

    todo: bool
    check: str
    facts: Mapping[str, str]

    def line(self) -> str:
        """The line on stdout."""
        return " ".join([f"todo={'yes' if self.todo else 'no'}", f"check={self.check}",
                         *(f"{name}={value}" for name, value in self.facts.items())])


def _erasures(listed: Mapping[str, Any], state: State) -> Iterable[Finding]:
    erased = [row["user_id"] for row in listed["erased"]]
    for user_id in erased:
        if user_id in state.live:
            yield Finding(True, "erasure", {"user_id": user_id, "state": "live"})
    # Also one that the restored moment caught half way: the other services may have their data of the person back.
    for user_id, (request_id, waiting) in state.requests.items():
        if waiting and user_id not in state.live:
            yield Finding(True, "erasure", {"user_id": user_id, "state": "waiting", "request_id": request_id,
                                            "services": ",".join(waiting)})


def _credentials(listed: Mapping[str, Any], state: State) -> Iterable[Finding]:
    done = {*state.closed, *(row["user_id"] for row in listed["erased"])}
    for row in listed["credentials"]:
        if row["user_id"] in state.live and row["user_id"] not in done:
            yield Finding(True, "credentials", {"user_id": row["user_id"], "state": "open"})


def _staff(listed: Mapping[str, Any], state: State) -> Iterable[Finding]:
    now = {one["user_id"]: one for one in state.staff}
    known = {one["user_id"] for one in listed["staff"]}
    for one in listed["staff"]:
        user_id, there = one["user_id"], now.get(one["user_id"])
        if there is None:
            yield Finding(False, "roster", {"user_id": user_id, "state": "account_missing", "role": one["role"],
                                            "wants": one["duty"]})
            continue
        if there["duty"] != one["duty"]:
            yield Finding(True, "roster", {"user_id": user_id, "state": "differs", "has": there["duty"], "wants": one["duty"]})
        if there["status"] != one["status"]:
            again = there["status"] == "active"
            yield Finding(again, "account", {"user_id": user_id, "state": f"{there['status']}_again", "wants": one["status"]})
    for user_id, one in now.items():
        if user_id not in known and one["duty"] != "off":
            yield Finding(False, "roster", {"user_id": user_id, "state": "not_in_the_list", "has": one["duty"]})
    if any(one["duty"] != "off" for one in listed["staff"]):
        yield from _nobody_on_call(state)


def _nobody_on_call(state: State) -> Iterable[Finding]:
    if not any(one["duty"] == "primary" and one["status"] == "active" for one in state.staff):
        yield Finding(True, "roster", {"state": "no_primary_on_call"})


def _care_teams(listed: Mapping[str, Any], state: State) -> Iterable[Finding]:
    wanted = [(row["clinician_id"], row["user_id"]) for row in listed["care_teams"]]
    for clinician_id, user_id in wanted:
        if (clinician_id, user_id) not in state.care_teams:
            both = clinician_id in state.live and user_id in state.live
            yield Finding(both, "care_team", {"clinician_id": clinician_id, "user_id": user_id,
                                              "state": "missing" if both else "account_missing"})
    for clinician_id, user_id in sorted(set(state.care_teams) - set(wanted)):
        yield Finding(False, "care_team", {"clinician_id": clinician_id, "user_id": user_id, "state": "not_in_the_list"})


def _rank(level: str) -> int:
    return level_rank(CrisisLevel(level))


def _crises(listed: Mapping[str, Any], state: State) -> Iterable[Finding]:
    for alert in listed["alerts"]:
        was, level = alert["status"], alert["level"]
        there, has_level = state.alerts.get(alert["alert_id"], (None, level))
        lower = _rank(has_level) < _rank(level)
        if there is None:
            now = "lost"
        elif there == "open" and was != "open":
            now = "open_again"
        elif there in ("acknowledged", "resolved") and was == "open":  # a rise had opened it again: nothing pages it now
            now = "closed_again"
        elif lower:
            now = "lower_again"
        else:
            continue
        yield Finding(False, "crisis", {"alert_id": alert["alert_id"], "user_id": alert["user_id"], "level": level, "state": now,
                                        "was": was, **({"has_level": has_level} if lower else {})})
    for event in listed["events"]:
        if not event["paged"] and event["event_id"] not in state.events:
            yield Finding(False, "crisis", {"event_id": event["event_id"], "user_id": event["user_id"], "state": "lost",
                                            "was": "not_paged"})


def _consents(listed: Mapping[str, Any], state: State) -> Iterable[Finding]:
    """No command and no route records a decision for somebody else, so a person has to know."""
    erased = {row["user_id"] for row in listed["erased"]}
    for row in listed["consents"]:
        user_id, kind, wants = row["user_id"], row["consent_type"], row["granted"]
        if user_id in state.live and user_id not in erased and state.consents.get((user_id, kind), False) != wants:
            yield Finding(False, "consent", {"user_id": user_id, "consent_type": kind, "state": "missing" if wants else "granted_again",
                                             "wants": "granted" if wants else "withdrawn"})


def _z(moment: str | datetime) -> str:
    """A time as ``solace-restore``, ``--since`` and ``--target-time`` take it."""
    return (datetime.fromisoformat(moment) if isinstance(moment, str) else moment).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def begins_too_late(listed: Mapping[str, Any], target_time: datetime | None) -> list[Finding]:
    """The finding when the database was restored to a time before the list begins."""
    if target_time is None or target_time >= datetime.fromisoformat(listed["since"]):
        return []
    return [Finding(True, "list", {"state": "begins_too_late", "since": _z(listed["since"]), "target_time": _z(target_time)})]


def unfinished(state: State) -> list[Finding]:
    """What the restored database shows without a list."""
    return [*_erasures(_NO_LIST, state), *_nobody_on_call(state)]


def compare(listed: Mapping[str, Any], state: State) -> list[Finding]:
    """What the restored database still has to be corrected in, in the order of the runbook."""
    return [finding for part in (_erasures, _credentials, _staff, _care_teams, _consents, _crises) for finding in part(listed, state)]


async def read_state(conn: Any, listed: Mapping[str, Any]) -> State:
    """The restored database, read in the caller's transaction."""
    named = {row[field] for name in ("erased", "credentials", "staff", "care_teams", "consents") for row in listed[name]
             for field in _LISTS[name]}
    accounts, written_at = [UUID(one) for one in named], datetime.fromisoformat(listed["written_at"])
    erased = [UUID(row["user_id"]) for row in listed["erased"]]
    alerts = [UUID(row["alert_id"]) for row in listed["alerts"]]
    events = [UUID(row["event_id"]) for row in listed["events"]]
    consents = {}
    for user_id in {row["user_id"] for row in listed["consents"]}:
        await conn.execute(_ACT_AS_SQL, user_id)
        consents |= {(user_id, row["consent_type"]): row["granted"] for row in await conn.fetch(_CONSENTS_SQL, UUID(user_id))}
    return State(
        live={str(row["id"]) for row in await conn.fetch(
            "SELECT id FROM users WHERE id = ANY($1::uuid[]) AND deleted_at IS NULL", accounts)},
        requests={str(row["user_id"]): (str(row["id"]), row["waiting"]) for row in await conn.fetch(_REQUESTS_SQL, erased)},
        closed={str(row["user_id"]) for row in await conn.fetch(_CLOSED_SQL, written_at, [RESTORED, _COMPROMISED])},
        staff=_plain(await conn.fetch(_STAFF_SQL)),
        care_teams={(str(row["clinician_id"]), str(row["user_id"])) for row in await conn.fetch(_CARE_TEAMS_SQL)},
        consents=consents,
        alerts={str(row["alert_id"]): (row["status"], row["level"]) for row in await conn.fetch(
            _ALERTS_NOW_SQL, alerts, written_at)},
        events={str(row["event_id"]) for row in await conn.fetch(
            "SELECT event_id FROM event_outbox WHERE event_id = ANY($1::uuid[])", events)})


# --- The command ---


class _ListParser(_Parser):
    hints: ClassVar[dict[str, str]] = {
        **dict.fromkeys(("--since", "--target-time"), "must be a UTC time of the past, as in 2026-12-25T09:30:00Z"),
        **dict.fromkeys(("--compare", "--also"), "must be a file, or - for stdin"),
        **dict.fromkeys(("--first", "--no-list"), "takes no value")}


def _time(value: str) -> datetime:
    if not _TIME.fullmatch(value):
        raise ValueError
    moment = datetime.fromisoformat(value)
    if moment > datetime.now(UTC):
        raise ValueError
    return moment


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = _ListParser(prog="restore_list", allow_abbrev=False,
                         description="Write down what a restore would lose or bring back, or compare with it afterwards.")
    parser.add_argument("--since", type=_time, metavar="TIME", help="the target time of the restore; the list goes to stdout")
    parser.add_argument("--compare", metavar="FILE", help="the list, or - for stdin; says what is left to do")
    parser.add_argument("--also", metavar="FILE", help="with --since: the list from before an earlier restore, or - for stdin")
    parser.add_argument("--first", action="store_true", help="with --since: there was no list before the earlier restore")
    parser.add_argument("--target-time", type=_time, metavar="TIME", help="with --compare: the time that was restored; see that recovered_to of the restore is close to it")
    parser.add_argument("--no-list", action="store_true", help="there is no list; says which erasures are not confirmed")
    return parser


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    if sum((args.since is not None, args.compare is not None, args.no_list)) != 1:
        raise ResetCliError(EXIT_USAGE, "give one of --since, --compare and --no-list")
    if (args.also is not None or args.first) and args.since is None or args.also is not None and args.first:
        raise ResetCliError(EXIT_USAGE, "give --since with either --also or --first")
    if args.target_time is not None and args.compare is None:
        raise ResetCliError(EXIT_USAGE, "--target-time needs --compare")
    return args


async def _read(work: Any) -> Any:
    """``work(conn)`` in one read-only transaction on the service's pool."""
    ProductionGuards.assert_startup(ServiceConfig().env, service_name=SERVICE_NAME, required_vars=("POSTGRES_PASSWORD",))
    try:
        pool = await ConnectionPoolManager.get_pool("default")
        async with pool.acquire() as conn, conn.transaction(isolation="repeatable_read", readonly=True):
            return await work(conn)
    finally:
        await ConnectionPoolManager.close_all_pools()


def _count(listed: Mapping[str, Any]) -> str:
    parts = [f"{len(listed[name])} {name.replace('_', ' ')}" for name in _LISTS]
    unnamed = listed["credentials_without_an_account"]
    if unnamed:
        parts.append(f"and {unnamed} changes of a password or a factor for which the audit trail names no account: look for the "
                     "people who asked for help then")
    return ", ".join(parts)


async def _write(conn: Any, args: argparse.Namespace, old: Mapping[str, Any] | None) -> dict[str, Any]:
    if old is None and not args.first and await conn.fetchval(_RESTORED_SQL, args.since):
        raise ResetCliError(EXIT_USAGE, "this database was restored after that time, and what that restore lost is only in the list "
                                        "that was written before it: add it with --also, or say --first when there was none")
    listed = await write_list(conn, args.since)
    return listed if old is None else await _joined(conn, old, listed)


def _run(args: argparse.Namespace) -> tuple[int, str, str]:
    """Exit code, stdout and the message."""
    if args.since is not None:
        old = None if args.also is None else load_list(args.also)
        listed = asyncio.run(_read(lambda conn: _write(conn, args, old)))
        return EXIT_OK, json.dumps(listed, indent=1), f"written: {_count(listed)}"
    listed = _NO_LIST if args.no_list else load_list(args.compare)
    state = asyncio.run(_read(lambda conn: read_state(conn, listed)))
    if args.no_list:
        findings, which = unfinished(state), "without a list: only the erasures and whether somebody is on call"
    else:
        findings = [*begins_too_late(listed, args.target_time), *compare(listed, state)]
        which = f"the list has what changed since {_z(listed['since'])}, and was written at {_z(listed['written_at'])}"
        if args.target_time is not None:
            which += f"; look yourself that recovered_to of the restore is close to {_z(args.target_time)}"
    left = sum(finding.todo for finding in findings)
    return (EXIT_LEFT_TO_DO if left else EXIT_OK), "\n".join(finding.line() for finding in findings), \
        f"{left} left to do, {len(findings) - left} to know; {which}"


def main(argv: Sequence[str] | None = None, *, configure_logging: bool = False) -> int:
    """Run the command and return its exit code (``--help`` exits instead)."""
    stdout, text = sys.stdout, ""
    try:
        args = _parse(argv)
        with contextlib.redirect_stdout(sys.stderr):  # nothing a library prints may join the list
            if configure_logging:
                _configure_stderr_logging()
            code, text, message = _run(args)
    except ResetCliError as exc:
        code, message = exc.exit_code, str(exc)
    except _SAFE_ERRORS as exc:
        code, message = EXIT_ERROR, " ".join(str(exc).split())
    except (KeyboardInterrupt, asyncio.CancelledError):
        code, message = EXIT_ERROR, "interrupted; there is no list"
    except Exception as exc:  # the text can quote a row or a connection string: class name only
        code, message = EXIT_ERROR, f"failed ({type(exc).__name__})"
    if text:
        print(text, file=stdout, flush=True)
    print(f"restore_list: {message}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main(configure_logging=True))
