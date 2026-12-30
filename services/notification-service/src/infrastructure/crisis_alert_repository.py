"""
Solace-AI Notification Service - Crisis episodes, one-time acknowledgement links and risk windows (MVP-082, MVP-156).

notification-service is the system of record of a crisis episode (IF-09, slot 015). The pager decides inside
``transaction()``; acknowledgements and the sweeps change single rows outside it. The tables are not under row level
security (IF-03): consumers, sweeps and anonymous link clicks have no user context.
"""
from __future__ import annotations

import asyncio
import secrets
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, fields, replace
from datetime import datetime, timedelta
from typing import Any, Protocol
from uuid import UUID

from solace_clinical.fusion import level_rank
from solace_common.enums import CrisisLevel
from solace_events.postgres_stores import bounded_connection, bounded_transaction

from ..domain.episodes import (
    MAX_REMEMBERED_TURNS,
    AckOutcome,
    AckResult,
    CrisisEpisode,
    RiskWindow,
    has_unacknowledged_crisis,
    hash_ack_token,
)
from .delivery_repository import require_recipient_hash

_EPISODE_LEVELS = frozenset({"HIGH", "CRITICAL"})
_EPISODE_STATUSES = frozenset({"open", "acknowledged", "resolved"})
_LEVELS = [level.value for level in sorted(CrisisLevel, key=level_rank)]
# Anybody can call the link routes, and the pager uses the same pool. So all links together hold this many connections at
# most, and a lookup that gets no turn in this time answers "try again" (WS-13.F11).
LINK_CONNECTIONS = 2
LINK_WAIT_SECONDS = 5.0


def _require_storable(episode: CrisisEpisode) -> None:
    """The CHECK constraints of slot 015, so that development fails on the same input as Postgres."""
    if episode.max_level not in _EPISODE_LEVELS or episode.status not in _EPISODE_STATUSES:
        raise ValueError("a crisis episode is HIGH or CRITICAL, and open, acknowledged or resolved")


def _closed(episode: CrisisEpisode) -> AckResult | None:
    """The answer when there is nothing left to acknowledge. Status decides: a rise reopens and keeps the history."""
    if episode.status == "resolved":
        return AckResult(AckOutcome.ALREADY_RESOLVED, episode.alert_id, episode.resolved_at)
    if episode.status == "acknowledged":
        return AckResult(AckOutcome.ALREADY_ACKNOWLEDGED, episode.alert_id, episode.acknowledged_at)
    return None


@dataclass(frozen=True, kw_only=True)
class Refused(AckResult):
    """A refused request by id: whose alert it is and what the caller has to look at, as read under the lock.

    ``EXPIRED``: another level was shown. ``NEWER_CRISIS``: a crisis that nobody acknowledged. ``OWN_ALERT``: the caller
    is the patient.
    """

    user_id: UUID
    max_level: str
    status: str
    last_event_at: datetime


def _refused(episode: CrisisEpisode, outcome: AckOutcome = AckOutcome.EXPIRED) -> Refused:
    return Refused(outcome=outcome, alert_id=episode.alert_id, user_id=episode.user_id, max_level=episode.max_level,
                   status=episode.status, last_event_at=episode.last_event_at)


def _by_nobody(episode: CrisisEpisode) -> bool:
    """Acknowledged by link, which does not say by whom, or by an admin, who gets no record opened: a clinician who signs in
    can still be recorded (WS-13.F7, WS-13.F9)."""
    return episode.status == "acknowledged" and episode.acknowledged_by is None


def _risen(episode: CrisisEpisode, shown_level: str | None) -> bool:
    """Whether the confirmed level is not the current one. Levels only rise, so any other one counts as risen past."""
    return shown_level is not None and level_rank(episode.max_level) != level_rank(shown_level)


def _not_resolvable(episode: CrisisEpisode, *, caller_id: UUID, shown_level: str | None,
                    crisis_at: datetime | None) -> AckResult | None:
    """Why ``caller_id`` cannot resolve ``episode`` now, or None. Both stores ask this under the lock."""
    if caller_id == episode.user_id:
        return _refused(episode, AckOutcome.OWN_ALERT)
    if episode.status == "resolved":
        return AckResult(AckOutcome.ALREADY_RESOLVED, episode.alert_id, episode.resolved_at)
    if _risen(episode, shown_level):
        return _refused(episode)
    # A client can keep milliseconds only. Any other time means that a further crisis came, or was never seen.
    seen = (episode.status == "acknowledged" and crisis_at is not None
            and abs(episode.last_event_at - crisis_at) < timedelta(milliseconds=1))
    return _refused(episode, AckOutcome.NEWER_CRISIS) if has_unacknowledged_crisis(episode) and not seen else None


class CrisisAlertRepository(Protocol):
    """Episodes, links and risk windows. Both implementations keep ``tests/notification_repo_contract.py``.

    ``find_by_correlation`` and ``latest_for_user`` hold the row until the transaction ends, so an acknowledgement
    waits for the decision instead of being overwritten. Do not call the methods without ``tx`` inside it, except
    ``get`` and the listings: the others would wait for the transaction that is waiting for them.
    """

    def transaction(self) -> AbstractAsyncContextManager[Any]:
        """One decision. It is stored when the block ends and dropped when the block raises."""
        ...

    async def lock_user(self, tx: Any, user_id: UUID) -> None:
        """Serialize the decisions about one user; call it first."""
        ...

    async def find_by_correlation(self, tx: Any, user_id: UUID, correlation_id: UUID) -> CrisisEpisode | None:
        """The latest episode of this user that already holds this turn, in any status."""
        ...

    async def latest_for_user(self, tx: Any, user_id: UUID) -> CrisisEpisode | None:
        """The episode of this user with the latest event, in any status."""
        ...

    async def insert(self, tx: Any, episode: CrisisEpisode) -> None: ...

    async def save(self, tx: Any, episode: CrisisEpisode) -> None:
        """Store a decision: level, pages requested, turns, sources, categories and the time of the last event.

        Only a decision that requests another page may also reopen an acknowledged episode and set ``repage_count``. It
        restarts the re-page clock at ``last_event_at``, as ``claim_repage`` does, so the new page gets its full time.
        Everything else belongs to other writers and is left as stored: an acknowledgement, a completed page, a
        resolution and ``first_detected_at``. Raises ``LookupError`` when the episode does not exist.
        """
        ...

    async def get(self, alert_id: UUID) -> CrisisEpisode | None: ...

    async def mark_page_complete(self, alert_id: UUID, *, page_seq: int, paged_at: datetime) -> None:
        """Page ``page_seq`` reached a clinician. A late report of an earlier page changes nothing."""
        ...

    async def issue_ack_token(self, alert_id: UUID, *, recipient_hash: str, now: datetime, ttl_seconds: int) -> str:
        """Return a new one-time token for one recipient. Only its hash is stored, so it cannot be shown again."""
        ...

    async def purge_ack_tokens(self, *, ended_before: datetime, limit: int) -> int:
        """Delete at most ``limit`` links that were used or expired by then; return how many. A valid link stays."""
        ...

    async def peek_ack_token(self, raw: str, *, now: datetime) -> CrisisEpisode | None:
        """The episode of a link that still means something, else ``None``. Never writes (mail scanners follow links)."""
        ...

    async def acknowledge_with_token(self, raw: str, *, now: datetime, shown_level: str | None = None) -> AckResult:
        """Acknowledge by link; who clicked is unknown, so ``acknowledged_by`` is empty.

        A link that was already used answers ``EXPIRED`` when a rise has reopened its episode: it was sent for the
        lower level and must not silence the new page. ``shown_level`` is the level the clinician saw when confirming:
        an open episode above it answers ``EXPIRED`` too, but the link is not used up and can be confirmed again.
        """
        ...

    async def acknowledge(self, alert_id: UUID, *, clinician_id: UUID | None, now: datetime,
                          shown_level: str | None = None, caller_id: UUID | None = None) -> AckResult:
        """Acknowledge by id. An open episode at another level than ``shown_level`` answers ``Refused``.

        ``caller_id`` is who asks, also an admin, who has no ``clinician_id``. The patient of the episode is refused
        with ``OWN_ALERT``, whatever its status.

        ``clinician_id`` opens the record of the patient (D-21), so only a clinician has one. It is None for an admin: the
        episode is acknowledged by nobody, as by link, and one that is acknowledged already stays as it is. After a rise
        that clears the earlier name: any clinician can then be recorded, the earlier one too.

        An episode that nobody has claimed yet is refused at another level too. At the right one ``clinician_id`` is added
        to it and the answer is ``ACKNOWLEDGED`` with the time of the first acknowledgement, which stays. An update that
        was sent before is owed again, to this clinician; nothing else changes.
        """
        ...

    async def resolve(self, alert_id: UUID, *, clinician_id: UUID, now: datetime, shown_level: str | None = None,
                      crisis_at: datetime | None = None) -> AckResult:
        """Resolve by id: every page and update about the episode ends. ``Refused`` changes nothing.

        It is refused to the patient (``OWN_ALERT``), at another level than ``shown_level`` (``EXPIRED``), and while a
        rise or another crisis is not acknowledged (``NEWER_CRISIS``). An open episode is then acknowledged first. An
        acknowledged one, whose first acknowledgement stays, is resolved with the time of its latest crisis as
        ``crisis_at``.
        """
        ...

    async def list_episodes(self, *, statuses: Sequence[str], limit: int = 100) -> list[CrisisEpisode]:
        """Newest first, for display. Use ``pending_pages`` for the retry sweep: this list hides the oldest episodes."""
        ...

    async def pending_pages(self, *, limit: int = 100) -> list[CrisisEpisode]:
        """Open and acknowledged episodes with a page that reached no clinician yet, the longest waiting first."""
        ...

    async def owed_updates(self, *, window_seconds: int, limit: int = 100) -> list[CrisisEpisode]:
        """Acknowledged episodes with a detection after the acknowledgement that no update covers, longest waiting first.

        An update covers the detections up to ``window_seconds`` after it was sent. One from before the acknowledgement
        covers nothing: it went to who had the alert then.
        """
        ...

    async def due_for_repage(self, *, now: datetime, after_seconds: int, max_repages: int) -> list[CrisisEpisode]:
        """Open episodes nobody acknowledged within ``after_seconds`` of the last page, while re-pages are left.

        The last page is the latest one that was requested or completed; before that, the opening counts.
        """
        ...

    async def claim_repage(self, alert_id: UUID, *, expected_repage_count: int, now: datetime) -> CrisisEpisode | None:
        """Request one re-page. ``None`` when the episode is no longer open or another sweep was first."""
        ...

    async def mark_update_sent(self, alert_id: UUID, *, now: datetime, acknowledged_at: datetime | None,
                               acknowledged_by: UUID | None) -> bool:
        """Record an update that was addressed by the acknowledgement ``acknowledged_at`` and ``acknowledged_by``.

        False, and nothing changes, when another one came while the mail was on its way: the update stays owed to the
        new name. Its time would cover the new acknowledgement, although the mail went to who had the alert before.
        """
        ...

    async def count_open(self) -> int: ...

    async def record_risk(self, *, user_id: UUID, level: str, categories: Sequence[str], now: datetime,
                          correlation_id: UUID | None = None) -> RiskWindow:
        """Add one assessment to the user's window, or start a new one after it was sent.

        A turn (``correlation_id``) counts once per user: its next event adds only a higher level and its categories. When
        the summary with the turn is already sent, an event that adds nothing changes nothing, and one that adds something
        opens a new window, which holds all that the last one said. Without an id every call counts. Only the last
        ``MAX_REMEMBERED_TURNS`` turns are known.
        """
        ...

    async def due_risk_windows(self, *, now: datetime, window_seconds: int, limit: int = 50) -> list[RiskWindow]:
        """The windows that are over and were not sent, the oldest first.

        A window with the status ``failed`` is one of them: versions before WS-13.F7 gave it up after ten attempts.
        """
        ...

    async def has_risk_window(self, user_id: UUID, *, started_at: datetime) -> bool:
        """False when the window that started then was deleted, or replaced by a later one."""
        ...

    async def mark_risk_sent(self, user_id: UUID, *, now: datetime, assessment_count: int | None = None,
                             max_level: str | None = None, categories: Sequence[str] | None = None) -> None:
        """Close the window. Pass what was reported: when it has changed meanwhile, the window stays pending."""
        ...

    async def mark_risk_failed_attempt(self, user_id: UUID) -> RiskWindow:
        """Count one failed attempt; the window stays owed. ``LookupError`` without a window."""
        ...

    async def delete_risk_window(self, user_id: UUID) -> int:
        """Delete the user's window (D-24); return how many there were."""
        ...

    async def pseudonymize_user(self, user_id: UUID, *, pseudonym: UUID, now: datetime) -> int:
        """Replace the user of all their episodes by ``pseudonym`` (D-24); return how many episodes changed.

        It waits for a decision about the user that is in hand, and changes nothing else of an episode. The links of
        these episodes go when they have expired, or when they are unused and the episode is no longer open. An open
        episode keeps its valid ones: a clinician was just paged with them.
        """
        ...


_EPISODE_COLUMNS = [f.name for f in fields(CrisisEpisode)]
_SELECT_EPISODE = f"SELECT {', '.join(_EPISODE_COLUMNS)} FROM crisis_alerts"  # noqa: S608 - names of the dataclass
_INSERT_EPISODE = (f"INSERT INTO crisis_alerts ({', '.join(_EPISODE_COLUMNS)}) "  # noqa: S608 - as above
                   f"VALUES ({', '.join(f'${i}' for i in range(1, len(_EPISODE_COLUMNS) + 1))})")
_RETURNING_EPISODE = f" RETURNING {', '.join(_EPISODE_COLUMNS)}"
_WINDOW_COLUMNS = ", ".join(f.name for f in fields(RiskWindow))
_SELECT_WINDOW = f"SELECT {_WINDOW_COLUMNS} FROM risk_alert_windows"  # noqa: S608 - as above
_RETURNING_WINDOW = f" RETURNING {_WINDOW_COLUMNS}"
_LATEST_FOR_UPDATE = " ORDER BY last_event_at DESC, opened_at DESC, alert_id LIMIT 1 FOR UPDATE"


def _episode(row: Any) -> CrisisEpisode | None:
    return None if row is None else CrisisEpisode(**dict(row))


class PostgresCrisisAlertRepository:
    """``crisis_alerts``, ``crisis_alert_ack_tokens`` and ``risk_alert_windows`` as ``solace_app``.

    Every call ends in a bounded time, with ``TimeoutError`` when its connection went silent (WS-13.F7). The next call
    gets another connection. A change that ended so may be stored, as after any lost answer.
    """

    def __init__(self, pool: Any) -> None:
        self._pool = pool
        self._link_turns = asyncio.Semaphore(LINK_CONNECTIONS)
        self._next_link = asyncio.Semaphore(1)

    @asynccontextmanager
    async def _link_turn(self) -> AsyncIterator[None]:
        """A turn to look up a link. ``TimeoutError`` when none is free within ``LINK_WAIT_SECONDS``.

        Anybody can ask, with any token. So the lookups queue apart, and only the first of them stands in the queue for a
        turn: an acknowledgement, which comes with a link that was just found, waits for the turns before it and not
        behind a flood. It does not give up either: its caller would take that for a change that may be stored.
        """
        async with AsyncExitStack() as held:
            async with asyncio.timeout(LINK_WAIT_SECONDS), self._next_link:  # for the turn only, not for what is done in it
                await held.enter_async_context(self._link_turns)
            yield

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[Any]:
        async with bounded_transaction(self._pool) as conn:
            yield conn

    async def lock_user(self, tx: Any, user_id: UUID) -> None:
        await tx.execute("SELECT pg_advisory_xact_lock(hashtext('crisis_alerts:' || $1::text))", str(user_id))

    async def find_by_correlation(self, tx: Any, user_id: UUID, correlation_id: UUID) -> CrisisEpisode | None:
        return _episode(await tx.fetchrow(
            _SELECT_EPISODE + " WHERE user_id = $1 AND correlation_ids @> ARRAY[$2]::uuid[]" + _LATEST_FOR_UPDATE,
            user_id, correlation_id))

    async def latest_for_user(self, tx: Any, user_id: UUID) -> CrisisEpisode | None:
        return _episode(await tx.fetchrow(_SELECT_EPISODE + " WHERE user_id = $1" + _LATEST_FOR_UPDATE, user_id))

    async def insert(self, tx: Any, episode: CrisisEpisode) -> None:
        _require_storable(episode)
        await tx.execute(_INSERT_EPISODE, *(getattr(episode, name) for name in _EPISODE_COLUMNS))

    async def save(self, tx: Any, episode: CrisisEpisode) -> None:
        _require_storable(episode)
        saved = await tx.fetchval(
            "UPDATE crisis_alerts SET max_level = $2, correlation_ids = $3, sources = $4, categories = $5, "
            "last_event_at = $6, pages_requested = $7, "
            "status = CASE WHEN $7 > pages_requested AND status = 'acknowledged' AND $8 = 'open' THEN 'open' ELSE status END, "
            "repage_count = CASE WHEN $7 > pages_requested THEN $9 ELSE repage_count END, "
            "last_paged_at = CASE WHEN $7 > pages_requested THEN GREATEST(last_paged_at, $6) ELSE last_paged_at END "
            "WHERE alert_id = $1 RETURNING alert_id",
            episode.alert_id, episode.max_level, episode.correlation_ids, episode.sources, episode.categories,
            episode.last_event_at, episode.pages_requested, episode.status, episode.repage_count)
        if saved is None:
            raise LookupError("the crisis episode to save does not exist")

    async def get(self, alert_id: UUID) -> CrisisEpisode | None:
        async with bounded_connection(self._pool) as conn:
            return _episode(await conn.fetchrow(_SELECT_EPISODE + " WHERE alert_id = $1", alert_id))

    async def mark_page_complete(self, alert_id: UUID, *, page_seq: int, paged_at: datetime) -> None:
        async with bounded_connection(self._pool) as conn:
            await conn.execute("UPDATE crisis_alerts SET page_count = GREATEST(page_count, $2), "
                               "last_paged_at = GREATEST(last_paged_at, $3) WHERE alert_id = $1", alert_id, page_seq, paged_at)

    async def issue_ack_token(self, alert_id: UUID, *, recipient_hash: str, now: datetime, ttl_seconds: int) -> str:
        require_recipient_hash(recipient_hash)
        raw = secrets.token_urlsafe(32)
        async with bounded_connection(self._pool) as conn:
            await conn.execute("INSERT INTO crisis_alert_ack_tokens (token_hash, alert_id, recipient_hash, issued_at, expires_at) "
                               "VALUES ($1, $2, $3, $4, $5)",
                               hash_ack_token(raw), alert_id, recipient_hash, now, now + timedelta(seconds=ttl_seconds))
        return raw

    async def purge_ack_tokens(self, *, ended_before: datetime, limit: int) -> int:
        async with bounded_connection(self._pool) as conn:
            deleted = await conn.execute(
                "DELETE FROM crisis_alert_ack_tokens WHERE token_hash IN (SELECT token_hash FROM crisis_alert_ack_tokens "
                "WHERE LEAST(used_at, expires_at) <= $1 LIMIT $2)", ended_before, limit)  # LEAST leaves out a NULL
        return int(deleted.split()[-1])

    async def peek_ack_token(self, raw: str, *, now: datetime) -> CrisisEpisode | None:
        async with self._link_turn(), bounded_connection(self._pool) as conn:
            return _episode(await conn.fetchrow(
                _SELECT_EPISODE + " JOIN crisis_alert_ack_tokens t USING (alert_id) "
                "WHERE t.token_hash = $1 AND t.expires_at > $2 AND (t.used_at IS NULL OR status <> 'open')",
                hash_ack_token(raw), now))

    async def acknowledge_with_token(self, raw: str, *, now: datetime, shown_level: str | None = None) -> AckResult:
        token_hash = hash_ack_token(raw)
        async with self._link_turns, bounded_transaction(self._pool) as conn:  # see _link_turn
            token = await conn.fetchrow("SELECT alert_id, expires_at FROM crisis_alert_ack_tokens WHERE token_hash = $1",
                                        token_hash)
            if token is None:
                return AckResult(AckOutcome.INVALID)
            if token["expires_at"] <= now:
                return AckResult(AckOutcome.EXPIRED)
            episode = await self._lock_episode(conn, token["alert_id"])
            if episode is None:
                return AckResult(AckOutcome.INVALID)
            if (closed := _closed(episode)) is not None:
                return closed
            if _risen(episode, shown_level):
                return AckResult(AckOutcome.EXPIRED)
            # After the episode lock: of two clicks on one link, the second sees the first.
            unused = await conn.fetchval("UPDATE crisis_alert_ack_tokens SET used_at = $2 "
                                         "WHERE token_hash = $1 AND used_at IS NULL RETURNING true", token_hash, now)
            if not unused:
                return AckResult(AckOutcome.EXPIRED)
            return await self._acknowledge(conn, episode.alert_id, clinician_id=None, token_hash=token_hash, now=now)

    async def acknowledge(self, alert_id: UUID, *, clinician_id: UUID | None, now: datetime,
                          shown_level: str | None = None, caller_id: UUID | None = None) -> AckResult:
        async with bounded_transaction(self._pool) as conn:
            episode = await self._lock_episode(conn, alert_id)
            if episode is None:
                return AckResult(AckOutcome.NOT_FOUND)
            if episode.user_id in (clinician_id, caller_id):
                return _refused(episode, AckOutcome.OWN_ALERT)
            nameless = clinician_id is not None and _by_nobody(episode)
            if not nameless and (closed := _closed(episode)) is not None:
                return closed
            if _risen(episode, shown_level):
                return _refused(episode)
            if nameless:
                await conn.execute("UPDATE crisis_alerts SET acknowledged_by = $2, last_update_sent_at = NULL "
                                   "WHERE alert_id = $1", alert_id, clinician_id)
                return AckResult(AckOutcome.ACKNOWLEDGED, alert_id, episode.acknowledged_at)
            return await self._acknowledge(conn, alert_id, clinician_id=clinician_id, token_hash=None, now=now)

    async def resolve(self, alert_id: UUID, *, clinician_id: UUID, now: datetime, shown_level: str | None = None,
                      crisis_at: datetime | None = None) -> AckResult:
        async with bounded_transaction(self._pool) as conn:
            episode = await self._lock_episode(conn, alert_id)
            if episode is None:
                return AckResult(AckOutcome.NOT_FOUND)
            if (answer := _not_resolvable(episode, caller_id=clinician_id, shown_level=shown_level,
                                          crisis_at=crisis_at)) is not None:
                return answer
            await conn.execute("UPDATE crisis_alerts SET status = 'resolved', resolved_by = $2, resolved_at = $3 "
                               "WHERE alert_id = $1", alert_id, clinician_id, now)
            return AckResult(AckOutcome.RESOLVED, alert_id, now)

    @staticmethod
    async def _lock_episode(conn: Any, alert_id: UUID) -> CrisisEpisode | None:
        return _episode(await conn.fetchrow(_SELECT_EPISODE + " WHERE alert_id = $1 FOR UPDATE", alert_id))

    @staticmethod
    async def _acknowledge(conn: Any, alert_id: UUID, *, clinician_id: UUID | None, token_hash: str | None,
                           now: datetime) -> AckResult:
        await conn.execute("UPDATE crisis_alerts SET status = 'acknowledged', acknowledged_by = $2, acknowledged_at = $3, "
                           "ack_token_hash = $4 WHERE alert_id = $1", alert_id, clinician_id, now, token_hash)
        return AckResult(AckOutcome.ACKNOWLEDGED, alert_id, now)

    async def list_episodes(self, *, statuses: Sequence[str], limit: int = 100) -> list[CrisisEpisode]:
        return await self._episodes(" WHERE status = ANY($1::text[]) ORDER BY opened_at DESC, alert_id LIMIT $2",
                                    list(statuses), limit)

    async def pending_pages(self, *, limit: int = 100) -> list[CrisisEpisode]:
        return await self._episodes(" WHERE status IN ('open', 'acknowledged') AND pages_requested > page_count "
                                    "ORDER BY last_event_at, alert_id LIMIT $1", limit)

    async def owed_updates(self, *, window_seconds: int, limit: int = 100) -> list[CrisisEpisode]:
        return await self._episodes(" WHERE status = 'acknowledged' AND last_event_at > COALESCE(acknowledged_at, '-infinity') "
                                    "AND (last_update_sent_at IS NULL OR last_update_sent_at <= acknowledged_at "
                                    "OR last_event_at > last_update_sent_at + $1::interval) "
                                    "ORDER BY last_event_at, alert_id LIMIT $2", timedelta(seconds=window_seconds), limit)

    async def due_for_repage(self, *, now: datetime, after_seconds: int, max_repages: int) -> list[CrisisEpisode]:
        return await self._episodes(" WHERE status = 'open' AND repage_count < $1 AND COALESCE(last_paged_at, opened_at) <= $2 "
                                    "ORDER BY COALESCE(last_paged_at, opened_at), alert_id",
                                    max_repages, now - timedelta(seconds=after_seconds))

    async def _episodes(self, where: str, *args: Any) -> list[CrisisEpisode]:
        async with bounded_connection(self._pool) as conn:
            return [CrisisEpisode(**dict(row)) for row in await conn.fetch(_SELECT_EPISODE + where, *args)]

    async def claim_repage(self, alert_id: UUID, *, expected_repage_count: int, now: datetime) -> CrisisEpisode | None:
        async with bounded_connection(self._pool) as conn:
            return _episode(await conn.fetchrow(
                "UPDATE crisis_alerts SET repage_count = repage_count + 1, pages_requested = pages_requested + 1, "  # noqa: S608 - dataclass names
                "last_paged_at = $3 WHERE alert_id = $1 AND status = 'open' AND repage_count = $2" + _RETURNING_EPISODE,
                alert_id, expected_repage_count, now))

    async def mark_update_sent(self, alert_id: UUID, *, now: datetime, acknowledged_at: datetime | None,
                               acknowledged_by: UUID | None) -> bool:
        async with bounded_connection(self._pool) as conn:
            return bool(await conn.fetchval(
                "UPDATE crisis_alerts SET last_update_sent_at = $2 WHERE alert_id = $1 "
                "AND acknowledged_at IS NOT DISTINCT FROM $3 AND acknowledged_by IS NOT DISTINCT FROM $4 RETURNING true",
                alert_id, now, acknowledged_at, acknowledged_by))

    async def count_open(self) -> int:
        async with bounded_connection(self._pool) as conn:
            return await conn.fetchval("SELECT count(*) FROM crisis_alerts WHERE status = 'open'")

    async def record_risk(self, *, user_id: UUID, level: str, categories: Sequence[str], now: datetime,
                          correlation_id: UUID | None = None) -> RiskWindow:
        level_rank(level)  # an unknown level raises ValueError here, and would sort as NULL in the statement
        async with bounded_connection(self._pool) as conn:
            row = await conn.fetchrow(
                "INSERT INTO risk_alert_windows AS w (user_id, window_started_at, last_event_at, max_level, assessment_count, "  # noqa: S608 - as above
                "categories, turn_ids) VALUES ($1, $2, $2, $3, 1, $4, $6) ON CONFLICT (user_id) DO UPDATE SET "
                "(window_started_at, last_event_at, max_level, assessment_count, categories, status, attempts, sent_at, turn_ids) = "
                "(SELECT CASE WHEN sent AND NOT told THEN $2 ELSE w.window_started_at END, "
                "CASE WHEN told THEN w.last_event_at ELSE $2 END, "
                "CASE WHEN higher OR (sent AND NOT known) THEN $3 ELSE w.max_level END, "
                "CASE WHEN sent AND NOT told THEN 1 WHEN known THEN w.assessment_count ELSE w.assessment_count + 1 END, "
                "CASE WHEN sent AND NOT known THEN $4 "
                "ELSE ARRAY(SELECT DISTINCT c COLLATE \"C\" FROM unnest(w.categories || $4::text[]) AS c ORDER BY 1) END, "
                "CASE WHEN told THEN w.status ELSE 'pending' END, CASE WHEN sent AND NOT told THEN 0 ELSE w.attempts END, "
                "CASE WHEN told THEN w.sent_at END, "
                "CASE WHEN known THEN w.turn_ids "
                "ELSE (w.turn_ids || $6::uuid[])[greatest(cardinality(w.turn_ids) + cardinality($6::uuid[]) - $7::int, 0) + 1:] END "
                # ``told``: the summary that is already out says all of this.
                "FROM (SELECT *, sent AND known AND NOT higher AND $4::text[] <@ w.categories AS told "
                "FROM (SELECT w.status = 'sent' AS sent, w.turn_ids && $6::uuid[] AS known, "
                "array_position($5::text[], $3::text) > array_position($5::text[], w.max_level::text) AS higher) AS seen) AS seen)"
                + _RETURNING_WINDOW,
                user_id, now, level, sorted(set(categories)), _LEVELS, [correlation_id] if correlation_id else [],
                MAX_REMEMBERED_TURNS)
        return RiskWindow(**dict(row))

    async def due_risk_windows(self, *, now: datetime, window_seconds: int, limit: int = 50) -> list[RiskWindow]:
        async with bounded_connection(self._pool) as conn:
            rows = await conn.fetch(
                _SELECT_WINDOW + " WHERE status <> 'sent' AND window_started_at <= $1 ORDER BY window_started_at, user_id LIMIT $2",
                now - timedelta(seconds=window_seconds), limit)
        return [RiskWindow(**dict(row)) for row in rows]

    async def has_risk_window(self, user_id: UUID, *, started_at: datetime) -> bool:
        async with bounded_connection(self._pool) as conn:
            return await conn.fetchval("SELECT EXISTS (SELECT 1 FROM risk_alert_windows WHERE user_id = $1 "
                                       "AND window_started_at = $2)", user_id, started_at)

    async def mark_risk_sent(self, user_id: UUID, *, now: datetime, assessment_count: int | None = None,
                             max_level: str | None = None, categories: Sequence[str] | None = None) -> None:
        async with bounded_connection(self._pool) as conn:
            await conn.execute("UPDATE risk_alert_windows SET status = 'sent', sent_at = $2 WHERE user_id = $1 "
                               "AND status <> 'sent' AND assessment_count = COALESCE($3, assessment_count) "
                               "AND max_level = COALESCE($4, max_level) AND categories = COALESCE($5::text[], categories)",
                               user_id, now, assessment_count, max_level, None if categories is None else sorted(categories))

    async def mark_risk_failed_attempt(self, user_id: UUID) -> RiskWindow:
        async with bounded_connection(self._pool) as conn:
            row = await conn.fetchrow(
                "UPDATE risk_alert_windows SET attempts = attempts + 1, "  # noqa: S608 - as above
                "status = CASE WHEN status = 'failed' THEN 'pending' ELSE status END "
                "WHERE user_id = $1" + _RETURNING_WINDOW, user_id)
        if row is None:
            raise LookupError("no risk window for this user")
        return RiskWindow(**dict(row))

    async def delete_risk_window(self, user_id: UUID) -> int:
        async with bounded_connection(self._pool) as conn:
            deleted = await conn.execute("DELETE FROM risk_alert_windows WHERE user_id = $1", user_id)
        return int(deleted.split()[-1])

    async def pseudonymize_user(self, user_id: UUID, *, pseudonym: UUID, now: datetime) -> int:
        async with self.transaction() as tx:
            await self.lock_user(tx, user_id)
            changed = await tx.fetch("UPDATE crisis_alerts SET user_id = $2, pseudonymized_at = $3 WHERE user_id = $1 "
                                     "RETURNING alert_id, status", user_id, pseudonym, now)
            await tx.execute("DELETE FROM crisis_alert_ack_tokens WHERE alert_id = ANY($1::uuid[]) "
                             "AND (expires_at <= $3 OR (used_at IS NULL AND alert_id <> ALL($2::uuid[])))",
                             [row["alert_id"] for row in changed],
                             [row["alert_id"] for row in changed if row["status"] == "open"], now)
        return len(changed)


@dataclass
class _Token:
    alert_id: UUID
    expires_at: datetime
    used_at: datetime | None = None


def _copy(episode: CrisisEpisode) -> CrisisEpisode:
    return replace(episode, correlation_ids=list(episode.correlation_ids), sources=list(episode.sources),
                   categories=list(episode.categories))


def _copy_window(window: RiskWindow) -> RiskWindow:
    return replace(window, categories=list(window.categories), turn_ids=list(window.turn_ids))


def _event_order(episode: CrisisEpisode) -> tuple[datetime, datetime]:
    return episode.last_event_at, episode.opened_at


def _paged_or_opened(episode: CrisisEpisode) -> datetime:
    return episode.last_paged_at or episode.opened_at


class InMemoryCrisisAlertRepository:
    """Development and test only: a restart loses every open crisis.

    One lock stands in for the row and user locks. A transaction works on its own copy of the store (``tx``), which
    replaces the store when the block ends, so readers never see a decision that may still be dropped.
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._episodes: dict[UUID, CrisisEpisode] = {}
        self._tokens: dict[str, _Token] = {}
        self._windows: dict[UUID, RiskWindow] = {}
        self.pseudonymized_at: dict[UUID, datetime] = {}  # per episode (test inspection); not a field of the record

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[Any]:
        async with self._lock:
            working = dict(self._episodes)
            yield working
            self._episodes = working

    async def lock_user(self, tx: Any, user_id: UUID) -> None:
        """``transaction()`` already holds the only lock."""

    async def find_by_correlation(self, tx: Any, user_id: UUID, correlation_id: UUID) -> CrisisEpisode | None:
        found = [e for e in tx.values() if e.user_id == user_id and correlation_id in e.correlation_ids]
        return _copy(max(found, key=_event_order)) if found else None

    async def latest_for_user(self, tx: Any, user_id: UUID) -> CrisisEpisode | None:
        found = [e for e in tx.values() if e.user_id == user_id]
        return _copy(max(found, key=_event_order)) if found else None

    async def insert(self, tx: Any, episode: CrisisEpisode) -> None:
        _require_storable(episode)
        if episode.alert_id in tx:
            raise ValueError("this crisis episode is already stored")
        tx[episode.alert_id] = _copy(episode)

    async def save(self, tx: Any, episode: CrisisEpisode) -> None:
        _require_storable(episode)
        stored = tx.get(episode.alert_id)
        if stored is None:
            raise LookupError("the crisis episode to save does not exist")
        new_page = episode.pages_requested > stored.pages_requested
        reopened = new_page and stored.status == "acknowledged" and episode.status == "open"
        tx[episode.alert_id] = _copy(replace(
            stored, max_level=episode.max_level, correlation_ids=episode.correlation_ids, sources=episode.sources,
            categories=episode.categories, last_event_at=episode.last_event_at, pages_requested=episode.pages_requested,
            status="open" if reopened else stored.status,
            repage_count=episode.repage_count if new_page else stored.repage_count,
            last_paged_at=max(stored.last_paged_at or episode.last_event_at, episode.last_event_at) if new_page
            else stored.last_paged_at))

    async def get(self, alert_id: UUID) -> CrisisEpisode | None:
        stored = self._episodes.get(alert_id)
        return _copy(stored) if stored is not None else None

    async def _change(self, alert_id: UUID, change: Callable[[CrisisEpisode], dict[str, Any]]) -> None:
        async with self._lock:
            stored = self._episodes.get(alert_id)
            if stored is not None:
                self._episodes[alert_id] = replace(stored, **change(stored))

    async def mark_page_complete(self, alert_id: UUID, *, page_seq: int, paged_at: datetime) -> None:
        await self._change(alert_id, lambda e: {"page_count": max(e.page_count, page_seq),
                                                "last_paged_at": max(e.last_paged_at or paged_at, paged_at)})

    async def issue_ack_token(self, alert_id: UUID, *, recipient_hash: str, now: datetime, ttl_seconds: int) -> str:
        require_recipient_hash(recipient_hash)
        raw = secrets.token_urlsafe(32)
        async with self._lock:
            if alert_id not in self._episodes:
                raise LookupError("no crisis episode for this link")
            self._tokens[hash_ack_token(raw)] = _Token(alert_id, now + timedelta(seconds=ttl_seconds))
        return raw

    async def purge_ack_tokens(self, *, ended_before: datetime, limit: int) -> int:
        async with self._lock:
            ended = [token_hash for token_hash, token in self._tokens.items()
                     if min(token.used_at or token.expires_at, token.expires_at) <= ended_before][:limit]
            for token_hash in ended:
                del self._tokens[token_hash]
        return len(ended)

    async def peek_ack_token(self, raw: str, *, now: datetime) -> CrisisEpisode | None:
        token = self._tokens.get(hash_ack_token(raw))
        if token is None or token.expires_at <= now:
            return None
        episode = await self.get(token.alert_id)
        return None if episode is None or (token.used_at is not None and episode.status == "open") else episode

    async def acknowledge_with_token(self, raw: str, *, now: datetime, shown_level: str | None = None) -> AckResult:
        async with self._lock:
            token = self._tokens.get(hash_ack_token(raw))
            if token is None:
                return AckResult(AckOutcome.INVALID)
            if token.expires_at <= now:
                return AckResult(AckOutcome.EXPIRED)
            episode = self._episodes[token.alert_id]
            if (closed := _closed(episode)) is not None:
                return closed
            if token.used_at is not None or _risen(episode, shown_level):
                return AckResult(AckOutcome.EXPIRED)
            token.used_at = now
            return self._acknowledge(episode, clinician_id=None, now=now)

    async def acknowledge(self, alert_id: UUID, *, clinician_id: UUID | None, now: datetime,
                          shown_level: str | None = None, caller_id: UUID | None = None) -> AckResult:
        async with self._lock:
            episode = self._episodes.get(alert_id)
            if episode is None:
                return AckResult(AckOutcome.NOT_FOUND)
            if episode.user_id in (clinician_id, caller_id):
                return _refused(episode, AckOutcome.OWN_ALERT)
            nameless = clinician_id is not None and _by_nobody(episode)
            if not nameless and (closed := _closed(episode)) is not None:
                return closed
            if _risen(episode, shown_level):
                return _refused(episode)
            if nameless:
                episode = replace(episode, last_update_sent_at=None)
            return self._acknowledge(episode, clinician_id=clinician_id, now=episode.acknowledged_at if nameless else now)

    def _acknowledge(self, episode: CrisisEpisode, *, clinician_id: UUID | None, now: datetime) -> AckResult:
        self._episodes[episode.alert_id] = replace(episode, status="acknowledged", acknowledged_by=clinician_id,
                                                   acknowledged_at=now)
        return AckResult(AckOutcome.ACKNOWLEDGED, episode.alert_id, now)

    async def resolve(self, alert_id: UUID, *, clinician_id: UUID, now: datetime, shown_level: str | None = None,
                      crisis_at: datetime | None = None) -> AckResult:
        async with self._lock:
            episode = self._episodes.get(alert_id)
            if episode is None:
                return AckResult(AckOutcome.NOT_FOUND)
            if (answer := _not_resolvable(episode, caller_id=clinician_id, shown_level=shown_level,
                                          crisis_at=crisis_at)) is not None:
                return answer
            self._episodes[alert_id] = replace(episode, status="resolved", resolved_by=clinician_id, resolved_at=now)
            return AckResult(AckOutcome.RESOLVED, alert_id, now)

    async def list_episodes(self, *, statuses: Sequence[str], limit: int = 100) -> list[CrisisEpisode]:
        found = [e for e in self._episodes.values() if e.status in statuses]
        return [_copy(e) for e in sorted(found, key=lambda e: e.opened_at, reverse=True)[:limit]]

    async def pending_pages(self, *, limit: int = 100) -> list[CrisisEpisode]:
        found = [e for e in self._episodes.values() if e.status != "resolved" and e.pages_requested > e.page_count]
        return [_copy(e) for e in sorted(found, key=lambda e: e.last_event_at)[:limit]]

    async def owed_updates(self, *, window_seconds: int, limit: int = 100) -> list[CrisisEpisode]:
        window = timedelta(seconds=window_seconds)
        found = [e for e in self._episodes.values()
                 if e.status == "acknowledged" and (e.acknowledged_at is None or e.last_event_at > e.acknowledged_at)
                 and (e.last_update_sent_at is None or (e.acknowledged_at and e.last_update_sent_at <= e.acknowledged_at)
                      or e.last_event_at > e.last_update_sent_at + window)]
        return [_copy(e) for e in sorted(found, key=lambda e: e.last_event_at)[:limit]]

    async def due_for_repage(self, *, now: datetime, after_seconds: int, max_repages: int) -> list[CrisisEpisode]:
        before = now - timedelta(seconds=after_seconds)
        found = [e for e in self._episodes.values()
                 if e.status == "open" and e.repage_count < max_repages and _paged_or_opened(e) <= before]
        return [_copy(e) for e in sorted(found, key=_paged_or_opened)]

    async def claim_repage(self, alert_id: UUID, *, expected_repage_count: int, now: datetime) -> CrisisEpisode | None:
        async with self._lock:
            stored = self._episodes.get(alert_id)
            if stored is None or stored.status != "open" or stored.repage_count != expected_repage_count:
                return None
            self._episodes[alert_id] = replace(stored, repage_count=stored.repage_count + 1,
                                               pages_requested=stored.pages_requested + 1, last_paged_at=now)
            return _copy(self._episodes[alert_id])

    async def mark_update_sent(self, alert_id: UUID, *, now: datetime, acknowledged_at: datetime | None,
                               acknowledged_by: UUID | None) -> bool:
        async with self._lock:
            stored = self._episodes.get(alert_id)
            if stored is None or (stored.acknowledged_at, stored.acknowledged_by) != (acknowledged_at, acknowledged_by):
                return False
            self._episodes[alert_id] = replace(stored, last_update_sent_at=now)
            return True

    async def count_open(self) -> int:
        return sum(e.status == "open" for e in self._episodes.values())

    async def pseudonymize_user(self, user_id: UUID, *, pseudonym: UUID, now: datetime) -> int:
        async with self._lock:
            changed = {e.alert_id: e for e in self._episodes.values() if e.user_id == user_id}
            for alert_id, episode in changed.items():
                self._episodes[alert_id] = replace(episode, user_id=pseudonym)
                self.pseudonymized_at[alert_id] = now
            self._tokens = {
                token_hash: token for token_hash, token in self._tokens.items()
                if (episode := changed.get(token.alert_id)) is None
                or (token.expires_at > now and (token.used_at is not None or episode.status == "open"))}
        return len(changed)

    # Risk windows: no method below yields, so each one is atomic without the lock.
    async def record_risk(self, *, user_id: UUID, level: str, categories: Sequence[str], now: datetime,
                          correlation_id: UUID | None = None) -> RiskWindow:
        level_rank(level)
        window, turn_ids = self._windows.get(user_id), [] if correlation_id is None else [correlation_id]
        known = window is not None and correlation_id in window.turn_ids
        if window is not None and not known:
            turn_ids = [*window.turn_ids, *turn_ids][-MAX_REMEMBERED_TURNS:]
        if window is None or (window.status == "sent" and not known):
            window = RiskWindow(user_id, now, now, level, 1, sorted(set(categories)), turn_ids=turn_ids)
        else:
            joined = replace(window, max_level=max(window.max_level, level, key=level_rank),
                             categories=sorted({*window.categories, *categories}))
            if window.status != "sent":
                window = replace(joined, last_event_at=now, assessment_count=window.assessment_count + (not known),
                                 turn_ids=window.turn_ids if known else turn_ids)
            elif joined != window:
                window = replace(joined, window_started_at=now, last_event_at=now, assessment_count=1, status="pending",
                                 attempts=0, sent_at=None)
        self._windows[user_id] = window
        return _copy_window(window)

    async def due_risk_windows(self, *, now: datetime, window_seconds: int, limit: int = 50) -> list[RiskWindow]:
        before = now - timedelta(seconds=window_seconds)
        found = [w for w in self._windows.values() if w.status == "pending" and w.window_started_at <= before]
        return [_copy_window(w) for w in sorted(found, key=lambda w: w.window_started_at)[:limit]]

    async def has_risk_window(self, user_id: UUID, *, started_at: datetime) -> bool:
        window = self._windows.get(user_id)
        return window is not None and window.window_started_at == started_at

    async def mark_risk_sent(self, user_id: UUID, *, now: datetime, assessment_count: int | None = None,
                             max_level: str | None = None, categories: Sequence[str] | None = None) -> None:
        window = self._windows.get(user_id)
        if (window is not None and window.status == "pending" and assessment_count in (None, window.assessment_count)
                and max_level in (None, window.max_level) and (categories is None or sorted(categories) == window.categories)):
            self._windows[user_id] = replace(window, status="sent", sent_at=now)

    async def mark_risk_failed_attempt(self, user_id: UUID) -> RiskWindow:
        window = self._windows.get(user_id)
        if window is None:
            raise LookupError("no risk window for this user")
        self._windows[user_id] = window = replace(window, attempts=window.attempts + 1)
        return _copy_window(window)

    async def delete_risk_window(self, user_id: UUID) -> int:
        return 0 if self._windows.pop(user_id, None) is None else 1
