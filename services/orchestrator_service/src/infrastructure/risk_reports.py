"""
Solace-AI Orchestrator Service - Risk Reports to Therapy (WS-15.F6).

The therapy service goes by the messages that reach it, and a crisis is answered without it. So the graph reports each risk
that therapy got no message of: codes, the chat and the time, and never what the user wrote. A report runs beside its turn
and nothing waits for it. The watch that the next message to therapy names catches one that is lost.
"""
from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Collection, Iterable
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

import httpx
import structlog

from solace_common.enums import CrisisLevel
from solace_common.peer_http import peer_limits
from solace_security.service_auth import service_auth_headers

from .clients import fallback_reason, record_fallback

logger = structlog.get_logger(__name__)

RISK_REPORT_PATH = "/api/v1/internal/therapy/risk-reports"
_THERAPY_SERVICE = "therapy-service"
# The flags that change a therapy at any level: ``SUICIDE_RISK_FLAGS`` of the therapy service (CLINICAL-VALIDATION 6).
THERAPY_RISK_FLAGS = frozenset({"suicidal_ideation", "suicide_plan", "self_harm", "overdose", "means_access"})

# How long one attempt may take, with its token, and the pauses before the next ones: some 8 s in all.
ATTEMPT_SECONDS = 2.0
RETRY_PAUSES = (0.5, 1.5)
# So many reports may be open at once, and so many of one person, who must not take the places of the others.
MAX_OPEN_REPORTS = 64
MAX_OPEN_REPORTS_PER_USER = 8
# How long a stop waits for the open reports; under the 5 s that the runtime gives a step.
STOP_SECONDS = 4.0


@dataclass(frozen=True)
class KnownRisk:
    """What the therapy service knows of a turn: from the turn's message, or from a report."""
    level: CrisisLevel
    flags: frozenset[str]


# What therapy knows of the running turn. The therapy agent adds to it when the provider has answered; None outside a turn.
known_to_therapy: ContextVar[list[KnownRisk] | None] = ContextVar("orchestrator_known_to_therapy", default=None)


def note_known_to_therapy(level: CrisisLevel, flags: Iterable[str]) -> None:
    """Therapy has answered the message of the running turn: it knows this level and these flags."""
    known = known_to_therapy.get()
    if known is not None:
        known.append(KnownRisk(level, frozenset(flags)))


class _ReportRefused(Exception):  # noqa: N818 - says what happened
    """No attempt was made: too many reports are open, or the service stops."""


class TherapyRiskReporter:
    """
    Sends the reports, each as a task of its own with a few attempts.

    It has a connection pool of its own and no circuit breaker: what the agents see of the therapy service must not keep
    back a crisis, and the number of the reports and their time are limited.
    """

    def __init__(self, base_url: str, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._url = base_url.rstrip("/") + RISK_REPORT_PATH
        self._http = httpx.AsyncClient(timeout=ATTEMPT_SECONDS, transport=transport, limits=peer_limits())
        self._open: dict[asyncio.Task[None], str] = {}
        self._closing = asyncio.Event()
        self._route_is_missing = False

    def report(
        self, *, user_id: str, chat_session_id: UUID, level: CrisisLevel, flags: Collection[str], message_at: datetime,
    ) -> None:
        """
        Start to report a risk; it does not wait and does not raise. A report that is lost is one ERROR line, and counted.

        Args:
            user_id: The person
            chat_session_id: The id under which the memory service has the turns of the chat, as therapy gets it
            level: What was found in the message
            flags: Its category codes
            message_at: The time of the message
        """
        users = list(self._open.values())
        if self._closing.is_set() or len(users) >= MAX_OPEN_REPORTS or users.count(user_id) >= MAX_OPEN_REPORTS_PER_USER:
            self._lost(level, _ReportRefused())
            return
        task = asyncio.create_task(self._send(user_id, level, {
            "user_id": user_id, "chat_session_id": str(chat_session_id), "level": level.value, "flags": sorted(flags),
            "message_at": message_at.isoformat()}))
        self._open[task] = user_id
        task.add_done_callback(lambda ended: self._ended(ended, level))

    async def _send(self, user_id: str, level: CrisisLevel, body: dict[str, Any]) -> None:
        """Up to one attempt more than there are pauses. A repeated report changes nothing, so also after a timeout."""
        error: Exception = _ReportRefused()
        for pause in (0.0, *RETRY_PAUSES):
            with contextlib.suppress(TimeoutError):  # at a stop the next attempt comes at once
                if pause:
                    await asyncio.wait_for(self._closing.wait(), pause)
            try:
                response = await asyncio.wait_for(self._post(user_id, body), ATTEMPT_SECONDS)
            except Exception as e:
                error = e
                continue
            if self._is_settled(response):
                return
            error = httpx.HTTPStatusError("refused", request=response.request, response=response)
            if response.status_code < 500 and response.status_code != httpx.codes.TOO_MANY_REQUESTS:
                break  # it would be refused again
        self._lost(level, error)

    async def _post(self, user_id: str, body: dict[str, Any]) -> httpx.Response:
        headers = await service_auth_headers(_THERAPY_SERVICE, on_behalf_of=user_id)
        return await self._http.post(self._url, json=body, headers=headers)

    def _is_settled(self, response: httpx.Response) -> bool:
        """Whether there is nothing more to do: therapy has the report, or neither wants nor can have it."""
        if response.status_code == httpx.codes.NOT_FOUND:  # the route itself never answers so
            if not self._route_is_missing:
                logger.warning("therapy_risk_reports_unknown", hint="an older therapy service does not have the route")
            self._route_is_missing = True
            return True
        if response.status_code == httpx.codes.GONE:
            logger.info("therapy_risk_report_of_an_erased_user")
            return True
        return response.is_success

    def _ended(self, task: asyncio.Task[None], level: CrisisLevel) -> None:
        self._open.pop(task, None)
        if task.cancelled():
            self._lost(level, _ReportRefused())
        elif (error := task.exception()) is not None:
            self._lost(level, error if isinstance(error, Exception) else _ReportRefused())

    @staticmethod
    def _lost(level: CrisisLevel, error: Exception) -> None:
        """The next message of the chat to therapy tells it of a crisis all the same; of an ELEVATED message nothing does."""
        reason = "unavailable" if isinstance(error, _ReportRefused) else fallback_reason(error)
        record_fallback("therapy_risk_report", reason)
        status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
        logger.error("therapy_risk_report_lost", level=level.value, error_type=type(error).__name__, status_code=status)

    async def aclose(self) -> None:
        """At shutdown: give the open reports ``STOP_SECONDS``, then give them up and close the connection pool."""
        self._closing.set()
        if self._open:
            _, late = await asyncio.wait(set(self._open), timeout=STOP_SECONDS)
            for task in late:
                task.cancel()
            if late:
                await asyncio.wait(late, timeout=0.3)
        await self._http.aclose()
