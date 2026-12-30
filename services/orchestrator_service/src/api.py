"""
Solace-AI Orchestrator Service - API Endpoints.
Chat endpoints, WebSocket handler, and REST API for multi-agent orchestration.
"""
from __future__ import annotations
import asyncio
import hashlib
import json
import math
import os
import re
import time
from collections import Counter, deque
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from contextvars import Context, ContextVar, copy_context
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from functools import cache, partial
from itertools import groupby
from typing import Annotated, Any, Literal, NamedTuple
from uuid import UUID, uuid4
from weakref import WeakKeyDictionary
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Body,
    Depends,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect, HTTPConnection
from starlette.websockets import WebSocketState
import structlog

from .agents.diagnosis_agent import end_provider_sessions
from .events import EventFactory, UsageEvents, get_event_bus, session_uuid
from .infrastructure.thread_registry import (
    _UUID,
    ThreadBinding,
    ThreadNotOwned,
    ThreadRegistry,
    TurnNote,
    validate_thread_id,
)
from .langgraph import CrisisInfo, OrchestratorGraphBuilder, TurnResult
from .langgraph.crisis_screen import SCREEN_ERROR_RULE_ID, risk_rank, screen_local
from .langgraph.graph_builder import GRAPH_ERROR, TURN_TIMEOUT
from .langgraph.memory_node import MemoryTurnWriter
from .response.safety_copy import SAFE_FALLBACK_TEXT, crisis_reply_text
from .websocket import (
    MAX_MESSAGE_LENGTH,
    WS_SUBPROTOCOL,
    WS_TOKEN_EXPIRED,
    WS_TOO_MANY,
    ClientFrame,
    ClientFrameError,
    SocketLimits,
    SocketOutbox,
    WsLimiter,
    WsToken,
    bearer_token,
    chat_response_frame,
    error_frame,
    is_text as _is_text,
    parse_client_frame,
    receive_frame,
    safety_alert_frame,
)
from solace_clinical import crisis_resource_set, resolve_locale
from solace_common.enums import CrisisLevel
from solace_common.request_context import acting_as_user
from solace_events.service_plane import erase_user_events
from solace_infrastructure.runtime import is_strict_environment
from solace_infrastructure.runtime.http import VALIDATION_ERROR_CODE, mint_id

from solace_security import audit_runtime
from solace_security.audit import AuditEventType, AuditOutcome

from solace_security.rate_limit import count_chat_messages

# Authentication dependencies from shared security library
from solace_security.auth import TokenPayload, TokenType
from solace_security.middleware import (
    AuthenticatedUser,
    AuthenticatedService,
    _bearer_scheme,
    get_current_user,
    get_current_user_optional,
    get_current_service,
    require_roles,
    require_permissions,
)

logger = structlog.get_logger(__name__)

MAX_BATCH_MESSAGES = 10
# How many turns of one batch run at the same time.
BATCH_CONCURRENCY = 2
INTERNAL_ERROR = "internal_error"
# The message got no turn: while it waited, the access token has ended, or its user has withdrawn a consent.
AUTH_EXPIRED = "auth_expired"
THREAD_REGISTRY_UNAVAILABLE = "thread_registry_unavailable"
THREAD_NOT_FOUND = "THREAD_NOT_FOUND"
HISTORY_UNAVAILABLE = "HISTORY_UNAVAILABLE"
RATE_LIMIT_EXCEEDED = "RATE_LIMIT_EXCEEDED"
# The reason in the audit row of a message that got no answer, and for which nobody may have been paged. The log lines
# name no user, so this row is how the on-call staff finds them (docs/runbooks/alerting.md, WS-11.F5).
NOT_SCREENED_NO_PLACE = "not_screened_no_place"
NOT_SCREENED_FAILED = "not_screened_failed"
NOT_SCREENED_STOPPED = "not_screened_stopped"
# There was a body, but no message was found in it, or it was too large or too slow to read. No alert fires for it.
NOT_SCREENED_NO_MESSAGE = "not_screened_no_message"
# The message was screened, but its page failed.
NOT_PAGED = "not_paged"
# At most one such row for a user and reason in this time.
MISSED_ROW_SECONDS = 60.0
# How many audit rows of refused messages may wait to be written, over all users: some megabytes of memory.
MAX_WAITING_REFUSED_ROWS = 2000
# How long a message waits for the registry to say whose thread it names.
THREAD_CHECK_TIMEOUT_SECONDS = 2.0
# The same for a message that shows a risk: a crisis reply is due within 3 s, and the turn counts this wait as its own.
CRISIS_THREAD_CHECK_SECONDS = 0.15
WS_FOREIGN_THREAD = 4403
# MVP-100: the code of a refusal without the required consents, and its text. A socket is closed with 4403 too.
CONSENT_REQUIRED = "CONSENT_REQUIRED"
_CONSENT_MESSAGE = "Chat needs your consent. Accept the current documents, then refresh your access token"
# A socket without a frame for this long is closed.
WS_IDLE_SECONDS = 300.0
# How often the token of a socket is checked while no frame comes: a revocation closes an open socket too.
WS_TOKEN_RECHECK_SECONDS = 5.0
# How long ``WsLimiter.close_user`` waits for one socket. A turn that runs then goes on, and the socket ends after it.
CLOSE_USER_SECONDS = 3.0
# How long the first frame of a socket waits for the registry to say which turn was the last.
LAST_TURN_SECONDS = 0.5
# How long the next frame of a socket waits until the registry has noted the turn before.
TURN_NOTE_SECONDS = 0.15
# From the parsed body to the answer of a message that gets no turn, or whose turn failed: the search for its risk and
# the wait for its page share this. The page itself goes on after the answer.
CRISIS_ANSWER_SECONDS = 2.8
# What a turn of a batch needs of that time at least. A HIGH or CRITICAL message that has no slot by then gets no turn,
# but its page and its crisis reply at once.
BATCH_CRISIS_TURN_SECONDS = 1.0
# How long after CRISIS_ANSWER_SECONDS a batch with a crisis is answered, or after a turn has found the crisis later than
# that: a turn that ends just then is still in it.
BATCH_ANSWER_GRACE_SECONDS = 0.1
# A refused text is screened in parts of MAX_MESSAGE_LENGTH. A part that cannot end with a sentence shares this much
# with the next one, so that a phrase on the border is whole in one of them.
PART_OVERLAP = 1000
# A text that pages (HIGH or CRITICAL) waits at most until this long after the search began for the rest of it: more
# urgent text, and the other categories of the same message.
PAGE_SEARCH_SECONDS = 1.0
# How long the server waits for a message of a WebSocket client that is gone, or whose socket it closes, to screen it.
UNREAD_FRAMES_SECONDS = 1.0
# What such a client sent within this time after the first message is screened with it, for one page and not many.
UNREAD_BATCH_SECONDS = 0.1
# A client that never stops writing is not listened to for longer than this and the page that is awaited then.
UNREAD_LIMIT_SECONDS = 10.0
# How many frames are read ahead while a page is awaited. The rest waits in the socket.
_UNREAD_FRAMES_HELD = 64
# How long a socket that ends, and a stop of the service, wait for turns that are still written to memory. A REST
# request does not wait at all: a server that stops drains the requests before it runs the closers, and the latency of
# the request would count the wait.
MEMORY_DRAIN_SECONDS = 2.0
MEMORY_STOP_SECONDS = 4.0
# How long a stop of the service waits for the audit rows that are still written: longer than ``audit()`` can take, and
# under the 5 s that the runtime gives a step.
AUDIT_STOP_SECONDS = 4.8
# How long a stop of the service waits for the events that analytics counts.
USAGE_STOP_SECONDS = 2.0
# A longer WebSocket frame is parsed in a thread: to find the texts of a refused one can take seconds.
_LARGE_FRAME = 65_536

# One thread: the screen holds the interpreter lock, so more of them only make the event loop wait longer. Requests
# queue here for one part at a time, so a small refused message does not wait for the whole of a large one.
_refused_screens = ThreadPoolExecutor(max_workers=1, thread_name_prefix="refused-screen")
# Work that outlives its request. asyncio itself keeps only a weak reference to a task.
_background: set[asyncio.Task[Any]] = set()
# Whose message a task works on: one that a stop cuts off is noted for its user (``note_messages_left_at_stop``).
_senders: WeakKeyDictionary[asyncio.Task[Any], _AuditTrail] = WeakKeyDictionary()
# The trail of the request or socket that is being served. A task inherits it.
_trail: ContextVar[_AuditTrail | None] = ContextVar("orchestrator_audit_trail", default=None)
# The same for calls of the thread registry. No page depends on one, so a stop does not wait for them.
_registry_calls: set[asyncio.Task[Any]] = set()
# And for the turns that are written to memory, of REST and of open and ended sockets.
_memory_writes: set[asyncio.Task[Any]] = set()
# And for the audit rows, which no answer waits for.
_audit_rows: set[asyncio.Task[Any]] = set()
# And for the turns that analytics still gets to know, once the registry has noted them.
_usage_notes: set[asyncio.Task[Any]] = set()
_usage_events = UsageEvents(lambda event: get_event_bus().publish(event), lambda user_id: erase_user_events(user_id))
# How many sockets each thread has open in this process.
_open_sockets: Counter[str] = Counter()
# A client that drops its connection comes back within this time, else it has left the thread.
RECONNECT_SECONDS = 60.0
# The threads whose last socket has just closed.
_leaving: dict[str, asyncio.TimerHandle] = {}
# And for the turns of a batch, some of which go on after its answer. A stop does not wait for them: a message that is
# HIGH or CRITICAL by its text is in ``_background`` instead.
_batch_turns: set[asyncio.Task[Any]] = set()

_PART_SEPARATOR = " . "


class _Named(NamedTuple):
    """The session and the thread that a message without a turn names. Nobody has checked whose thread that is."""
    session_id: str | None
    thread_id: str | None


# A message that gets no turn, and its session id, or what it names.
_Refused = tuple[str, _Named | str | None]
_Channel = Literal["rest", "ws"]


class _MessageRoute(APIRoute):
    """
    Screens the messages of a body that fails validation, before the 422 (IF-12: no message is refused unscreened).

    Only the routes that depend on ``_message_sender`` do this; the others behave like an ordinary route. The answer
    is the application's own 422 with a ``crisis`` key. A body in which no message is found gets the 422 without it.
    So does one that is no JSON, and one that FastAPI cannot decode at all gets its 400: nothing is screened then, and
    the row in the audit trail says whose it was.
    """

    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
        handle = super().get_route_handler()
        takes_messages = any(needed.dependency is _message_sender for needed in self.dependencies)

        async def screened(request: Request) -> Response:
            try:
                return await handle(request)
            except StarletteHTTPException as exc:
                # FastAPI's own, not ours: no dependency has run yet, and none answers 400.
                if takes_messages and exc.status_code == status.HTTP_400_BAD_REQUEST:
                    # The client of a body that was cut off has left, or gets a 413 instead.
                    cut_off = isinstance(exc.__cause__, ClientDisconnect)
                    await _note_unread_body(request, None if cut_off else exc.status_code)
                raise
            except RequestValidationError as exc:
                sender = getattr(request.state, "message_sender", None)
                if sender is None:  # no such route, or the body was no JSON
                    if takes_messages:
                        await _note_unread_body(request, status.HTTP_422_UNPROCESSABLE_CONTENT)
                    raise
                messages = _sent_messages(exc.body)
                user, graph_builder, answer_by = sender
                trail = _AuditTrail(user, request.method, _route_of(request))
                if not messages:  # "crisis": null would say that something was screened
                    logger.warning("chat_refused_body_not_screened", reason="no_message_found")
                    if exc.body:
                        trail.missed(NOT_SCREENED_NO_MESSAGE, status.HTTP_422_UNPROCESSABLE_CONTENT)
                    raise
                crisis = await _crisis_of_refused(graph_builder, user.user_id, messages, answer_by, locale=user.locale)
                answer = await request.app.exception_handlers[RequestValidationError](request, exc)
                if crisis:
                    trail.shown_crisis(VALIDATION_ERROR_CODE, answer.status_code)
                    trail.write()
                content = {**json.loads(answer.body), "crisis": crisis.to_dict() if crisis else None}
                return JSONResponse(content, status_code=answer.status_code)

        return screened


router = APIRouter(tags=["orchestrator"], route_class=_MessageRoute)


class ChatMessageRequest(BaseModel):
    """One message of the authenticated user (IF-12). Other fields, a ``user_id`` included, are ignored."""
    message: str = Field(..., min_length=1, max_length=MAX_MESSAGE_LENGTH, description="User message to process")
    thread_id: str | None = Field(default=None, description="Thread ID for conversation continuity; new when omitted")
    session_id: str | None = Field(default=None, description="Session identifier; new when omitted")

    @field_validator("thread_id", "session_id")
    @classmethod
    def _refuse_broken_text(cls, value: str | None) -> str | None:
        if value is not None and not _is_text(value):
            raise ValueError("not valid text")
        return value


class ChatMessageResponse(BaseModel):
    """The answer to one message (IF-12)."""
    response: str = Field(..., description="Generated response")
    thread_id: str = Field(..., description="Thread ID for conversation continuity")
    session_id: str = Field(..., description="Session identifier")
    turn_id: str = Field(..., description="Identifier of this turn, made by the server")
    crisis: dict[str, Any] | None = Field(default=None, description="Crisis level and resources to show, or null")
    degraded: list[str] = Field(default_factory=list, description="Codes of what did not work in this turn")
    agents: list[str] = Field(default_factory=list, description="Agents that contributed to the response")
    request_id: str = Field(..., description="Request identifier for support")


class SessionCreateRequest(BaseModel):
    """Request model for session creation."""
    user_id: str | None = Field(default=None, description="Ignored: the session belongs to the token's user")
    initial_context: str | None = Field(default=None, description="Initial conversation context")
    metadata: dict[str, Any] | None = Field(default=None, description="Session metadata")


class SessionCreateResponse(BaseModel):
    """Response model for session creation."""
    session_id: str = Field(..., description="Created session identifier")
    thread_id: str = Field(..., description="Thread ID for checkpointing")
    created_at: str = Field(..., description="Session creation timestamp")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Session metadata")


class ConversationHistoryResponse(BaseModel):
    """Response model for conversation history."""
    thread_id: str = Field(..., description="Thread identifier")
    messages: list[dict[str, Any]] = Field(..., description="Conversation messages")
    message_count: int = Field(..., description="Total message count")
    last_activity: str | None = Field(default=None, description="Last activity timestamp")


class BatchItemRefused(BaseModel):
    """What a message of a batch gets instead of an answer (IF-12). The other messages are answered."""
    error: dict[str, str] = Field(..., description="Code, message and request_id")
    crisis: dict[str, Any] | None = Field(default=None, exclude_if=lambda crisis: crisis is None,
                                          description="Crisis level and resources to show; absent when there is none")


def get_graph_builder(request: Request) -> OrchestratorGraphBuilder:
    """Dependency to get the graph builder from app state."""
    if not hasattr(request.app.state, "graph_builder"):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Graph builder not initialized")
    return request.app.state.graph_builder


def get_thread_registry(request: Request) -> ThreadRegistry | None:
    """Dependency to get the thread registry from app state. None counts as a registry that does not answer."""
    return getattr(request.app.state, "thread_registry", None)


def consent_ok(user: AuthenticatedUser) -> bool:
    """
    Whether the user may chat: the ``cns`` claim of the access token says so (D-23, MVP-100).

    A token without the claim is refused when the service's own environment or the bare one is strict. Every entry that
    runs a turn asks here first; whoever refuses screens the message all the same.
    """
    if user.cns is not None:
        return user.cns.get("ok") is True
    strict = is_strict_environment(os.getenv("ORCHESTRATOR_ENVIRONMENT", "")) or is_strict_environment()
    _report_missing_consent_claim(strict)
    return not strict


@cache
def _report_missing_consent_claim(refused: bool) -> None:
    """Once per process, not per message: the cause is the issuer of the tokens and not a user."""
    logger.warning("consent_claim_missing", refused=refused)


def _now() -> float:
    """The clock of all time limits here: that of the event loop, which the limits of a turn use too."""
    return asyncio.get_running_loop().time()


async def _received_at() -> float:
    """When the messages of this request came in. The same value for every dependency of the request."""
    return _now()


def _message_sender(
    request: Request,
    received_at: float = Depends(_received_at),
    current_user: AuthenticatedUser = Depends(get_current_user),
    graph_builder: OrchestratorGraphBuilder = Depends(get_graph_builder),
) -> None:
    """Who sent the messages of this request, for ``_MessageRoute``. Dependencies run before the body is validated."""
    request.state.message_sender = (current_user, graph_builder, received_at + CRISIS_ANSWER_SECONDS)


async def _note_unread_body(request: Request, status_code: int | None) -> None:
    """A row for the sender of a body that could not be read. FastAPI refuses it before it asks who that is."""
    try:
        user = await get_current_user(request, await _bearer_scheme(request))
    except HTTPException:  # nobody to name
        return
    logger.warning("chat_refused_body_not_screened", reason="no_message_found")
    _AuditTrail(user, request.method, _route_of(request)).missed(NOT_SCREENED_NO_MESSAGE, status_code)


def get_memory_writer(request: Request) -> MemoryTurnWriter | None:
    """Dependency to get the writer of turns to memory from app state."""
    return getattr(request.app.state, "memory_writer", None)


def _request_id() -> str:
    """The id that the runtime bound for this request, or a new one."""
    return structlog.contextvars.get_contextvars().get("request_id") or mint_id()


def _sent_messages(body: Any) -> list[_Refused]:
    """Every message of a body that failed validation, with the session and the thread that it names, when usable."""
    if isinstance(body, bytes):  # FastAPI does not parse a body without a JSON content type
        try:
            body = json.loads(body)
        except (ValueError, RecursionError):
            return []
    found = []
    for item in body if isinstance(body, list) else [body]:
        if not isinstance(item, dict) or not isinstance(item.get("message"), str) or not item["message"]:
            continue
        named = (item.get("session_id"), item.get("thread_id"))
        found.append((item["message"],
                      _Named(*(name if isinstance(name, str) and _is_text(name) else None for name in named))))
    return found


def _refused_message(sent: ChatMessageRequest) -> _Refused:
    return sent.message, _Named(sent.session_id, sent.thread_id)


def _local_crisis(message: str, locale: str | None) -> CrisisInfo | None:
    """The crisis object of the message alone, with the resources of the token's ``locale``. Pages nobody."""
    screen = screen_local(message)
    if risk_rank(screen.level) < risk_rank(CrisisLevel.ELEVATED):
        return None
    served = crisis_resource_set(resolve_locale(locale))
    return CrisisInfo(
        level=screen.level.value,
        categories=sorted(screen.categories),
        resources=[dict(resource) for resource in served.resources],
        resources_version=served.version,
    )


def _one_space(run: re.Match[str]) -> str:
    """One space for a run of them, or one line break when the run has any."""
    return "\n" if len(f"x{run.group()}x".splitlines()) > 1 else " "


def _parts(text: str) -> Iterator[str]:
    """
    ``text`` in parts of at most ``MAX_MESSAGE_LENGTH``, which screened one by one give the level of the whole.

    The lexicon reads one clause at a time, so a cut after a sentence changes nothing. In a text without one, a cut
    is made between two words and the parts overlap.
    """
    text = re.sub(r"\s{2,}", _one_space, text)
    start = 0
    while len(text) - start > MAX_MESSAGE_LENGTH:
        part = text[start:start + MAX_MESSAGE_LENGTH]
        sentences = max(part.rfind(end) for end in (". ", "! ", "? ")) + 1
        if sentences:
            yield part[:sentences]
            start += sentences
            continue
        spaces = [space.start() for space in re.compile(r"\s").finditer(part, MAX_MESSAGE_LENGTH - PART_OVERLAP)]
        yield part[:spaces[-1]] if spaces else part
        start += spaces[0] if spaces else MAX_MESSAGE_LENGTH - PART_OVERLAP
    yield text[start:]


class _Urgent:
    """What the parts of one refused message say together."""

    def __init__(self, session_id: _Named | str | None = None) -> None:
        self.session_id = session_id
        self.rank = 0
        self.categories: frozenset[str] = frozenset()
        # The parts to page with: they have the level and every category of the message, one part a category at most.
        self._parts: list[tuple[str, frozenset[str]]] = []

    def add(self, part: str) -> None:
        """Screen one more part, and keep it when it raises the level or adds a category."""
        screen = screen_local(part)
        rank = risk_rank(screen.level)
        if rank > self.rank:
            self._parts = [kept for kept in self._parts if not kept[1] <= screen.categories]
        elif screen.categories <= self.categories:
            return
        self.rank = max(self.rank, rank)
        self.categories |= screen.categories
        self._parts.append((part, screen.categories))

    @property
    def text(self) -> str:
        """The kept parts. The separator ends a sentence, so nothing is read across two of them."""
        return _PART_SEPARATOR.join(part for part, _ in self._parts)


def _groups(messages: Iterable[_Refused]) -> Iterator[list[_Refused]]:
    """Messages of at most ``MAX_MESSAGE_LENGTH``, in groups of about that length: a body may hold thousands."""
    group: list[_Refused] = []
    size = 0
    for text, session_id in messages:
        if group and size + len(text) > MAX_MESSAGE_LENGTH:
            yield group
            group, size = [], 0
        group.append((text, session_id))
        size += len(text) + len(_PART_SEPARATOR)
    yield group


def _search(messages: list[_Refused]) -> Iterator[_Urgent]:
    """
    The most urgent message so far, after each group of small messages and each part of a long one.

    Ends early with a CRITICAL message, once all its parts are read. The messages of a group are screened one by one
    only when the group is worse than what is found, so a body full of risk costs no more than a calm one.
    """
    worst = _Urgent()
    for long, run in groupby(messages, key=lambda sent: len(sent[0]) > MAX_MESSAGE_LENGTH):
        if long:
            for text, session_id in run:
                message = _Urgent(session_id)
                for part in _parts(text):
                    message.add(part)
                    if message.rank > worst.rank:
                        worst = message
                    yield worst
                if worst.rank == risk_rank(CrisisLevel.CRITICAL):
                    return
            continue
        for group in _groups(run):
            screen = screen_local(_PART_SEPARATOR.join(text for text, _ in group))
            # A screen that failed says nothing of the messages: then every one of them is screened.
            level = risk_rank(CrisisLevel.CRITICAL if SCREEN_ERROR_RULE_ID in screen.rule_ids else screen.level)
            for text, session_id in group:
                if worst.rank >= level:
                    break
                message = _Urgent(session_id)
                message.add(text)
                if message.rank > worst.rank:
                    worst = message
            yield worst
            if worst.rank == risk_rank(CrisisLevel.CRITICAL):
                return


async def _most_urgent(messages: list[_Refused], answer_by: float = math.inf) -> _Refused | None:
    """
    What to page for: the most urgent message, a long one as its parts with risk. None when the messages call for
    nothing. Never screens on the event loop.

    Text that pages is searched on until ``PAGE_SEARCH_SECONDS`` or ``answer_by``, without waiting for the part that
    is being read then.
    """
    loop = asyncio.get_running_loop()
    search_until = min(_now() + PAGE_SEARCH_SECONDS, answer_by)
    search = _search(messages)
    urgent = False
    sent: _Refused | None = None
    while not urgent or _now() < search_until:
        read = loop.run_in_executor(_refused_screens, next, search, None)
        await asyncio.wait({read}, timeout=max(0.0, search_until - _now()) if urgent else None)
        if not read.done():
            read.cancel()
            break
        worst = read.result()
        if worst is None:
            break
        # Taken now: the next read changes ``worst`` in the other thread.
        sent = (worst.text, worst.session_id) if worst.rank else None
        urgent = worst.rank >= risk_rank(CrisisLevel.HIGH)
    return sent


def _in_background(work: Coroutine[Any, Any, Any], tasks: set[asyncio.Task[Any]] = _background) -> asyncio.Task[Any]:
    """Start ``work`` as a task that no caller has to await."""
    task = asyncio.create_task(work)
    tasks.add(task)
    task.add_done_callback(partial(_background_ended, tasks))
    return task


def _on_message(
    work: Coroutine[Any, Any, Any], user_id: str, tasks: set[asyncio.Task[Any]] = _background
) -> asyncio.Task[Any]:
    """``_in_background`` for work on a message of the user, whom a stop that cuts it off then knows."""
    task = _in_background(work, tasks)
    _senders[task] = _trail_of(user_id)
    return task


def _background_ended(tasks: set[asyncio.Task[Any]], task: asyncio.Task[Any]) -> None:
    tasks.discard(task)
    if not task.cancelled():
        task.exception()  # retrieved, so that asyncio does not log an error that may quote the message


async def _crisis_of_refused(
    graph_builder: OrchestratorGraphBuilder,
    user_id: str,
    messages: list[_Refused],
    answer_by: float,
    turn_id: UUID | None = None,
    channel: _Channel = "rest",
    locale: str | None = None,
) -> CrisisInfo | None:
    """
    Screen messages that get no turn, and page for the most urgent one. Each message comes with its session id.

    One refusal is one page, however many messages it had. When the page fails, or is not done at ``answer_by``, the
    crisis object is still returned. A client that leaves does not stop the page.

    ``locale`` is the raw claim of the user's token (D-29), here and below: it is resolved where resources are chosen. A
    call without it would show US numbers in every country, so a test looks for one.
    """
    return await asyncio.shield(_on_message(_page_refused(graph_builder, user_id, messages, answer_by, turn_id,
                                                          channel, locale=locale), user_id))


async def _page_refused(
    graph_builder: OrchestratorGraphBuilder,
    user_id: str,
    messages: list[_Refused],
    answer_by: float,
    turn_id: UUID | None = None,
    channel: _Channel = "rest",
    locale: str | None = None,
) -> CrisisInfo | None:
    """The work of ``_crisis_of_refused``."""
    sent: _Refused | None = messages[0]
    if len(messages) > 1 or len(messages[0][0]) > MAX_MESSAGE_LENGTH:
        try:
            sent = await _most_urgent(messages, answer_by)
        except Exception as e:  # logged here: when the client has left, nobody reads the outcome
            logger.critical("orchestrator_refused_message_not_paged", error_type=type(e).__name__,
                            turn_id=str(turn_id) if turn_id else None)
            _trail_of(user_id).missed(NOT_SCREENED_FAILED)
            raise
    if sent is None:
        return None
    message, session_id = sent
    page = _on_message(_page(graph_builder, user_id, session_id, message, turn_id or UUID(mint_id()), channel,
                             locale=locale), user_id)
    await asyncio.wait({page}, timeout=max(0.0, answer_by - _now()))
    return page.result() if page.done() else _local_crisis(message, locale=locale)


async def _page(
    graph_builder: OrchestratorGraphBuilder,
    user_id: str,
    named: _Named | str | None,
    message: str,
    turn_id: UUID,
    channel: _Channel,
    locale: str | None,
) -> CrisisInfo | None:
    """Page for one message, and return its crisis object also when the page fails."""
    session_id, thread_id = named if isinstance(named, _Named) else (named, None)
    try:
        return await graph_builder.crisis_for_refused_message(
            user_id=user_id, session_id=session_id or str(uuid4()), message=message, turn_id=turn_id, channel=channel,
            locale=locale, **({"thread_id": thread_id} if thread_id else {}),
        )
    except Exception as e:
        logger.critical("orchestrator_refused_message_not_paged", error_type=type(e).__name__, turn_id=str(turn_id))
        _trail_of(user_id).missed(NOT_PAGED)
        return _local_crisis(message, locale=locale)


async def _refusal(
    status_code: int,
    code: str,
    message: str,
    graph_builder: OrchestratorGraphBuilder,
    user_id: str,
    messages: list[ChatMessageRequest],
    answer_by: float,
    locale: str | None,
) -> JSONResponse:
    """The IF-12 error body of a request whose messages get no turn, after they are screened."""
    refused = [_refused_message(sent) for sent in messages]
    crisis = await _crisis_of_refused(graph_builder, user_id, refused, answer_by, locale=locale) if refused else None
    logger.info("chat_request_refused", code=code, crisis_level=crisis.level if crisis else None)
    return _error(status_code, code, message, crisis=crisis.to_dict() if crisis else None)


def _error_object(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message, "request_id": _request_id()}


def _error(status_code: int, code: str, message: str, **more: Any) -> JSONResponse:
    """The IF-12 error body."""
    return JSONResponse({"error": _error_object(code, message), **more}, status_code=status_code)


@dataclass(frozen=True)
class _Lookup:
    """A call of the thread registry, and when it began."""
    call: asyncio.Task[ThreadBinding]
    started: float

    @property
    def failed(self) -> bool:
        """Whether it was given up, or has ended without the thread being the user's."""
        if self.call.cancelling() or self.call.cancelled():
            return True
        return self.call.done() and self.call.exception() is not None


def _look_up(
    registry: ThreadRegistry | None, user_id: str, thread_id: str, session_id: str, channel: _Channel
) -> _Lookup:
    """Start to bind the thread to the user, or to check that it is theirs."""
    async def bind() -> ThreadBinding:
        # Another user's prefix is refused also while the registry is down.
        if not validate_thread_id(thread_id, user_id):
            raise ThreadNotOwned
        if registry is None:
            raise LookupError("no thread registry")
        return await registry.bind_or_verify(thread_id=thread_id, user_id=user_id, session_id=session_id, channel=channel)
    return _Lookup(_in_background(bind(), _registry_calls), _now())


async def _wait_until(calls: Iterable[asyncio.Task[Any]], end: float) -> set[asyncio.Task[Any]]:
    """
    The calls that are not done at ``end``.

    Not ``asyncio.wait_for``: that waits until a call it gives up has cleaned up its connection, which can take a minute
    while the database is silent.
    """
    running = {call for call in calls if not call.done()}
    if running:
        _, running = await asyncio.wait(running, timeout=max(0.0, end - _now()))
    return running


def _shows_risk(texts: list[str]) -> bool:
    """Whether one of the texts is ELEVATED or above."""
    return any(risk_rank(screen_local(text).level) >= risk_rank(CrisisLevel.ELEVATED) for text in texts)


def _foreign(call: asyncio.Task[Any]) -> bool:
    """Whether the registry has said that the thread is not the user's."""
    return call.done() and not call.cancelled() and isinstance(call.exception(), ThreadNotOwned)


async def _verified(lookups: list[_Lookup], texts: list[str]) -> list[ThreadBinding | Literal[False] | None]:
    """
    For each lookup, the binding of the user's thread: False when it is not theirs, None when the registry has failed or
    is too slow.

    The texts are the messages that wait for it. When one of them shows a risk, none waits longer than
    ``CRISIS_THREAD_CHECK_SECONDS``: an outage of the database must not hold up a crisis reply (R-17).
    """
    if not lookups:
        return []
    calls, started = {lookup.call for lookup in lookups}, min(lookup.started for lookup in lookups)
    try:
        late = await _wait_until(calls, started + CRISIS_THREAD_CHECK_SECONDS)
        # Only a slow lookup costs a second screen, and not on the event loop.
        if late and not await asyncio.to_thread(_shows_risk, texts):
            await _wait_until(late, started + THREAD_CHECK_TIMEOUT_SECONDS)
        # Read only now: an answer that came during the screen or the longer wait counts too.
        failures = {_failure(call) for call in calls if not _foreign(call)} - {None}
        if failures:
            logger.error("thread_registry_unavailable", error_types=sorted(failures))
        return [False if _foreign(lookup.call) else
                lookup.call.result() if lookup.call.done() and not lookup.failed else None for lookup in lookups]
    finally:
        for call in calls:
            call.cancel()  # nothing happens to a call that is done


def _failure(call: asyncio.Task[Any]) -> str | None:
    """The class of what went wrong, for the log: the text of an exception can quote an id."""
    if not call.done():
        return TimeoutError.__name__
    if call.cancelled():
        return asyncio.CancelledError.__name__
    return type(call.exception()).__name__ if call.exception() is not None else None


@dataclass(frozen=True)
class _Place:
    """
    Where the turn of one message runs. ``verified`` is False for a stand-in for a thread that was not checked.

    ``session_id`` is that of the thread's binding: memory and therapy know the chat by it, so it stays the same whatever
    the client names with a later message. The stand-in has what the client named.
    """
    thread_id: str
    session_id: str
    verified: bool

    @property
    def degraded(self) -> list[str]:
        return [] if self.verified else [THREAD_REGISTRY_UNAVAILABLE]

    @classmethod
    def of(cls, found: ThreadBinding | None, thread_id: str, session_id: str) -> _Place:
        """The place on the thread that was ``found``, or on a new one that stands in for it."""
        return cls(thread_id, found.session_id, True) if found else cls(str(uuid4()), session_id, False)


async def _places(
    registry: ThreadRegistry | None, user_id: str, messages: Sequence[ChatMessageRequest]
) -> list[_Place | None]:
    """
    The thread and the session of every message; new ones where the client names none. None for a message that names a
    thread that is not the user's.

    When the registry does not answer in time, the turn gets a new thread: it is never refused for that, and never runs
    on a thread whose owner is not known.
    """
    wanted = [(sent.thread_id or str(uuid4()), sent.session_id or str(uuid4())) for sent in messages]
    lookups: dict[str, _Lookup] = {}
    for thread_id, session_id in wanted:
        if thread_id not in lookups:
            lookups[thread_id] = _look_up(registry, user_id, thread_id, session_id, "rest")
    found = await _verified(list(lookups.values()), [sent.message for sent in messages])
    verified = dict(zip(lookups, found, strict=True))
    return [None if (binding := verified[thread_id]) is False else _Place.of(binding, thread_id, session_id)
            for thread_id, session_id in wanted]


@contextmanager
def _paged_when_left(
    graph_builder: OrchestratorGraphBuilder, user_id: str, waiting: dict[int, ChatMessageRequest], answer_by: float,
    locale: str | None,
) -> Iterator[None]:
    """
    When the client leaves, page for the most urgent of the messages that are still ``waiting`` then: nobody else does.

    A message is taken out of ``waiting`` when its turn starts, which pages for itself, or when it is paged without one.
    """
    try:
        yield
    except asyncio.CancelledError:
        if waiting:
            left = [_refused_message(sent) for sent in waiting.values()]
            _on_message(_page_refused(graph_builder, user_id, left, answer_by, locale=locale), user_id)
        raise


async def _run_turn(
    graph_builder: OrchestratorGraphBuilder,
    registry: ThreadRegistry | None,
    user_id: str,
    place: _Place,
    message: str,
    turn_id: UUID,
    channel: _Channel,
    received_at: float,
    *,
    locale: str | None,
    notes: set[asyncio.Task[Any]] | None = None,
    **more: Any,
) -> TurnResult:
    """
    Run the turn of a message at its place, and note it in the registry. The answer does not wait for the note, which is
    added to ``notes``.

    The time limits of the turn count from ``received_at``, so the check of the thread is part of them. ``more`` goes to
    the turn as it is.

    Analytics is told of the session and the reply behind the note, by ids and counts: no answer waits for that either.
    """
    result: TurnResult | None = None
    try:
        result = await graph_builder.run_turn(
            user_id=user_id, thread_id=place.thread_id, session_id=place.session_id, message=message, turn_id=turn_id,
            channel=channel, received_at=received_at, locale=locale, **more,
        )
        return result
    finally:
        # A turn that failed, or whose client left, has a checkpoint too.
        note: asyncio.Task[TurnNote | None] | None = None
        took = max(0.0, _now() - received_at)
        if registry is not None and not place.verified:
            note = _in_background(
                _bind_stand_in(registry, user_id, place, channel, turn_id if result else None, took), _registry_calls)
        elif registry is not None and result:
            note = _in_background(registry.record_turn(place.thread_id, user_id, turn_id, took_seconds=took),
                                  _registry_calls)
            if notes is not None:
                notes.add(note)
        if note and result:
            _in_background(_tell_analytics(note, user_id, turn_id, len(result.response_text), took), _usage_notes)


async def _tell_analytics(
    note: asyncio.Task[TurnNote | None], user_id: str, turn_id: UUID, reply_length: int, took_seconds: float
) -> None:
    """
    Queue what analytics counts of an answered turn, once the registry has noted it (WS-11.F7): ids, times and counts.

    A turn that could not be noted has no session to count it in, and its user may have been erased.
    """
    await asyncio.wait({note})
    noted = None if note.cancelled() or note.exception() else note.result()
    if noted is None:
        return
    user, session_id = UUID(str(user_id)), session_uuid(noted.session_id)
    made = [EventFactory.message_processed(session_id, user, took_seconds * 1000, response_length=reply_length,
                                           correlation_id=turn_id)]
    if noted.session_number is not None:
        made.insert(0, EventFactory.session_started(session_id, user, turn_id, session_number=noted.session_number,
                                                    channel=noted.channel))
    if noted.ended is not None:
        made.insert(0, EventFactory.session_ended(session_uuid(noted.ended.session_id), user,
                                                  duration_seconds=noted.ended.seconds, correlation_id=turn_id))
    _usage_events.add(made)


async def finish_usage_events() -> None:
    """At shutdown, before the event bridge stops: give the events that analytics still gets a moment."""
    end = _now() + USAGE_STOP_SECONDS
    await _wait_until(_usage_notes, end)
    await _usage_events.finish(max(0.0, end - _now()))


async def _bind_stand_in(
    registry: ThreadRegistry, user_id: str, place: _Place, channel: _Channel, turn_id: UUID | None, took_seconds: float
) -> TurnNote | None:
    """
    Make the thread that stood in for an unverified one the user's, and note its turn. Without this they could not read its
    history, and an erasure that goes by the registry would miss its checkpoint. One try only.
    """
    try:
        await registry.bind_or_verify(
            thread_id=place.thread_id, user_id=user_id, session_id=place.session_id, channel=channel
        )
    except Exception as e:
        logger.warning("thread_stand_in_not_bound", error_type=type(e).__name__)
        return None
    if turn_id is None:
        return None
    return await registry.record_turn(place.thread_id, user_id, turn_id, took_seconds=took_seconds)


# The type of the resource in a row of the audit trail. The id is that of the thread in both.
CHAT_HISTORY = "chat_history"
CHAT_TURN = "chat_turn"
_MAX_REASON_CHARS = 128
_ID_THREAD = re.compile(rf"{_UUID}(?::{_UUID})?", re.IGNORECASE | re.ASCII)


def _thread_ref(thread_id: str) -> str:
    """The thread as the audit trail names it. A client picks the session in ``<user>:<session>``, so that can be any
    text, a name too: a thread that is not made of ids is stored as its digest, by which it can still be looked for."""
    if _ID_THREAD.fullmatch(thread_id):
        return thread_id
    return f"sha256:{hashlib.sha256(thread_id.encode(errors='replace')).hexdigest()}"


@dataclass
class _AuditRow:
    """One access to a thread. A failure until its route says how it ended, so a request that breaks off has a row too."""
    event_type: AuditEventType
    resource_type: str
    # The thread that was used, or the one that a refused caller has named.
    thread_id: str | None = None
    # Whether the data is that of the caller. Else the row names no patient: it would read as access to their own data.
    own: bool = False
    outcome: AuditOutcome = AuditOutcome.FAILURE
    # Of the answer. A socket has none.
    status_code: int | None = None
    codes: Sequence[str] = ()
    # How many messages the request has, or its answer shows. Of a ``missed`` one: how many times that happened.
    count: int | None = None
    # Of a message or a socket that got no turn: it is written through ``_refused_rows``.
    refusal: bool = False
    # Whether it had no place there. It is not in the trail then.
    lost: bool = False
    # With the request id of the turn: a socket writes the row when that is not bound any more.
    context: Context = field(default_factory=copy_context)

    def refused(self, code: str, status_code: int | None = None) -> None:
        self.outcome, self.codes, self.status_code = AuditOutcome.DENIED, [code], status_code

    def ended(self, degraded: Sequence[str], status_code: int | None = None) -> None:
        """The turn has an answer, with these codes of what did not work. A safe reply in place of one is a failure."""
        self.codes, self.status_code = degraded, status_code
        if AUTH_EXPIRED in degraded:
            self.outcome = AuditOutcome.DENIED
        elif not {INTERNAL_ERROR, GRAPH_ERROR, TURN_TIMEOUT} & set(degraded):
            self.outcome = AuditOutcome.SUCCESS

    @property
    def reason(self) -> str:
        """The codes, as many as fit into the detail."""
        reason = ",".join(self.codes)
        return reason if len(reason) <= _MAX_REASON_CHARS else reason[:_MAX_REASON_CHARS + 1].rpartition(",")[0]


class _RefusedRows:
    """
    The audit rows of refused messages, over REST and sockets. One is written at a time, and the users take turns.

    No limit holds for these messages, and a process writes two rows at a time: a flood would hold up the rows of all
    others until they are lost. So these rows leave one of the two to the others, and wait here and not for the writer,
    which gives a row up after 4.5 s. When too many wait, the user who has the most loses the newest one.
    """

    def __init__(self, limit: int) -> None:
        self._limit = limit
        # By user, in the order of their turns. The function starts to write the row.
        self._waiting: dict[str, deque[tuple[_AuditRow, Callable[[], asyncio.Task[Any]]]]] = {}
        self._writer: asyncio.Task[Any] | None = None

    def add(self, user_id: str, row: _AuditRow, start: Callable[[], asyncio.Task[Any]]) -> None:
        if sum(map(len, self._waiting.values())) >= self._limit:
            most = max(self._waiting.values(), key=len)
            if len(most) <= len(self._waiting.get(user_id, ())) + 1:
                self._lose(row, "QueueFull")
                return
            self._lose(most.pop()[0], "QueueFull")
        self._waiting.setdefault(user_id, deque()).append((row, start))
        if not self._writer:
            self._writer = _in_background(self._write(), _audit_rows)

    async def _write(self) -> None:
        try:
            while self._waiting:
                user_id = next(iter(self._waiting))
                rows = self._waiting.pop(user_id)
                _, start = rows.popleft()
                if rows:
                    self._waiting[user_id] = rows  # behind the other users
                await asyncio.wait({start()})
        finally:  # the event loop is closing when some still wait
            self._writer = None
            waiting, self._waiting = self._waiting, {}
            for rows in waiting.values():
                for row, _ in rows:
                    self._lose(row, "CancelledError")

    @staticmethod
    def _lose(row: _AuditRow, error_type: str) -> None:
        """Counted and logged like a row that could not be written."""
        row.lost = True
        if runtime := audit_runtime._runtime:
            # With the ids of the row: this can run for the request of another user.
            row.context.run(audit_runtime._report_lost, runtime, row.event_type.value, error_type, attempts=0)


_refused_rows = _RefusedRows(MAX_WAITING_REFUSED_ROWS)


@dataclass
class _HeldRow:
    """The last row of a user and reason, when its time ends, and the row for the others, which waits for that."""
    written: _AuditRow
    ends: asyncio.TimerHandle
    waiting: tuple[_AuditRow, Callable[[], asyncio.Task[Any]]] | None = None


class _MissedRows:
    """
    The rows of messages that nobody has screened, or paged for: one for a user and reason in ``MISSED_ROW_SECONDS``.

    The first is written at once. Those that come within its time are one row at the end of it, that of the last of them
    with their count. Whoever floods the service does not fill the trail, and is in it all the same.
    """

    def __init__(self) -> None:
        self._held: dict[tuple[str, str], _HeldRow] = {}

    def add(self, user_id: str, row: _AuditRow, start: Callable[[], asyncio.Task[Any]]) -> None:
        """``row`` has its reason and its count."""
        key = (user_id, row.reason)
        held = self._held.get(key)
        if held is None:
            self._write(key, row, start)
            return
        if held.waiting:
            row.count = (row.count or 1) + (held.waiting[0].count or 1)
        held.waiting = (row, start)
        if held.written.lost:  # then nothing names the user yet
            held.ends.cancel()
            self._end(key)

    def finish(self) -> None:
        """At a stop: write the rows that wait."""
        for key, held in list(self._held.items()):
            held.ends.cancel()
            del self._held[key]
            if held.waiting:
                _refused_rows.add(key[0], *held.waiting)

    def _write(self, key: tuple[str, str], row: _AuditRow, start: Callable[[], asyncio.Task[Any]]) -> None:
        self._held[key] = _HeldRow(row, asyncio.get_running_loop().call_later(MISSED_ROW_SECONDS, self._end, key))
        _refused_rows.add(key[0], row, start)

    def _end(self, key: tuple[str, str]) -> None:
        held = self._held.pop(key)
        if held.waiting:
            self._write(key, *held.waiting)


_missed_rows = _MissedRows()


class _AuditTrail:
    """
    The rows of one request or socket in the audit trail (IF-14): one for each read of a history, each turn, each replay
    and each refusal. They hold ids and codes only.

    Whoever is known and is shown a crisis object leaves exactly one row for that message: that of its turn, or of the
    refusal of its user or thread, or else ``shown_crisis``. A message that shows none, and gets none of these, has no
    row. A caller who was never known has none either.

    A message that nobody has screened, or whose page has failed, has a row more: ``missed``.
    """

    def __init__(self, user: AuthenticatedUser, method: str, route: str, **ids: str) -> None:
        """``route`` is the template: a path can hold an id. The rows get ``ids`` next to those that are bound."""
        self._user, self._ids = user, ids
        # Whether ``missed`` was called.
        self.has_missed = False
        self._details: dict[str, str | int | bool] = {"method": method, "route": route}
        self._rows: list[_AuditRow] = []

    def add(self, event_type: AuditEventType, resource_type: str, thread_id: str | None = None, *, own: bool = False,
            count: int | None = None, refusal: bool = False) -> _AuditRow:
        """A row that ``write`` writes. The route fills in what it learns until then."""
        row = self._row(event_type, resource_type, thread_id, own, count=count, refusal=refusal)
        self._rows.append(row)
        return row

    def _row(self, *fields: Any, **more: Any) -> _AuditRow:
        with structlog.contextvars.bound_contextvars(**self._ids):
            return _AuditRow(*fields, **more)

    def foreign_thread(self, thread_id: str | None, status_code: int | None = None, *,
                       count: int | None = None) -> _AuditRow:
        """A message or a socket for a thread that is not the caller's."""
        row = self.add(AuditEventType.PHI_WRITE, CHAT_TURN, thread_id, count=count, refusal=True)
        row.refused(THREAD_NOT_FOUND, status_code)
        return row

    def no_consent(self, status_code: int | None = None, *, count: int | None = None) -> _AuditRow:
        """A socket or messages of a user without the required consents. Nobody has looked whose thread they name."""
        row = self.add(AuditEventType.PHI_WRITE, CHAT_TURN, own=True, count=count, refusal=True)
        row.refused(CONSENT_REQUIRED, status_code)
        return row

    def shown_crisis(self, code: str, status_code: int | None = None) -> None:
        """
        A message without another row, whose refusal shows a crisis object: it tells of what the user wrote. ``code`` is
        that of the refusal. Nobody has looked whose thread the message names.
        """
        self.add(AuditEventType.PHI_WRITE, CHAT_TURN, own=True, refusal=True).refused(code, status_code)

    @property
    def user_id(self) -> str:
        return str(self._user.user_id)

    def missed(self, reason: str, status_code: int | None = None, *, count: int = 1) -> None:
        """
        Nobody has screened a message, or its page has failed, for ``reason``: the row says whose it was.

        For each critical log line about it, which does not. It is written at once, and nobody waits for it. ``count`` is
        the number of requests, or of pages that failed, and not of messages: a batch is one request with up to 10.
        ``_MissedRows`` bounds their number.
        """
        self.has_missed = True
        row = self._row(AuditEventType.PHI_WRITE, CHAT_TURN, own=True, status_code=status_code, codes=[reason],
                        count=count, refusal=True)
        _missed_rows.add(self.user_id, row, partial(self._start, row))

    def broke_off(self, error: BaseException) -> None:
        """The request ends with ``error``: a row that has no status yet gets this one's."""
        for row in self._rows:
            row.status_code = row.status_code or audit_runtime._status_of(error)

    def write(self) -> None:
        """Write the rows in the background: nobody waits for one, a crisis reply least of all."""
        rows, self._rows = self._rows, []
        for row in rows:
            if row.refusal:
                _refused_rows.add(self.user_id, row, partial(self._start, row))
            else:
                self._start(row)

    def _start(self, row: _AuditRow) -> asyncio.Task[Any]:
        """Start to write one row."""
        user = self._user
        via_service = None
        if user.is_service_token:  # a user token can carry this name in its own claims
            via_service = user.via_service or user.metadata.get("via_service")
        details = dict(self._details)
        if row.status_code is not None:
            details["status_code"] = row.status_code
        if row.codes:
            details["reason_code"] = row.reason
        if row.count is not None:
            details["count"] = row.count
        if via_service:
            details["via_service"] = via_service
            if not row.own:  # else the subject column names the user
                details["on_behalf_of"] = user.user_id
        return row.context.run(_in_background, audit_runtime.audit(
            row.event_type,
            actor_id=via_service or user.user_id,
            actor_type="service" if via_service else "user",
            action=f"{details['method']} {details['route']}",
            outcome=row.outcome,
            resource_type=row.resource_type,
            resource_id=_thread_ref(row.thread_id) if row.thread_id else None,
            subject_user_id=user.user_id if row.own else None,
            details=details,
        ), _audit_rows)


def _trail_of(user_id: str) -> _AuditTrail:
    """The trail of the request or socket that is being served. A caller that has none for this user gets a new one."""
    trail = _trail.get()
    if trail is not None and trail.user_id == str(user_id):
        return trail
    return _AuditTrail(AuthenticatedUser(user_id=str(user_id), token_type=TokenType.ACCESS), "UNKNOWN", "__unmatched__")


def note_messages_left_at_stop() -> None:
    """
    A row for each user whose message is still worked on in ``_background``, with the number of their requests: a batch or a
    frame is one, however many messages it has.

    ``finish_audit_rows`` waits for the rows. It runs after the closer that calls this.
    """
    # The requests of each user.
    left: dict[str, dict[str | None, tuple[_AuditTrail, Context]]] = {}
    for task in _background:
        if trail := _senders.get(task):
            context = task.get_context().copy()
            # Several tasks can work on one request. They have its ids.
            request_id = context.run(structlog.contextvars.get_contextvars).get("request_id")
            left.setdefault(trail.user_id, {})[request_id] = (trail, context)
    for requests in left.values():
        trail, context = next(iter(requests.values()))
        context.run(partial(trail.missed, NOT_SCREENED_STOPPED, count=len(requests)))


def _route_of(connection: HTTPConnection) -> str:
    return getattr(connection.scope.get("route"), "path", "__unmatched__")


async def _audit_trail(
    request: Request, current_user: AuthenticatedUser = Depends(get_current_user)
) -> AsyncIterator[_AuditTrail]:
    """The rows of one request, written once its answer is sent, or when it has none: its data may have been used."""
    trail = _AuditTrail(current_user, request.method, _route_of(request))
    _trail.set(trail)
    try:
        yield trail
    except BaseException as e:
        trail.broke_off(e)
        raise
    finally:
        trail.write()


async def _history_row(trail: _AuditTrail = Depends(_audit_trail)) -> _AuditRow:
    """The row of a request for a history. Take it before the other dependencies, or one that refuses leaves no row."""
    return trail.add(AuditEventType.PHI_READ, CHAT_HISTORY)


async def finish_audit_rows() -> None:
    """At shutdown: give the rows that are still written, or wait for it, a moment. One that is lost is reported."""
    _missed_rows.finish()
    if _audit_rows:
        await asyncio.wait(set(_audit_rows), timeout=AUDIT_STOP_SECONDS)


# Writes one turn to memory when it is called.
_Write = Callable[[], Coroutine[Any, Any, None]]


def _memory_write(
    writer: MemoryTurnWriter, user_id: str, place: _Place, turn_id: UUID, message: str, reply: str
) -> _Write:
    """
    The write of one turn that ran: the user's message, and the reply that they were shown ("" when there was none).

    For every endpoint that runs turns, to be called after the reply is on its way: a slow memory service holds up no
    answer.
    """
    return partial(writer.record_turn, user_id=user_id, session_id=place.session_id, thread_id=place.thread_id,
                   turn_id=turn_id, user_text=message, assistant_text=reply)


class _OrderedWrites:
    """The writes of one socket or request, one after the other in the background: no frame or answer waits for them."""

    def __init__(self) -> None:
        self._last: asyncio.Task[Any] | None = None

    def add(self, write: _Write) -> None:
        """Start ``write`` after the writes before it. It keeps the ids that are bound now."""
        previous = self._last

        async def in_turn() -> None:
            if previous:
                await asyncio.wait({previous})
            await write()

        self._last = _in_background(in_turn(), _memory_writes)

    async def drain(self) -> None:
        """Wait a moment for the writes. Those that need longer go on."""
        if self._last:
            await asyncio.wait({self._last}, timeout=MEMORY_DRAIN_SECONDS)


async def _start_memory_writes(writes: list[_Write]) -> None:
    """For BackgroundTasks: start ``writes`` once the response is sent. The request does not last until they are done."""
    ordered = _OrderedWrites()
    for write in writes:
        ordered.add(write)


async def finish_memory_writes() -> None:
    """At shutdown: give the turns that are still written a moment."""
    if _memory_writes:
        _, left = await asyncio.wait(set(_memory_writes), timeout=MEMORY_STOP_SECONDS)
        if left:
            logger.error("memory_writes_left_at_stop", tasks=len(left))


def _reply(
    place: _Place, turn_id: UUID, crisis: CrisisInfo | None, degraded: list[str], text: str | None = None,
    agents: Iterable[str] = (),
) -> ChatMessageResponse:
    """The answer to one message. Without a ``text`` of the graph it is the crisis reply, or else the safe one."""
    if text is None:
        text = crisis_reply_text(crisis.level, crisis.resources) if crisis else SAFE_FALLBACK_TEXT
    return ChatMessageResponse(
        response=text,
        thread_id=place.thread_id,
        session_id=place.session_id,
        turn_id=str(turn_id),
        crisis=crisis.to_dict() if crisis else None,
        degraded=[*place.degraded, *degraded],
        agents=list(agents),
        request_id=_request_id(),
    )


async def _answer(
    graph_builder: OrchestratorGraphBuilder,
    registry: ThreadRegistry | None,
    user_id: str,
    sent: ChatMessageRequest,
    received_at: float,
    place: _Place,
    turn_id: UUID,
    item: int | None = None,
    *,
    locale: str | None = None,
    **more: Any,
) -> ChatMessageResponse:
    """
    Run the turn of one message. When it raises, the answer still depends on what the message says.

    ``item`` is the place of the message in its batch. ``more`` goes to the turn as it is.
    """
    try:
        result = await _run_turn(graph_builder, registry, user_id, place, sent.message, turn_id, "rest", received_at,
                                 locale=locale, **more)
        return _reply(place, turn_id, result.crisis, result.degraded, result.response_text, result.agents)
    except Exception as e:
        if item is None:
            logger.error("chat_turn_failed", turn_id=str(turn_id), exc_info=True)
        else:  # the type only: an exception can quote the message
            logger.error("chat_batch_item_failed", item=item, turn_id=str(turn_id), error_type=type(e).__name__)
        crisis = await _crisis_of_refused(graph_builder, user_id, [(sent.message, place.session_id)],
                                          received_at + CRISIS_ANSWER_SECONDS, turn_id, locale=locale)
        return _reply(place, turn_id, crisis, [INTERNAL_ERROR])


@router.post("/chat", response_model=ChatMessageResponse, summary="Process chat message",
             dependencies=[Depends(_message_sender)])
async def process_chat_message(
    request_data: ChatMessageRequest,
    background: BackgroundTasks,
    received_at: float = Depends(_received_at),
    current_user: AuthenticatedUser = Depends(get_current_user),
    graph_builder: OrchestratorGraphBuilder = Depends(get_graph_builder),
    registry: ThreadRegistry | None = Depends(get_thread_registry),
    writer: MemoryTurnWriter | None = Depends(get_memory_writer),
    trail: _AuditTrail = Depends(_audit_trail),
) -> Any:
    """
    Process a message of the authenticated user through the multi-agent orchestration system.

    The turn screens the message and pages a clinician for a crisis before the graph runs. A failure inside the turn
    is a 200 with ``degraded``, and with crisis resources when the message calls for them.
    """
    start_time = time.perf_counter()
    logger.info("chat_request_received", user_id=current_user.user_id, message_length=len(request_data.message))
    answer_by = received_at + CRISIS_ANSWER_SECONDS
    if not consent_ok(current_user):
        trail.no_consent(status.HTTP_403_FORBIDDEN, count=1)
        return await _refusal(status.HTTP_403_FORBIDDEN, CONSENT_REQUIRED, _CONSENT_MESSAGE, graph_builder,
                              current_user.user_id, [request_data], answer_by, locale=current_user.locale)
    with _paged_when_left(graph_builder, current_user.user_id, {0: request_data}, answer_by,
                          locale=current_user.locale):
        [place] = await _places(registry, current_user.user_id, [request_data])
    if place is None:
        trail.foreign_thread(request_data.thread_id, status.HTTP_404_NOT_FOUND)
        return await _refusal(status.HTTP_404_NOT_FOUND, THREAD_NOT_FOUND, "Thread not found", graph_builder,
                              current_user.user_id, [request_data], answer_by, locale=current_user.locale)
    row = trail.add(AuditEventType.PHI_WRITE, CHAT_TURN, place.thread_id, own=True)
    turn_id = UUID(mint_id())
    answer = await _answer(graph_builder, registry, current_user.user_id, request_data, received_at, place, turn_id,
                           locale=current_user.locale)
    row.ended(answer.degraded, status.HTTP_200_OK)
    if writer is not None:
        background.add_task(_start_memory_writes, [
            _memory_write(writer, current_user.user_id, place, turn_id, request_data.message, answer.response)])
    logger.info(
        "chat_request_completed",
        turn_id=answer.turn_id,
        processing_time_ms=round((time.perf_counter() - start_time) * 1000, 2),
        crisis_level=answer.crisis["level"] if answer.crisis else None,
        degraded=answer.degraded,
        agents=answer.agents,
    )
    return answer


@router.post("/sessions", response_model=SessionCreateResponse, summary="Create new session")
async def create_session(
    request_data: SessionCreateRequest,
    request: Request,
    current_user: AuthenticatedUser = Depends(get_current_user),
    registry: ThreadRegistry | None = Depends(get_thread_registry),
) -> SessionCreateResponse:
    """
    Create a new orchestration session for a user.

    Returns a session ID and thread ID for conversation continuity. The thread is bound to the user here when the
    registry answers, else with its first message.
    """
    session_id = str(uuid4())
    thread_id = str(uuid4())
    created_at = datetime.now(timezone.utc)
    await _verified([_look_up(registry, current_user.user_id, thread_id, session_id, "rest")], [])
    logger.info("session_created", session_id=session_id, user_id=current_user.user_id)
    return SessionCreateResponse(
        session_id=session_id,
        thread_id=thread_id,
        created_at=created_at.isoformat(),
        metadata={**(request_data.metadata or {}), "user_id": current_user.user_id, "initial_context": request_data.initial_context is not None},
    )


@router.get("/sessions/{session_id}/history", response_model=ConversationHistoryResponse, summary="Get conversation history")
async def get_conversation_history(
    session_id: str,
    thread_id: str = Query(..., description="Thread ID for conversation lookup"),
    limit: int = Query(default=50, ge=1, le=200, description="Maximum messages to return"),
    row: _AuditRow = Depends(_history_row),
    current_user: AuthenticatedUser = Depends(get_current_user),
    graph_builder: OrchestratorGraphBuilder = Depends(get_graph_builder),
    registry: ThreadRegistry | None = Depends(get_thread_registry),
) -> Any:
    """
    Retrieve the conversation history of one of the caller's own threads.

    A thread of another user is a 404, like one that does not exist. A history that cannot be read now is a 503, never
    an empty one.
    """
    user_id = current_user.user_id
    row.thread_id = thread_id
    if not validate_thread_id(thread_id, user_id):
        row.refused(THREAD_NOT_FOUND, status.HTTP_404_NOT_FOUND)
        return _thread_not_found()
    try:
        if registry is None:
            raise LookupError("no thread registry")
        lookup = _in_background(registry.get_binding(thread_id, user_id), _registry_calls)
        try:
            if await _wait_until([lookup], _now() + THREAD_CHECK_TIMEOUT_SECONDS) or lookup.cancelled():
                raise TimeoutError
        finally:
            lookup.cancel()  # nothing happens to a call that is done
        if lookup.result() is None:
            row.refused(THREAD_NOT_FOUND, status.HTTP_404_NOT_FOUND)
            return _thread_not_found()
        row.own = True
        with acting_as_user(user_id):
            messages = await graph_builder.get_thread_messages(thread_id, limit=limit)
    except Exception as e:
        # The thread is the caller's or its owner is not known: a lost key or a damaged checkpoint is no "not found".
        logger.error("history_unavailable", error_type=type(e).__name__)
        row.codes, row.status_code = [HISTORY_UNAVAILABLE], status.HTTP_503_SERVICE_UNAVAILABLE
        return _error(status.HTTP_503_SERVICE_UNAVAILABLE, HISTORY_UNAVAILABLE, "The history cannot be read right now")
    row.outcome, row.status_code, row.count = AuditOutcome.SUCCESS, status.HTTP_200_OK, len(messages)
    return ConversationHistoryResponse(
        thread_id=thread_id,
        messages=messages,
        message_count=len(messages),
        last_activity=messages[-1].get("timestamp") if messages else None,
    )


def _thread_not_found() -> JSONResponse:
    """The 404 of a request without a message."""
    return _error(status.HTTP_404_NOT_FOUND, THREAD_NOT_FOUND, "Thread not found")


def _ws_thread_id(user_id: str, session_id: str) -> str:
    """API-1: derive a STABLE, user-scoped LangGraph thread id for a WS session.

    A fresh uuid per connection destroyed conversation continuity on every reconnect
    (LangGraph checkpoints by thread_id). Keying on (user_id, session_id) makes
    reconnects resume the same thread, while scoping to the authenticated user keeps
    a different user presenting the same session_id from resuming someone else's
    conversation (the isolation the fresh uuid used to provide).
    """
    return f"{user_id}:{session_id}"


def _token_locale(claims: TokenPayload) -> str | None:
    """The raw locale of a socket's token (D-29). To be asked at each use: a socket can get a new token."""
    return claims.loc


async def _ws_refused(
    graph_builder: OrchestratorGraphBuilder,
    user_id: str,
    session_id: str,
    texts: list[str],
    answer_by: float,
    turn_id: UUID | None = None,
    *,
    locale: str | None,
    thread_id: str | None = None,
) -> list[dict[str, Any]]:
    """
    Screen texts that get no turn and page for them. The ``safety.alert`` frame to send first, when there is one.

    ``thread_id`` is the one that a frame names, if not the socket's own.
    """
    if not texts:
        return []
    named = _Named(session_id, thread_id or _ws_thread_id(user_id, session_id))
    messages: list[_Refused] = [(text, named) for text in texts]
    crisis = await _crisis_of_refused(graph_builder, user_id, messages, answer_by, turn_id, "ws", locale=locale)
    return [safety_alert_frame(crisis)] if crisis else []


def _read_frame(raw: str) -> tuple[ClientFrame, str | None]:
    """
    A client frame, and the thread that a chat message names.

    Raises:
        ClientFrameError: The frame is refused.
    """
    frame = parse_client_frame(raw)
    thread_id = json.loads(raw).get("thread_id") if frame.type == "chat.message" else None
    if thread_id is not None and not _is_text(thread_id):
        raise ClientFrameError("INVALID_FRAME", "thread_id must be a text", [frame.content])
    return frame, thread_id


async def _parsed_frame(raw: str) -> tuple[ClientFrame, str | None]:
    """``_read_frame``, without holding up the other sockets for a large frame."""
    return _read_frame(raw) if len(raw) <= _LARGE_FRAME else await asyncio.to_thread(_read_frame, raw)


class _WsCloseError(Exception):
    """
    The server ends the socket. ``frames`` is what to send before the close.

    ``refusal`` is the code of the audit rows of the messages that still wait then. ``row`` is that of the refusal, when it
    has one and no message yet. It is that of the first message that is shown a crisis.
    """
    event = "websocket_closed_by_server"

    def __init__(self, code: int, reason: str, frames: list[dict[str, Any]], refusal: str,
                 row: _AuditRow | None = None) -> None:
        super().__init__(reason)
        self.code, self.reason, self.frames, self.refusal, self.row = code, reason, frames, refusal, row


class _WsThreadRefusedError(_WsCloseError):
    """The socket or a frame names a thread that is not the user's."""
    event = "websocket_thread_refused"

    def __init__(self, alert: list[dict[str, Any]], row: _AuditRow | None = None) -> None:
        super().__init__(WS_FOREIGN_THREAD, "Thread not found", alert, THREAD_NOT_FOUND, row)


class _WsTokenExpiredError(_WsCloseError):
    """The token of the socket is expired or revoked, or its new token does not fit."""

    def __init__(self, alert: list[dict[str, Any]]) -> None:
        error = error_frame("AUTH_EXPIRED", "The access token is not valid any more")
        super().__init__(WS_TOKEN_EXPIRED, "Authentication expired", [*alert, error], AUTH_EXPIRED)


class _WsConsentRefusedError(_WsCloseError):
    """The token of the socket, or its new one, carries no consent (``consent_ok``)."""
    event = "websocket_consent_refused"

    def __init__(self, alert: list[dict[str, Any]], row: _AuditRow | None = None) -> None:
        error = error_frame(CONSENT_REQUIRED, _CONSENT_MESSAGE)
        super().__init__(WS_FOREIGN_THREAD, "Consent required", [*alert, error], CONSENT_REQUIRED, row)


class _WsThreads:
    """The threads of one socket: its own, which is bound once, and any other one that a frame names."""

    def __init__(self, registry: ThreadRegistry | None, user_id: str, session_id: str, thread_id: str) -> None:
        """Start to bind the socket's own thread."""
        self.registry, self._user_id, self._session_id, self._own = registry, user_id, session_id, thread_id
        self._own_lookup = self._look_up(thread_id, session_id)
        self.notes: set[asyncio.Task[Any]] = set()

    def _look_up(self, thread_id: str, session_id: str) -> _Lookup:
        return _look_up(self.registry, self._user_id, thread_id, session_id, "ws")

    async def last_turn_id(self) -> str | None:
        """The last turn of the socket's own thread. None when there is none, or the registry cannot say it in time."""
        call = self._own_lookup.call
        await _wait_until([call], self._own_lookup.started + LAST_TURN_SECONDS)
        if not call.done() or self._own_lookup.failed:
            return None
        turn_id = call.result().last_turn_id
        return str(turn_id) if turn_id else None

    async def noted(self) -> None:
        """
        Wait a moment until the last turn is noted. Two notes at once could end in the wrong order, and a client that
        comes back would be told of the older turn.
        """
        notes, self.notes = self.notes, set()
        await _wait_until(notes, _now() + TURN_NOTE_SECONDS)

    async def handshake(self) -> None:
        """
        Give the registry a moment for the socket's own thread. Its first frame takes over a lookup that needs longer.

        Raises:
            ThreadNotOwned: The user cannot have a thread for this session.
        """
        call = self._own_lookup.call
        await _wait_until([call], self._own_lookup.started + CRISIS_THREAD_CHECK_SECONDS)
        if _foreign(call):
            raise ThreadNotOwned

    async def place(self, named: str | None, text: str) -> _Place:
        """
        Where the message ``text`` runs: on the thread that its frame names, or on the socket's own.

        Raises:
            ThreadNotOwned: The thread is not the user's.
        """
        thread_id = named or self._own
        if thread_id != self._own:
            # The session is for one that is new: another conversation than that of the socket.
            lookup = self._look_up(thread_id, str(uuid4()))
        else:
            if self._own_lookup.failed:
                self._own_lookup = self._look_up(thread_id, self._session_id)
            lookup = self._own_lookup
        [found] = await _verified([lookup], [text])
        if found is False:
            raise ThreadNotOwned
        return _Place.of(found, thread_id, self._session_id)

    def close(self) -> None:
        self._own_lookup.call.cancel()


async def _ws_answer(
    graph_builder: OrchestratorGraphBuilder, user_id: str, session_id: str, threads: _WsThreads, raw: str,
    received_at: float, turn_id: UUID, writer: MemoryTurnWriter | None, writes: _OrderedWrites, token: WsToken,
    limits: SocketLimits, asked: _WsCloseRequest, trail: _AuditTrail,
) -> list[dict[str, Any]]:
    """
    The server frames that answer one client frame, ``safety.alert`` first. A chat message is one turn, ``turn_id``.

    Raises:
        _WsCloseError: The socket ends: its token is not valid any more, it sends too much, the frame names a thread
            that is not the user's, or ``asked`` says so before the turn begins. The text of the frame has been screened.
    """
    answer_by = received_at + CRISIS_ANSWER_SECONDS
    frame: ClientFrame | None = None
    named: str | None = None
    refusal: ClientFrameError | None = None
    try:
        frame, named = await _parsed_frame(raw)
        texts = [frame.content] if frame.content else []
    except ClientFrameError as e:
        refusal, texts = e, e.texts
    if limits.frame_too_large(raw):
        frame, refusal = None, ClientFrameError("INVALID_FRAME", "The frame is too large", texts)
    # Also one that could not be read: it is screened, and can page.
    message = bool(texts) and (refusal is None or refusal.code == "INVALID_FRAME")

    async def shows_risk() -> bool:
        return bool(texts) and await asyncio.to_thread(_shows_risk, texts)

    async def alert(refused_as: str | None = None) -> list[dict[str, Any]]:
        """``refused_as`` is the code of the refusal, for a message that has no other audit row."""
        shown = await _ws_refused(graph_builder, user_id, session_id, texts, answer_by, turn_id,
                                  locale=_token_locale(token.claims), thread_id=named)
        if shown and refused_as:
            trail.shown_crisis(refused_as)
        return shown

    place: _Place | None = None
    try:
        # A new token is checked instead of the old one, which may have expired.
        check = token.replace(frame.token, shows_risk) if frame and frame.type == "auth" else token.holds(shows_risk)
        valid, admitted = await asyncio.gather(check, limits.admit(message=message))
        if valid and admitted == "ok" and frame and frame.content and not asked.code.done():
            place = await threads.place(named, frame.content)
    except ThreadNotOwned:
        trail.foreign_thread(named or _ws_thread_id(user_id, session_id))
        raise _WsThreadRefusedError(await alert()) from None
    except asyncio.CancelledError:
        if texts:
            sent = [(text, _Named(session_id, named or _ws_thread_id(user_id, session_id))) for text in texts]
            _on_message(_page_refused(graph_builder, user_id, sent, answer_by, turn_id, "ws",
                                      locale=_token_locale(token.claims)), user_id)
        raise
    if not valid:
        raise _WsTokenExpiredError(await alert(AUTH_EXPIRED))
    if not consent_ok(AuthenticatedUser.from_payload(token.claims)):  # a new token can have lost it
        row = trail.no_consent()
        raise _WsConsentRefusedError(await alert(), None if texts else row)
    if asked.code.done():  # nothing is awaited between here and the turn
        raise asked.error(await alert(asked.error([]).refusal))
    if admitted == "close":
        raise _WsCloseError(WS_TOO_MANY, "Too many messages", await alert("RATE_LIMITED"), "RATE_LIMITED")
    if admitted == "refuse":
        return [*await alert("RATE_LIMITED"), error_frame("RATE_LIMITED", "Too many messages. Please wait a minute")]
    if refusal:
        shown = await alert(refusal.code)
        logger.info("websocket_frame_refused", code=refusal.code, crisis=bool(shown))
        return [*shown, error_frame(refusal.code, str(refusal))]
    if not frame or not place:
        return [{"type": "auth.ok" if frame and frame.type == "auth" else "pong"}]
    row = trail.add(AuditEventType.PHI_WRITE, CHAT_TURN, place.thread_id, own=True)
    try:
        result = await _run_turn(graph_builder, threads.registry, user_id, place, frame.content, turn_id, "ws",
                                 received_at, locale=_token_locale(token.claims), notes=threads.notes)
    except Exception as e:
        # The type only: an exception can quote the message.
        logger.error("websocket_turn_failed", turn_id=str(turn_id), error_type=type(e).__name__)
        row.ended([INTERNAL_ERROR])
        if writer is not None:  # what the user said; an error is no reply
            writes.add(_memory_write(writer, user_id, place, turn_id, frame.content, ""))
        return [*await alert(), error_frame("INTERNAL", "The message could not be processed")]
    result = replace(result, degraded=[*place.degraded, *result.degraded])
    row.ended(result.degraded)
    reply = chat_response_frame(result, thread_id=place.thread_id, client_message_id=frame.client_message_id)
    # Started here, while the frame's ids are bound; it runs while the reply is sent, which does not wait for it.
    if writer is not None:
        writes.add(_memory_write(writer, user_id, place, turn_id, frame.content, result.response_text))
    return [*([safety_alert_frame(result.crisis)] if result.crisis else []), reply]


class _WsCloseRequest:
    """How ``WsLimiter.close_user`` ends a socket. Only its own handler closes it, so no message is left unscreened."""

    def __init__(self) -> None:
        """To be made by the handler of the socket."""
        self.code: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        self._handler = asyncio.current_task()

    async def __call__(self, code: int) -> None:
        """Let no further turn begin, and wait a moment until the socket is closed. A turn that runs still answers."""
        if not self.code.done():
            self.code.set_result(code)
        if self._handler:
            await asyncio.wait({self._handler}, timeout=CLOSE_USER_SECONDS)

    def error(self, alert: list[dict[str, Any]]) -> _WsCloseError:
        """What ends the socket, once it was asked for."""
        if (code := self.code.result()) == WS_TOKEN_EXPIRED:
            return _WsTokenExpiredError(alert)
        return _WsCloseError(code, "Closed by the server", alert, "CLOSED_BY_SERVER")


# The text of a client frame, and when it was read.
_Received = tuple[str, float]


def _receive(websocket: WebSocket) -> asyncio.Task[_Received]:
    """Begin to receive the next client frame."""
    async def receive() -> _Received:
        return await receive_frame(websocket), _now()
    return _in_background(receive(), set())


async def _ws_next_frame(receiving: asyncio.Task[_Received], token: WsToken, asked: _WsCloseRequest) -> _Received:
    """
    The next client frame, from the one call that receives it.

    That call is never cancelled to check the token of an idle socket, and a frame does not wait for that check.

    Raises:
        WebSocketDisconnect: The client is gone.
        _WsCloseError: The token is not valid any more, no frame has come for too long, or ``asked`` says so.
            ``receiving`` goes on.
    """
    async def no_risk() -> bool:
        return False

    idle_until = time.monotonic() + WS_IDLE_SECONDS
    while True:
        wait = min(idle_until, token.checked_at + WS_TOKEN_RECHECK_SECONDS) - time.monotonic()
        if wait > 0:
            await asyncio.wait({receiving, asked.code}, timeout=wait, return_when=asyncio.FIRST_COMPLETED)
        if asked.code.done():
            raise asked.error([])
        if receiving.done():
            return receiving.result()
        if time.monotonic() >= idle_until:
            raise _WsCloseError(1000, "Idle timeout", [], "IDLE_TIMEOUT")
        if wait > 0:
            continue
        check = _in_background(token.holds(no_risk), set())
        try:
            await asyncio.wait({receiving, asked.code, check}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            check.cancel()  # nothing happens to a check that is done
        if check.done() and not check.cancelled() and not check.result() and not receiving.done():
            raise _WsTokenExpiredError([])


async def _texts_of(raw: str) -> list[str]:
    """What the user may have written in a frame that gets no answer."""
    try:
        content = (await _parsed_frame(raw))[0].content
    except ClientFrameError as refusal:
        return refusal.texts
    return [content] if content else []


class _Unread:
    """
    The frames of a socket whose messages get no turn any more: its client is gone, or the server is about to close it.

    They are read from the start until ``stop``, also while an earlier message is paged for and while the socket closes:
    the server drops what nobody has read.
    """

    def __init__(self, websocket: WebSocket, receiving: asyncio.Task[_Received] | None = None) -> None:
        """``receiving`` is a call for the next frame that has begun."""
        # With the time at which each was read, and None after the last one.
        self._frames: asyncio.Queue[_Received | None] = asyncio.Queue(_UNREAD_FRAMES_HELD)
        # In a set of its own: a stop of the service does not wait for a client.
        self._reader = _in_background(self._read(websocket, receiving), set())

    async def _read(self, websocket: WebSocket, receiving: asyncio.Task[_Received] | None) -> None:
        with suppress(WebSocketDisconnect):
            if receiving:
                await self._frames.put(await receiving)
            while websocket.client_state is WebSocketState.CONNECTED:
                raw = await receive_frame(websocket)
                await self._frames.put((raw, _now()))
        await self._frames.put(None)

    async def _next(self, end: float) -> _Received | None:
        """The next frame. None when there is none by ``end``, or no more can come."""
        with suppress(asyncio.QueueEmpty):
            return self._frames.get_nowait()
        if not self._reader.done():
            with suppress(TimeoutError):
                return await asyncio.wait_for(self._frames.get(), end - _now())
        return None

    async def texts(self, wait: float) -> tuple[list[str], float]:
        """
        The texts of the next messages, and when the first of them was read.

        Empty when no message comes within ``wait`` seconds; with 0 only what has been read already counts.
        """
        end = _now() + wait
        texts: list[str] = []
        messages, since = 0, 0.0
        while (first := await self._next(end)) is not None:
            await asyncio.wait({self._reader}, timeout=UNREAD_BATCH_SECONDS)
            for frame in [first, *(self._frames.get_nowait() for _ in range(self._frames.qsize()))]:
                if frame is None:
                    continue
                written = await _texts_of(frame[0])
                since = since if texts else frame[1]
                texts.extend(written)
                messages += bool(written)
            if texts or _now() >= end:
                break
        if messages:
            logger.warning("websocket_messages_left_behind", count=messages)
        return texts, since

    def stop(self) -> None:
        self._reader.cancel()


async def _ws_screen_unread(
    unread: _Unread, outbox: SocketOutbox, graph_builder: OrchestratorGraphBuilder, user_id: str, session_id: str,
    row: Callable[[], None], trail: _AuditTrail, *, locale: str | None,
) -> None:
    """
    Screen the unread messages until there are none, and page for the most urgent one of those that came together.

    Nobody waits for an answer. The ``safety.alert`` goes to this socket when it is still open, and to a client that
    comes back. ``row`` adds its audit row to ``trail``, also when the client is gone: nobody knows what it still got.
    """
    until, wait = _now() + UNREAD_LIMIT_SECONDS, UNREAD_FRAMES_SECONDS
    while True:
        texts, since = await unread.texts(wait)
        if not texts:
            return
        shown = await _ws_refused(graph_builder, user_id, session_id, texts, since + CRISIS_ANSWER_SECONDS, locale=locale)
        if shown:
            row()
        outbox.put(shown)
        try:
            with suppress(WebSocketDisconnect, RuntimeError):  # the client is gone, or the socket is closed
                await outbox.flush()
        finally:
            trail.write()
        if _now() >= until:
            return
        wait = 0.0  # what came during the page has been read


async def _ws_left_behind(
    websocket: WebSocket, outbox: SocketOutbox, graph_builder: OrchestratorGraphBuilder, user_id: str, session_id: str,
    trail: _AuditTrail, receiving: asyncio.Task[_Received] | None = None, *, locale: str | None,
) -> None:
    """Screen the messages that a client had sent before it was gone. They waited for the turn before them."""
    unread = _Unread(websocket, receiving)
    try:
        await _ws_screen_unread(unread, outbox, graph_builder, user_id, session_id,
                                partial(trail.shown_crisis, "SOCKET_ENDED"), trail, locale=locale)
    finally:
        unread.stop()


async def _ws_close(
    websocket: WebSocket, outbox: SocketOutbox, graph_builder: OrchestratorGraphBuilder, user_id: str, session_id: str,
    end: _WsCloseError, trail: _AuditTrail, receiving: asyncio.Task[_Received] | None = None, *, locale: str | None,
) -> None:
    """
    Close the socket. First come the frames of ``end`` and the screen of the messages that still wait in it.

    The client can write until it hears of the close, so the socket is read all the time. A close ends only when what the
    client wrote before is read, so that is screened next to it.
    """
    crisis = any(frame["type"] == "safety.alert" for frame in end.frames)
    if end.code == WS_FOREIGN_THREAD:
        logger.warning(end.event, crisis=crisis)
    else:
        logger.info(end.event, code=end.code, reason=end.reason, session_id=session_id, crisis=crisis)
    of_refusal = end.row

    def row() -> None:
        nonlocal of_refusal
        if not of_refusal or of_refusal.lost:
            trail.shown_crisis(end.refusal)
        of_refusal = None

    unread = _Unread(websocket, receiving)
    screen = partial(_ws_screen_unread, unread, outbox, graph_builder, user_id, session_id, row, trail, locale=locale)
    try:
        with suppress(WebSocketDisconnect, RuntimeError):  # the client is gone
            outbox.put(end.frames)
            await outbox.flush()
        await screen()
        # It fails when the client is gone, and then there is nothing to close.
        closing = _in_background(websocket.close(code=end.code, reason=end.reason), set())
        running = {closing}
        while running:
            await screen()
            _, running = await asyncio.wait(running, timeout=UNREAD_BATCH_SECONDS)
        await screen()
    finally:
        unread.stop()


async def _end_provider_sessions(thread_id: str, user_id: str, correlation_id: str) -> None:
    """The user has left the thread: end its provider sessions, within 2 s."""
    with acting_as_user(user_id), structlog.contextvars.bound_contextvars(
        request_id=mint_id(), correlation_id=correlation_id
    ):
        await end_provider_sessions(thread_id, user_id)


def _end_unless_back(thread_id: str, user_id: str, correlation_id: str) -> None:
    """The last socket of the thread has closed: end its provider sessions when none is open after RECONNECT_SECONDS."""
    def end() -> None:
        del _leaving[thread_id]
        if not _open_sockets[thread_id]:
            _in_background(_end_provider_sessions(thread_id, user_id, correlation_id), _registry_calls)
    if waiting := _leaving.pop(thread_id, None):
        waiting.cancel()
    _leaving[thread_id] = asyncio.get_running_loop().call_later(RECONNECT_SECONDS, end)


@router.websocket("/ws/{session_id}")
async def websocket_chat_endpoint(
    websocket: WebSocket,
    session_id: str,
    token: str | None = Query(
        default=None, deprecated=True, description="Access token; offer the subprotocol 'bearer.<token>' instead"
    ),
    last_seq: int | None = Query(
        default=None,
        description="REV-23: last outbound seq the client saw; the server replays "
        "buffered messages with seq > last_seq before resuming live streaming.",
    ),
) -> None:
    """
    WebSocket endpoint for real-time chat interaction (IF-12).

    The access token comes as the subprotocol ``bearer.<token>`` next to ``solace.v1``, or as the deprecated query
    parameter (D-27); without a valid one the socket is closed with 4401. ``connected`` is always the first server
    frame. Its ``last_turn_id`` is the last completed turn of the thread, or null when there is none or it is not known:
    a client that misses a reply reads it from the history. Client frames are answered in order. For a crisis message
    ``safety.alert`` comes before the reply, and before the error of a frame that is refused.

    Without consent (``consent_ok``) no chat starts: the first frame is the error ``CONSENT_REQUIRED`` and not
    ``connected``, what the client has written by then is screened, and the socket is closed with 4403.

    A frame runs on the thread that it names, or on the socket's own. For a thread of another user the text is screened
    and the socket is closed with 4403. While the registry does not answer, the socket stays open, and each message gets
    a new thread and the degraded code ``thread_registry_unavailable``.

    The token is checked again with every frame, and every few seconds while none comes; the frame ``auth`` replaces it
    by a new one of the same user. When it does not hold any more, the text is screened, and the socket gets the error
    ``AUTH_EXPIRED`` and is closed with 4401. A user with too many sockets or messages gets 4429; the first message over
    the limit is only refused, with ``RATE_LIMITED``. A socket over the cap is closed without ``connected``.

    REV-23 (message-tail replay): if a replay buffer is configured on
    ``app.state.replay_buffer`` and the client presents a cursor (``?last_seq=<n>``
    or a ``Last-Event-ID`` header), any buffered OUTBOUND messages the client
    missed while disconnected are replayed (in order, exactly once) before live
    streaming resumes. Each ``safety.alert`` and ``chat.response`` carries its ``seq``
    so the client can advance its cursor. When the cursor is older than the retained
    window the server emits a ``resync`` signal instead of silently dropping messages.
    A frame that another socket of the thread buffers later is sent here at once.
    The feature is inert when no replay buffer is wired (OFF by default).
    """
    # Authenticate before accepting the WebSocket connection
    from solace_security.middleware import _get_jwt_manager

    user_id: str | None = None
    auth_result: Any = None
    if access_token := bearer_token(websocket) or token:
        # REV-06 (M1 gate): async validator so a revoked/logged-out token (Redis
        # blacklist) is rejected here too — the sync path silently misses revocations.
        auth_result = await _get_jwt_manager().validate_access_token_async(access_token)
        user_id = auth_result.user_id if auth_result.success and auth_result.payload else None
    if not user_id:
        # Before accept, so a real client sees HTTP 403 and not the close code.
        await websocket.close(code=4401, reason="Authentication failed")
        return
    user = AuthenticatedUser.from_payload(auth_result.payload)
    may_chat = consent_ok(user)

    # A browser drops a socket whose server selects a subprotocol that it did not offer.
    offered = websocket.scope.get("subprotocols") or ()
    await websocket.accept(subprotocol=WS_SUBPROTOCOL if WS_SUBPROTOCOL in offered else None)
    # A client may write before it hears ``connected``: the time of its message begins then, and not after the checks.
    receiving: asyncio.Task[_Received] | None = _receive(websocket)
    # API-1: stable per (user, session) so reconnects resume the same conversation.
    thread_id = _ws_thread_id(str(user_id), str(session_id))
    connection_id = str(uuid4())
    graph_builder: OrchestratorGraphBuilder | None = getattr(websocket.app.state, "graph_builder", None)
    limiter: WsLimiter | None = getattr(websocket.app.state, "ws_limiter", None)
    # MVP-356: one for the connection, so that its frames can be found together. The runtime's when it bound one.
    correlation_id = structlog.contextvars.get_contextvars().get("correlation_id") or mint_id()
    trail = _AuditTrail(user, "WS", _route_of(websocket), correlation_id=correlation_id)
    _trail.set(trail)
    asked = _WsCloseRequest()
    try:
        admitted = not limiter or await limiter.register(user_id, connection_id, closer=asked)
    except BaseException:
        receiving.cancel()
        raise
    if not admitted:
        await _ws_close(websocket, SocketOutbox(websocket, None, thread_id, None), graph_builder, user_id, session_id,
                        _WsCloseError(WS_TOO_MANY, "Too many connections", [], "TOO_MANY_CONNECTIONS"), trail, receiving,
                        locale=_token_locale(auth_result.payload))
        return
    active_connections: dict[str, set] = getattr(websocket.app.state, "active_connections", {})
    if session_id not in active_connections:
        active_connections[session_id] = set()
    active_connections[session_id].add(connection_id)
    _open_sockets[thread_id] += 1
    logger.info(
        "websocket_connected",
        session_id=session_id,
        user_id=user_id,
        connection_id=connection_id,
        thread_id=thread_id,
    )
    # REV-23: the cursor comes from ?last_seq or the Last-Event-ID header
    # (SSE-style). Absent cursor => normal live behaviour (no replay).
    cursor = last_seq
    if cursor is None:
        _hdr = websocket.headers.get("last-event-id")
        if _hdr:
            try:
                cursor = int(_hdr)
            except (TypeError, ValueError):
                cursor = None
    # REV-23: per-session outbound replay buffer (inert / OFF when not wired).
    # Keyed on thread_id so it inherits the (user, session) scoping of continuity.
    outbox = SocketOutbox(websocket, getattr(websocket.app.state, "replay_buffer", None), thread_id,
                          cursor if may_chat else None)
    follower: asyncio.Task[Any] | None = None
    threads: _WsThreads | None = None
    writer: MemoryTurnWriter | None = getattr(websocket.app.state, "memory_writer", None)
    writes = _OrderedWrites()
    replay: _AuditRow | None = None
    if outbox.replayed:
        replay = trail.add(AuditEventType.PHI_READ, CHAT_HISTORY, thread_id, count=outbox.replayed)
    auth, limits = WsToken(access_token, user_id, auth_result.payload), SocketLimits(limiter, user_id)
    refused: _WsCloseError | None = None
    released: asyncio.Task[None] | None = None
    try:
        if not may_chat:
            raise _WsConsentRefusedError([], trail.no_consent())
        threads = _WsThreads(getattr(websocket.app.state, "thread_registry", None), str(user_id), session_id, thread_id)
        await websocket.send_json({
            "type": "connected",
            "session_id": session_id,
            "thread_id": thread_id,
            "connection_id": connection_id,
            "last_turn_id": await threads.last_turn_id(),
            "recovery": "history",
        })
        if not graph_builder:
            await websocket.send_json(error_frame("INTERNAL", "Service not ready"))
            await websocket.close(code=1011)
            receiving.cancel()
            return
        try:
            await threads.handshake()
        except ThreadNotOwned:
            outbox.drop()  # else the close would send the replay
            raise _WsThreadRefusedError([], trail.foreign_thread(thread_id)) from None
        if replay:
            replay.own = True
        # REV-23: on reconnect, replay the outbound tail the client missed BEFORE
        # resuming live streaming.
        await outbox.flush()
        if replay:
            replay.outcome = AuditOutcome.SUCCESS
        trail.write()
        follower = _in_background(outbox.follow())
        while True:
            receiving = receiving or _receive(websocket)
            raw, received_at = await _ws_next_frame(receiving, auth, asked)
            receiving = None
            turn_id = mint_id()
            with acting_as_user(user_id), structlog.contextvars.bound_contextvars(
                request_id=mint_id(), correlation_id=correlation_id, turn_id=turn_id
            ):
                frames = await _ws_answer(graph_builder, user_id, session_id, threads, raw, received_at,
                                          UUID(turn_id), writer, writes, auth, limits, asked, trail)
            outbox.put(frames)
            await outbox.flush()
            trail.write()
            await threads.noted()
    except asyncio.CancelledError:
        if receiving:
            receiving.cancel()  # nothing happens to a call that is done
        raise
    except WebSocketDisconnect:
        logger.info("websocket_disconnected", session_id=session_id, connection_id=connection_id)
    except _WsCloseError as e:
        refused = e
    except Exception as e:
        # The type only: an exception can quote a message.
        logger.error("websocket_error", error_type=type(e).__name__, session_id=session_id)
    finally:
        trail.write()  # of a socket that ends with a refusal, or whose client could not be sent the last reply
        outbox.close()
        if follower:
            follower.cancel()
        if threads:
            threads.close()
        if session_id in active_connections:
            active_connections[session_id].discard(connection_id)
            if not active_connections[session_id]:
                del active_connections[session_id]
        _open_sockets[thread_id] -= 1
        if not _open_sockets[thread_id]:
            del _open_sockets[thread_id]
            _end_unless_back(thread_id, user_id, correlation_id)
        if limiter:  # next to the close: a Redis that hangs must not hold up the alert of the last message
            released = _in_background(limiter.release(user_id, connection_id))
    if refused:  # also without a graph builder: the page fails then, and the client still gets the resources
        await _ws_close(websocket, outbox, graph_builder, user_id, session_id, refused, trail, receiving,
                        locale=_token_locale(auth.claims))
    elif graph_builder:
        await _ws_left_behind(websocket, outbox, graph_builder, user_id, session_id, trail, receiving,
                              locale=_token_locale(auth.claims))
    elif receiving:
        receiving.cancel()
    # Last: the screen of what a client left behind comes before the memory.
    await writes.drain()
    if released:
        await asyncio.wait({released})


async def _may_still_chat(request: Request, user: AuthenticatedUser) -> bool:
    """Whether the token of a request holds now, for a message that has waited. One that acts for a user is not asked."""
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    if user.via_service or scheme.lower() != "bearer":
        return True

    async def no_risk() -> bool:
        return False

    held = WsToken(token, user.user_id, None)
    return await held.holds(no_risk) and consent_ok(AuthenticatedUser.from_payload(held.claims))


def _risk_ranks(texts: list[str]) -> list[int]:
    return [risk_rank(screen_local(text).level) for text in texts]


# Why a message of a batch gets no turn: its thread is not the user's, or it is over the limit of the chat.
_ITEM_REFUSALS = {THREAD_NOT_FOUND: "Thread not found", RATE_LIMIT_EXCEEDED: "Too many messages. Please retry later."}


def _refused_item(item: int, code: str, crisis: CrisisInfo | None) -> BatchItemRefused:
    """The error object of a message of a batch that is refused for ``code``."""
    logger.info("chat_batch_item_refused", item=item, code=code, crisis_level=crisis.level if crisis else None)
    return BatchItemRefused(error=_error_object(code, _ITEM_REFUSALS[code]), crisis=crisis.to_dict() if crisis else None)


def _is_crisis(answer: ChatMessageResponse | BatchItemRefused) -> bool:
    return answer.crisis is not None and risk_rank(answer.crisis["level"]) >= risk_rank(CrisisLevel.HIGH)


async def _batch_answered(
    calls: Iterable[asyncio.Task[ChatMessageResponse | BatchItemRefused]], crisis: bool, answer_by: float
) -> None:
    """
    Wait until a batch can be answered: when all ``calls`` are done, and with a crisis at ``answer_by``.

    ``crisis`` is whether one of the messages is HIGH or CRITICAL by its text. When a turn finds one, its reply does not
    wait for the other turns either, except for ``BATCH_ANSWER_GRACE_SECONDS``.
    """
    left = set(calls)
    while left and not crisis:
        done, left = await asyncio.wait(left, return_when=asyncio.FIRST_COMPLETED)
        crisis = any(_is_crisis(call.result()) for call in done)
    await _wait_until(left, max(answer_by, _now()) + BATCH_ANSWER_GRACE_SECONDS)


@router.post("/batch", response_model=list[ChatMessageResponse | BatchItemRefused], summary="Process batch of messages",
             dependencies=[Depends(_message_sender)])
async def process_batch_messages(
    messages: Annotated[list[ChatMessageRequest], Body(max_length=MAX_BATCH_MESSAGES)],
    request: Request,
    background: BackgroundTasks,
    received_at: float = Depends(_received_at),
    current_user: AuthenticatedUser = Depends(get_current_user),
    graph_builder: OrchestratorGraphBuilder = Depends(get_graph_builder),
    registry: ThreadRegistry | None = Depends(get_thread_registry),
    writer: MemoryTurnWriter | None = Depends(get_memory_writer),
    trail: _AuditTrail = Depends(_audit_trail),
) -> Any:
    """
    Process at most 10 chat messages of the authenticated user, two at a time. The answers have the order of the messages.

    Each message is a turn of its own, like in ``/chat``; the most urgent ones start first. A message that names a thread
    of another user is screened and gets an ``error`` object in its place. So does one that is over the limit of the chat,
    against which each message counts: the most urgent ones are the last to be refused. A batch that is too large, or that
    has a message that is not valid, runs no turn at all.

    A batch with a HIGH or CRITICAL message is answered in time for that one. A message whose turn is not done by then
    gets the safe reply, or the one for the risk that its text shows or its turn has found, with the code
    ``turn_timeout``. Its turn goes on, so that the safety service still sees the message, and a crisis is paged.

    Except for a HIGH or CRITICAL message that waited too long for its turn: it gets none. It is paged and answered for
    its own text, and the safety service does not see it. Nor does it see a message whose thread is another user's.

    A calm message that had to wait for its turn gets none when the token does not hold any more by then: its user may
    have deleted the account. It is screened, and answered with the code ``auth_expired``.
    """
    user_id, locale = current_user.user_id, current_user.locale
    answer_by = received_at + CRISIS_ANSWER_SECONDS
    sent_at = datetime.now(timezone.utc) - timedelta(seconds=_now() - received_at)
    if not consent_ok(current_user):
        trail.no_consent(status.HTTP_403_FORBIDDEN, count=len(messages))
        return await _refusal(status.HTTP_403_FORBIDDEN, CONSENT_REQUIRED, _CONSENT_MESSAGE, graph_builder, user_id,
                              messages, answer_by, locale=locale)
    waiting = dict(enumerate(messages))
    turn_ids = [UUID(mint_id()) for _ in messages]
    slots = asyncio.Semaphore(BATCH_CONCURRENCY)
    # The risks that the turns have found so far, for an answer that does not wait for the turn: HIGH and CRITICAL ones
    # are paged already.
    risks: dict[int, CrisisInfo] = {}
    gone: set[int] = set()  # the messages without a turn, as their user may not chat any more

    with _paged_when_left(graph_builder, user_id, waiting, answer_by, locale=locale):
        # All threads are checked before the first turn. The screens say what is urgent: each turn screens again.
        places, ranks, allowed = await asyncio.gather(
            _places(registry, user_id, messages), asyncio.to_thread(_risk_ranks, [sent.message for sent in messages]),
            count_chat_messages(request, len(messages)))
        by_urgency = sorted(range(len(messages)), key=lambda item: -ranks[item])
        refused = {**dict.fromkeys(by_urgency[allowed:], RATE_LIMIT_EXCEEDED),
                   **{item: THREAD_NOT_FOUND for item, place in enumerate(places) if place is None}}
        # One for each message, in their order. The status is that of the whole answer.
        rows: dict[int, _AuditRow] = {}
        for item, (sent, place) in enumerate(zip(messages, places, strict=True)):
            if place is None:
                trail.foreign_thread(sent.thread_id, status.HTTP_200_OK, count=len(messages))
            elif item not in refused:
                rows[item] = trail.add(AuditEventType.PHI_WRITE, CHAT_TURN, place.thread_id, own=True, count=len(messages))
        ready = _now()
        urgent = {item for item, rank in enumerate(ranks) if rank >= risk_rank(CrisisLevel.HIGH)}

        async def refuse(item: int) -> BatchItemRefused:
            sent = waiting.pop(item)
            return _refused_item(item, refused[item], await _crisis_of_refused(
                graph_builder, user_id, [_refused_message(sent)], answer_by, locale=locale))

        async def turn(item: int, place: _Place) -> ChatMessageResponse:
            waited = slots.locked()
            try:
                async with asyncio.timeout_at(answer_by - BATCH_CRISIS_TURN_SECONDS if item in urgent else None):
                    await slots.acquire()
            except TimeoutError:
                return await without_turn(item, place)
            try:
                if waited and item not in urgent and not await _may_still_chat(request, current_user):
                    gone.add(item)
                    return await without_turn(item, place, AUTH_EXPIRED)
                # The wait for a slot is part of the time of a crisis reply. A calm turn would have none left.
                since = received_at if item in urgent else received_at + _now() - ready
                # The user wrote the messages in their order, whichever turn starts or gets its thread first.
                return await _answer(graph_builder, registry, user_id, waiting.pop(item), since, place, turn_ids[item],
                                     item, locale=locale, on_risk=partial(risks.__setitem__, item),
                                     sent_at=sent_at + timedelta(microseconds=item), waited_for_turn=waited)
            finally:
                slots.release()

        async def without_turn(item: int, place: _Place, code: str = TURN_TIMEOUT) -> ChatMessageResponse:
            if code == TURN_TIMEOUT:
                logger.error("chat_batch_crisis_item_without_turn", item=item, turn_id=str(turn_ids[item]))
            else:
                logger.info("chat_batch_item_without_turn", item=item, turn_id=str(turn_ids[item]), reason=code)
            message = waiting.pop(item).message
            crisis = await _crisis_of_refused(graph_builder, user_id, [(message, place.session_id)],
                                              max(answer_by, _now() + PAGE_SEARCH_SECONDS), turn_ids[item], locale=locale)
            return _reply(place, turn_ids[item], crisis, [code])

        # The slots are given in the order in which the tasks start. A refused message needs none.
        calls = {
            item: _on_message(refuse(item) if item in refused else turn(item, places[item]), user_id,
                              _background if item in urgent else _batch_turns)
            for item in by_urgency
        }
        try:
            await _batch_answered(calls.values(), bool(urgent), answer_by)
        except asyncio.CancelledError:
            for call in calls.values():
                call.cancel()
            raise

        answers: list[ChatMessageResponse | BatchItemRefused] = []
        writes: list[_Write] = []
        for item, (sent, place) in enumerate(zip(messages, places, strict=True)):
            if calls[item].done():
                answer = calls[item].result()
            else:  # it pages by itself
                crisis = risks.get(item)
                if crisis is None and ranks[item] >= risk_rank(CrisisLevel.ELEVATED):
                    crisis = _local_crisis(sent.message, locale=locale)
                answer = (_refused_item(item, refused[item], crisis) if item in refused
                          else _reply(place, turn_ids[item], crisis, [TURN_TIMEOUT]))
                logger.warning("chat_batch_item_cut", item=item, turn_id=str(turn_ids[item]))
            answers.append(answer)
            if isinstance(answer, ChatMessageResponse):
                rows[item].ended(answer.degraded, status.HTTP_200_OK)
            elif answer.crisis and refused[item] == RATE_LIMIT_EXCEEDED:  # a foreign thread has its row already
                trail.shown_crisis(RATE_LIMIT_EXCEEDED, status.HTTP_200_OK)
            # With the reply that the user is shown.
            if writer is not None and isinstance(answer, ChatMessageResponse) and item not in gone:
                writes.append(_memory_write(writer, user_id, place, turn_ids[item], sent.message, answer.response))
    if writes:
        background.add_task(_start_memory_writes, writes)
    return answers


@router.get("/agents", summary="List available agents")
async def list_agents() -> dict[str, Any]:
    """List all available agents in the orchestration system."""
    return {
        "agents": [
            {"type": "safety", "priority": 0, "description": "Crisis detection and safety monitoring", "always_active": True},
            {"type": "supervisor", "priority": 1, "description": "Intent classification and routing", "always_active": True},
            {"type": "diagnosis", "priority": 2, "description": "Symptom assessment and clinical screening", "always_active": False},
            {"type": "therapy", "priority": 2, "description": "Evidence-based therapeutic interventions", "always_active": False},
            {"type": "personality", "priority": 3, "description": "Big Five personality adaptation", "always_active": False},
            {"type": "chat", "priority": 3, "description": "General conversation handling", "always_active": False},
            {"type": "aggregator", "priority": 4, "description": "Response aggregation and generation", "always_active": True},
        ],
        "total_agents": 7,
    }
