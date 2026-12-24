"""
Solace-AI Orchestrator Service - API Endpoints.
Chat endpoints, WebSocket handler, and REST API for multi-agent orchestration.
"""
from __future__ import annotations
import asyncio
import json
import math
import re
import time
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import partial
from itertools import groupby
from typing import Any, Literal
from uuid import UUID, uuid4
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, field_validator
from starlette.websockets import WebSocketState
import structlog

from .infrastructure.thread_registry import ThreadBinding, ThreadNotOwned, ThreadRegistry, validate_thread_id
from .langgraph import CrisisInfo, OrchestratorGraphBuilder, TurnResult
from .langgraph.crisis_screen import SCREEN_ERROR_RULE_ID, risk_rank, screen_local
from .response.safety_copy import SAFE_FALLBACK_TEXT, crisis_reply_text
from .websocket import (
    MAX_MESSAGE_LENGTH,
    WS_SUBPROTOCOL,
    ClientFrame,
    ClientFrameError,
    SocketOutbox,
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
from solace_infrastructure.runtime.http import mint_id

# Authentication dependencies from shared security library
from solace_security.middleware import (
    AuthenticatedUser,
    AuthenticatedService,
    get_current_user,
    get_current_user_optional,
    get_current_service,
    require_roles,
    require_permissions,
)

logger = structlog.get_logger(__name__)

MAX_BATCH_MESSAGES = 50
INTERNAL_ERROR = "internal_error"
THREAD_REGISTRY_UNAVAILABLE = "thread_registry_unavailable"
# How long a message waits for the registry to say whose thread it names.
THREAD_CHECK_TIMEOUT_SECONDS = 2.0
# The same for a message that shows a risk: a crisis reply is due within 3 s, and the turn itself may take 2.8 s of them.
CRISIS_THREAD_CHECK_SECONDS = 0.15
WS_FOREIGN_THREAD = 4403
# From the parsed body to the answer of a message that gets no turn, or whose turn failed: the search for its risk and
# the wait for its page share this. The page itself goes on after the answer.
CRISIS_ANSWER_SECONDS = 2.8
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
# A longer WebSocket frame is parsed in a thread: to find the texts of a refused one can take seconds.
_LARGE_FRAME = 65_536

# One thread: the screen holds the interpreter lock, so more of them only make the event loop wait longer. Requests
# queue here for one part at a time, so a small refused message does not wait for the whole of a large one.
_refused_screens = ThreadPoolExecutor(max_workers=1, thread_name_prefix="refused-screen")
# Work that outlives its request. asyncio itself keeps only a weak reference to a task.
_background: set[asyncio.Task[Any]] = set()
# The same for calls of the thread registry. No page depends on one, so a stop does not wait for them.
_registry_calls: set[asyncio.Task[Any]] = set()

_PART_SEPARATOR = " . "

# A message that gets no turn, and its session id.
_Refused = tuple[str, str | None]
_Channel = Literal["rest", "ws"]


class _MessageRoute(APIRoute):
    """
    Screens the messages of a body that fails validation, before the 422 (IF-12: no message is refused unscreened).

    Only the routes that depend on ``_message_sender`` do this; the others behave like an ordinary route. The answer
    is the application's own 422 with a ``crisis`` key. A body in which no message is found gets the 422 without it.
    """

    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
        handle = super().get_route_handler()

        async def screened(request: Request) -> Response:
            try:
                return await handle(request)
            except RequestValidationError as exc:
                sender = getattr(request.state, "message_sender", None)
                if sender is None:  # no such route, or the body was no JSON
                    raise
                messages = _sent_messages(exc.body)
                if not messages:  # "crisis": null would say that something was screened
                    logger.warning("chat_refused_body_not_screened", reason="no_message_found")
                    raise
                user_id, graph_builder, answer_by = sender
                crisis = await _crisis_of_refused(graph_builder, user_id, messages, answer_by)
                answer = await request.app.exception_handlers[RequestValidationError](request, exc)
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


def get_graph_builder(request: Request) -> OrchestratorGraphBuilder:
    """Dependency to get the graph builder from app state."""
    if not hasattr(request.app.state, "graph_builder"):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Graph builder not initialized")
    return request.app.state.graph_builder


def get_thread_registry(request: Request) -> ThreadRegistry | None:
    """Dependency to get the thread registry from app state. None counts as a registry that does not answer."""
    return getattr(request.app.state, "thread_registry", None)


async def _answer_by() -> float:
    """When a crisis answer to this request is due. The same value for every dependency of the request."""
    return time.monotonic() + CRISIS_ANSWER_SECONDS


def _message_sender(
    request: Request,
    answer_by: float = Depends(_answer_by),
    current_user: AuthenticatedUser = Depends(get_current_user),
    graph_builder: OrchestratorGraphBuilder = Depends(get_graph_builder),
) -> None:
    """Who sent the messages of this request, for ``_MessageRoute``. Dependencies run before the body is validated."""
    request.state.message_sender = (current_user.user_id, graph_builder, answer_by)


def _request_id() -> str:
    """The id that the runtime bound for this request, or a new one."""
    return structlog.contextvars.get_contextvars().get("request_id") or mint_id()


def _sent_messages(body: Any) -> list[_Refused]:
    """Every message of a body that failed validation, with its session id when that is usable."""
    if isinstance(body, bytes):  # FastAPI does not parse a body without a JSON content type
        try:
            body = json.loads(body)
        except (ValueError, RecursionError):
            return []
    found = []
    for item in body if isinstance(body, list) else [body]:
        if not isinstance(item, dict) or not isinstance(item.get("message"), str) or not item["message"]:
            continue
        session_id = item.get("session_id")
        found.append((item["message"], session_id if isinstance(session_id, str) and _is_text(session_id) else None))
    return found


def _local_crisis(message: str) -> CrisisInfo | None:
    """The crisis object of the message alone. Pages nobody."""
    screen = screen_local(message)
    if risk_rank(screen.level) < risk_rank(CrisisLevel.ELEVATED):
        return None
    served = crisis_resource_set(resolve_locale(None))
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

    def __init__(self, session_id: str | None = None) -> None:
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
    search_until = min(time.monotonic() + PAGE_SEARCH_SECONDS, answer_by)
    search = _search(messages)
    urgent = False
    sent: _Refused | None = None
    while not urgent or time.monotonic() < search_until:
        read = loop.run_in_executor(_refused_screens, next, search, None)
        await asyncio.wait({read}, timeout=max(0.0, search_until - time.monotonic()) if urgent else None)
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
) -> CrisisInfo | None:
    """
    Screen messages that get no turn, and page for the most urgent one. Each message comes with its session id.

    One refusal is one page, however many messages it had. When the page fails, or is not done at ``answer_by``, the
    crisis object is still returned. A client that leaves does not stop the page.
    """
    return await asyncio.shield(_in_background(_page_refused(graph_builder, user_id, messages, answer_by, turn_id,
                                                                channel)))


async def _page_refused(
    graph_builder: OrchestratorGraphBuilder,
    user_id: str,
    messages: list[_Refused],
    answer_by: float,
    turn_id: UUID | None = None,
    channel: _Channel = "rest",
) -> CrisisInfo | None:
    """The work of ``_crisis_of_refused``."""
    sent: _Refused | None = messages[0]
    if len(messages) > 1 or len(messages[0][0]) > MAX_MESSAGE_LENGTH:
        try:
            sent = await _most_urgent(messages, answer_by)
        except Exception as e:  # logged here: when the client has left, nobody reads the outcome
            logger.critical("orchestrator_refused_message_not_paged", error_type=type(e).__name__,
                            turn_id=str(turn_id) if turn_id else None)
            raise
    if sent is None:
        return None
    message, session_id = sent
    page = _in_background(_page(graph_builder, user_id, session_id, message, turn_id or UUID(mint_id()), channel))
    await asyncio.wait({page}, timeout=max(0.0, answer_by - time.monotonic()))
    return page.result() if page.done() else _local_crisis(message)


async def _page(
    graph_builder: OrchestratorGraphBuilder,
    user_id: str,
    session_id: str | None,
    message: str,
    turn_id: UUID,
    channel: _Channel,
) -> CrisisInfo | None:
    """Page for one message, and return its crisis object also when the page fails."""
    try:
        return await graph_builder.crisis_for_refused_message(
            user_id=user_id, session_id=session_id or str(uuid4()), message=message, turn_id=turn_id, channel=channel
        )
    except Exception as e:
        logger.critical("orchestrator_refused_message_not_paged", error_type=type(e).__name__, turn_id=str(turn_id))
        return _local_crisis(message)


async def _refusal(
    status_code: int,
    code: str,
    message: str,
    graph_builder: OrchestratorGraphBuilder,
    user_id: str,
    messages: list[ChatMessageRequest],
    answer_by: float,
) -> JSONResponse:
    """The IF-12 error body of a request whose messages get no turn, after they are screened."""
    crisis = await _crisis_of_refused(graph_builder, user_id, [(m.message, m.session_id) for m in messages], answer_by)
    logger.info("chat_request_refused", code=code, crisis_level=crisis.level if crisis else None)
    return _error(status_code, code, message, crisis=crisis.to_dict() if crisis else None)


def _error(status_code: int, code: str, message: str, **more: Any) -> JSONResponse:
    """The IF-12 error body."""
    return JSONResponse({"error": {"code": code, "message": message, "request_id": _request_id()}, **more},
                        status_code=status_code)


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
    return _Lookup(_in_background(bind(), _registry_calls), time.monotonic())


async def _wait_until(calls: Iterable[asyncio.Task[Any]], end: float) -> set[asyncio.Task[Any]]:
    """
    The calls that are not done at ``end``.

    Not ``asyncio.wait_for``: that waits until a call it gives up has cleaned up its connection, which can take a minute
    while the database is silent.
    """
    running = {call for call in calls if not call.done()}
    if running:
        _, running = await asyncio.wait(running, timeout=max(0.0, end - time.monotonic()))
    return running


def _shows_risk(texts: list[str]) -> bool:
    """Whether one of the texts is ELEVATED or above."""
    return any(risk_rank(screen_local(text).level) >= risk_rank(CrisisLevel.ELEVATED) for text in texts)


async def _verified(lookups: list[_Lookup], texts: list[str]) -> list[bool]:
    """
    For each lookup, whether the thread is the user's. False when the registry has failed or is too slow.

    The texts are the messages that wait for it. When one of them shows a risk, none waits longer than
    ``CRISIS_THREAD_CHECK_SECONDS``: an outage of the database must not hold up a crisis reply (R-17).

    Raises:
        ThreadNotOwned: One of the threads is not the user's.
    """
    if not lookups:
        return []
    calls, started = {lookup.call for lookup in lookups}, min(lookup.started for lookup in lookups)
    try:
        late = await _wait_until(calls, started + CRISIS_THREAD_CHECK_SECONDS)
        _refuse_foreign(calls)
        # Only a slow lookup costs a second screen, and not on the event loop.
        if late and not await asyncio.to_thread(_shows_risk, texts):
            await _wait_until(late, started + THREAD_CHECK_TIMEOUT_SECONDS)
        _refuse_foreign(calls)  # again: an answer that came during the screen or the longer wait counts too
        failures = {_failure(call) for call in calls} - {None}
        if failures:
            logger.error("thread_registry_unavailable", error_types=sorted(failures))
        return [lookup.call.done() and not lookup.failed for lookup in lookups]
    finally:
        for call in calls:
            call.cancel()  # nothing happens to a call that is done


def _refuse_foreign(calls: Iterable[asyncio.Task[Any]]) -> None:
    for call in calls:
        if call.done() and not call.cancelled() and isinstance(call.exception(), ThreadNotOwned):
            raise ThreadNotOwned


def _failure(call: asyncio.Task[Any]) -> str | None:
    """The class of what went wrong, for the log: the text of an exception can quote an id."""
    if not call.done():
        return TimeoutError.__name__
    if call.cancelled():
        return asyncio.CancelledError.__name__
    return type(call.exception()).__name__ if call.exception() is not None else None


@dataclass(frozen=True)
class _Place:
    """Where the turn of one message runs. ``verified`` is False for a stand-in for a thread that was not checked."""
    thread_id: str
    session_id: str
    verified: bool

    @property
    def degraded(self) -> list[str]:
        return [] if self.verified else [THREAD_REGISTRY_UNAVAILABLE]


async def _places(
    graph_builder: OrchestratorGraphBuilder,
    registry: ThreadRegistry | None,
    user_id: str,
    messages: list[ChatMessageRequest],
    answer_by: float,
) -> list[_Place]:
    """
    The thread and the session of every message; new ones where the client names none.

    When the registry does not answer in time, the turn gets a new thread: it is never refused for that, and never runs
    on a thread whose owner is not known. No turn has started yet, so a client that leaves here is paged for here.

    Raises:
        ThreadNotOwned: One of the threads is not the user's.
    """
    wanted = [(sent.thread_id or str(uuid4()), sent.session_id or str(uuid4())) for sent in messages]
    lookups: dict[str, _Lookup] = {}
    for thread_id, session_id in wanted:
        if thread_id not in lookups:
            lookups[thread_id] = _look_up(registry, user_id, thread_id, session_id, "rest")
    try:
        found = await _verified(list(lookups.values()), [sent.message for sent in messages])
    except asyncio.CancelledError:
        refused = [(m.message, m.session_id) for m in messages]
        _in_background(_page_refused(graph_builder, user_id, refused, answer_by))
        raise
    theirs = {thread_id for thread_id, verified in zip(lookups, found, strict=True) if verified}
    return [_Place(thread_id if thread_id in theirs else str(uuid4()), session_id, thread_id in theirs)
            for thread_id, session_id in wanted]


async def _run_turn(
    graph_builder: OrchestratorGraphBuilder,
    registry: ThreadRegistry | None,
    user_id: str,
    place: _Place,
    message: str,
    turn_id: UUID,
    channel: _Channel,
) -> TurnResult:
    """Run the turn of a message at its place, and note it in the registry. The answer does not wait for the note."""
    answered = False
    try:
        result = await graph_builder.run_turn(
            user_id=user_id, thread_id=place.thread_id, session_id=place.session_id, message=message, turn_id=turn_id,
            channel=channel,
        )
        answered = True
        return result
    finally:
        # A turn that failed, or whose client left, has a checkpoint too.
        if registry is not None and not place.verified:
            _in_background(_bind_stand_in(registry, user_id, place, channel, turn_id if answered else None),
                           _registry_calls)
        elif registry is not None and answered:
            _in_background(registry.record_turn(place.thread_id, user_id, turn_id), _registry_calls)


async def _bind_stand_in(
    registry: ThreadRegistry, user_id: str, place: _Place, channel: _Channel, turn_id: UUID | None
) -> None:
    """
    Make the thread that stood in for an unverified one the user's. Without this they could not read its history, and an
    erasure that goes by the registry would miss its checkpoint. One try only.
    """
    try:
        await registry.bind_or_verify(
            thread_id=place.thread_id, user_id=user_id, session_id=place.session_id, channel=channel
        )
    except Exception as e:
        logger.warning("thread_stand_in_not_bound", error_type=type(e).__name__)
        return
    if turn_id is not None:
        await registry.record_turn(place.thread_id, user_id, turn_id)


async def _answer(
    graph_builder: OrchestratorGraphBuilder,
    registry: ThreadRegistry | None,
    user_id: str,
    sent: ChatMessageRequest,
    answer_by: float,
    place: _Place,
) -> ChatMessageResponse:
    """Run the turn of one message. When it raises, the answer still depends on what the message says."""
    turn_id = UUID(mint_id())
    thread_id, session_id = place.thread_id, place.session_id
    try:
        result = await _run_turn(graph_builder, registry, user_id, place, sent.message, turn_id, "rest")
        response, crisis, agents = result.response_text, result.crisis, result.agents
        degraded = [*place.degraded, *result.degraded]
    except Exception:
        logger.error("chat_turn_failed", turn_id=str(turn_id), exc_info=True)
        crisis = await _crisis_of_refused(graph_builder, user_id, [(sent.message, session_id)], answer_by, turn_id)
        response = crisis_reply_text(crisis.level, crisis.resources) if crisis else SAFE_FALLBACK_TEXT
        agents, degraded = [], [*place.degraded, INTERNAL_ERROR]
    return ChatMessageResponse(
        response=response,
        thread_id=thread_id,
        session_id=session_id,
        turn_id=str(turn_id),
        crisis=crisis.to_dict() if crisis else None,
        degraded=degraded,
        agents=agents,
        request_id=_request_id(),
    )


@router.post("/chat", response_model=ChatMessageResponse, summary="Process chat message",
             dependencies=[Depends(_message_sender)])
async def process_chat_message(
    request_data: ChatMessageRequest,
    answer_by: float = Depends(_answer_by),
    current_user: AuthenticatedUser = Depends(get_current_user),
    graph_builder: OrchestratorGraphBuilder = Depends(get_graph_builder),
    registry: ThreadRegistry | None = Depends(get_thread_registry),
) -> Any:
    """
    Process a message of the authenticated user through the multi-agent orchestration system.

    The turn screens the message and pages a clinician for a crisis before the graph runs. A failure inside the turn
    is a 200 with ``degraded``, and with crisis resources when the message calls for them.
    """
    start_time = time.perf_counter()
    logger.info("chat_request_received", user_id=current_user.user_id, message_length=len(request_data.message))
    try:
        [place] = await _places(graph_builder, registry, current_user.user_id, [request_data], answer_by)
    except ThreadNotOwned:
        return await _refusal(status.HTTP_404_NOT_FOUND, "THREAD_NOT_FOUND", "Thread not found", graph_builder,
                              current_user.user_id, [request_data], answer_by)
    answer = await _answer(graph_builder, registry, current_user.user_id, request_data, answer_by, place)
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
    if not validate_thread_id(thread_id, user_id):
        return _thread_not_found()
    try:
        if registry is None:
            raise LookupError("no thread registry")
        lookup = _in_background(registry.get_binding(thread_id, user_id), _registry_calls)
        try:
            if await _wait_until([lookup], time.monotonic() + THREAD_CHECK_TIMEOUT_SECONDS) or lookup.cancelled():
                raise TimeoutError
        finally:
            lookup.cancel()  # nothing happens to a call that is done
        if lookup.result() is None:
            return _thread_not_found()
        with acting_as_user(user_id):
            messages = await graph_builder.get_thread_messages(thread_id, limit=limit)
    except Exception as e:
        # The thread is the caller's or its owner is not known: a lost key or a damaged checkpoint is no "not found".
        logger.error("history_unavailable", error_type=type(e).__name__)
        return _error(status.HTTP_503_SERVICE_UNAVAILABLE, "HISTORY_UNAVAILABLE", "The history cannot be read right now")
    return ConversationHistoryResponse(
        thread_id=thread_id,
        messages=messages,
        message_count=len(messages),
        last_activity=messages[-1].get("timestamp") if messages else None,
    )


def _thread_not_found() -> JSONResponse:
    """The 404 of a request without a message."""
    return _error(status.HTTP_404_NOT_FOUND, "THREAD_NOT_FOUND", "Thread not found")


def _ws_thread_id(user_id: str, session_id: str) -> str:
    """API-1: derive a STABLE, user-scoped LangGraph thread id for a WS session.

    A fresh uuid per connection destroyed conversation continuity on every reconnect
    (LangGraph checkpoints by thread_id). Keying on (user_id, session_id) makes
    reconnects resume the same thread, while scoping to the authenticated user keeps
    a different user presenting the same session_id from resuming someone else's
    conversation (the isolation the fresh uuid used to provide).
    """
    return f"{user_id}:{session_id}"


async def _ws_refused(
    graph_builder: OrchestratorGraphBuilder,
    user_id: str,
    session_id: str,
    texts: list[str],
    answer_by: float,
    turn_id: UUID | None = None,
) -> list[dict[str, Any]]:
    """Screen texts that get no turn and page for them. The ``safety.alert`` frame to send first, when there is one."""
    if not texts:
        return []
    messages: list[_Refused] = [(text, session_id) for text in texts]
    crisis = await _crisis_of_refused(graph_builder, user_id, messages, answer_by, turn_id, "ws")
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


class _WsThreadRefusedError(Exception):
    """The socket or a frame names a thread that is not the user's. ``alert`` is what to send before the close."""

    def __init__(self, alert: list[dict[str, Any]]) -> None:
        super().__init__("foreign thread")
        self.alert = alert


class _WsThreads:
    """The threads of one socket: its own, which is bound once, and any other one that a frame names."""

    def __init__(self, registry: ThreadRegistry | None, user_id: str, session_id: str, thread_id: str) -> None:
        """Start to bind the socket's own thread."""
        self.registry, self._user_id, self._session_id, self._own = registry, user_id, session_id, thread_id
        self._own_lookup = self._look_up(thread_id)

    def _look_up(self, thread_id: str) -> _Lookup:
        return _look_up(self.registry, self._user_id, thread_id, self._session_id, "ws")

    async def handshake(self) -> None:
        """
        Give the registry a moment for the socket's own thread. Its first frame takes over a lookup that needs longer.

        Raises:
            _WsThreadRefusedError: The user cannot have a thread for this session.
        """
        call = self._own_lookup.call
        await _wait_until([call], self._own_lookup.started + CRISIS_THREAD_CHECK_SECONDS)
        try:
            _refuse_foreign([call])
        except ThreadNotOwned:
            raise _WsThreadRefusedError([]) from None

    async def place(self, named: str | None, text: str) -> _Place:
        """
        Where the message ``text`` runs: on the thread that its frame names, or on the socket's own.

        Raises:
            ThreadNotOwned: The thread is not the user's.
        """
        thread_id = named or self._own
        if thread_id != self._own:
            lookup = self._look_up(thread_id)
        else:
            if self._own_lookup.failed:
                self._own_lookup = self._look_up(thread_id)
            lookup = self._own_lookup
        [verified] = await _verified([lookup], [text])
        return _Place(thread_id if verified else str(uuid4()), self._session_id, verified)

    def close(self) -> None:
        self._own_lookup.call.cancel()


async def _ws_answer(
    graph_builder: OrchestratorGraphBuilder, user_id: str, session_id: str, threads: _WsThreads, raw: str
) -> list[dict[str, Any]]:
    """
    The server frames that answer one client frame, ``safety.alert`` first. A chat message is one turn.

    Raises:
        _WsThreadRefusedError: The frame names a thread that is not the user's. Its text has been screened.
    """
    answer_by = time.monotonic() + CRISIS_ANSWER_SECONDS
    try:
        frame, named = await _parsed_frame(raw)
    except ClientFrameError as refusal:
        alert = await _ws_refused(graph_builder, user_id, session_id, refusal.texts, answer_by)
        logger.info("websocket_frame_refused", code=refusal.code, crisis=bool(alert))
        return [*alert, error_frame(refusal.code, str(refusal))]
    if frame.type == "ping":
        return [{"type": "pong"}]
    turn_id = UUID(mint_id())
    try:
        place = await threads.place(named, frame.content)
    except ThreadNotOwned:
        alert = await _ws_refused(graph_builder, user_id, session_id, [frame.content], answer_by, turn_id)
        raise _WsThreadRefusedError(alert) from None
    except asyncio.CancelledError:
        _in_background(_page_refused(graph_builder, user_id, [(frame.content, session_id)], answer_by, turn_id, "ws"))
        raise
    try:
        result = await _run_turn(graph_builder, threads.registry, user_id, place, frame.content, turn_id, "ws")
    except Exception as e:
        # The type only: an exception can quote the message.
        logger.error("websocket_turn_failed", turn_id=str(turn_id), error_type=type(e).__name__)
        alert = await _ws_refused(graph_builder, user_id, session_id, [frame.content], answer_by, turn_id)
        return [*alert, error_frame("INTERNAL", "The message could not be processed")]
    result = replace(result, degraded=[*place.degraded, *result.degraded])
    reply = chat_response_frame(result, thread_id=place.thread_id, client_message_id=frame.client_message_id)
    return [*([safety_alert_frame(result.crisis)] if result.crisis else []), reply]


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

    def __init__(self, websocket: WebSocket) -> None:
        # With the time at which each was read, and None after the last one.
        self._frames: asyncio.Queue[tuple[str, float] | None] = asyncio.Queue(_UNREAD_FRAMES_HELD)
        # In a set of its own: a stop of the service does not wait for a client.
        self._reader = _in_background(self._read(websocket), set())

    async def _read(self, websocket: WebSocket) -> None:
        with suppress(WebSocketDisconnect):
            while websocket.client_state is WebSocketState.CONNECTED:
                raw = await receive_frame(websocket)
                await self._frames.put((raw, time.monotonic()))
        await self._frames.put(None)

    async def _next(self, end: float) -> tuple[str, float] | None:
        """The next frame. None when there is none by ``end``, or no more can come."""
        with suppress(asyncio.QueueEmpty):
            return self._frames.get_nowait()
        if not self._reader.done():
            with suppress(TimeoutError):
                return await asyncio.wait_for(self._frames.get(), end - time.monotonic())
        return None

    async def texts(self, wait: float) -> tuple[list[str], float]:
        """
        The texts of the next messages, and when the first of them was read.

        Empty when no message comes within ``wait`` seconds; with 0 only what has been read already counts.
        """
        end = time.monotonic() + wait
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
            if texts or time.monotonic() >= end:
                break
        if messages:
            logger.warning("websocket_messages_left_behind", count=messages)
        return texts, since

    def stop(self) -> None:
        self._reader.cancel()


async def _ws_screen_unread(
    unread: _Unread, outbox: SocketOutbox, graph_builder: OrchestratorGraphBuilder, user_id: str, session_id: str
) -> None:
    """
    Screen the unread messages until there are none, and page for the most urgent one of those that came together.

    Nobody waits for an answer. The ``safety.alert`` goes to this socket when it is still open, and to a client that
    comes back.
    """
    until, wait = time.monotonic() + UNREAD_LIMIT_SECONDS, UNREAD_FRAMES_SECONDS
    while True:
        texts, since = await unread.texts(wait)
        if not texts:
            return
        outbox.put(await _ws_refused(graph_builder, user_id, session_id, texts, since + CRISIS_ANSWER_SECONDS))
        with suppress(WebSocketDisconnect, RuntimeError):  # the client is gone, or the socket is closed
            await outbox.flush()
        if time.monotonic() >= until:
            return
        wait = 0.0  # what came during the page has been read


async def _ws_left_behind(
    websocket: WebSocket, outbox: SocketOutbox, graph_builder: OrchestratorGraphBuilder, user_id: str, session_id: str
) -> None:
    """Screen the messages that a client had sent before it was gone. They waited for the turn before them."""
    unread = _Unread(websocket)
    try:
        await _ws_screen_unread(unread, outbox, graph_builder, user_id, session_id)
    finally:
        unread.stop()


async def _ws_close_foreign(
    websocket: WebSocket, outbox: SocketOutbox, graph_builder: OrchestratorGraphBuilder, user_id: str, session_id: str,
    alert: list[dict[str, Any]],
) -> None:
    """
    Close the socket with 4403. First come ``alert`` and the screen of the messages that still wait in it.

    The client can write until it hears of the close, so the socket is read all the time. A close ends only when what the
    client wrote before is read, so that is screened next to it.
    """
    logger.warning("websocket_thread_refused", crisis=bool(alert))
    unread = _Unread(websocket)
    try:
        with suppress(WebSocketDisconnect, RuntimeError):  # the client is gone
            outbox.put(alert)
            await outbox.flush()
        await _ws_screen_unread(unread, outbox, graph_builder, user_id, session_id)
        # It fails when the client is gone, and then there is nothing to close.
        closing = _in_background(websocket.close(code=WS_FOREIGN_THREAD, reason="Thread not found"), set())
        running = {closing}
        while running:
            await _ws_screen_unread(unread, outbox, graph_builder, user_id, session_id)
            _, running = await asyncio.wait(running, timeout=UNREAD_BATCH_SECONDS)
        await _ws_screen_unread(unread, outbox, graph_builder, user_id, session_id)
    finally:
        unread.stop()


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
    frame. Client frames are answered in order. For a crisis message ``safety.alert`` comes before the reply, and
    before the error of a frame that is refused.

    A frame runs on the thread that it names, or on the socket's own. For a thread of another user the text is screened
    and the socket is closed with 4403. While the registry does not answer, the socket stays open, and each message gets
    a new thread and the degraded code ``thread_registry_unavailable``.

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
    if access_token := bearer_token(websocket) or token:
        # REV-06 (M1 gate): async validator so a revoked/logged-out token (Redis
        # blacklist) is rejected here too — the sync path silently misses revocations.
        auth_result = await _get_jwt_manager().validate_access_token_async(access_token)
        user_id = auth_result.user_id if auth_result.success and auth_result.payload else None
    if not user_id:
        # Before accept, so a real client sees HTTP 403 and not the close code.
        await websocket.close(code=4401, reason="Authentication failed")
        return

    # A browser drops a socket whose server selects a subprotocol that it did not offer.
    offered = websocket.scope.get("subprotocols") or ()
    await websocket.accept(subprotocol=WS_SUBPROTOCOL if WS_SUBPROTOCOL in offered else None)
    # API-1: stable per (user, session) so reconnects resume the same conversation.
    thread_id = _ws_thread_id(str(user_id), str(session_id))
    connection_id = str(uuid4())
    active_connections: dict[str, set] = getattr(websocket.app.state, "active_connections", {})
    if session_id not in active_connections:
        active_connections[session_id] = set()
    active_connections[session_id].add(connection_id)
    logger.info(
        "websocket_connected",
        session_id=session_id,
        user_id=user_id,
        connection_id=connection_id,
        thread_id=thread_id,
    )
    graph_builder: OrchestratorGraphBuilder | None = getattr(websocket.app.state, "graph_builder", None)
    # Timeout for receiving messages — close zombie connections after 5 min idle
    ws_receive_timeout = 300.0  # seconds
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
    outbox = SocketOutbox(websocket, getattr(websocket.app.state, "replay_buffer", None), thread_id, cursor)
    follower: asyncio.Task[Any] | None = None
    threads: _WsThreads | None = None
    refused: _WsThreadRefusedError | None = None
    try:
        await websocket.send_json({
            "type": "connected",
            "session_id": session_id,
            "thread_id": thread_id,
            "connection_id": connection_id,
        })
        if not graph_builder:
            await websocket.send_json(error_frame("INTERNAL", "Service not ready"))
            await websocket.close(code=1011)
            return
        threads = _WsThreads(getattr(websocket.app.state, "thread_registry", None), str(user_id), session_id, thread_id)
        await threads.handshake()
        # REV-23: on reconnect, replay the outbound tail the client missed BEFORE
        # resuming live streaming.
        await outbox.flush()
        follower = _in_background(outbox.follow())
        while True:
            try:
                raw = await asyncio.wait_for(receive_frame(websocket), timeout=ws_receive_timeout)
            except asyncio.TimeoutError:
                logger.info(
                    "websocket_idle_timeout",
                    session_id=session_id,
                    connection_id=connection_id,
                    timeout_seconds=ws_receive_timeout,
                )
                await websocket.close(code=1000, reason="Idle timeout")
                return
            with acting_as_user(user_id):
                frames = await _ws_answer(graph_builder, user_id, session_id, threads, raw)
            outbox.put(frames)
            await outbox.flush()
    except WebSocketDisconnect:
        logger.info("websocket_disconnected", session_id=session_id, connection_id=connection_id)
    except _WsThreadRefusedError as e:
        refused = e
    except Exception as e:
        # The type only: an exception can quote a message.
        logger.error("websocket_error", error_type=type(e).__name__, session_id=session_id)
    finally:
        outbox.close()
        if follower:
            follower.cancel()
        if threads:
            threads.close()
        if session_id in active_connections:
            active_connections[session_id].discard(connection_id)
            if not active_connections[session_id]:
                del active_connections[session_id]
    if graph_builder and refused:
        await _ws_close_foreign(websocket, outbox, graph_builder, user_id, session_id, refused.alert)
    elif graph_builder:
        await _ws_left_behind(websocket, outbox, graph_builder, user_id, session_id)


@router.post("/batch", response_model=list[ChatMessageResponse], summary="Process batch of messages",
             dependencies=[Depends(_message_sender)])
async def process_batch_messages(
    messages: list[ChatMessageRequest],
    answer_by: float = Depends(_answer_by),
    current_user: AuthenticatedUser = Depends(get_current_user),
    graph_builder: OrchestratorGraphBuilder = Depends(get_graph_builder),
    registry: ThreadRegistry | None = Depends(get_thread_registry),
) -> Any:
    """
    Process a batch of chat messages of the authenticated user in parallel.

    Each message is a turn of its own, like in ``/chat``. A batch that is refused runs no turn at all.
    """
    user_id = current_user.user_id
    if len(messages) > MAX_BATCH_MESSAGES:
        return await _refusal(status.HTTP_400_BAD_REQUEST, "BATCH_TOO_LARGE",
                              f"Maximum {MAX_BATCH_MESSAGES} messages per batch", graph_builder, user_id, messages,
                              answer_by)
    try:
        places = await _places(graph_builder, registry, user_id, messages, answer_by)
    except ThreadNotOwned:
        return await _refusal(status.HTTP_404_NOT_FOUND, "THREAD_NOT_FOUND", "Thread not found", graph_builder,
                              user_id, messages, answer_by)
    return await asyncio.gather(
        *(_answer(graph_builder, registry, user_id, sent, answer_by, place)
          for sent, place in zip(messages, places, strict=True))
    )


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
