"""
Solace-AI Orchestrator Service - FastAPI Application Entry Point.
LangGraph-based multi-agent orchestration with WebSocket support.

The app is built by the IF-01 runtime (``create_service_app``): logging, the strict start-up
guards, the uniform error bodies, ``/live`` ``/ready`` ``/health`` ``/metrics``, the request
context, the rate limiter and, because the orchestrator is an edge service, CORS from
``CORS_ALLOWED_ORIGINS``. The lifespan is bracketed by ``service_runtime`` and registers every
service-owned stop with ``runtime.register_shutdown``. A chat message that the rate limiter refuses
is screened here all the same, and a crisis pages.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import partial
from typing import Any
from uuid import UUID

import httpx
import structlog
from fastapi import FastAPI, HTTPException, Request, status
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from services.shared.infrastructure.llm_client import LLMClientSettings, UnifiedLLMClient
from solace_common.peer_http import peer_limits
from solace_infrastructure.gdpr.consumer import (
    erasure_group_id,
    register_user_erasure_consumer,
    watch_late_consumer,
)
from solace_infrastructure.runtime import (
    ServiceRuntime,
    ServiceRuntimeSpec,
    StartupDependencyError,
    create_service_app,
    service_runtime,
)
from solace_infrastructure.runtime.http import spec_is_strict
from solace_security.middleware import _bearer_scheme, get_current_user
from solace_security.production_guards import is_strict_environment
from solace_security.rate_limit import RefusedBodyReader, set_refused_message_hook

from .agents import configure_agent_runtime
from .agents.chat_agent import configure_chat_agent_llm
from .api import (
    CRISIS_ANSWER_SECONDS,
    MAX_MESSAGE_LENGTH,
    NOT_SCREENED_FAILED,
    NOT_SCREENED_NO_MESSAGE,
    NOT_SCREENED_NO_PLACE,
    PAGE_SEARCH_SECONDS,
    RATE_LIMIT_EXCEEDED,
    _AuditTrail,
    _background,
    _crisis_of_refused,
    _on_message,
    _sent_messages,
    _trail,
    _trail_of,
    _usage_events,
    finish_audit_rows,
    finish_memory_writes,
    finish_usage_events,
    note_messages_left_at_stop,
    router,
)
from .config import ServiceEndpoints
from .events import get_event_bus
from .infrastructure.clients import ServiceClientFactory, assert_peer_endpoints
from .infrastructure.event_bridge import KafkaEventBridge, initialize_event_bridge
from .infrastructure.thread_registry import (
    CloseSockets,
    build_orchestrator_erasure,
    close_user_sockets,
    create_thread_registry,
)
from .langgraph import OrchestratorGraphBuilder
from .langgraph.memory_node import MemoryTurnWriter
from .langgraph.supervisor import configure_supervisor_llm
from .websocket import WS_TOKEN_EXPIRED, WsLimiter

logger = structlog.get_logger(__name__)

SERVICE_NAME = "orchestrator-service"
API_PREFIX = "/api/v1/orchestrator"
PEER_CHECK_TIMEOUT_SECONDS = 1.0
# A refused message whose screen is not done this long after its answer was due gets the plain 429.
_LATE_SCREEN_GRACE_SECONDS = 0.2
# A body with one message of MAX_MESSAGE_LENGTH fits in this, also with every character escaped (12 bytes for one
# outside the basic plane).
SMALL_REFUSED_BODY_BYTES = 65_536
# How many refused requests with more than one short message may be in progress at once, over all users. They share the
# one screening thread. A large one holds up to SPEC.max_request_body_bytes, some 5 MB of memory in the worst case. The
# small ones have places of their own, so that large bodies cannot keep out an ordinary batch.
MAX_LARGE_REFUSED_SCREENS = 16
MAX_SMALL_REFUSED_SCREENS = 64
# How fast large refused bodies are parsed, over all users, and how much of that may be used at once. To parse 1 MiB can
# hold the event loop for some 200 ms, and a thread does not help: the parser keeps the interpreter lock.
LARGE_REFUSED_BYTES_PER_SECOND = 1_048_576
LARGE_REFUSED_BURST_SECONDS = 2.0
# How long a stop waits for the refused messages that are still screened; under the 5 s that the runtime gives a step.
REFUSED_SCREENS_STOP_SECONDS = 4.0


class OrchestratorAppSettings(BaseSettings):
    """Orchestrator service application configuration."""

    service_name: str = Field(default=SERVICE_NAME)
    version: str = Field(default="1.0.0")
    environment: str = Field(default="development")
    debug: bool = Field(default=False)
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    log_level: str = Field(default="INFO")
    request_timeout_ms: int = Field(default=60000)
    websocket_timeout_ms: int = Field(default=300000)
    max_connections: int = Field(default=1000)
    enable_metrics: bool = Field(default=True)
    enable_tracing: bool = Field(default=True)
    # REV-23: server-side replay of the outbound WS message tail on reconnect.
    # OFF by default (feature is inert unless a replay buffer is wired). In-memory
    # store only, so it is refused in staging and production (MVP-294): a client reads the history instead.
    enable_ws_replay: bool = Field(default=False)
    ws_replay_buffer_size: int = Field(default=100, ge=1)
    ws_max_per_user: int = Field(default=3, ge=1)
    ws_max_frame_bytes: int = Field(default=8192, ge=1)
    ws_messages_per_minute: int = Field(default=30, ge=1)
    model_config = SettingsConfigDict(env_prefix="ORCHESTRATOR_", env_file=".env", extra="ignore")


_SETTINGS = OrchestratorAppSettings()

SPEC = ServiceRuntimeSpec(
    service_name=SERVICE_NAME,
    environment=_SETTINGS.environment,
    version=_SETTINGS.version,
    log_level=_SETTINGS.log_level,
    debug=_SETTINGS.debug,
    uses_postgres=True,
    uses_redis=True,
    event_plane="publish_consume",
    handles_phi=True,
    audited=True,
    rate_limited=True,
    edge=True,
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Compose the orchestrator inside the IF-01 runtime; every stop is a registered closer."""
    async with service_runtime(app, SPEC) as runtime:
        assert_peer_endpoints(SPEC.environment)
        settings = OrchestratorAppSettings()
        assert_replay_allowed(environment=settings.environment, enable_ws_replay=settings.enable_ws_replay)

        # Missing provider keys disable the LLM outside strict; in strict, initialize raises.
        llm_client = UnifiedLLMClient(LLMClientSettings(service_environment=settings.environment))
        await llm_client.initialize()
        runtime.register_shutdown("llm_client", llm_client.shutdown)
        configure_chat_agent_llm(llm_client)
        configure_supervisor_llm(llm_client)

        app.state.thread_registry = await create_thread_registry(runtime)
        app.state.ws_limiter = create_ws_limiter(runtime, settings)
        # Before every closer that still pages at shutdown, so before the graph, which it gets when that is built.
        graph_built: asyncio.Future[OrchestratorGraphBuilder] = asyncio.get_running_loop().create_future()
        _register_erasure(runtime, app, graph_built,
                          close_sockets=partial(app.state.ws_limiter.close_user, code=WS_TOKEN_EXPIRED))
        # Before the graph, so that it closes after the graph's own closers.
        agent_clients = ServiceClientFactory()
        runtime.register_shutdown("agent_clients", agent_clients.close_all)
        configure_agent_runtime(clients=agent_clients, threads=app.state.thread_registry)
        app.state.memory_writer = MemoryTurnWriter(agent_clients.agent_client("memory-service"))
        # Before the closers of all that still works on a message, so that it runs after them.
        runtime.register_shutdown("audit_rows", finish_audit_rows)
        # Registered after agent_clients, so it runs before the clients close.
        runtime.register_shutdown("memory_writes", finish_memory_writes)

        # After the LLM is configured: the graph keeps the supervisor's client that it is built with.
        graph_builder = await OrchestratorGraphBuilder.from_runtime(runtime)
        graph_built.set_result(graph_builder)
        # Closers run in reverse order: this one before the graph sends its last pages.
        runtime.register_shutdown("refused_screens", _finish_refused_screens)
        app.state.graph_builder = graph_builder
        app.state.compiled_graph = graph_builder.get_compiled_graph()
        app.state.llm_client = llm_client
        app.state.active_connections = {}
        # REV-23: attach the outbound-tail replay buffer only when enabled, so the WS
        # handler stays inert (existing behaviour) by default.
        app.state.replay_buffer = _replay_buffer(settings)

        event_bridge = await initialize_event_bridge(
            event_bus=get_event_bus(), postgres_pool=runtime.pg_pool
        )
        app.state.event_bridge = event_bridge
        runtime.register_shutdown("event_bridge", partial(_stop_event_bridge, event_bridge))

        peer_http = httpx.AsyncClient(timeout=PEER_CHECK_TIMEOUT_SECONDS, limits=peer_limits())
        runtime.register_shutdown("peer_http", peer_http.aclose)
        register_orchestrator_readiness(
            runtime,
            graph_builder=graph_builder,
            llm_client=llm_client,
            http=peer_http,
            endpoints=ServiceEndpoints(),
        )

        logger.info(
            "orchestrator_service_started",
            checkpointing=graph_builder.get_checkpointer() is not None,
            llm_available=llm_client.is_available,
            ws_replay=app.state.replay_buffer is not None,
        )
        yield


async def _stop_event_bridge(bridge: KafkaEventBridge) -> None:
    """Stop the bridge, once the events that analytics still gets have had their moment.

    One closer and not two: the grace of a stop has room for each of them (docker-compose.yml, ``stop_grace_period``).
    """
    try:
        await finish_usage_events()
    finally:
        await bridge.stop()


def _register_erasure(
    runtime: ServiceRuntime,
    app: FastAPI,
    graph_built: asyncio.Future[OrchestratorGraphBuilder],
    *,
    close_sockets: CloseSockets | None,
) -> None:
    """Erase the threads of every user whose account is deleted (IF-16, MVP-071).

    ``watch_late_consumer`` registers a stop of the whole event plane, and closers run in reverse
    order. Registered after the graph it would run before the last crisis pages, which would be lost.
    """
    if runtime.event_plane is None:  # strict does not start without it
        logger.warning("user_erasure_unavailable", hint="no event plane; development and test only")
        return
    register_user_erasure_consumer(
        runtime.event_plane,
        service_name=SERVICE_NAME,
        erasure=build_orchestrator_erasure(
            registry=app.state.thread_registry, graph_builder=graph_built, close_sockets=close_sockets,
            forget_usage=_usage_events.purge_user,
        ),
        purge_caches=partial(_purge_user, app, close_sockets),
    )
    watch_late_consumer(runtime, erasure_group_id(SERVICE_NAME))


async def _purge_user(app: FastAPI, close_sockets: CloseSockets | None, user_id: UUID) -> None:
    """The last step of an erasure: close the sockets that were opened during it, then forget their replies and the
    events of the user. What analytics was still to count was dropped in the first step (``build_orchestrator_erasure``)
    and is dropped once more.

    A crisis page of the user that still waits for the event plane stays: it must reach a clinician.
    """
    _usage_events.purge_user(user_id)
    try:
        await close_user_sockets(close_sockets, str(user_id))
    finally:
        replay_buffer = getattr(app.state, "replay_buffer", None)
        if replay_buffer is not None:
            replay_buffer.drop_user(str(user_id))
        get_event_bus().purge_user(user_id)


def register_orchestrator_readiness(
    runtime: ServiceRuntime,
    *,
    graph_builder: OrchestratorGraphBuilder,
    llm_client: UnifiedLLMClient | None,
    http: httpx.AsyncClient,
    endpoints: ServiceEndpoints,
) -> None:
    """Add the orchestrator's own checks to ``/ready`` (MVP-160).

    Only ``graph`` is critical. Without the LLM or a peer, a crisis message is still screened here
    and still pages, so their checks are reported and do not take the service out of traffic. The
    datastores and the event plane are checked by the runtime.
    """

    async def graph() -> tuple[bool, str]:
        try:
            graph_builder.get_compiled_graph()
        except Exception as exc:
            return False, f"graph: {type(exc).__name__}"
        return True, "ok"

    async def no_llm() -> tuple[bool, str]:
        return False, "llm: disabled"

    runtime.register_readiness_check("graph", graph, critical=True)
    runtime.register_readiness_check("llm", no_llm if llm_client is None else llm_client.readiness, critical=False)
    for peer, url in (
        ("safety-service", endpoints.safety_service_url),
        ("therapy-service", endpoints.therapy_service_url),
        ("diagnosis-service", endpoints.diagnosis_service_url),
        ("memory-service", endpoints.memory_service_url),
        ("personality-service", endpoints.personality_service_url),
    ):
        runtime.register_readiness_check(f"peer:{peer}", _peer_check(http, url), critical=False)


def _peer_check(http: httpx.AsyncClient, url: str) -> Callable[[], Awaitable[tuple[bool, str]]]:
    """Whether the service at ``url`` answers 200 on ``/live`` in time."""

    async def check() -> tuple[bool, str]:
        try:
            # httpx applies its own timeout to each step of a request, not to the whole of it.
            async with asyncio.timeout(PEER_CHECK_TIMEOUT_SECONDS):
                answer = await http.get(f"{url.rstrip('/')}/live")
        except Exception as exc:
            return False, type(exc).__name__
        return (True, "ok") if answer.status_code == 200 else (False, f"HTTP {answer.status_code}")

    return check


def create_ws_limiter(runtime: ServiceRuntime, settings: OrchestratorAppSettings) -> WsLimiter:
    """The limits of the WebSocket (MVP-158), with their counts in Redis when the runtime has one.

    Raises:
        StartupDependencyError: There is no Redis, in staging or production.
    """
    if runtime.redis is None and spec_is_strict(runtime.spec):
        raise StartupDependencyError("ws_limiter", "the limits of the WebSocket need Redis")
    limiter = WsLimiter(
        runtime.redis,
        max_per_user=settings.ws_max_per_user,
        max_frame_bytes=settings.ws_max_frame_bytes,
        messages_per_minute=settings.ws_messages_per_minute,
    )
    if runtime.redis is None:
        logger.warning("ws_limiter_in_memory", reason="no Redis; each process counts for itself")
    else:
        runtime.register_background_task("ws_limiter", asyncio.create_task(limiter.run(), name="ws_limiter"))
    return limiter


def assert_replay_allowed(*, environment: str, enable_ws_replay: bool) -> None:
    """Refuse the in-memory replay buffer in staging and production (MVP-294).

    It is lost at a restart, which is why most sockets drop. A client that comes back reads the history instead.

    Raises:
        StartupDependencyError: The buffer is on in a strict environment.
    """
    if enable_ws_replay and (is_strict_environment(environment) or is_strict_environment()):
        raise StartupDependencyError(
            "ws_replay", "ORCHESTRATOR_ENABLE_WS_REPLAY keeps messages in memory and is not allowed in this environment"
        )


def _replay_buffer(settings: OrchestratorAppSettings):
    """The in-memory WS replay buffer when ``ORCHESTRATOR_ENABLE_WS_REPLAY`` is on, else None."""
    if not settings.enable_ws_replay:
        return None
    from .replay_buffer import InMemoryReplayBufferStore

    return InMemoryReplayBufferStore(max_per_session=settings.ws_replay_buffer_size)


def create_application() -> FastAPI:
    """Build the orchestrator app on the IF-01 runtime."""
    app = create_service_app(
        SPEC,
        lifespan=lifespan,
        routers=[(router, API_PREFIX)],
        title="Solace-AI Orchestrator Service",
    )
    screen_refused = partial(
        _screen_rate_limited_message,
        _ScreenPlaces(MAX_LARGE_REFUSED_SCREENS),
        _ScreenPlaces(MAX_SMALL_REFUSED_SCREENS),
        _LargeBodyPace(),
    )
    set_refused_message_hook(app, screen_refused, max_body_bytes=SPEC.max_request_body_bytes,
                             on_failure=_note_not_screened)
    return app


class _ScreenPlaces:
    """
    The refused requests in progress that hold more than one short message: at most ``limit``, and one for a user.

    The limiter has already refused these callers, so nothing else bounds the memory and the screening time that they
    can use.
    """

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._users: set[str] = set()

    def take(self, user_id: str) -> Callable[[], None] | None:
        """The function that gives the place back, or None when there is no place."""
        if user_id in self._users or len(self._users) >= self._limit:
            return None
        self._users.add(user_id)
        return partial(self._users.discard, user_id)


class _LargeBodyPace:
    """Lets large refused bodies be parsed in the order of their arrival, at ``LARGE_REFUSED_BYTES_PER_SECOND``."""

    def __init__(self) -> None:
        self._booked_until = 0.0

    async def wait_for_turn(self, size: int) -> None:
        """Wait until a body of ``size`` bytes may be parsed."""
        now = time.monotonic()
        turn = max(now, self._booked_until)
        self._booked_until = turn + size / LARGE_REFUSED_BYTES_PER_SECOND
        await asyncio.sleep(turn - LARGE_REFUSED_BURST_SECONDS - now)


def _is_small(request: Request) -> bool:
    """Whether the request says that its body is small. A body without a length can be of any size."""
    size = request.headers.get("content-length", "")
    return size.isascii() and size.isdigit() and len(size) <= 5 and int(size) <= SMALL_REFUSED_BODY_BYTES


async def _screen_rate_limited_message(
    large: _ScreenPlaces,
    small: _ScreenPlaces,
    pace: _LargeBodyPace,
    request: Request,
    read_body: RefusedBodyReader,
) -> dict[str, Any]:
    """Screen a chat message that the rate limiter refuses, and page once for a crisis (IF-12, F3).

    The caller is authenticated like on the route itself. One whom the route would refuse is not
    screened: there is no user to page for. One short message is always screened, which is cheap.
    Anything more needs a place: in ``large`` before a body over ``SMALL_REFUSED_BODY_BYTES`` is
    read, else in ``small``. It is kept until the screen ends, which can be after the 429.
    A 429 that shows a crisis starts its audit row, and does not wait for it. So does one whose message was not
    screened: its critical log line names nobody.

    Returns:
        ``crisis`` for the 429: the crisis object, or None for a message that calls for nothing.
        Empty when nothing was screened, or not in time; the screen goes on, and can still page.
    """
    try:
        user = await get_current_user(request, await _bearer_scheme(request))
    except HTTPException:
        return {}
    # The limiter runs before the router. It calls the hook only for the paths of /chat and /batch, which hold no id.
    trail = request.state.refused_message_trail = _AuditTrail(user, request.method, request.url.path.rstrip("/"))
    _trail.set(trail)
    says_small = _is_small(request)
    give_back = None if says_small else large.take(str(user.user_id))
    try:
        body = await (read_body() if give_back else read_body(SMALL_REFUSED_BODY_BYTES))
        if body is None and not says_small and not give_back:
            _log_no_place(trail)
            return {}
        answer_by = time.monotonic() + CRISIS_ANSWER_SECONDS
        graph_builder = getattr(request.app.state, "graph_builder", None)
        screen = _on_message(
            _screen_refused_body(
                None if give_back else small, pace, graph_builder, user.user_id, body, answer_by, locale=user.locale
            ),
            user.user_id,
        )
        if give_back:
            screen.add_done_callback(lambda _, ended=give_back: ended())
            give_back = None
    finally:
        if give_back:
            give_back()
    in_time = False
    try:
        await asyncio.wait({screen}, timeout=CRISIS_ANSWER_SECONDS + _LATE_SCREEN_GRACE_SECONDS)
        in_time = screen.done()
    finally:  # also when the client leaves
        if not in_time:
            screen.add_done_callback(partial(_log_late_failure, trail))
    if not in_time:
        logger.warning("chat_refused_message_still_screening")
        return {}
    answer = screen.result()  # raises what the screen raised; the limiter logs it
    if answer.get("crisis"):
        trail.shown_crisis(RATE_LIMIT_EXCEEDED, status.HTTP_429_TOO_MANY_REQUESTS)
        trail.write()
    return answer


async def _screen_refused_body(
    small: _ScreenPlaces | None,
    pace: _LargeBodyPace,
    graph_builder: OrchestratorGraphBuilder | None,
    user_id: str,
    body: bytes | None,
    answer_by: float,
    locale: str | None,
) -> dict[str, Any]:
    """Screen the messages of a refused body, and page. Returns what the 429 gets when it is in time.

    ``small`` is where more than one short message takes its place; None when the request has one.
    """
    if body and len(body) > SMALL_REFUSED_BODY_BYTES:
        await pace.wait_for_turn(len(body))
        # After a long wait too, the search has the time to find the most urgent text.
        answer_by = max(answer_by, time.monotonic() + PAGE_SEARCH_SECONDS)
    messages = _sent_messages(body)
    if not messages:
        logger.warning("chat_refused_body_not_screened", reason="no_message_found")
        if body != b"":
            _trail_of(user_id).missed(NOT_SCREENED_NO_MESSAGE, status.HTTP_429_TOO_MANY_REQUESTS)
        return {}
    give_back = None
    if small and (len(messages) > 1 or len(messages[0][0]) > MAX_MESSAGE_LENGTH):
        give_back = small.take(str(user_id))
        if not give_back:
            _log_no_place(_trail_of(user_id))
            return {}
    try:
        crisis = await _crisis_of_refused(graph_builder, user_id, messages, answer_by, locale=locale)
    finally:
        if give_back:
            give_back()
    return {"crisis": crisis.to_dict() if crisis else None}


def _log_no_place(trail: _AuditTrail) -> None:
    """Critical: it may have been a crisis message that now pages nobody. The user is in the audit trail only."""
    logger.critical("chat_refused_message_not_screened", reason="too_many_screens")
    trail.missed(NOT_SCREENED_NO_PLACE, status.HTTP_429_TOO_MANY_REQUESTS)


def _log_late_failure(trail: _AuditTrail, screen: asyncio.Task[dict[str, Any]]) -> None:
    """Critical, when a screen that nobody waits for any more has failed: the limiter does not see it.

    The class name only: the text of the exception may quote the message.
    """
    if not screen.cancelled() and (exc := screen.exception()):
        logger.critical("chat_refused_message_not_screened", reason="failed", error_type=type(exc).__name__)
        _note_failed(trail)


def _note_not_screened(request: Request) -> None:
    """The limiter has logged that the message of ``request`` was not screened: keep whose it was, if that is known."""
    trail = getattr(request.state, "refused_message_trail", None)
    if trail is not None:
        _note_failed(trail)


def _note_failed(trail: _AuditTrail) -> None:
    """One row for a message, although its search, the late screen and the limiter can each report it."""
    if not trail.has_missed:
        trail.missed(NOT_SCREENED_FAILED, status.HTTP_429_TOO_MANY_REQUESTS)


async def _finish_refused_screens() -> None:
    """At shutdown: give the refused messages that are still screened, and their pages, a moment.

    Their requests have been answered, so the server does not wait for them.
    """
    give_up_at = time.monotonic() + REFUSED_SCREENS_STOP_SECONDS
    # Again after each wait: a screen that finds a crisis starts a page.
    while _background and (left := give_up_at - time.monotonic()) > 0:
        await asyncio.wait(set(_background), timeout=left)
    if _background:
        logger.critical("chat_refused_messages_left_at_stop", tasks=len(_background))
        note_messages_left_at_stop()


app = create_application()


def run_server() -> None:
    """Run the orchestrator service server."""
    import uvicorn

    settings = OrchestratorAppSettings()
    uvicorn.run(
        "services.orchestrator_service.src.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
        access_log=settings.debug,
    )


if __name__ == "__main__":
    run_server()
