"""
Solace-AI Orchestrator Service - Service Clients.
HTTP clients for service-to-service communication with circuit breaker and time limits.
"""

from __future__ import annotations
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from http.cookiejar import CookieJar, DefaultCookiePolicy
from ipaddress import IPv4Address, IPv6Address, ip_address
from socket import inet_aton
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar
from urllib.parse import urlsplit
from uuid import UUID
import asyncio
import random
import re
import structlog
import httpx
from prometheus_client import Counter
from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict
from solace_infrastructure.runtime import StartupDependencyError, is_strict_environment
from solace_infrastructure.runtime.metrics import _metric
from solace_security.service_auth import service_auth_headers

from ..config import ServiceEndpoints, get_config

if TYPE_CHECKING:
    from .thread_registry import ThreadRegistry

logger = structlog.get_logger(__name__)
T = TypeVar("T")

# The services that a turn calls, as the ``ServiceEndpoints`` fields that hold their URLs.
_PEER_URL_FIELDS = (
    "safety_service_url",
    "therapy_service_url",
    "diagnosis_service_url",
    "memory_service_url",
    "personality_service_url",
)

# A whole agent node, with every call it makes (WS-10.14). The safety check, memory and the classifier can have used 9 s
# of the 20 s turn before it, and a turn that times out loses the replies of all agents.
AGENT_NODE_SECONDS = 10.0
# The last call of a node ends this much before the node, so that its timeout counts for the circuit breaker.
_NODE_MARGIN_SECONDS = 0.1
# uvicorn closes an idle connection after 5 s. A POST that meets the close would fail, and is not sent again.
_KEEPALIVE_SECONDS = 3.0


_HOST_NAME = re.compile(r"[a-z0-9_-]+(\.[a-z0-9_-]+)*")


def _reaches_another_host(url: str) -> bool:
    """
    True when the clients can use ``url`` as it is, and it names a host other than this machine.

    It must be a plain http(s) URL. httpx sends a login in it as Basic auth, in place of the service token, and a
    query or a fragment swallows the API path that the clients append.
    """
    if not url.isprintable() or any(c in url for c in " @?#"):
        return False
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").rstrip(".")
        if parts.scheme not in ("http", "https") or parts.port == 0:
            return False
        address: IPv4Address | IPv6Address | None = ip_address(host) if ":" in host else None
    except ValueError:
        return False
    if address is None:
        if not _HOST_NAME.fullmatch(host) or host == "localhost" or host.endswith(".localhost"):
            return False
        try:
            address = IPv4Address(inet_aton(host))  # the resolver also reads 127.1 and 2130706433 as addresses
        except OSError:
            return True
    return not (address.is_loopback or address.is_unspecified)


def assert_peer_endpoints(environment: str) -> None:
    """
    Refuse a strict start (``environment`` or the bare ``ENVIRONMENT``) in which a peer has no usable URL.

    An unset URL falls back to localhost, where every call fails and the user gets canned replies. The
    environment is read again here, not taken from the cached ``get_config()``.

    Raises:
        StartupDependencyError: naming the variables that the clients cannot use, never their values.
    """
    if not (is_strict_environment(environment) or is_strict_environment()):
        return
    endpoints = ServiceEndpoints()
    unusable = [f"SERVICE_{name.upper()}" for name in _PEER_URL_FIELDS if not _reaches_another_host(getattr(endpoints, name))]
    if unusable:
        raise StartupDependencyError(
            "peer_endpoints",
            "unset, pointing at this machine, or not a plain http(s)://host:port URL (no login, query or spaces): "
            f"{', '.join(unusable)}",
        )


class CircuitState(str, Enum):
    """Circuit breaker states."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class ClientConfig:
    """HTTP client configuration."""

    base_url: str
    timeout_seconds: float = 30.0
    max_retries: int = 3
    retry_delay_seconds: float = 1.0
    circuit_failure_threshold: int = 5
    circuit_recovery_timeout: int = 30
    verify_ssl: bool = True
    ssl_cert_path: str | None = None


@dataclass
class ServiceResponse(Generic[T]):
    """Generic service response wrapper."""

    success: bool
    data: T | None = None
    error: str | None = None
    status_code: int = 0
    response_time_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "success": self.success,
            "data": self.data,
            "error": self.error,
            "status_code": self.status_code,
            "response_time_ms": self.response_time_ms,
        }


class CircuitBreaker:
    """Circuit breaker for fault tolerance. Thread-safe via asyncio.Lock."""

    def __init__(self, failure_threshold: int = 5, recovery_timeout: int = 30) -> None:
        self._failure_threshold = failure_threshold
        self._recovery_timeout = recovery_timeout
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time: datetime | None = None
        self._probing = False
        self._lock = asyncio.Lock()

    @property
    def state(self) -> CircuitState:
        """Get current circuit state (read-only, no mutation)."""
        return self._state

    async def record_success(self) -> None:
        """Record successful call."""
        async with self._lock:
            self._failure_count = 0
            self._probing = False
            self._state = CircuitState.CLOSED

    async def record_failure(self) -> None:
        """Record failed call."""
        async with self._lock:
            self._failure_count += 1
            self._probing = False
            self._last_failure_time = datetime.now(timezone.utc)
            if self._failure_count >= self._failure_threshold:
                self._state = CircuitState.OPEN
                logger.warning("circuit_breaker_opened", failures=self._failure_count)

    def release_probe(self) -> None:
        """The HALF_OPEN request ended without a result, so the next one may probe. Not async: a cancelled call uses it."""
        self._probing = False

    async def allow_request(self) -> bool:
        """
        Check if request should be allowed. Handles OPEN→HALF_OPEN transition under lock.

        HALF_OPEN admits one request at a time, the probe. Whoever made it records its result or releases it.
        """
        async with self._lock:
            if self._state == CircuitState.OPEN and self._last_failure_time:
                elapsed = (datetime.now(timezone.utc) - self._last_failure_time).total_seconds()
                if elapsed >= self._recovery_timeout:
                    self._state = CircuitState.HALF_OPEN
                    self._probing = False
                    logger.info("circuit_breaker_half_open")
            if self._state == CircuitState.HALF_OPEN:
                if self._probing:
                    return False
                self._probing = True
                return True
            return self._state == CircuitState.CLOSED


class BaseServiceClient:
    """Base HTTP client with retry, circuit breaker, and optional service auth."""

    def __init__(
        self,
        config: ClientConfig,
        token_manager: Any = None,
        service_name: str = "orchestrator-service",
    ) -> None:
        self._config = config
        self._circuit = CircuitBreaker(
            config.circuit_failure_threshold, config.circuit_recovery_timeout
        )
        self._client: httpx.AsyncClient | None = None
        self._token_manager = token_manager
        self._service_name = service_name

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client with SSL verification."""
        if self._client is None:
            verify: bool | str = self._config.ssl_cert_path or self._config.verify_ssl
            self._client = httpx.AsyncClient(
                base_url=self._config.base_url,
                timeout=httpx.Timeout(self._config.timeout_seconds),
                headers={"Content-Type": "application/json"},
                verify=verify,
            )
        return self._client

    def _get_auth_headers(self) -> dict[str, str]:
        """Get service authentication headers if token manager is configured."""
        if self._token_manager is None:
            return {}
        try:
            credentials = self._token_manager.get_or_create_token(self._service_name)
            return {
                "Authorization": f"Bearer {credentials.token}",
                "X-Service-Name": self._service_name,
            }
        except Exception as e:
            logger.warning("service_auth_header_failed", error=str(e))
            return {}

    async def close(self) -> None:
        """Close HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None

    async def _request(
        self,
        method: str,
        path: str,
        data: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> ServiceResponse[dict[str, Any]]:
        """Execute HTTP request with retry logic."""
        if not await self._circuit.allow_request():
            return ServiceResponse(success=False, error="Circuit breaker open", status_code=503)
        probe = self._circuit.state == CircuitState.HALF_OPEN
        try:
            return await self._request_with_retries(method, path, data, params, headers)
        finally:
            if probe:
                self._circuit.release_probe()

    async def _request_with_retries(
        self,
        method: str,
        path: str,
        data: dict[str, Any] | None,
        params: dict[str, Any] | None,
        headers: dict[str, str] | None,
    ) -> ServiceResponse[dict[str, Any]]:
        start_time = datetime.now(timezone.utc)
        last_error: str | None = None
        for attempt in range(self._config.max_retries + 1):
            try:
                client = await self._get_client()
                request_headers = {**self._get_auth_headers(), **(headers or {})}
                response = await client.request(
                    method, path, json=data, params=params, headers=request_headers
                )
                elapsed_ms = (datetime.now(timezone.utc) - start_time).total_seconds() * 1000
                if response.status_code >= 200 and response.status_code < 300:
                    await self._circuit.record_success()
                    try:
                        response_data = response.json() if response.content else None
                    except (ValueError, UnicodeDecodeError):
                        response_data = {"raw": response.text}
                    return ServiceResponse(
                        success=True,
                        data=response_data,
                        status_code=response.status_code,
                        response_time_ms=elapsed_ms,
                    )
                if response.status_code >= 500:
                    last_error = f"Server error: {response.status_code}"
                    await self._circuit.record_failure()
                else:
                    return ServiceResponse(
                        success=False,
                        error=response.text,
                        status_code=response.status_code,
                        response_time_ms=elapsed_ms,
                    )
            except httpx.TimeoutException:
                last_error = "Request timeout"
                await self._circuit.record_failure()
            except httpx.RequestError as e:
                last_error = str(e)
                await self._circuit.record_failure()
            if attempt < self._config.max_retries:
                base_delay = self._config.retry_delay_seconds * (2 ** attempt)
                jitter = random.uniform(0, base_delay * 0.1)
                delay = min(base_delay + jitter, 30.0)
                await asyncio.sleep(delay)
        elapsed_ms = (datetime.now(timezone.utc) - start_time).total_seconds() * 1000
        return ServiceResponse(
            success=False, error=last_error, status_code=503, response_time_ms=elapsed_ms
        )

    async def get(
        self, path: str, params: dict[str, Any] | None = None
    ) -> ServiceResponse[dict[str, Any]]:
        """Execute GET request."""
        return await self._request("GET", path, params=params)

    async def post(
        self, path: str, data: dict[str, Any] | None = None
    ) -> ServiceResponse[dict[str, Any]]:
        """Execute POST request."""
        return await self._request("POST", path, data=data)

    async def put(
        self, path: str, data: dict[str, Any] | None = None
    ) -> ServiceResponse[dict[str, Any]]:
        """Execute PUT request."""
        return await self._request("PUT", path, data=data)

    def get_health(self) -> dict[str, Any]:
        """Get client health status."""
        return {"circuit_state": self._circuit.state.value, "base_url": self._config.base_url}


class MemoryServiceClient(BaseServiceClient):
    """Client for Memory Service."""

    def __init__(self, endpoints: ServiceEndpoints | None = None, token_manager: Any = None) -> None:
        eps = endpoints or get_config().endpoints()
        super().__init__(ClientConfig(base_url=eps.memory_service_url), token_manager=token_manager)

    async def get_context(self, user_id: UUID, session_id: UUID) -> ServiceResponse[dict[str, Any]]:
        """Get conversation context."""
        return await self.post(
            "/api/v1/memory/context", {"user_id": str(user_id), "session_id": str(session_id)}
        )

    async def store_memory(
        self, user_id: UUID, content: str, memory_type: str
    ) -> ServiceResponse[dict[str, Any]]:
        """Store memory entry."""
        return await self.post(
            "/api/v1/memory/store",
            {"user_id": str(user_id), "content": content, "content_type": memory_type},
        )

    async def assemble_context(
        self,
        user_id: UUID,
        session_id: UUID,
        current_message: str,
        token_budget: int = 4000,
        headers: dict[str, str] | None = None,
    ) -> ServiceResponse[dict[str, Any]]:
        """Assemble context for LLM within token budget. ``headers`` are for this call only."""
        return await self._request(
            "POST",
            "/api/v1/memory/context",
            {
                "user_id": str(user_id),
                "session_id": str(session_id),
                "current_message": current_message,
                "token_budget": token_budget,
            },
            headers=headers,
        )


class AgentCallTimeout(TimeoutError):  # noqa: N818 - named in the plan's interfaces
    """A provider gave no answer in time."""


class AgentCallUnavailable(Exception):  # noqa: N818 - like AgentCallTimeout
    """A provider was not asked: it failed too often just now, or no token could be made for the call."""


class AgentTransportSettings(BaseSettings):
    """How the agents call their providers."""

    # One call. More than a node has (AGENT_NODE_SECONDS) stops the service from starting.
    timeout_seconds: float = Field(default=8.0, gt=0.0, le=AGENT_NODE_SECONDS)
    model_config = SettingsConfigDict(env_prefix="ORCHESTRATOR_AGENT_", env_file=".env", extra="ignore")


# When the calls of the running agent node must end, on the clock of the event loop; None outside a node.
_node_deadline: ContextVar[float | None] = ContextVar("orchestrator_agent_node_deadline", default=None)


@asynccontextmanager
async def agent_node_budget() -> AsyncIterator[None]:
    """
    Give the block, with all its provider calls, ``AGENT_NODE_SECONDS``.

    Raises:
        TimeoutError: The block was not done by then. A call gets what is left, and raises ``AgentCallTimeout``.
    """
    ends_at = asyncio.get_running_loop().time() + AGENT_NODE_SECONDS
    token = _node_deadline.set(ends_at - _NODE_MARGIN_SECONDS)
    try:
        async with asyncio.timeout_at(ends_at):
            yield
    finally:
        _node_deadline.reset(token)


class AgentHttpClient:
    """
    The calls to one provider, for all users, over one connection pool.

    A call is one attempt with a time limit. It carries a token for its user, made for this call, and the correlation
    ids of the turn. The log names the kind of a failure, never its text, which can quote a message.
    """

    def __init__(
        self,
        *,
        service: str,
        base_url: str,
        timeout_seconds: float,
        transport: httpx.AsyncBaseTransport | None = None,
        honours_idempotency_key: bool = False,
    ) -> None:
        """
        Args:
            service: The provider's service identity, such as ``therapy-service``
            base_url: Its URL, without the API path
            timeout_seconds: The limit of one attempt, with the token and the wait for a connection
            transport: Used instead of the network
            honours_idempotency_key: The provider answers a repeated ``Idempotency-Key`` without doing the work again
        """
        self._service = service
        self._base_url = base_url
        self._timeout = timeout_seconds
        self._honours_idempotency_key = honours_idempotency_key
        self._breaker = CircuitBreaker()
        self._http = httpx.AsyncClient(
            base_url=base_url,
            timeout=None,  # noqa: S113 - _call limits the whole attempt; httpx would limit each step of it
            transport=transport,
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=_KEEPALIVE_SECONDS),
            cookies=CookieJar(DefaultCookiePolicy(allowed_domains=())),  # none: the pool serves every user
        )

    async def post_json(
        self,
        path: str,
        body: dict[str, Any],
        *,
        user_id: str | None,
        idempotency_key: str | None = None,
        timeout_seconds: float | None = None,
    ) -> httpx.Response:
        """
        POST ``body`` on behalf of ``user_id``, or as the service itself without one; return any answer.

        It is sent once more, after a 5xx or a transport error, only when the provider honours the idempotency key and
        there is one. Never after a timeout: the provider may still be at work.

        Raises:
            AgentCallTimeout: No answer in ``timeout_seconds`` (or the client's own limit), or the node's time is over.
            AgentCallUnavailable: The provider was not asked: it failed too often just now, or there is no token.
            httpx.RequestError: The request could not be sent, or its answer not be read.
        """
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else {}
        may_repeat = self._honours_idempotency_key and idempotency_key is not None
        try:
            response = await self._call("POST", path, user_id, timeout_seconds, headers, json=body)
        except httpx.TransportError:
            if not may_repeat:
                raise
        else:
            if response.status_code < 500 or not may_repeat:
                return response
        return await self._call("POST", path, user_id, timeout_seconds, headers, json=body)

    async def get_json(self, path: str, *, params: Mapping[str, str] | None = None) -> httpx.Response:
        """GET as the service itself, once. Raises like ``post_json``."""
        return await self._call("GET", path, None, None, {}, params=params)

    async def _call(
        self, method: str, path: str, user_id: str | None, timeout_seconds: float | None, headers: dict[str, str],
        **content: Any,
    ) -> httpx.Response:
        limit = self._timeout if timeout_seconds is None else timeout_seconds
        if (deadline := _node_deadline.get()) is not None:
            limit = min(limit, deadline - asyncio.get_running_loop().time())
        if limit <= 0:
            raise AgentCallTimeout(f"{self._service} was not asked: the agent's time is over")
        if not await self._breaker.allow_request():
            logger.warning("agent_call_skipped", service=self._service, reason="circuit_open")
            raise AgentCallUnavailable(f"{self._service} is not asked: it failed too often")
        probe = self._breaker.state == CircuitState.HALF_OPEN
        try:
            response = await asyncio.wait_for(self._send(method, path, user_id, headers, content), limit)
            if response.status_code >= 500:
                await self._breaker.record_failure()
            else:
                await self._breaker.record_success()
        except (TimeoutError, httpx.TimeoutException) as e:
            await self._breaker.record_failure()
            logger.warning("agent_call_failed", service=self._service, error_type=type(e).__name__)
            raise AgentCallTimeout(f"{self._service} gave no answer in time") from None
        except httpx.RequestError as e:
            await self._breaker.record_failure()
            logger.warning("agent_call_failed", service=self._service, error_type=type(e).__name__)
            raise
        finally:
            if probe:
                self._breaker.release_probe()
        if not response.is_success:
            logger.warning("agent_call_refused", service=self._service, status_code=response.status_code)
        return response

    async def _send(
        self, method: str, path: str, user_id: str | None, headers: dict[str, str], content: dict[str, Any]
    ) -> httpx.Response:
        try:
            auth = await service_auth_headers(self._service, on_behalf_of=user_id)
        except ValueError as e:  # else it would pass for an answer that cannot be read
            logger.warning("agent_call_skipped", service=self._service, reason="no_token", error_type=type(e).__name__)
            raise AgentCallUnavailable(f"{self._service} is not asked: no token could be made") from e
        return await self._http.request(method, path, headers={**headers, **auth}, **content)

    def get_health(self) -> dict[str, Any]:
        """The state of the circuit breaker, and the URL."""
        return {"circuit_state": self._breaker.state.value, "base_url": self._base_url}

    async def aclose(self) -> None:
        """Close the connection pool."""
        await self._http.aclose()


# The peers by service identity: "therapy-service" has its URL in ``therapy_service_url``.
_PEER_URLS = {name.removesuffix("_url").replace("_", "-"): name for name in _PEER_URL_FIELDS}


class ServiceClientFactory:
    """The clients of the providers, one for each. The only source of their URLs for the agents and memory."""

    def __init__(
        self, transport: httpx.AsyncBaseTransport | None = None, *, endpoints: ServiceEndpoints | None = None
    ) -> None:
        """
        Args:
            transport: Used instead of the network
            endpoints: The URLs; read from the environment now when omitted

        Raises:
            ValidationError: ``ORCHESTRATOR_AGENT_TIMEOUT_SECONDS`` is not usable.
        """
        self._transport = transport
        self._endpoints = endpoints or ServiceEndpoints()
        self._settings = AgentTransportSettings()
        self._clients: dict[str, AgentHttpClient] = {}

    def agent_client(self, service: str) -> AgentHttpClient:
        """
        The client of ``service``, such as ``therapy-service``. It is the same one on every call.

        Raises:
            ValueError: ``service`` is no provider of the orchestrator.
        """
        if service not in _PEER_URLS:
            raise ValueError(f"unknown provider: {service}")
        if service not in self._clients:
            # No provider reads Idempotency-Key today, so none is said to honour it.
            self._clients[service] = AgentHttpClient(
                service=service,
                base_url=getattr(self._endpoints, _PEER_URLS[service]),
                timeout_seconds=self._settings.timeout_seconds,
                transport=self._transport,
            )
        return self._clients[service]

    async def close_all(self) -> None:
        """Close all clients."""
        clients, self._clients = self._clients, {}
        for client in clients.values():
            await client.aclose()

    def get_health(self) -> dict[str, Any]:
        """Get health status of all clients."""
        return {name: client.get_health() for name, client in self._clients.items()}


@dataclass(frozen=True)
class _AgentRuntime:
    """What the service gives its agents."""

    clients: ServiceClientFactory
    threads: ThreadRegistry | None = None


# Here and not in ``agents``, which the memory node cannot import: agents imports langgraph.
_runtime: _AgentRuntime | None = None


def set_agent_runtime(clients: ServiceClientFactory, threads: ThreadRegistry | None = None) -> None:
    """Give the agents and the memory node their clients. ``agents.configure_agent_runtime`` is the public name."""
    global _runtime
    _runtime = _AgentRuntime(clients, threads)


def agent_client(service: str) -> AgentHttpClient:
    """
    The client of ``service``. Ask on every call and do not keep it: the service can be given another factory.

    A process that has not configured the agents gets a factory of its own, with the URLs of its environment.
    """
    global _runtime
    if _runtime is None:
        _runtime = _AgentRuntime(ServiceClientFactory())
    return _runtime.clients.agent_client(service)


def agent_threads() -> ThreadRegistry | None:
    """The registry that keeps a thread's provider sessions; None when the agents have none."""
    return _runtime.threads if _runtime is not None else None


def idempotency_key(state: Mapping[str, Any], provider: str, operation: str) -> str | None:
    """The key of one operation of a turn; it stays the same when the operation is repeated. None without a turn id."""
    turn_id = state.get("turn_id")
    return f"{turn_id}:{provider}:{operation}" if turn_id else None


FallbackReason = Literal["unavailable", "timeout", "bad_response"]

AGENT_FALLBACK_TOTAL = _metric(
    Counter,
    "solace_orchestrator_agent_fallback_total",
    "Turns in which an agent went on without its provider, or without a part of it, by agent and reason.",
    ("agent", "reason"),
)


def fallback_reason(error: Exception) -> FallbackReason:
    """
    Why an agent got nothing usable from its provider.

    ``timeout``: no answer in time, or the time of the node is over. ``unavailable``: not reached, a 5xx, or not asked
    (circuit breaker, token, an invalid setting). ``bad_response``: a refusal, or an answer that cannot be read.
    """
    if isinstance(error, TimeoutError):
        return "timeout"
    if isinstance(error, httpx.HTTPStatusError):
        return "unavailable" if error.response.status_code >= 500 else "bad_response"
    # A RuntimeError is no answer either: no service auth, or a client that is closed. ValidationError: the settings.
    if isinstance(error, AgentCallUnavailable | httpx.RequestError | ValidationError | RuntimeError):
        return "unavailable"
    return "bad_response"


def record_fallback(agent: str, reason: FallbackReason) -> str:
    """Count that ``agent`` went on without its provider, once for each turn; return the degraded code of the turn."""
    AGENT_FALLBACK_TOTAL.labels(agent=agent, reason=reason).inc()
    return f"{agent}_unavailable"


def invalid_settings(error: Exception) -> list[str]:
    """The names of the settings that ``error`` refuses, for the log; never their values. Empty for another error."""
    return [str(e["loc"][0]) for e in error.errors() if e["loc"]] if isinstance(error, ValidationError) else []
