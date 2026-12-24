"""
Solace-AI Orchestrator Service - WebSocket Management.
WebSocket connection lifecycle, message routing, and session management.
"""
from __future__ import annotations
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from itertools import chain
from typing import Any, ClassVar, Literal
from uuid import UUID, uuid4
import asyncio
import json
import re
import structlog
from fastapi import WebSocket, WebSocketDisconnect

from .config import WebSocketSettings, get_config
from .events import EventFactory, get_event_bus
from .langgraph import CrisisInfo, TurnResult
from .replay_buffer import InMemoryReplayBufferStore

logger = structlog.get_logger(__name__)

# The subprotocol of IF-12. A client offers it together with "bearer.<access token>".
WS_SUBPROTOCOL = "solace.v1"
_BEARER_SUBPROTOCOL = "bearer."
MAX_MESSAGE_LENGTH = 4000

# The frames that a client gets again when it reconnects.
_REPLAYED_FRAMES = frozenset({"safety.alert", "chat.response"})
# One word under these keys is for the protocol. An access token is never handed on as a text.
_PROTOCOL_KEYS = frozenset({"type", "token"})
# A JSON escape, or any other escaped character: a frame that is refused may not be JSON at all.
_ESCAPE = re.compile(r"\\(?:u([0-9a-fA-F]{4})|(.))", re.DOTALL)
_ESCAPED_CHARACTERS = {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f"}
# A client may have encoded its message twice, or sent a part of a frame that holds JSON as a text.
_ESCAPE_LEVELS = 2
# A string of JSON source, also one that is cut off, and the colon when it is a field name.
_JSON_STRING = re.compile(r'"((?:[^"\\]|\\.)*+)"?(\s*+:)?', re.DOTALL)
# What JSON has between two strings: punctuation, a value that is no text, and a field name without quotes.
_JSON_GAP = re.compile(r"(?:[\s,:\[\]{}]|true|false|null|-?\d[\w.+-]*+|[\w$]++(?=\s*+:))*+")
# The value after a field name when it is no text: also one that only Python or JavaScript has (None, undefined).
_BARE_VALUE = re.compile(r":\s*+[\w$.+-]++(?=\s*+[,}\]])")
_JSON_BRACKET = re.compile(r'[\[{]\s*+"|"\s*+[\]}]')
# A text of a frame, after the name of the field that it is in.
_Named = tuple[str, str]

ErrorCode = Literal["UNSUPPORTED_FRAME", "INVALID_FRAME", "INTERNAL"]


@dataclass(frozen=True)
class ClientFrame:
    """A client frame that is answered (IF-12). ``content`` is empty for a ping."""
    type: Literal["chat.message", "ping"]
    content: str = ""
    client_message_id: str | None = None


class ClientFrameError(Exception):
    """
    A client frame that is refused. ``code`` and ``str()`` are for the error frame and quote nothing of the frame.

    ``texts`` is what the user may have written in it: it must be screened before the refusal is sent.
    """

    def __init__(self, code: ErrorCode, message: str, texts: list[str]) -> None:
        super().__init__(message)
        self.code: ErrorCode = code
        self.texts = texts


def is_text(value: Any) -> bool:
    """False for no string, and for half a surrogate pair: legal in JSON, but no page or answer can be sent with it."""
    if not isinstance(value, str):
        return False
    try:
        value.encode()
    except UnicodeEncodeError:
        return False
    return True


def _is_written(name: str, text: str) -> bool:
    """False for a text of the protocol."""
    return name not in _PROTOCOL_KEYS or len(text.split()) > 1


def _texts_in(data: Any) -> Iterator[_Named]:
    """Every text in decoded JSON, at any depth: the field names are not trusted in a frame that is refused."""
    values = [("", data)]
    while values:
        name, value = values.pop()
        if isinstance(value, str):
            if _is_written(name, value):
                yield name, value
        elif isinstance(value, list):
            values.extend((name, item) for item in reversed(value))
        elif isinstance(value, dict):
            for key, item in reversed(value.items()):
                values.append((key, item))
                if len(key.split()) > 1:  # no field name
                    values.append(("", key))


def _texts_in_source(source: str, as_sent: bool) -> Iterator[list[_Named]]:
    """
    The same for JSON that cannot be decoded, or that is itself a text in a frame: a list for each piece of JSON.

    Quoted words in a text are no JSON. Strings belong together only when nothing but JSON stands between them, and when
    a bracket is among them or the whole source is like that (a frame that is cut at both ends). In a source that is
    ``as_sent``, a bracket anywhere is enough: quotes that a client did not escape can stand around the strings.
    """
    name, end = "", 0
    piece: list[_Named] = []
    json_like = as_sent and _JSON_BRACKET.search(source) is not None
    whole, bracket, named = True, json_like, False
    for string in _JSON_STRING.finditer(source):
        gap, end = source[end:string.start()], string.end()
        gap = _BARE_VALUE.sub(":", ":" + gap if named else gap)
        named = string[2] is not None
        if _JSON_GAP.fullmatch(gap):
            bracket = bracket or any(mark in gap for mark in "[]{}")
        else:
            if bracket:
                yield piece
            piece, whole, bracket = [], False, json_like
        text = _unescaped(string[1]) if "\\" in string[1] else string[1]
        if string[2]:
            name = text
            if len(text.split()) > 1:
                piece.append(("", text))
        elif _is_written(name, text):
            piece.append((name, text))
    if bracket or (whole and _JSON_GAP.fullmatch(source, end)):
        yield piece


def _joined(found: list[_Named]) -> list[str]:
    """
    The texts read as one, for a phrase that is spread over several of them (rich text, a list of lines).

    All of them, and those of each field name without the texts between them. A phrase can also be cut inside a word.
    """
    if len(found) < 2:
        return []
    fields: dict[str, list[str]] = {}
    for name, text in found:
        fields.setdefault(name, []).append(text)
    parts = [[text for _, text in found]]
    if len(fields) > 1:
        parts.extend(texts for texts in fields.values() if len(texts) > 1)
    return [separator.join(texts) for texts in parts for separator in (" ", "")]


def _unescaped(text: str) -> str:
    """``text`` with its escapes decoded once. A bad one only loses its backslash."""
    text = _ESCAPE.sub(lambda m: chr(int(m[1], 16)) if m[1] else _ESCAPED_CHARACTERS.get(m[2], m[2]), text)
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")  # joins the surrogate pairs


def _levels(text: str) -> list[str]:
    """``text`` as it came, and once more for each level of escapes in it."""
    levels = [text]
    while "\\" in levels[-1] and len(levels) <= _ESCAPE_LEVELS:
        levels.append(_unescaped(levels[-1]))
    return levels


def _written_texts(data: Any, raw: str) -> list[str]:
    """
    What the user may have written in a refused frame. ``data`` is the decoded frame, or None when it is no JSON.

    A text with a backslash comes once more for each level of escapes: "\\\\nword" is another word to the crisis screen.
    Several texts also come joined: the crisis screen reads each one alone.
    """
    found = [("", raw)] if data is None else list(_texts_in(data))
    texts = []
    for text in (text for _, text in found):
        levels = _levels(text)
        texts.extend(levels)
        for source in levels:
            if '"' in source:
                # The second reading is for a text that begins inside a string, or that has lost only its last quote.
                as_sent = source is text
                for piece in chain(_texts_in_source(source, as_sent), _texts_in_source('"' + source, as_sent)):
                    texts.extend(_joined(piece))
    for text in _joined(found):
        texts.extend(_levels(text))
    texts = [text for text in dict.fromkeys(texts) if text.strip()]
    if not texts:
        logger.warning("websocket_refused_frame_not_screened", reason="no_text_found")
    return texts


def parse_client_frame(raw: str) -> ClientFrame:
    """
    Read one client frame. ``{type: 'message', message}``, also without a type, is the legacy ``chat.message``.

    Raises:
        ClientFrameError: The frame is not one of the documented ones, or a field of it is not valid.
    """
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        data = None

    def refused(code: ErrorCode, message: str) -> ClientFrameError:
        return ClientFrameError(code, message, _written_texts(data, raw))

    if not isinstance(data, dict):
        raise refused("INVALID_FRAME", "The frame is not a JSON object")
    kind = data.get("type", "message")
    if kind == "ping":
        return ClientFrame("ping")
    if kind not in ("chat.message", "message"):
        raise refused("UNSUPPORTED_FRAME", "The frame type is not supported")
    field = "content" if kind == "chat.message" else "message"
    content, message_id = data.get(field), data.get("client_message_id")
    if not content or not is_text(content) or len(content) > MAX_MESSAGE_LENGTH:
        raise refused("INVALID_FRAME", f"{field} must be a text of 1 to {MAX_MESSAGE_LENGTH} characters")
    if message_id is not None and not is_text(message_id):
        raise refused("INVALID_FRAME", "client_message_id must be a text")
    return ClientFrame("chat.message", content, message_id)


def safety_alert_frame(crisis: CrisisInfo) -> dict[str, Any]:
    """The crisis level and the resources to show. Sent before the frame that answers the message."""
    return {"type": "safety.alert", **crisis.to_dict()}


def chat_response_frame(result: TurnResult, *, thread_id: str, client_message_id: str | None) -> dict[str, Any]:
    """The reply to one message."""
    return {
        "type": "chat.response",
        "content": result.response_text,
        "thread_id": thread_id,
        "turn_id": str(result.turn_id),
        "client_message_id": client_message_id,
        "degraded": result.degraded,
        "agents": result.agents,
    }


def error_frame(code: ErrorCode, message: str) -> dict[str, Any]:
    """Why a frame got no reply. ``message`` is a fixed text, never a part of the frame or an exception."""
    return {"type": "error", "code": code, "message": message}


def bearer_token(websocket: WebSocket) -> str | None:
    """The access token that the client offered as a subprotocol (D-27), or None. It is never logged or echoed."""
    for offered in websocket.scope.get("subprotocols") or ():
        if offered.startswith(_BEARER_SUBPROTOCOL):
            return offered[len(_BEARER_SUBPROTOCOL):] or None
    return None


async def receive_frame(websocket: WebSocket) -> str:
    """
    The text of the next client frame, also of a binary one.

    Unlike ``receive_text``, this still works after a send has failed: the server keeps the frames that came in before.

    Raises:
        WebSocketDisconnect: The client is gone, and every frame it had sent has been read.
    """
    message = await websocket.receive()
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message.get("code") or 1005, message.get("reason"))
    text = message.get("text")
    return text if text is not None else (message.get("bytes") or b"").decode(errors="replace")


class SocketOutbox:
    """
    The frames for one socket, in order (REV-23).

    With a replay buffer, ``safety.alert`` and ``chat.response`` get their ``seq`` and go to every open socket of the
    thread: a turn can end after its own socket is gone, and the client is then on another one. Without a buffer the
    frames only pass through. The sockets are those of this process, like the in-memory buffer.
    """
    _open: ClassVar[dict[str, set[SocketOutbox]]] = {}

    def __init__(
        self, websocket: WebSocket, replay_buffer: InMemoryReplayBufferStore | None, thread_id: str, cursor: int | None
    ) -> None:
        """Queue what the client missed after ``cursor``, if it has one. From here on it misses nothing."""
        self._websocket = websocket
        self._replay_buffer = replay_buffer
        self._thread_id = thread_id
        self._frames: deque[dict[str, Any]] = deque()
        self._sending = asyncio.Lock()
        self._from_others = asyncio.Event()
        if replay_buffer is None:
            return
        self._open.setdefault(thread_id, set()).add(self)
        if cursor is None:
            return
        replay = replay_buffer.get_replay(thread_id, cursor)
        if replay.gap:
            # Cursor older than the retained window: some messages were
            # evicted. Signal a resync rather than silently dropping them.
            self._frames.append({
                "type": "resync",
                "reason": "cursor_too_old",
                "last_seq": cursor,
                "oldest_seq": replay.oldest_seq,
                "latest_seq": replay.latest_seq,
            })
        self._frames.extend(replay.messages)

    def put(self, frames: list[dict[str, Any]]) -> None:
        """Queue frames, and buffer the ones that are replayed. They are safe before the first of them is sent."""
        for frame in frames:
            if self._replay_buffer is not None and frame["type"] in _REPLAYED_FRAMES:
                frame = self._replay_buffer.append(self._thread_id, frame)
                for other in self._open.get(self._thread_id, set()) - {self}:
                    other._frames.append(frame)
                    other._from_others.set()
            self._frames.append(frame)

    async def flush(self) -> None:
        """Send all queued frames. A frame that cannot be sent stays, so the next call fails too."""
        async with self._sending:
            while self._frames:
                await self._websocket.send_json(self._frames[0])
                self._frames.popleft()

    async def follow(self) -> None:
        """Send the frames of other sockets at once, also while this one is idle or runs a turn. Ends when a send fails."""
        while True:
            await self._from_others.wait()
            self._from_others.clear()
            await self.flush()

    def close(self) -> None:
        """No more frames from other sockets."""
        sockets = self._open.get(self._thread_id, set())
        sockets.discard(self)
        if not sockets:
            self._open.pop(self._thread_id, None)


class ConnectionState(str, Enum):
    """WebSocket connection states."""
    CONNECTING = "connecting"
    CONNECTED = "connected"
    AUTHENTICATED = "authenticated"
    DISCONNECTING = "disconnecting"
    DISCONNECTED = "disconnected"


class MessageType(str, Enum):
    """WebSocket message types."""
    CHAT = "chat"
    PING = "ping"
    PONG = "pong"
    SYSTEM = "system"
    ERROR = "error"
    TYPING = "typing"
    STREAM_START = "stream_start"
    STREAM_CHUNK = "stream_chunk"
    STREAM_END = "stream_end"


@dataclass
class WebSocketConnection:
    """Represents an active WebSocket connection."""
    connection_id: UUID
    websocket: WebSocket
    user_id: UUID
    session_id: UUID
    state: ConnectionState
    connected_at: datetime
    last_activity: datetime
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "connection_id": str(self.connection_id),
            "user_id": str(self.user_id),
            "session_id": str(self.session_id),
            "state": self.state.value,
            "connected_at": self.connected_at.isoformat(),
            "last_activity": self.last_activity.isoformat(),
        }


@dataclass
class WebSocketMessage:
    """WebSocket message structure."""
    message_id: UUID
    message_type: MessageType
    payload: dict[str, Any]
    timestamp: datetime
    connection_id: UUID | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "message_id": str(self.message_id),
            "type": self.message_type.value,
            "payload": self.payload,
            "timestamp": self.timestamp.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], connection_id: UUID | None = None) -> WebSocketMessage:
        """Create from dictionary."""
        return cls(
            message_id=UUID(data.get("message_id", str(uuid4()))),
            message_type=MessageType(data.get("type", "chat")),
            payload=data.get("payload", {}),
            timestamp=datetime.fromisoformat(data["timestamp"]) if data.get("timestamp") else datetime.now(timezone.utc),
            connection_id=connection_id,
        )

    @classmethod
    def chat(cls, content: str, connection_id: UUID | None = None) -> WebSocketMessage:
        """Create chat message."""
        return cls(uuid4(), MessageType.CHAT, {"content": content}, datetime.now(timezone.utc), connection_id)

    @classmethod
    def system(cls, message: str) -> WebSocketMessage:
        """Create system message."""
        return cls(uuid4(), MessageType.SYSTEM, {"message": message}, datetime.now(timezone.utc))

    @classmethod
    def error(cls, error: str, code: str = "UNKNOWN") -> WebSocketMessage:
        """Create error message."""
        return cls(uuid4(), MessageType.ERROR, {"error": error, "code": code}, datetime.now(timezone.utc))

    @classmethod
    def pong(cls) -> WebSocketMessage:
        """Create pong response."""
        return cls(uuid4(), MessageType.PONG, {}, datetime.now(timezone.utc))


class ConnectionManager:
    """Manages WebSocket connections for the orchestrator.

    Note: _connections and _user_connections are process-local dicts. In a
    multi-worker deployment (uvicorn --workers N), each worker maintains its
    own set of connections. Cross-worker messaging (e.g., via Redis pub/sub)
    is not yet implemented — deploy with a single worker or use sticky sessions
    until Redis pub/sub fan-out is added.
    """

    def __init__(self, settings: WebSocketSettings | None = None, jwt_manager: Any = None) -> None:
        self._settings = settings or get_config().websocket()
        self._connections: dict[UUID, WebSocketConnection] = {}
        self._user_connections: dict[UUID, set[UUID]] = {}
        self._event_bus = get_event_bus()
        self._jwt_manager = jwt_manager
        self._heartbeat_task: asyncio.Task[None] | None = None

    async def authenticate_token(self, token: str | None) -> dict[str, Any] | None:
        """Validate JWT token. Returns decoded payload or None on failure."""
        if not token:
            return None
        if self._jwt_manager is None:
            logger.warning("websocket_jwt_manager_not_configured")
            return None
        try:
            # REV-06 (M1 gate): use the async validator so the Redis token
            # blacklist is consulted — the sync path can't see revocations.
            result = await self._jwt_manager.decode_token_async(token)
            if result.success and result.payload:
                return {"sub": result.payload.sub, "user_id": result.payload.sub}
            logger.warning("websocket_auth_failed", error=result.error_message)
            return None
        except Exception as e:
            logger.warning("websocket_auth_error", error=str(e))
            return None

    async def connect(
        self,
        websocket: WebSocket,
        user_id: UUID,
        session_id: UUID,
        token: str | None = None,
    ) -> WebSocketConnection:
        """Accept and register a new WebSocket connection.

        Args:
            websocket: FastAPI WebSocket instance.
            user_id: User identifier.
            session_id: Session identifier.
            token: JWT token for authentication (from query param).
                   When jwt_manager is configured, token is required.
        """
        # Authenticate if jwt_manager is configured
        if self._jwt_manager is not None:
            auth_payload = await self.authenticate_token(token)
            if auth_payload is None:
                await websocket.close(code=1008, reason="Authentication required")
                raise ConnectionError("WebSocket authentication failed")

        user_conns = self._user_connections.get(user_id, set())
        if len(user_conns) >= self._settings.max_connections_per_user:
            await websocket.close(code=4003, reason="Too many connections")
            raise ConnectionError(f"User {user_id} has too many connections")
        await websocket.accept()
        connection_id = uuid4()
        now = datetime.now(timezone.utc)
        initial_state = ConnectionState.AUTHENTICATED if self._jwt_manager else ConnectionState.CONNECTED
        connection = WebSocketConnection(
            connection_id=connection_id, websocket=websocket, user_id=user_id, session_id=session_id,
            state=initial_state, connected_at=now, last_activity=now,
        )
        self._connections[connection_id] = connection
        if user_id not in self._user_connections:
            self._user_connections[user_id] = set()
        self._user_connections[user_id].add(connection_id)
        await self._event_bus.publish(EventFactory.session_started(session_id, user_id))
        logger.info("websocket_connected", connection_id=str(connection_id), user_id=str(user_id))
        return connection

    async def disconnect(self, connection_id: UUID, reason: str = "normal") -> None:
        """Disconnect and cleanup a WebSocket connection."""
        connection = self._connections.get(connection_id)
        if not connection:
            return
        connection.state = ConnectionState.DISCONNECTING
        try:
            await connection.websocket.close(code=1000, reason=reason)
        except Exception as e:
            logger.warning("websocket_close_failed", connection_id=str(connection_id), error=str(e))
        self._connections.pop(connection_id, None)
        user_conns = self._user_connections.get(connection.user_id)
        if user_conns:
            user_conns.discard(connection_id)
            if not user_conns:
                self._user_connections.pop(connection.user_id, None)
        await self._event_bus.publish(EventFactory.session_ended(connection.session_id, connection.user_id, reason))
        logger.info("websocket_disconnected", connection_id=str(connection_id), reason=reason)

    async def send(self, connection_id: UUID, message: WebSocketMessage) -> bool:
        """Send message to specific connection."""
        connection = self._connections.get(connection_id)
        if not connection or connection.state not in (ConnectionState.CONNECTED, ConnectionState.AUTHENTICATED):
            return False
        try:
            await connection.websocket.send_json(message.to_dict())
            connection.last_activity = datetime.now(timezone.utc)
            return True
        except Exception as e:
            logger.error("websocket_send_error", connection_id=str(connection_id), error=str(e))
            return False

    async def broadcast_to_user(self, user_id: UUID, message: WebSocketMessage) -> int:
        """Broadcast message to all user's connections."""
        user_conns = self._user_connections.get(user_id, set())
        sent_count = 0
        for conn_id in list(user_conns):
            if await self.send(conn_id, message):
                sent_count += 1
        return sent_count

    async def receive(self, connection_id: UUID) -> WebSocketMessage | None:
        """Receive message from connection."""
        connection = self._connections.get(connection_id)
        if not connection:
            return None
        try:
            data = await asyncio.wait_for(
                connection.websocket.receive_json(),
                timeout=self._settings.connection_timeout_seconds,
            )
            connection.last_activity = datetime.now(timezone.utc)
            return WebSocketMessage.from_dict(data, connection_id)
        except asyncio.TimeoutError:
            logger.warning("websocket_timeout", connection_id=str(connection_id))
            return None
        except WebSocketDisconnect:
            return None

    def get_connection(self, connection_id: UUID) -> WebSocketConnection | None:
        """Get connection by ID."""
        return self._connections.get(connection_id)

    def get_user_connections(self, user_id: UUID) -> list[WebSocketConnection]:
        """Get all connections for a user."""
        conn_ids = self._user_connections.get(user_id, set())
        return [self._connections[cid] for cid in conn_ids if cid in self._connections]

    def get_connection_count(self) -> int:
        """Get total connection count."""
        return len(self._connections)

    async def start_heartbeat(self) -> None:
        """Start background heartbeat loop that pings connections every interval."""
        if self._heartbeat_task is not None:
            return
        interval = self._settings.heartbeat_interval_seconds

        async def _heartbeat_loop() -> None:
            while True:
                try:
                    await asyncio.sleep(interval)
                    await self._ping_all()
                    await self.cleanup_stale()
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    logger.error("heartbeat_error", error=str(e))

        self._heartbeat_task = asyncio.create_task(_heartbeat_loop())
        logger.info("websocket_heartbeat_started", interval_seconds=interval)

    async def stop_heartbeat(self) -> None:
        """Stop the heartbeat loop."""
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
            self._heartbeat_task = None

    async def _ping_all(self) -> None:
        """Send ping to all active connections."""
        for conn_id in list(self._connections.keys()):
            conn = self._connections.get(conn_id)
            if conn and conn.state in (ConnectionState.CONNECTED, ConnectionState.AUTHENTICATED):
                try:
                    await conn.websocket.send_json(
                        {"type": "ping", "timestamp": datetime.now(timezone.utc).isoformat()}
                    )
                except Exception:
                    logger.debug("ping_failed_marking_stale", connection_id=str(conn_id))

    async def cleanup_stale(self) -> int:
        """Disconnect connections that have been idle beyond the timeout."""
        now = datetime.now(timezone.utc)
        timeout = self._settings.connection_timeout_seconds
        stale_ids: list[UUID] = []
        for conn_id, conn in self._connections.items():
            idle_seconds = (now - conn.last_activity).total_seconds()
            if idle_seconds > timeout:
                stale_ids.append(conn_id)
        for conn_id in stale_ids:
            logger.info("disconnecting_stale_connection", connection_id=str(conn_id))
            await self.disconnect(conn_id, reason="idle_timeout")
        if stale_ids:
            logger.info("stale_connections_cleaned", count=len(stale_ids))
        return len(stale_ids)

    def get_statistics(self) -> dict[str, Any]:
        """Get connection statistics."""
        return {
            "total_connections": len(self._connections),
            "unique_users": len(self._user_connections),
            "connections_by_state": {
                state.value: sum(1 for c in self._connections.values() if c.state == state)
                for state in ConnectionState
            },
        }


_connection_manager: ConnectionManager | None = None


def get_connection_manager() -> ConnectionManager:
    """Get singleton connection manager instance."""
    global _connection_manager
    if _connection_manager is None:
        _connection_manager = ConnectionManager()
    return _connection_manager
