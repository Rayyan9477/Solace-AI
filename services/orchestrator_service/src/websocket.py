"""
Solace-AI Orchestrator Service - WebSocket Management.
The frames of a socket, its access token and its limits.
"""
from __future__ import annotations
from collections import deque
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from itertools import chain
from typing import Any, ClassVar, Literal
import asyncio
import json
import re
import time
import structlog
from fastapi import WebSocket, WebSocketDisconnect
from prometheus_client import Counter

from .langgraph import CrisisInfo, TurnResult
from .replay_buffer import InMemoryReplayBufferStore

logger = structlog.get_logger(__name__)

# The subprotocol of IF-12. A client offers it together with "bearer.<access token>".
WS_SUBPROTOCOL = "solace.v1"
_BEARER_SUBPROTOCOL = "bearer."
MAX_MESSAGE_LENGTH = 4000
WS_TOKEN_EXPIRED = 4401
# How long a frame waits for the revocation store. Then the signature and the expiry of the token decide (D13), and for a
# message that shows a risk already after the first time: a crisis reply is due within 3 s.
TOKEN_CHECK_URGENT_SECONDS = 0.2
TOKEN_CHECK_SECONDS = 1.0
# Over a limit: too many sockets, or messages after a first warning.
WS_TOO_MANY = 4429
LIMIT_WINDOW_SECONDS = 60
# How many frames that are no message one socket may send in a window: each costs a look at the revocation store.
OTHER_FRAMES_PER_MINUTE = 120
# A socket counts for this long after its server has last said that it is open. So a server that crashed or was replaced
# does not lock its users out.
SOCKET_TTL_SECONDS = 60
RENEW_SECONDS = 20.0
# How long a socket or a message waits for Redis. Then it is let through (D-26: the chat stays open).
LIMITER_REDIS_SECONDS = 0.2
_RENEW_LIMIT_SECONDS = 2.0
# Without Redis, in development and test: the user whose count began first makes room.
MAX_COUNTED_USERS = 10_000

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
# Ends a socket with a close code.
Closer = Callable[[int], Awaitable[None]]

WS_LIMITER_ERRORS = Counter(
    "solace_ws_limiter_errors_total", "Calls of the WebSocket limiter that Redis did not answer, so that nothing was limited."
)

ErrorCode = Literal["UNSUPPORTED_FRAME", "INVALID_FRAME", "INTERNAL", "AUTH_EXPIRED", "RATE_LIMITED",
                    "CONSENT_REQUIRED"]


@dataclass(frozen=True)
class ClientFrame:
    """A client frame that is answered (IF-12). ``content`` is empty when it is no message."""
    type: Literal["chat.message", "ping", "auth"]
    content: str = ""
    client_message_id: str | None = None
    token: str = field(default="", repr=False)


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
    if kind == "auth":
        token = data.get("token")
        if not is_text(token) or len(token.split()) != 1:
            raise refused("INVALID_FRAME", "token must be an access token")
        if "content" in data or "message" in data:  # it would get no answer
            raise refused("INVALID_FRAME", "An auth frame carries no message")
        return ClientFrame("auth", token=token)
    if kind not in ("chat.message", "message"):
        raise refused("UNSUPPORTED_FRAME", "The frame type is not supported")
    written = "content" if kind == "chat.message" else "message"
    content, message_id = data.get(written), data.get("client_message_id")
    if not content or not is_text(content) or len(content) > MAX_MESSAGE_LENGTH:
        raise refused("INVALID_FRAME", f"{written} must be a text of 1 to {MAX_MESSAGE_LENGTH} characters")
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


class WsToken:
    """
    The access token of one socket. A socket can outlive it, so it is checked again with every frame (D-27).

    ``claims`` is the payload of the token that was accepted last, and ``checked_at`` when that was (monotonic).
    """

    def __init__(self, token: str, user_id: str, claims: Any) -> None:
        self._token, self._user_id, self.claims = token, user_id, claims
        self.checked_at = time.monotonic()

    async def holds(self, shows_risk: Callable[[], Awaitable[bool]]) -> bool:
        """
        Whether the token is still valid. Never raises; a check that fails is a no.

        ``shows_risk`` tells whether the message that waits for the answer shows a risk. It is only asked when the
        revocation store is slow.
        """
        return await self._accept(self._token, shows_risk)

    async def replace(self, token: str, shows_risk: Callable[[], Awaitable[bool]]) -> bool:
        """Take over a new token of the same user, also when the old one is no longer valid. False when it does not fit."""
        return await self._accept(token, shows_risk)

    async def _accept(self, token: str, shows_risk: Callable[[], Awaitable[bool]]) -> bool:
        try:
            result = await self._validated(token, shows_risk)
        except Exception as e:  # the class only: the text can quote the token
            logger.error("websocket_token_check_failed", error_type=type(e).__name__)
            return False
        if not result.success or not result.payload or result.user_id != self._user_id:
            return False
        self._token, self.claims, self.checked_at = token, result.payload, time.monotonic()
        return True

    @staticmethod
    async def _validated(token: str, shows_risk: Callable[[], Awaitable[bool]]) -> Any:
        from solace_security.middleware import _get_jwt_manager

        manager, started = _get_jwt_manager(), time.monotonic()
        check = asyncio.ensure_future(manager.validate_access_token_async(token))
        try:
            await asyncio.wait({check}, timeout=TOKEN_CHECK_URGENT_SECONDS)
            if not check.done() and not await shows_risk():
                await asyncio.wait({check}, timeout=max(0.0, started + TOKEN_CHECK_SECONDS - time.monotonic()))
            return check.result() if check.done() else manager.validate_access_token(token)
        finally:
            check.cancel()  # nothing happens to a check that is done


class _Count:
    """How often something happened in a window. The first time after a window begins the next one."""

    def __init__(self) -> None:
        self._until, self._times = 0.0, 0

    def add(self) -> int:
        now = time.monotonic()
        if now >= self._until:
            self._until, self._times = now + LIMIT_WINDOW_SECONDS, 0
        self._times += 1
        return self._times


class WsLimiter:
    """
    How many sockets a user may have, and how many messages they may send in a window (D-26).

    The counts are in Redis, for all processes. Without one (development and test) they are in this process. While Redis
    does not answer, everything is let through.
    """

    def __init__(self, redis: Any, *, max_per_user: int, max_frame_bytes: int, messages_per_minute: int) -> None:
        self._redis = redis
        self._max_per_user, self._max_frame_bytes, self._max_messages = max_per_user, max_frame_bytes, messages_per_minute
        self._sockets: dict[str, dict[str, Closer | None]] = {}  # those of this process
        self._counts: dict[str, _Count] = {}
        self._releases: set[asyncio.Task[None]] = set()
        self._down = False

    @staticmethod
    def _key(kind: str, user: str) -> str:
        return f"orchestrator:ws:{kind}:{user}"

    def frame_too_large(self, raw: str) -> bool:
        """Whether a frame has more bytes than allowed, in UTF-8."""
        return len(raw) > self._max_frame_bytes or len(raw.encode(errors="surrogatepass")) > self._max_frame_bytes

    async def register(self, user_id: str, connection_id: str, *, closer: Closer | None = None) -> bool:
        """
        Count a socket that opens, with an id that was never used before. False when the user has too many. ``closer`` is
        for ``close_user``.
        """
        user = str(user_id).lower()
        if self._redis is None and len(self._sockets.get(user, {})) >= self._max_per_user:
            return False
        self._sockets.setdefault(user, {})[connection_id] = closer
        if self._redis is None:
            return True
        key, now = self._key("sockets", user), time.time()
        pipe = self._redis.pipeline()
        pipe.zremrangebyscore(key, "-inf", now)
        pipe.zadd(key, {connection_id: now + SOCKET_TTL_SECONDS})
        pipe.zcard(key)
        pipe.expire(key, SOCKET_TTL_SECONDS)
        found = await self._ask(pipe.execute())
        if found is None or found[2] <= self._max_per_user:
            return True
        # Nobody waits for it: a message that the socket has sent is still to be screened.
        release = asyncio.create_task(self.release(user, connection_id))
        self._releases.add(release)
        release.add_done_callback(self._releases.discard)
        return False

    async def release(self, user_id: str, connection_id: str) -> None:
        """Stop to count a socket. Nothing happens for one that is not registered."""
        user = str(user_id).lower()
        mine = self._sockets.get(user, {})
        mine.pop(connection_id, None)
        if not mine:
            self._sockets.pop(user, None)
        if self._redis is not None:
            await self._ask(self._redis.zrem(self._key("sockets", user), connection_id))

    async def allow_message(self, user_id: str) -> bool:
        """Count one message. False when the user has sent too many in this window, over all sockets."""
        user = str(user_id).lower()
        if self._redis is None:
            if user not in self._counts and len(self._counts) >= MAX_COUNTED_USERS:
                self._counts.pop(next(iter(self._counts)))
            return self._counts.setdefault(user, _Count()).add() <= self._max_messages
        key = self._key("messages", user)
        pipe = self._redis.pipeline()  # one transaction: the count never stays without its end
        pipe.set(key, 0, ex=LIMIT_WINDOW_SECONDS, nx=True)
        pipe.incr(key)
        found = await self._ask(pipe.execute())
        return found is None or found[1] <= self._max_messages

    async def close_user(self, user_id: str, code: int) -> None:
        """End every socket that the user has in this process."""
        closers = [closer for closer in self._sockets.get(str(user_id).lower(), {}).values() if closer]
        for failure in await asyncio.gather(*(closer(code) for closer in closers), return_exceptions=True):
            if isinstance(failure, Exception):
                logger.error("websocket_close_failed", code=code, error_type=type(failure).__name__)

    async def renew(self) -> None:
        """Say that the sockets of this process are still open. Those of an outage of Redis are counted from now on."""
        if self._redis is None or not self._sockets:
            return
        until = time.time() + SOCKET_TTL_SECONDS
        held = {user: list(mine) for user, mine in self._sockets.items()}
        pipe = self._redis.pipeline(transaction=False)
        for user, connections in held.items():
            pipe.zadd(self._key("sockets", user), dict.fromkeys(connections, until))
            pipe.expire(self._key("sockets", user), SOCKET_TTL_SECONDS)
        if await self._ask(pipe.execute(), _RENEW_LIMIT_SECONDS) is None:
            return
        for user, connections in held.items():
            for ended in set(connections) - set(self._sockets.get(user, {})):  # while Redis was asked
                await self._ask(self._redis.zrem(self._key("sockets", user), ended))

    async def run(self) -> None:
        """Renew the sockets of this process until cancelled."""
        while True:
            await asyncio.sleep(RENEW_SECONDS)
            try:
                await self.renew()
            except Exception as e:
                logger.error("ws_limiter_renew_failed", error_type=type(e).__name__)

    async def _ask(self, call: Awaitable[Any], seconds: float | None = None) -> Any:
        """The answer of Redis, or None when it fails or takes too long. One warning for each outage."""
        asked = asyncio.ensure_future(call)
        try:
            await asyncio.wait({asked}, timeout=LIMITER_REDIS_SECONDS if seconds is None else seconds)
            error = asked.exception() if asked.done() else TimeoutError()
        finally:
            asked.cancel()  # nothing happens to a call that is done
        if error is None:
            self._down = False
            return asked.result()
        WS_LIMITER_ERRORS.inc()
        if not self._down:  # the class only: the text can hold the Redis URL
            logger.warning("ws_limiter_unavailable", error_type=type(error).__name__)
        self._down = True
        return None


class SocketLimits:
    """What one socket may still send. Without a limiter only the frames that are no message are limited."""

    def __init__(self, limiter: WsLimiter | None, user_id: str) -> None:
        self._limiter, self._user_id = limiter, user_id
        self._others, self._breaches = _Count(), _Count()

    def frame_too_large(self, raw: str) -> bool:
        return self._limiter is not None and self._limiter.frame_too_large(raw)

    async def admit(self, *, message: bool) -> Literal["ok", "refuse", "close"]:
        """Count one frame. The first message over the limit is refused; a second one in the same window ends the socket."""
        if not message:
            return "ok" if self._others.add() <= OTHER_FRAMES_PER_MINUTE else "close"
        if self._limiter is None or await self._limiter.allow_message(self._user_id):
            return "ok"
        return "refuse" if self._breaches.add() == 1 else "close"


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
        # How many frames the client gets again.
        self.replayed = 0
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
        self.replayed = len(replay.messages)

    def put(self, frames: list[dict[str, Any]]) -> None:
        """Queue frames, and buffer the ones that are replayed. They are safe before the first of them is sent."""
        for frame in frames:
            if self._replay_buffer is not None and frame["type"] in _REPLAYED_FRAMES:
                frame = self._replay_buffer.append(self._thread_id, frame)
                for other in self._open.get(self._thread_id, set()) - {self}:
                    other._frames.append(frame)
                    other._from_others.set()
            self._frames.append(frame)

    def drop(self) -> None:
        """Forget the queued frames: the socket's thread has turned out not to be the user's."""
        self._frames.clear()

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
