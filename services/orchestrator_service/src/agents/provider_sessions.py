"""
Solace-AI Orchestrator Service - Provider Sessions.

What the agents of a provider with sessions (therapy, diagnosis) share: the provider's session of a thread, the risk
that its answers name, and the history that it accepts.
"""
from __future__ import annotations

import asyncio
import re
from collections.abc import Coroutine, Iterable
from typing import Any
from uuid import UUID

import structlog

from solace_clinical import CATEGORIES
from solace_common.enums import CrisisLevel

from ..infrastructure.clients import agent_threads
from ..infrastructure.thread_registry import Provider, ThreadBinding
from ..langgraph.crisis_screen import max_level, risk_rank
from ..langgraph.state_schema import OrchestratorState

logger = structlog.get_logger(__name__)

# How long an agent waits for one call to the thread registry. The user waits for the reply, and the provider needs the
# rest of the node's time.
REGISTRY_SECONDS = 1.0
MAX_HISTORY_MESSAGES = 10

_REASON_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")

# A running call needs a strong reference, also one that was given up and still cleans up.
_registry_calls: set[asyncio.Task[Any]] = set()


def _registry_call_ended(task: asyncio.Task[Any]) -> None:
    _registry_calls.discard(task)
    if not task.cancelled():
        task.exception()  # retrieved, so that asyncio does not log the error of a call that was given up


async def _within_limit(call: Coroutine[Any, Any, Any]) -> Any:
    """
    Await ``call`` for ``REGISTRY_SECONDS``, then raise ``TimeoutError`` and leave it behind, cancelled.

    Not ``asyncio.wait_for``: that waits until the call has cleaned up its connection, which can take a minute while the
    database is silent.
    """
    task = asyncio.create_task(call)
    _registry_calls.add(task)
    task.add_done_callback(_registry_call_ended)
    try:
        await asyncio.wait({task}, timeout=REGISTRY_SECONDS)
        if not task.done():
            raise TimeoutError
        return task.result()
    finally:
        task.cancel()  # does nothing to a call that has ended


async def thread_binding(state: OrchestratorState) -> ThreadBinding | None:
    """The turn's thread with its provider sessions. None when it is not bound, or the registry gives no answer."""
    threads = agent_threads()
    if threads is None:
        return None
    try:
        return await _within_limit(threads.get_binding(state.get("thread_id", ""), state.get("user_id", "")))
    except Exception as e:
        logger.error("provider_session_not_read", error_type=type(e).__name__)
        return None


async def store_provider_session(
    state: OrchestratorState, provider: Provider, session_id: UUID | None, *, diagnosis_turns: int | None = None
) -> None:
    """
    Keep the provider's session for the next turns of the thread; None forgets it.

    Never raises: the reply is worth more. After a failed write the next turn sends an old session id, which the
    provider refuses, or starts one more session.
    """
    threads = agent_threads()
    if threads is None:
        return
    try:
        await _within_limit(threads.set_provider_session(
            state.get("thread_id", ""), state.get("user_id", ""), provider, session_id, diagnosis_turns=diagnosis_turns
        ))
    except Exception as e:
        logger.error("provider_session_not_stored", provider=provider, error_type=type(e).__name__)


def answer_body(response: Any) -> Any:
    """The JSON of an answer, or None when it has none."""
    try:
        return response.json()
    except ValueError:
        return None


def reason_codes(body: Any) -> list[str]:
    """What an answer says that it did without. The codes of a failure are in its ``detail``; other text is left out."""
    parts = [body, body.get("detail")] if isinstance(body, dict) else []
    listed = [part.get("degraded") for part in parts if isinstance(part, dict)]
    return [code for codes in listed if isinstance(codes, list) for code in codes
            if isinstance(code, str) and _REASON_CODE.fullmatch(code)]


_TOPICS = "risk_categories"  # what a level is about; the other lists of a provider are alerts


class ProviderRisk:
    """
    The risk that one provider found in the user's message, over all its answers of a turn. It only rises.

    It reads the raw answers, also those of a failure, so that it does not depend on the rest of the body. What it
    keeps are levels and category codes, never the text of an answer.
    """

    def __init__(self, source: str, code_fields: Iterable[str]) -> None:
        """
        Args:
            source: The ``signal_source`` of the safety flags
            code_fields: The fields that list what the provider found. One that is not empty means at least ELEVATED,
                also when it holds no known code: an alert that cannot be read is not an all-clear.
                Only ``risk_categories`` with nothing but known codes beside the level LOW stays LOW: it names the
                topics of an ordinary message, such as a bad night, and no alert.
        """
        self._source = source
        self._code_fields = tuple(code_fields)
        self._level = CrisisLevel.NONE
        self._codes: frozenset[str] = frozenset()

    def note(self, body: Any) -> None:
        """Read an answer. The risk of a failure is in its ``detail``."""
        if not isinstance(body, dict):
            return
        for part in (body, body.get("detail")):
            if isinstance(part, dict):
                self._read(part)

    def _read(self, part: dict[str, Any]) -> None:
        level = part.get("risk_level")
        if level is not None:
            self._level = max_level(self._level, level)  # a level that cannot be read counts as HIGH
        for name in self._code_fields:
            listed = part.get(name)
            if not listed:
                continue
            items = listed if isinstance(listed, list) else [listed]
            known = [item for item in items if isinstance(item, str) and item in CATEGORIES]
            self._codes |= set(known)
            topics = name == _TOPICS and isinstance(listed, list) and len(known) == len(items)
            if not (topics and level == CrisisLevel.LOW.value):
                self._level = max_level(self._level, CrisisLevel.ELEVATED)

    @property
    def level(self) -> CrisisLevel:
        """The highest level so far."""
        return self._level

    @property
    def categories(self) -> list[str]:
        """The known category codes."""
        return sorted(self._codes)

    @property
    def is_crisis(self) -> bool:
        """HIGH or above."""
        return risk_rank(self._level) >= risk_rank(CrisisLevel.HIGH)

    def safety_flags(self) -> dict[str, Any] | None:
        """
        The ``safety_flags`` update at ELEVATED or above, else None.

        It names no detection layer and no confidence: ``run_turn`` has its own for a level that the graph raised.
        """
        if risk_rank(self._level) < risk_rank(CrisisLevel.ELEVATED):
            return None
        return {"risk_level": self._level.value, "categories": self.categories, "signal_source": self._source}


def conversation_history(state: OrchestratorState) -> list[dict[str, str]]:
    """What the user and the assistant said last, without the current message, which a provider gets on its own."""
    messages = list(state.get("messages") or [])
    if messages and messages[-1].get("role") == "user" and messages[-1].get("content") == state.get("current_message"):
        messages.pop()
    said = [
        {"role": message["role"], "content": message["content"]}
        for message in messages
        if message.get("role") in ("user", "assistant") and isinstance(message.get("content"), str) and message["content"]
    ]
    return said[-MAX_HISTORY_MESSAGES:]
