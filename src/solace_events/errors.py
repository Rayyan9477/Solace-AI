"""Solace-AI event plane errors."""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any


class EventStoreSchemaError(RuntimeError):
    """The event tables that Alembic slot ``010_event_plane`` creates are absent or incomplete (MVP-266).

    Services never create these tables (D-01: Alembic is the only schema of record; D-02: ``solace_app`` has no
    DDL), so a store's ``ensure_table()`` raises this at startup instead of running DDL. ``missing`` maps each
    table to the columns it lacks; a table that is absent, or not visible to the connected role, lists all of its
    columns. The message names tables and columns only, never a DSN or a value.
    """

    def __init__(self, missing: Mapping[str, Iterable[str]]) -> None:
        self.missing: dict[str, list[str]] = {table: sorted(columns) for table, columns in sorted(missing.items())}
        detail = "; ".join(f"{table}: {', '.join(columns)}" for table, columns in self.missing.items())
        super().__init__(
            "event store schema is not at slot 010_event_plane; apply the migrations as solace_migrator "
            f"(python -m scripts.db.migrate upgrade head). Missing, or not visible to this role: {detail}"
        )

    def __reduce__(self) -> tuple[type[EventStoreSchemaError], tuple[dict[str, list[str]]]]:
        return (type(self), (self.missing,))


class OutboxOwnershipError(ValueError):
    """An outbox record owned by another service, or by a blank owner, was given to a store (MVP-133).

    A store writes only its own service's ``event_outbox`` rows, the same per-service ownership its claim
    enforces: a foreign-owned row would be published by the other service's poller, and a blank-owned one could
    never be claimed by any poller. Nothing is written. The message names only the two service names.
    """

    def __init__(self, *, store_service: str, record_service: str) -> None:
        self.store_service = store_service
        self.record_service = record_service
        super().__init__(
            f"outbox record owned by source_service {record_service!r} refused by the {store_service!r} store: "
            "a store writes only its own service's rows (MVP-133)"
        )

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuild_outbox_ownership_error, (self.store_service, self.record_service))


def _rebuild_outbox_ownership_error(store_service: str, record_service: str) -> OutboxOwnershipError:
    return OutboxOwnershipError(store_service=store_service, record_service=record_service)


class EventPlaneError(Exception):
    """Base of the IF-05 event plane errors."""


class RetryableEventError(EventPlaneError):
    """A handler failure worth retrying: the consumer retries the message in place with backoff (IF-05)."""


class NonRetryableEventError(EventPlaneError):
    """A handler failure no retry can fix: the consumer dead-letters the message at once, ``is_retriable=False``."""


class EventPublishError(EventPlaneError):
    """An event could not be written to the outbox, so it was not published (IF-05 ``publish``)."""


class EventPlaneConfigError(EventPlaneError, RuntimeError):
    """The event plane was configured unsafely (for example an in-memory store in a strict environment)."""


class EventPlaneNotStartedError(EventPlaneError, RuntimeError):
    """The event plane was used before it was started."""


class MalformedEventError(NonRetryableEventError):
    """A consumed message is not an event: undecodable bytes, a non-object value or no string ``event_type``."""


_SAFE_MESSAGE_MAX_CHARS = 200
# Where an error text starts to quote a value: pydantic (as text, ``errors()`` or ``json()``), PostgreSQL and asyncpg.
_QUOTED_VALUE = re.compile(
    r"""input_value=|['"]input['"]:|DETAIL:|CONTEXT:|Failing row contains"""
    r"|invalid input for query argument|invalid input syntax for"
)


def _text_safe(text: str) -> str:
    """``text`` as a Postgres TEXT column can hold it: NUL and lone surrogates become backslash escapes."""
    return text.replace("\x00", "\\x00").encode("utf-8", "backslashreplace").decode("utf-8")


def _bounded(text: str) -> str:
    """``text`` as Postgres TEXT can hold it, cut to the limit after the escaping, which makes it longer."""
    return _text_safe(text[:_SAFE_MESSAGE_MAX_CHARS])[:_SAFE_MESSAGE_MAX_CHARS]


def safe_error_message(exc: BaseException) -> str:
    """An error message safe to store and log: no input values, bounded length, storable as Postgres TEXT.

    A pydantic ``ValidationError`` renders the rejected input values (``input_value=...``), which can be PHI, so it
    is reduced to ``"ValidationError: <n> error(s) at <loc>[, <loc>]"``: the error count and the field locations
    only. Any other exception gives ``"<type name>: <str(exc)>"`` (``<unprintable>`` when ``str(exc)`` raises), cut where
    it starts to quote a value, as an error that wraps a ``ValidationError`` or a database error does (MVP-054). What
    follows the type name is at most 200 characters, the error count, the locations and all escapes included. A
    location can carry a key taken from the payload, so NUL and lone surrogates are escaped (``\\x00``, ``\\ud800``): a
    DLQ row whose message TEXT cannot hold would never be written (W063-CRI-3).
    """
    from pydantic import ValidationError

    if isinstance(exc, ValidationError):
        errors = exc.errors(include_url=False, include_context=False, include_input=False)
        locations = list(dict.fromkeys(".".join(str(part) for part in err.get("loc", ())) or "<root>"
                                       for err in errors))
        return f"ValidationError: {_bounded(f'{len(errors)} error(s) at ' + ', '.join(locations))}"
    try:
        text = str(exc)
    except Exception:  # a message that cannot be rendered must not stop the dead letter
        text = "<unprintable>"
    text = _QUOTED_VALUE.split(text, maxsplit=1)[0]
    return f"{_text_safe(type(exc).__name__)}: {_bounded(text)}"
