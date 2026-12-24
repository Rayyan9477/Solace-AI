"""WS-08 real-infra tests: the user-service identity stack, from its own suite's test kit, on real stores.

``identity_testkit`` imports the service as the package ``src``, and so do the tests of notification-service with
theirs. CI runs all of ``tests/realinfra`` in one process, so this directory keeps its ``src`` to itself: it is in
``sys.modules`` only while the kit is imported and while a test of this directory runs. A test here therefore takes
service names from ``identity_testkit``, never from ``src``.
"""
from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import UUID, uuid4

import asyncpg
import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[3] / "services" / "user-service"
# The same test-only values as services/user-service/tests/conftest.py, which also sets keys no test here reads.
_TEST_SECRET = "test_secret_key_for_pytest_only_not_for_production_use_minimum_32_chars"
_TEST_ENV = {
    "USER_SERVICE_JWT_SECRET_KEY": _TEST_SECRET,
    "USER_SERVICE_FIELD_ENCRYPTION_KEY": _TEST_SECRET,
    "SECURITY_JWT_SECRET": _TEST_SECRET,
    "ENCRYPTION_MASTER_KEY": "ab" * 32,
    "ENCRYPTION_SEARCH_HASH_SALT": "synthetic-search-salt-for-tests-only",
    "ENCRYPTION_KEY_ID": "test-k1",
    "SERVICE_NOTIFICATION_SERVICE_URL": "http://127.0.0.1:9",
}
_own_modules: dict[str, ModuleType] = {}


def _take_service_modules() -> dict[str, ModuleType]:
    """Remove ``src`` and the service's test helper ``fixtures`` from ``sys.modules`` and return them."""
    names = [name for name in sys.modules if name.partition(".")[0] in ("src", "fixtures")]
    return {name: sys.modules.pop(name) for name in names}


@contextmanager
def _user_service() -> Iterator[None]:
    """user-service as ``src``. What the process had before is put back, the loaded ``src`` of another service too."""
    path, others = sys.path[:], _take_service_modules()
    sys.modules.update(_own_modules)
    sys.path[:0] = [str(SERVICE_ROOT / "tests"), str(SERVICE_ROOT)]
    try:
        with pytest.MonkeyPatch.context() as env:
            for name, value in _TEST_ENV.items():
                if name not in os.environ:
                    env.setenv(name, value)
            yield
    finally:
        _own_modules.update(_take_service_modules())
        sys.modules.update(others)
        sys.path[:] = path


with _user_service():
    importlib.import_module("identity_testkit")


@pytest.fixture(autouse=True)
def _user_service_is_src() -> Iterator[None]:
    """The service imports some of its modules, and Pydantic looks some of them up, only when a test runs."""
    with _user_service():
        yield


# A value for each type of a ``users`` column that must be given, by ``information_schema.columns.data_type``.
_MINIMAL_VALUES: dict[str, Callable[[], Any]] = {
    "uuid": uuid4,
    "text": lambda: f"t-{uuid4().hex[:12]}",
    "character varying": lambda: f"t-{uuid4().hex[:12]}",
    "boolean": lambda: False,
    "smallint": lambda: 0,
    "integer": lambda: 0,
    "bigint": lambda: 0,
    "timestamp with time zone": lambda: datetime.now(UTC),
    "jsonb": lambda: "{}",
}


@pytest.fixture
def insert_minimal_user() -> Callable[[asyncpg.Connection], Awaitable[UUID]]:
    """``async insert(conn) -> UUID``: a users row with only what the migrated table asks for.

    A fixture and not a function to import: another directory's ``conftest`` module could shadow this one.
    """

    async def insert(conn: asyncpg.Connection) -> UUID:
        columns = await conn.fetch("""
            SELECT column_name, data_type FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'users' AND is_nullable = 'NO'
              AND column_default IS NULL AND is_generated = 'NEVER' AND is_identity = 'NO'
        """)
        row = {column["column_name"]: _MINIMAL_VALUES[column["data_type"]]() for column in columns}
        row.setdefault("id", uuid4())
        names, params = ", ".join(row), ", ".join(f"${n}" for n in range(1, len(row) + 1))
        # The names come from the catalogue; every value is a bound parameter.
        await conn.execute(f"INSERT INTO users ({names}) VALUES ({params})", *row.values())  # noqa: S608
        return row["id"]

    return insert
