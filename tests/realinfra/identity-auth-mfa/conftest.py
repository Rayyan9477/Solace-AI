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
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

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
