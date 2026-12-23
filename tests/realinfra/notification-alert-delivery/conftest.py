"""WS-13 real-infra setup: notification-service as the package ``src``, plus its shared test helpers.

The service root and its tests directory go to the front of ``sys.path``, so the tests here import ``src.*``,
``notification_fakes`` and ``notification_repo_contract`` exactly as the service's own suite does. The repository root
also holds a ``src`` package: if that one (or another service's) is already loaded, the tests would silently run
against the wrong code, so collection stops instead. ``pg_migrated`` and the session event loop come from the parent
conftest.
"""
from __future__ import annotations

import sys
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parents[3] / "services" / "notification-service"

for _path in (SERVICE_ROOT / "tests", SERVICE_ROOT):
    sys.path[:] = [str(_path), *(p for p in sys.path if p != str(_path))]

import src  # noqa: E402 - only after the path is set

if Path(src.__file__ or "").resolve().parent != SERVICE_ROOT / "src":
    raise ImportError(f"'src' is already loaded from {src.__file__}, not from {SERVICE_ROOT / 'src'}: run this directory "
                      "in its own pytest process")
