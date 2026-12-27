"""MVP-114: a log line written before a container is recreated is still queryable afterwards (dev and strict profiles).

Loki is published on a loopback port only in this stack (infrastructure/test/compose/loki-e2e.yml)."""
from __future__ import annotations

import time
import uuid

import httpx
import pytest

from solace_testing.e2e import wait_ready
from solace_testing.e2e_manifest import hop

pytestmark = [pytest.mark.e2e, pytest.mark.integration, pytest.mark.timeout(1800, func_only=True),
              pytest.mark.profile("dev", "strict")]

SERVICE = "safety-service"


def _found(loki: str, marker: str, timeout: float) -> list:
    deadline = time.monotonic() + timeout
    while True:
        r = httpx.get(f"{loki}/loki/api/v1/query_range", timeout=10, trust_env=False,
                      params={"query": f'{{service="{SERVICE}"}} |= "{marker}"', "limit": 5, "since": "1h"})
        result = r.json()["data"]["result"] if r.status_code == 200 else []
        if result or time.monotonic() > deadline:
            return result
        time.sleep(5)


def test_logs_survive_container_recreate(e2e_stack):
    marker = f"logprobe-{uuid.uuid4().hex[:12]}"
    before = e2e_stack.compose("ps", "-q", SERVICE).stdout.strip()
    # an unmatched route is logged at INFO (route "__unmatched__") with the bound request id
    e2e_stack.call(SERVICE, "GET", "/api/v1/safety/__logprobe__", headers={"X-Request-ID": marker})
    e2e_stack.compose("up", "-d", "--force-recreate", "--no-deps", SERVICE, timeout=600)
    assert e2e_stack.compose("ps", "-q", SERVICE).stdout.strip() != before   # the old container and its json-file are gone
    wait_ready(e2e_stack, SERVICE, 300)
    with hop("log_query"):
        result = _found(e2e_stack.urls["loki"], marker, 180)
        assert result, "the line of the removed container is not in Loki"
        assert set(result[0]["stream"]) - {"detected_level"} == {"service", "container"}
