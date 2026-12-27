"""WS-03.F6: the two suites of the whole stack hold one rule for published ports, shown here on a fake ``ps``.

``loki-e2e.yml`` publishes Loki for the tests. Loki has no login, so only the loopback address is accepted.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from solace_testing.e2e import MVP_SERVICES
from tests.e2e import test_mvp_039_stack_selftest as selftest
from tests.e2e import test_w0_boot_smoke as boot_smoke


def _row(service: str, url: str | None = None) -> dict:
    ports = [{"URL": url, "PublishedPort": 3100}] if url is not None else []
    return {"Service": service, "Name": f"p-{service}-1", "Publishers": ports}


def _stack(*extra: dict) -> SimpleNamespace:
    rows = [_row(s) for s in MVP_SERVICES] + [_row("caddy", "127.0.0.1"), _row("mailpit", "127.0.0.1"), *extra]
    out = "\n".join(json.dumps(r) for r in rows)
    return SimpleNamespace(project="p", compose=lambda *args: SimpleNamespace(stdout=out))


def _checks(stack: SimpleNamespace):
    yield lambda: selftest.test_mvp_039_no_fixed_container_names_and_only_test_ports_published(stack)
    yield lambda: boot_smoke._assert_only_edge_published(boot_smoke._ps_rows(stack))


def test_both_suites_accept_loki_on_the_loopback_address() -> None:
    for check in _checks(_stack(_row("loki", "127.0.0.1"))):
        check()


@pytest.mark.parametrize("extra", [
    _row("loki", "0.0.0.0"), _row("loki", "::"), _row("loki", ""),  # noqa: S104  # open to the network
    _row("postgres", "127.0.0.1"),
], ids=["loki-ipv4", "loki-ipv6", "loki-unknown", "postgres"])
def test_both_suites_refuse_any_other_published_port(extra: dict) -> None:
    for check in _checks(_stack(extra)):
        with pytest.raises(AssertionError):
            check()
