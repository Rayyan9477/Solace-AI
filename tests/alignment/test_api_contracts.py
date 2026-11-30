"""Alignment tests for API contracts between callers and services.

Verifies that peer-service URLs, versioned API prefixes and port numbers are
consistent between callers and the services they target. The checks read the
IF-02 env registry and parse source with ``ast``; they never import or edit the
modules they inspect, so the orchestrator rewrites of W1 (IF-06, IF-11) do not
break them for the wrong reason (MVP-357, WS-05.7). Field shapes are pinned by
the IF-20 contract files under tests/contracts.
"""

import ast
import re
from pathlib import Path
from urllib.parse import urlsplit

from deploy.env.registry import load_registry
from solace_testing.e2e import SERVICE_PORTS

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
AGENTS_DIR = PROJECT_ROOT / "services" / "orchestrator_service" / "src" / "agents"

# The IF-11 providers the orchestrator calls: safety, therapy, diagnosis, personality and memory.
ORCHESTRATOR_PROVIDERS = ("safety", "therapy", "diagnosis", "memory", "personality")
_PEER_URL = re.compile(r"^SERVICE_([A-Z]+)_SERVICE_URL$")
_VERSIONED = re.compile(r"^/api/v1/(" + "|".join(ORCHESTRATOR_PROVIDERS) + r")/")


def _peer_url_rows():
    return [row for row in load_registry() if _PEER_URL.match(row.name)]


def _api_constants(source: str) -> list[tuple[int, str]]:
    """Every string constant (f-string parts included) that starts with ``/api``, with its line."""
    return [(node.lineno, node.value) for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("/api")]


def _unversioned(source: str) -> list[tuple[int, str]]:
    return [(line, value) for line, value in _api_constants(source) if not _VERSIONED.match(value)]


class TestApiContractAlignment:
    """Tests that API contracts match between callers and services."""

    def test_peer_service_urls_match_service_ports(self) -> None:
        """Every registry ``SERVICE_*_SERVICE_URL`` default targets a known service on its own port.

        ``SERVICE_PORTS`` (solace_testing.e2e) is the port map the compose stack and the E2E harness use; a
        peer URL on another port fails every inter-service call at runtime.
        """
        rows = _peer_url_rows()
        assert rows, "no SERVICE_*_SERVICE_URL rows in deploy/env/env-contract.yaml"
        drift = []
        for row in rows:
            named = _PEER_URL.match(row.name).group(1).lower() + "-service"
            for value in (row.dev_default, row.strict_default):
                if value is None:
                    continue
                url = urlsplit(value)
                if url.hostname not in SERVICE_PORTS or url.port != SERVICE_PORTS[url.hostname]:
                    drift.append(f"{row.name}: {value} is not a service on its SERVICE_PORTS port")
                elif named in SERVICE_PORTS and url.hostname != named:
                    drift.append(f"{row.name}: {value} does not target {named}")
        assert drift == []

    def test_orchestrator_agents_use_versioned_provider_prefixes(self) -> None:
        """Every ``/api...`` constant in the orchestrator's agent modules starts with ``/api/v1/<provider>/``.

        Only parses the agent modules (owned by WS-10/WS-11). The same lock for the orchestrator's client
        module belongs to that module's owner (WS-11.2, request 15 of WS-05).
        """
        modules = sorted(AGENTS_DIR.glob("*.py"))
        assert modules, f"no orchestrator agent modules under {AGENTS_DIR}"
        found, drift = 0, []
        for module in modules:
            source = module.read_text(encoding="utf-8")
            found += len(_api_constants(source))
            drift += [f"{module.name}:{line}: {value}" for line, value in _unversioned(source)]
        assert found, "no /api constants found in the agent modules; the check would be vacuous"
        assert drift == []

    def test_prefix_check_flags_unversioned_and_unknown_provider_paths(self) -> None:
        """The prefix check is not vacuous: it flags the drift it exists to catch."""
        source = (
            'A = "/api/safety/check"\n'
            'B = f"{base}/api/v2/therapy/sessions"\n'
            'C = f"{base}/api/v1/users/me"\n'
            'D = f"{base}/api/v1/diagnosis/assess"\n'
            'E = "see /api/v1/anything in prose"\n'
        )
        assert [line for line, _ in _unversioned(source)] == [1, 2, 3]

    def test_notification_reaches_user_service_on_8001(self) -> None:
        """notification-service receives ``SERVICE_USER_SERVICE_URL`` and it ends in ``:8001``.

        The user service runs on port 8001 (SERVICE_PORTS); notification reads the on-call roster
        and contact details from it, so a wrong port silently stops crisis pages from resolving a recipient.
        """
        rows = [row for row in load_registry()
                if row.name == "SERVICE_USER_SERVICE_URL" and "notification-service" in row.services]
        assert rows, "SERVICE_USER_SERVICE_URL does not list notification-service"
        assert SERVICE_PORTS["user-service"] == 8001
        for row in rows:
            assert row.dev_default is not None and row.dev_default.endswith(":8001"), row.dev_default
