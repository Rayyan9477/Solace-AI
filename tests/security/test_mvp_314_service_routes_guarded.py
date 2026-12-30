"""MVP-314 acceptance: every route that accepts a service token enforces a receiver-side permission.

Also (Ruling WS-07.11 2): a route that asks for a staff role also asks staff for a second factor, and
(Ruling WS-07.4) no service of the nine reads permissions from a token with ``AuthenticatedService.from_payload``.
A route with no authentication dependency (none at all, a check only inside the handler, a plain Starlette
route) must be in ``RUNTIME_ROUTES`` or ``PUBLIC_ROUTES``. The role checks made inside a handler
(``has_role_with_mfa``, ``can_access_subject``) carry no marker and are outside this file.

Each app is imported in a fresh interpreter: this file, run as a script, is that probe.
"""
from __future__ import annotations

import ast
import importlib
import json
import os
import subprocess
import sys
import tempfile
from functools import cache

import pytest
from fastapi import Depends, FastAPI
from fastapi.routing import APIRoute, APIWebSocketRoute
from starlette.responses import PlainTextResponse
from starlette.routing import Host, Mount, WebSocketRoute

from solace_security.middleware import (
    find_unguarded_service_routes,
    get_current_service,
    get_current_user,
    get_current_user_optional,
    require_mfa_for_roles,
    require_roles,
    require_service_permission,
)
from solace_security.service_auth import SERVICE_PERMISSIONS
from tests.bootstrap.test_service_conformance import REPO, SERVICES, _probe_env

STAFF_ROLES = frozenset({"clinician", "admin", "superadmin"})
# The apps that have staff routes today: the MFA check must see them, or it checks nothing.
STAFF_APPS = {"analytics-service", "notification-service", "user-service"}
# What the runtime serves without a token: probes, metrics and the API docs, which strict switches off.
RUNTIME_ROUTES = ["GET /live", "GET /ready", "GET /health", "GET /metrics", "GET,HEAD /openapi.json",
                  "GET,HEAD /docs", "GET,HEAD /docs/oauth2-redirect", "GET,HEAD /redoc"]
# Every other route that no dependency authenticates. Written out, so that a new one is added on purpose:
# an entry needs a reason why a caller without a token may reach the handler.
PUBLIC_ROUTES = {
    "analytics-service": [],
    "diagnosis-service": ["GET /"],  # service name and version
    "memory-service": [],
    "notification-service": [
        "GET /api/v1/notifications/health",
        "GET /api/v1/notifications/crisis-alerts/sign-in",  # a static page: it signs in and calls the guarded routes
        # The one-time token in the link of the crisis page is the credential.
        "GET /api/v1/notifications/crisis-alerts/ack/{token}",
        "POST /api/v1/notifications/crisis-alerts/ack/{token}",
    ],
    "orchestrator-service": [
        "GET /api/v1/orchestrator/agents",  # static list
        "WEBSOCKET /api/v1/orchestrator/ws/{session_id}",  # the handler checks the token (subprotocol or query)
    ],
    "personality-service": ["GET /api/v1/personality/traits", "GET /api/v1/personality/styles"],  # static lists
    "safety-service": [],
    "therapy-service": ["GET /", "GET /api/v1/therapy/techniques"],  # name and version, static list
    "user-service": [
        "GET /.well-known/jwks.json",  # public keys
        # Before a login there is no access token: a password, a one-time token or a code is the credential.
        "POST /api/v1/auth/register",
        "POST /api/v1/auth/login",
        "POST /api/v1/auth/refresh",
        "POST /api/v1/auth/revoke-token",  # the token to revoke is the credential
        "POST /api/v1/auth/verify-email",
        "POST /api/v1/auth/resend-verification",
        "POST /api/v1/auth/mfa/verify",
        "POST /api/v1/auth/password/forgot",
        "POST /api/v1/auth/password/reset",
        "GET /api/v1/auth/oauth/google/start",
        "GET /api/v1/auth/oauth/google/callback",
        "POST /api/v1/auth/oauth/google/exchange",
        "POST /api/v1/auth/oauth/google/link",
        "POST /api/v1/users/account-setup",
    ],
}
# The authentication dependencies that a service has of its own, next to the two shared ones.
OWN_AUTH = {"user-service": ("src.api_deps:get_current_user", "src.mfa:_enrolling")}
# Who holds each permission that a route of the nine apps asks for. Written out for the same reason: only a service
# that calls such a route holds its permission. Change both when a grant comes or goes.
HOLDERS = {
    "service:escalate": {"safety-service"},
    "service:read:diagnosis": {"orchestrator-service"},
    "service:read:memory": {"orchestrator-service", "therapy-service"},
    "service:read:oncall": {"notification-service"},
    "service:read:personality": {"orchestrator-service"},
    "service:read:safety": {"orchestrator-service"},
    "service:read:therapy": {"orchestrator-service"},
    "service:write:analytics": set(),  # events reach analytics over Kafka
    "service:write:notification": {"user-service"},
    "service:write:personality": {"orchestrator-service"},
    "service:write:therapy": {"orchestrator-service"},
}
_MARK = "REPORT="


def _calls(dependant):
    for sub in dependant.dependencies:
        yield sub.call
        yield from _calls(sub)


def _routes(routes, prefix=""):
    """``("<METHODS> <path>", dependency calls)`` of every route, those of mounted applications included.

    A route of another kind (a plain Starlette route, a mounted application without routes) has no calls.
    """
    for route in routes:
        path = prefix + getattr(route, "path", getattr(route, "host", ""))
        if isinstance(route, Mount | Host) and route.routes:
            yield from _routes(route.routes, path)
        elif isinstance(route, APIRoute | APIWebSocketRoute):
            methods = ",".join(sorted(getattr(route, "methods", None) or ())) or "WEBSOCKET"
            yield f"{methods} {path}", list(_calls(route.dependant))
        else:
            methods = ",".join(sorted(getattr(route, "methods", None) or ())) or type(route).__name__.upper()
            yield f"{methods} {path}", []


def _marked(calls, marker: str) -> set[str]:
    return {str(getattr(role, "value", role)) for call in calls for role in getattr(call, marker, ())}


def inspect_app(app: FastAPI, own_auth=()) -> dict:
    """What the tests below check. Every list is made route by route from the same walk, never from a dict by label."""
    routes = list(_routes(app.routes))
    authentication = [get_current_user, get_current_service, *own_auth]
    staff = [(label, _marked(calls, "__solace_roles__") & STAFF_ROLES, calls) for label, calls in routes]
    return {
        "unguarded": sorted(label for label, calls in routes if get_current_service in calls
                            and not _marked(calls, "__solace_service_permissions__")),
        # The helper that the services' own tests use. It does not walk Host routes.
        "helper": find_unguarded_service_routes(app),
        # Without the shared dependencies (a stub, a scan that sees no route) the two lists are empty for nothing.
        "authenticated": sum(any(call in (get_current_user, get_current_service) for call in calls)
                             for _label, calls in routes),
        "staff": sorted(label for label, roles, _ in staff if roles),
        "no_mfa": sorted(label for label, roles, calls in staff
                         if not roles <= _marked(calls, "__solace_mfa_roles__")),
        # A list and not a set: a second open route under a known label counts too.
        "open": sorted(label for label, calls in routes if not any(call in authentication for call in calls)),
        "permissions": sorted(set().union(*(_marked(calls, "__solace_service_permissions__")
                                            for _label, calls in routes))),
    }


@cache
def _report(service: str) -> dict:
    svc = SERVICES[service]
    env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "USERPROFILE", "HOME") if k in os.environ}
    env.update(_probe_env(), PYTHONPATH=os.pathsep.join(str(p) for p in svc.paths), ENVIRONMENT="test",
               TELEMETRY_ENABLED="false")
    # The working directory has no .env file, so that no settings class reads one.
    with tempfile.TemporaryDirectory() as empty:
        out = subprocess.run([sys.executable, __file__, svc.module, *OWN_AUTH.get(service, ())], cwd=empty, env=env,
                             capture_output=True, text=True, timeout=240)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads([line for line in out.stdout.splitlines() if line.startswith(_MARK)][-1][len(_MARK):])


@pytest.mark.parametrize("service", sorted(SERVICES))
def test_every_service_token_route_enforces_a_permission(service):
    report = _report(service)
    assert report["authenticated"], f"{service}: the scan sees no route with authentication"
    assert report["unguarded"] == report["helper"] == [], f"{service} has service-token routes without a permission"


@pytest.mark.parametrize("service", sorted(SERVICES))
def test_a_route_without_authentication_is_a_known_public_one(service):
    assert _report(service)["open"] == sorted(RUNTIME_ROUTES + PUBLIC_ROUTES[service]), (
        f"{service}: a route lost its authentication dependency, or the list of public routes is out of date")


def test_each_permission_that_a_route_asks_for_has_only_its_known_holders():
    asked = set().union(*(_report(service)["permissions"] for service in SERVICES))
    granted = {permission: {identity.value for identity, grants in SERVICE_PERMISSIONS.items()
                            if permission in {grant.value for grant in grants}} for permission in asked}
    assert granted == HOLDERS


def test_the_scan_reports_every_route_without_an_authentication_dependency():
    app = FastAPI(openapi_url=None)

    async def handler():
        return None

    async def own_auth():
        return None

    async def in_the_handler(request):
        await get_current_service(request, None)

    async def asgi(scope, receive, send):
        await PlainTextResponse("")(scope, receive, send)

    app.add_api_route("/none", handler, methods=["POST"])
    app.add_api_route("/optional", handler, dependencies=[Depends(get_current_user_optional)])
    app.add_api_route("/own", handler, dependencies=[Depends(own_auth)])
    app.add_api_route("/user", handler, dependencies=[Depends(get_current_user)])
    app.add_api_route("/role", handler, dependencies=[Depends(require_roles("admin"))])
    app.add_api_route("/service", handler, dependencies=[Depends(require_service_permission("service:x"))])
    app.add_api_route("/twice", handler)
    app.add_api_route("/twice", handler)
    app.add_api_websocket_route("/socket", handler)
    app.add_route("/plain", in_the_handler, methods=["POST"])
    app.router.routes.append(WebSocketRoute("/plain-socket", in_the_handler))
    app.mount("/asgi", asgi)
    sub = FastAPI(openapi_url=None)
    sub.add_api_route("/none", handler)
    app.mount("/sub", sub)
    app.host("internal.test", sub)
    # Two handlers on one path: the router serves the first, whichever of them has the guard.
    guarded, bare = Depends(require_service_permission("service:x")), Depends(get_current_service)
    for path, dependency in (("/first", bare), ("/first", guarded), ("/last", guarded), ("/last", bare)):
        app.add_api_route(path, handler, dependencies=[dependency])
    sub.add_api_route("/token", handler, dependencies=[bare])

    expected = ["GET /optional", "GET /sub/none", "GET /twice", "GET /twice", "GET internal.test/none",
                "MOUNT /asgi", "POST /none", "POST /plain", "WEBSOCKET /socket", "WEBSOCKETROUTE /plain-socket"]
    assert inspect_app(app, [own_auth])["open"] == expected
    assert inspect_app(app)["open"] == sorted([*expected, "GET /own"])
    assert inspect_app(app)["permissions"] == ["service:x"]
    assert inspect_app(app)["unguarded"] == ["GET /first", "GET /last", "GET /sub/token", "GET internal.test/token"]


@pytest.mark.parametrize("service", sorted(SERVICES))
def test_every_staff_route_asks_for_a_second_factor(service):
    report = _report(service)
    assert report["staff"] or service not in STAFF_APPS, f"{service}: the scan sees no staff route"
    assert report["no_mfa"] == [], f"{service} has staff routes without require_mfa_for_roles for every staff role"


def test_the_scan_reports_a_staff_route_without_a_second_factor():
    app = FastAPI()

    @app.get("/bare", dependencies=[Depends(require_roles("admin"))])
    def bare():
        return None

    @app.get("/half", dependencies=[Depends(require_roles("admin", "clinician")),
                                    Depends(require_mfa_for_roles("admin"))])
    def half():
        return None

    @app.get("/covered", dependencies=[Depends(require_roles("admin")), Depends(require_mfa_for_roles("admin"))])
    def covered():
        return None

    sub = FastAPI()
    sub.add_api_route("/bare", bare, dependencies=[Depends(require_roles("clinician"))])
    app.mount("/sub", sub)
    app.host("internal.test", sub)
    # Two handlers on one path: each one is checked, and neither hides the other.
    staff, user = Depends(require_roles("admin")), Depends(get_current_user)
    for path, dependency in (("/first", staff), ("/first", user), ("/last", user), ("/last", staff)):
        app.add_api_route(path, bare, dependencies=[dependency])

    no_mfa = ["GET /bare", "GET /first", "GET /half", "GET /last", "GET /sub/bare", "GET internal.test/bare"]
    assert inspect_app(app)["no_mfa"] == no_mfa
    assert inspect_app(app)["staff"] == sorted([*no_mfa, "GET /covered"])


def _from_payload_uses(source: str) -> list[int]:
    """Line numbers that read ``from_payload`` of the service principal, under any imported name."""
    tree = ast.parse(source)
    names = {"AuthenticatedService", "CurrentService"}
    names |= {alias.asname for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
              for alias in node.names if alias.name in names and alias.asname}
    return [node.lineno for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr == "from_payload"
            and getattr(node.value, "attr", getattr(node.value, "id", None)) in names]


@pytest.mark.parametrize("service", sorted(SERVICES))
def test_no_service_takes_permissions_from_the_token(service):
    source_dir = (REPO / SERVICES[service].main_py).parent
    files = sorted(source_dir.rglob("*.py"))
    assert files
    uses = [f"{path.relative_to(REPO)}:{line}" for path in files
            for line in _from_payload_uses(path.read_text(encoding="utf-8"))]
    assert uses == [], "AuthenticatedService.from_payload trusts the permissions claim; use get_current_service"


def test_the_source_scan_reports_from_payload():
    source = ("from solace_security.middleware import AuthenticatedService as Principal\n"
              "Principal.from_payload(p)\nmiddleware.CurrentService.from_payload(p)\n"
              "AuthenticatedUser.from_payload(p)\n")
    assert _from_payload_uses(source) == [2, 3]


if __name__ == "__main__":
    sys.path.pop(0)  # this directory: the app is found on PYTHONPATH alone
    checked = importlib.import_module(sys.argv[1]).app
    own = [getattr(importlib.import_module(name.partition(":")[0]), name.partition(":")[2]) for name in sys.argv[2:]]
    print(_MARK + json.dumps(inspect_app(checked, own)))
