"""WS-13.F12: what the page of the clinicians runs against in a browser test.

The app of notification-service is the real one, with its limiter, its authentication and its stores in memory. The three
routes of user-service that the page calls are a small stand-in with the answers of ``docs/api/auth.md``. The browser is
driven by ``alert_page_browser.js``, which changes the alerts and breaks routes through ``/stage/...``.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import jwt
import notification_repo_contract as contract
import uvicorn
from fastapi import FastAPI, Header, Request, Response
from fastapi.responses import JSONResponse
from notification_fakes import FixedClock

from solace_infrastructure.runtime import create_service_app
from solace_security import middleware
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from solace_security.rate_limit import install_rate_limiting
from src import main
from src.api import crisis_router
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository

SCENARIOS = Path(__file__).with_name("alert_page_browser.js")
SECRET = "synthetic-test-secret-of-32-bytes!!"  # noqa: S105
PASSWORD, CODE, RECOVERY_CODE = "Synthetic-Pass-1", "123456", "abcde-fghjk"
SCENARIO_SECONDS = 90


def browser_missing() -> str | None:
    """Why no browser can be driven here, or None. Nothing is ever installed for these tests."""
    node = shutil.which("node")
    if node is None:
        return "node is not installed"
    probe = ("const {chromium} = require('playwright');"
             "if (!require('fs').existsSync(chromium.executablePath())) throw new Error('no chromium')")
    done = subprocess.run([node, "-e", probe], capture_output=True, timeout=60, check=False)  # noqa: S603
    return None if done.returncode == 0 else "Playwright for Node, or its Chromium, is not installed"


def _refusal(status: int, code: str, message: str = "synthetic") -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message, "request_id": None}}, status_code=status)


class Stage:
    """The two services as one origin (``app``) and user-service alone (``accounts``)."""

    def __init__(self, monkeypatch: Any) -> None:
        monkeypatch.delenv("REDIS_URL", raising=False)
        self._manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
        monkeypatch.setattr(middleware, "_get_jwt_manager", lambda: self._manager)
        self.repo, self.clock = InMemoryCrisisAlertRepository(), FixedClock()
        self.alerts = create_service_app(main.SPEC, lifespan=main.lifespan, title="t", routers=[(crisis_router, "")])
        install_rate_limiting(self.alerts, main.SPEC, force=True)
        self.alerts.state.crisis_alerts, self.alerts.state.clock = self.repo, self.clock
        self.people = {f"{name}@test.invalid": (uuid4(), name) for name in ("clinician", "second", "admin", "nofactor", "patient")}
        self.expires_in = 900
        self.asked: list[dict[str, Any]] = []
        self.faults: dict[str, str] = {}
        self.challenges: dict[str, str] = {}
        self.locked = False
        self.accounts = self._accounts()
        self._control = self._stage_routes()

    # --- The stand-in of user-service

    def _tokens(self, email: str, *, mfa: bool) -> dict[str, Any]:
        user_id, name = self.people[email]
        now = int(time.time())
        roles = [{"admin": "admin", "patient": "user"}.get(name, "clinician")]
        claims = {"sub": str(user_id), "type": "access", "jti": str(uuid4()), "iat": now, "exp": now + 900, "iss": "solace-ai",
                  "aud": "solace-ai-api", "roles": roles, "mfa": mfa}
        return {"access_token": jwt.encode(claims, SECRET, algorithm="HS256"), "refresh_token": "synthetic-refresh-token",
                "token_type": "Bearer", "expires_in": self.expires_in}

    def _accounts(self) -> FastAPI:
        app, challenges = FastAPI(), self.challenges

        @app.get("/live")
        async def live() -> dict[str, str]:
            return {"status": "ok"}

        @app.post("/api/v1/auth/login")
        async def login(body: dict[str, str]) -> Any:
            if body.get("email") not in self.people or body.get("password") != PASSWORD:
                return _refusal(401, "INVALID_CREDENTIALS")
            name = self.people[body["email"]][1]
            if name == "nofactor":
                return {"mfa_enrollment_required": True, "enrollment_token": "synthetic-enrollment", "expires_in": 600}
            if name == "patient":
                return self._tokens(body["email"], mfa=False)
            challenges[token := f"synthetic-challenge-{uuid4()}"] = body["email"]
            return {"mfa_required": True, "mfa_token": token, "expires_in": 300}

        @app.post("/api/v1/auth/mfa/verify")
        async def verify(body: dict[str, str]) -> Any:
            if set(body) not in ({"mfa_token", "code"}, {"mfa_token", "recovery_code"}):
                return _refusal(422, "VALIDATION_ERROR")
            if self.locked:
                return _refusal(429, "MFA_LOCKED")
            if body["mfa_token"] not in challenges:
                return _refusal(401, "MFA_TOKEN_INVALID")
            if body.get("code") != CODE and body.get("recovery_code") != RECOVERY_CODE:
                return _refusal(401, "MFA_INVALID")
            return self._tokens(challenges.pop(body["mfa_token"]), mfa=True)

        @app.post("/api/v1/auth/logout", status_code=204)
        async def logout(authorization: str = Header()) -> Response:
            await self._manager.revoke_token(authorization.removeprefix("Bearer "))
            return Response(status_code=204)

        return app

    # --- What a scenario asks for

    async def _change(self, alert_id: UUID, **fields: Any) -> None:
        async with self.repo.transaction() as tx:
            tx[alert_id] = replace(tx[alert_id], **fields)

    def _stage_routes(self) -> FastAPI:
        app = FastAPI()

        @app.post("/stage/open")
        async def open_alert(body: dict[str, Any]) -> dict[str, str]:
            user = self.people[body["about"]][0] if "about" in body else uuid4()
            episode = await contract.open_episode(self.repo, self.clock, user=user, level=body.get("level", "HIGH"))
            if "categories" in body:
                await self._change(episode.alert_id, categories=body["categories"])
            self.clock.advance(60)
            return {"id": str(episode.alert_id), "patient": str(episode.user_id)}

        @app.post("/stage/rise")
        async def rise(body: dict[str, str]) -> None:
            stored = await self.repo.get(UUID(body["id"]))
            self.clock.advance(60)
            await self._change(stored.alert_id, max_level="CRITICAL", status="open", pages_requested=stored.pages_requested + 1,
                               last_event_at=self.clock())

        @app.post("/stage/again")
        async def again(body: dict[str, str]) -> dict[str, str]:
            """Another crisis at the same level, after the acknowledgement."""
            self.clock.advance(60)
            await self._change(UUID(body["id"]), last_event_at=self.clock())
            return {"at": self.clock().isoformat()}

        @app.post("/stage/link")
        async def link(body: dict[str, str]) -> dict[str, str]:
            token = await self.repo.issue_ack_token(UUID(body["id"]), recipient_hash=uuid4().hex * 2, now=self.clock(), ttl_seconds=86_400)
            return {"path": f"/api/v1/notifications/crisis-alerts/ack/{token}"}

        @app.post("/stage/acknowledge")
        async def acknowledge(body: dict[str, str]) -> None:
            person = self.people[body["by"]][0]
            await self.repo.acknowledge(UUID(body["id"]), clinician_id=person, now=self.clock(), caller_id=person)

        @app.post("/stage/resolve")
        async def resolve(body: dict[str, str]) -> None:
            await self.repo.resolve(UUID(body["id"]), clinician_id=self.people[body["by"]][0], now=self.clock())

        @app.post("/stage/fault")
        async def fault(body: dict[str, str | None]) -> None:
            """``path`` is the end of a path: hang, lose (do it and lose the answer), 500, html, empty, no-mfa
            (the service sees a session without a second factor), or null for no fault."""
            if body["mode"] is None:
                self.faults.pop(body["path"], None)
            else:
                self.faults[body["path"]] = body["mode"]

        @app.post("/stage/tokens")
        async def tokens(body: dict[str, int]) -> None:
            self.expires_in = body["expires_in"]

        @app.post("/stage/challenges")
        async def change_challenges(body: dict[str, str]) -> None:
            """The next code finds its sign-in ``expired``, or the second factor of the account ``locked``."""
            self.challenges.clear()
            self.locked = body["are"] == "locked"

        @app.post("/stage/revoke")
        async def revoke() -> None:
            for asked in self.asked:
                if asked["bearer"]:
                    await self._manager.revoke_token(asked["bearer"])

        @app.get("/stage/alert/{alert_id}")
        async def alert(alert_id: UUID) -> dict[str, Any]:
            stored = await self.repo.get(alert_id)
            by = next((email for email, (user_id, _) in self.people.items() if user_id == stored.acknowledged_by), None)
            return {"status": stored.status, "by": by, "level": stored.max_level}

        @app.get("/stage/asked")
        async def asked() -> list[dict[str, Any]]:
            return self.asked

        return app

    async def app(self, scope: Any, receive: Any, send: Any) -> None:
        """One origin, as the edge makes it. It notes what the page asks for and breaks what a scenario wants broken."""
        path = scope.get("path", "")
        if path.startswith("/stage/"):
            return await self._control(scope, receive, send)
        inner = self.accounts if path.startswith("/api/v1/auth/") else self.alerts
        if scope["type"] != "http" or path == "/live":
            return await inner(scope, receive, send)
        request = Request(scope, receive)
        body = await request.body()
        self.asked.append({
            "method": request.method, "path": path, "query": request.url.query, "body": json.loads(body) if body[:1] == b"{" else None,
            "bearer": request.headers.get("authorization", "").removeprefix("Bearer "), "sent_cookies": "cookie" in request.headers,
            "referer": request.headers.get("referer")})
        mode = next((mode for end, mode in self.faults.items() if path.endswith(end)), None)
        if mode == "hang":
            await asyncio.sleep(60)
        elif mode == "500":
            return await _refusal(500, "INTERNAL_ERROR")(scope, receive, send)
        elif mode == "html":
            return await Response("<h1>Bad gateway</h1>", 502, media_type="text/html")(scope, receive, send)
        elif mode == "empty":  # what a proxy can make of an answer that broke off
            return await Response(status_code=200)(scope, receive, send)
        elif mode == "no-mfa":
            bearer = f"Bearer {self._tokens('clinician@test.invalid', mfa=False)['access_token']}".encode()
            scope = {**scope, "headers": [(name, bearer if name == b"authorization" else value) for name, value in scope["headers"]]}

        async def once() -> dict[str, Any]:
            return {"type": "http.request", "body": body, "more_body": False}

        async def lost(_message: Any) -> None:
            return None

        await inner(scope, once, lost if mode == "lose" else send)
        if mode == "lose":
            await _refusal(504, "HTTP_504")(scope, receive, send)


@asynccontextmanager
async def serving(app: Any, host: str = "127.0.0.1") -> AsyncIterator[int]:
    """``app`` on a free port of ``host``."""
    sock = socket.create_server((host, 0))
    server = uvicorn.Server(uvicorn.Config(app, interface="asgi3", lifespan="off", log_level="critical", access_log=False, timeout_graceful_shutdown=1))
    running = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        yield sock.getsockname()[1]
    finally:
        server.should_exit = True
        await running


async def play(scenario: str, *, site: str, stage: str) -> None:
    """Run one scenario of ``alert_page_browser.js`` against ``site``. What it prints is the failure."""
    env = {name: os.environ[name] for name in ("PATH", "HOME", "NODE_PATH", "PLAYWRIGHT_BROWSERS_PATH", "TMPDIR", "ALERT_PAGE_SHOTS")
           if name in os.environ}
    browser = await asyncio.create_subprocess_exec(
        shutil.which("node") or "node", str(SCENARIOS), scenario, site, stage, env=env,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    try:
        said = (await asyncio.wait_for(browser.communicate(), SCENARIO_SECONDS))[0].decode(errors="replace")
    finally:
        if browser.returncode is None:
            browser.kill()
            await browser.wait()
    assert browser.returncode == 0, said
