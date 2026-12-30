"""WS-13.F12: a clinician acknowledges an alert on the page through the repository's Caddyfile in the pinned image.

One origin for the browser: the edge sends the page and the alerts to notification-service, and the three sign-in routes to
user-service (a stand-in). Both listen on this host, as in ``test_ws13_f11_browser_through_the_edge.py``.
"""
from __future__ import annotations

import asyncio
import secrets
import time

import httpx
import pytest
import pytest_asyncio
from alert_page_stage import PASSWORD, Stage, browser_missing, play, serving

from tests.deploy.conftest import CADDY_IMAGE, REPO, _free_port
from tests.deploy.test_mvp_250_caddy_edge import API_SITE_ENV, _docker

pytestmark = [pytest.mark.realinfra, pytest.mark.integration]

PAGE = "/api/v1/notifications/crisis-alerts/sign-in"
SITES = {"CADDY_API_SITE": "http://api.localhost:8088", "CADDY_AUTH_SITE": "http://auth.localhost:8088", "DOMAIN": "localhost"}
_MISSING = browser_missing()


@pytest_asyncio.fixture(loop_scope="session")
async def edge(tmp_path, monkeypatch):
    """The port of the edge and that of the stage."""
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")  # as in strict: Caddy appends the address of the client
    stage = Stage(monkeypatch)
    text, name = (REPO / "Caddyfile").read_text(encoding="utf-8"), f"ws13f12-{secrets.token_hex(4)}"
    async with serving(stage.app, "0.0.0.0") as behind:  # noqa: S104 - the container reaches it on the address of the bridge
        for upstream in ("notification-service:8003", "user-service:8001"):
            assert text.count(upstream) == 1
            text = text.replace(upstream, f"host.docker.internal:{behind}")
        caddyfile, port = tmp_path / "Caddyfile", _free_port()
        caddyfile.write_text(text, encoding="utf-8")
        try:
            await asyncio.to_thread(
                _docker, "run", "-d", "--name", name, "--add-host", "host.docker.internal:host-gateway", "-p", f"127.0.0.1:{port}:8088",
                "-v", f"{caddyfile.as_posix()}:/etc/caddy/Caddyfile:ro",
                *(part for key, value in {**API_SITE_ENV, **SITES}.items() for part in ("-e", f"{key}={value}")), CADDY_IMAGE)
            async with httpx.AsyncClient(trust_env=False, headers={"Host": "api.localhost:8088"}) as client:
                deadline = time.monotonic() + 60
                while True:
                    try:
                        if (await client.get(f"http://127.0.0.1:{port}{PAGE}")).status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    assert time.monotonic() < deadline, "the edge did not come up"
                    await asyncio.sleep(0.3)
            yield port, behind
        finally:
            await asyncio.to_thread(_docker, "rm", "-f", "-v", name, check=False)


async def test_the_edge_keeps_the_headers_of_the_page_and_lets_nobody_frame_it(edge) -> None:
    port, behind = edge
    async with httpx.AsyncClient(trust_env=False, headers={"Host": "api.localhost:8088"}) as client:
        answer, direct = [await client.get(f"http://127.0.0.1:{at}{PAGE}") for at in (port, behind)]
        for header in ("cache-control", "content-security-policy", "x-robots-tag"):
            assert answer.headers[header] == direct.headers[header], header
        assert answer.headers["x-frame-options"] == "DENY" and answer.text == direct.text
        # The sign-in is there for the page only: nothing opens it to another origin.
        login = await client.post(f"http://127.0.0.1:{port}/api/v1/auth/login", headers={"Origin": "https://evil.example.test"},
                                  json={"email": "clinician@test.invalid", "password": PASSWORD})
        assert login.status_code == 200 and not [name for name in login.headers if name.startswith("access-control")]


@pytest.mark.skipif(_MISSING is not None, reason=_MISSING or "")
@pytest.mark.parametrize("name", ["from the mail to the record", "nothing is left behind", "after the link of the mail"])
async def test_a_clinician_goes_from_the_mail_to_the_record_through_the_edge(edge, name) -> None:
    port, behind = edge
    # Chromium takes any name below localhost to this host; the edge is told apart by the name and not by the port
    await play(name, site=f"http://api.localhost:{port}", stage=f"http://127.0.0.1:{behind}")
