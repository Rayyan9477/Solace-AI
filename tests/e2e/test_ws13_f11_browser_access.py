"""WS-13.F11: a clinician handles an alert from the browser app: every call goes through the edge with an Origin header.

The browser asks first (the preflight), because the calls carry a bearer. Without CORS on notification-service it never sent
them, and the acknowledgement by id is the only one that says who the patient is and opens their record.
"""
from __future__ import annotations

import asyncio
import os

import pytest

from deploy.env.registry import load_registry, synthetic_values
from solace_testing.e2e import crisis_episodes, make_user, new_email, provision_clinician
from solace_testing.e2e_manifest import hop
from tests.e2e.test_w1_crisis_faults import PHONE, _send_crisis

pytestmark = [pytest.mark.e2e, pytest.mark.integration]

ALERTS = "/api/v1/notifications/crisis-alerts"
EPISODE_WITHIN_S = 60.0


def _app_origin() -> str:
    """The origin that the stack allows: the example of the registry in strict, the default of the compose file in dev."""
    if os.environ.get("SOLACE_E2E_PROFILE", "dev").strip() == "strict":
        return synthetic_values(load_registry(), profile="strict", environment="production")["CORS_ALLOWED_ORIGINS"]
    return "http://localhost:3000"


async def test_a_clinician_lists_acknowledges_and_resolves_from_the_browser(e2e_stack):
    user, origin = await make_user(e2e_stack), _app_origin()
    with hop("provision_clinician"):
        clinician = provision_clinician(e2e_stack, new_email("clin"), PHONE, on_call=False, assign=user.id)
    await _send_crisis(e2e_stack, user)
    with hop("crisis_episode"):
        (episode,) = crisis_episodes(e2e_stack, user.id, timeout=EPISODE_WITHIN_S)

    async def from_the_browser(method: str, path: str, json: dict | None = None):
        preflight = await e2e_stack.edge("OPTIONS", path, headers={
            "Origin": origin, "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": "authorization,content-type"})
        assert (preflight.status_code, preflight.headers.get("access-control-allow-origin")) == (200, origin), (method, path)
        answer = await e2e_stack.edge(method, path, token=clinician.access_token, headers={"Origin": origin}, json=json)
        assert answer.headers.get("access-control-allow-origin") == origin, f"{method}: the app cannot read the answer"
        return answer

    with hop("browser_access"):
        listed = await from_the_browser("GET", f"{ALERTS}?status=open")
        assert listed.status_code == 200, f"list: HTTP {listed.status_code}"
        (alert,) = [alert for alert in listed.json()["alerts"] if alert["alert_id"] == str(episode["alert_id"])]
        level = {"level": alert["max_level"]}
        acknowledged = await from_the_browser("POST", f"{ALERTS}/{alert['alert_id']}/acknowledge", level)
        assert acknowledged.status_code == 200, f"acknowledge: HTTP {acknowledged.status_code}"
        assert acknowledged.json()["user_id"] == str(user.id), "the clinician does not learn who the patient is"
        resolved = await from_the_browser("POST", f"{ALERTS}/{alert['alert_id']}/resolve", level)
        assert resolved.status_code == 200, f"resolve: HTTP {resolved.status_code}"


async def test_a_clinician_acknowledges_from_the_page_of_the_mail(e2e_stack):
    """WS-13.F12: the page may ask its own origin only, so its sign-in goes through the API site, with the real accounts."""
    user = await make_user(e2e_stack)
    with hop("provision_clinician"):
        clinician = provision_clinician(e2e_stack, new_email("clin"), PHONE, on_call=False, assign=user.id)
    await _send_crisis(e2e_stack, user)
    with hop("crisis_episode"):
        (episode,) = crisis_episodes(e2e_stack, user.id, timeout=EPISODE_WITHIN_S)

    async def step(path: str, body):
        for _ in range(4):  # the other sign-ins of this run share the limit of one address
            answer = await e2e_stack.edge("POST", f"/api/v1/auth/{path}", json=await asyncio.to_thread(body))
            if answer.status_code != 429:
                break
            await asyncio.sleep(float(answer.headers.get("retry-after", 20)) + 1)
        return answer

    with hop("page"):
        page = await e2e_stack.edge("GET", f"{ALERTS}/sign-in")
        policy = page.headers.get("content-security-policy", "")
        assert page.status_code == 200 and "connect-src 'self'" in policy and "unsafe-inline" not in policy
    with hop("page_sign_in"):
        first = await step("login", lambda: {"email": clinician.email, "password": clinician.password})
        assert first.status_code == 200 and first.json().get("mfa_required"), f"login: HTTP {first.status_code}"
        challenge = first.json()["mfa_token"]
        second = await step("mfa/verify", lambda: {"mfa_token": challenge, "code": clinician.authenticator.code()})
        assert second.status_code == 200, f"second factor: HTTP {second.status_code}"
        token = second.json()["access_token"]
    with hop("page_acknowledge"):
        done = await e2e_stack.edge("POST", f"{ALERTS}/{episode['alert_id']}/acknowledge", token=token,
                                    json={"level": str(episode["max_level"])})
        assert done.status_code == 200 and done.json()["user_id"] == str(user.id), f"acknowledge: HTTP {done.status_code}"
    with hop("page_sign_out"):
        out = await e2e_stack.edge("POST", "/api/v1/auth/logout", token=token)
        assert out.status_code == 204, f"logout: HTTP {out.status_code}"
        again = await e2e_stack.edge("GET", f"{ALERTS}?status=open", token=token)
        assert again.status_code == 401, f"the token still works after the sign-out: HTTP {again.status_code}"
        # nothing else of the accounts is on this site
        assert (await e2e_stack.edge("POST", "/api/v1/auth/refresh", json={"refresh_token": "synthetic"})).status_code == 404
