"""WS-13.F12: the page on which a clinician signs in and acknowledges an alert by its id: how it is served and what leads there.

What it does in a browser is in ``test_ws13_f12_alert_page_browser.py``.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import re
import shutil
import sys
import time
from pathlib import Path
from uuid import uuid4

import jwt
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))  # the shared helpers, also under the repository's importlib import mode

import notification_repo_contract as contract
from alert_page_stage import PASSWORD, Stage, serving
from notification_fakes import (
    FakeNotifier,
    FakeRoster,
    FixedClock,
    clinician,
    crisis_signal,
    make_pager,
)

from solace_infrastructure.runtime import create_service_app
from solace_security import middleware
from solace_security.auth import AuthSettings, InMemoryTokenBlacklist, JWTManager
from solace_security.rate_limit import CRISIS_ALERT_LIMITS, install_rate_limiting
from src import main
from src.api import crisis_router
from src.domain.ack_pages import render_result_page
from src.domain.episodes import AckOutcome
from src.infrastructure.crisis_alert_repository import InMemoryCrisisAlertRepository

ALERTS = "/api/v1/notifications/crisis-alerts"
PAGE = f"{ALERTS}/sign-in"
SECRET = "synthetic-test-secret-of-32-bytes!!"
REPO = Path(__file__).resolve().parents[3]
RUNBOOK = REPO / "docs/runbooks/crisis-escalation.md"


@pytest.fixture
def client(monkeypatch):
    """The app as ``main`` builds it with its limiter, which counts in memory. Not entered: the lifespan is for all of it."""
    monkeypatch.delenv("REDIS_URL", raising=False)
    manager = JWTManager(AuthSettings(secret_key=SECRET), token_blacklist=InMemoryTokenBlacklist())
    monkeypatch.setattr(middleware, "_get_jwt_manager", lambda: manager)
    app = create_service_app(main.SPEC, lifespan=main.lifespan, title="t", routers=[(crisis_router, "")])
    install_rate_limiting(app, main.SPEC, force=True)
    app.state.crisis_alerts, app.state.clock = InMemoryCrisisAlertRepository(), FixedClock()
    return TestClient(app)


def _bearer() -> dict[str, str]:
    now = int(time.time())
    claims = {"sub": str(uuid4()), "type": "access", "jti": str(uuid4()), "iat": now, "exp": now + 600, "iss": "solace-ai",
              "aud": "solace-ai-api", "roles": ["clinician"], "mfa": True, "amr": ["pwd", "otp"]}
    return {"Authorization": f"Bearer {jwt.encode(claims, SECRET, algorithm='HS256')}"}


def _policy(answer) -> dict[str, list[str]]:
    parts = [part.split() for part in answer.headers["content-security-policy"].split(";")]
    assert len({name for name, *_ in parts}) == len(parts)
    return {name: values for name, *values in parts}


def _only(tag: str, page: str) -> str:
    """What is inside the one ``<tag>`` of the page."""
    [inside] = re.findall(rf"<{tag}\b[^>]*>(.*?)</{tag}>", page, re.DOTALL)
    return inside


# --- How it is served -----------------------------------------------------------------------------------------------------


def test_the_page_is_served_without_a_login_and_nothing_may_keep_it(client) -> None:
    answer = client.get(PAGE)
    assert (answer.status_code, answer.headers["content-type"]) == (200, "text/html; charset=utf-8")
    assert {name: answer.headers[name] for name in ("cache-control", "referrer-policy", "x-robots-tag")} == {
        "cache-control": "no-store", "referrer-policy": "no-referrer", "x-robots-tag": "noindex"}
    assert "set-cookie" not in answer.headers
    assert '<meta name="referrer" content="no-referrer">' in answer.text  # the edge replaces the header


def test_the_page_may_run_its_own_script_and_ask_its_own_origin_and_nothing_else(client) -> None:
    answer = client.get(PAGE)
    hashes = {tag: base64.b64encode(hashlib.sha256(_only(tag, answer.text).encode()).digest()).decode() for tag in ("script", "style")}
    assert _policy(answer) == {
        "default-src": ["'none'"], "script-src": [f"'sha256-{hashes['script']}'"], "style-src": [f"'sha256-{hashes['style']}'"],
        "connect-src": ["'self'"], "form-action": ["'none'"], "base-uri": ["'none'"], "frame-ancestors": ["'none'"],
        "require-trusted-types-for": ["'script'"], "trusted-types": ["'none'"]}


def test_the_page_needs_no_other_file_and_has_no_inline_code_that_the_policy_would_block(client) -> None:
    page = client.get(PAGE).text
    assert not re.search(r"\s(?:src|srcset|action|style|on\w+)\s*=", page) and "://" not in page and "<link" not in page
    assert "url(" not in _only("style", page) and "@import" not in _only("style", page)


def test_the_script_stores_nothing_and_never_makes_markup_of_a_value(client) -> None:
    script = _only("script", client.get(PAGE).text)
    for word in ("localStorage", "sessionStorage", "indexedDB", "cookie", "innerHTML", "outerHTML", "insertAdjacentHTML", "document.write",
                 "eval", "Function(", "console.", "pushState", "replaceState", "postMessage", "sendBeacon", "serviceWorker", "refresh_token"):
        assert word not in script, word


def test_no_field_can_end_up_in_an_address(client) -> None:
    """A browser puts the named fields of a form into the query when the script does not run."""
    page = client.get(PAGE).text
    assert "<form" in page and not re.search(r"<(?:input|select|textarea|button)\b[^>]*\sname=", page)


def test_the_page_calls_only_routes_that_exist(client) -> None:
    script = _only("script", client.get(PAGE).text)
    assert set(re.findall(r'"(/[^"]*)"', script)) == {
        ALERTS, "/api/v1/auth/login", "/api/v1/auth/mfa/verify", "/api/v1/auth/logout", "/acknowledge", "/resolve"}


async def test_the_page_tells_a_stranger_nothing_about_an_alert(client) -> None:
    """One text for everybody: it is the same with an alert, without one, and while the store is away."""
    empty = client.get(PAGE)
    assert empty.status_code == 200
    episode = await contract.open_episode(client.app.state.crisis_alerts, client.app.state.clock)
    for query in ("", f"?alert={episode.alert_id}", f"?alert={uuid4()}"):
        assert client.get(PAGE + query).content == empty.content
    client.app.state.crisis_alerts = None
    assert client.get(PAGE).content == empty.content


async def test_the_page_never_uses_up_the_budget_of_an_acknowledgement(client) -> None:
    """The limits of WS-13.F11 hold for the page, and neither the links nor somebody who has signed in pay for it."""
    repo, clock = client.app.state.crisis_alerts, client.app.state.clock
    codes = [client.get(PAGE).status_code for _ in range(CRISIS_ALERT_LIMITS["crisis-alert"] + 1)]
    assert set(codes[:-1]) == {200} and codes[-1] == 429
    episode, other = [await contract.open_episode(repo, clock) for _ in range(2)]
    assert client.post(f"{ALERTS}/{episode.alert_id}/acknowledge", json={"level": "CRITICAL"}, headers=_bearer()).status_code == 200
    token = await repo.issue_ack_token(other.alert_id, recipient_hash="a" * 64, now=clock(), ttl_seconds=86_400)
    assert client.post(f"{ALERTS}/ack/{token}", data={"level": "CRITICAL"}).status_code == 200


# --- What leads there -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("base", ["https://api.clinic.test", "https://api.clinic.test/"])
async def test_the_mail_of_a_page_leads_to_the_page_with_the_id_in_the_fragment(base) -> None:
    notifier = FakeNotifier()
    pager, _, _ = make_pager(roster=FakeRoster(on_call=[clinician("clin-c1@test.invalid")]), notifier=notifier, clock=FixedClock())
    pager._settings = pager._settings.model_copy(update={"ack_base_url": base})
    outcome = await pager.handle_detection(crisis_signal(uuid4()))
    [mail] = notifier.sent
    assert f"\nSign in: https://api.clinic.test{PAGE}#{outcome.alert_id}\n" in mail.body
    assert "?" not in re.search(r"^Sign in: (.*)$", mail.body, re.MULTILINE)[1]
    assert mail.body.index("\nAcknowledge: ") < mail.body.index("\nSign in: ")
    assert "use the second link" in mail.body.splitlines()[-1] and "opens the patient record" in mail.body.splitlines()[-1]


async def test_after_the_link_the_clinician_is_led_to_the_page(client) -> None:
    repo, clock = client.app.state.crisis_alerts, client.app.state.clock
    episode = await contract.open_episode(repo, clock)
    token = await repo.issue_ack_token(episode.alert_id, recipient_hash="a" * 64, now=clock(), ttl_seconds=86_400)
    link = f"{ALERTS}/ack/{token}"
    for answer in (client.post(link, data={"level": "CRITICAL"}), client.get(link), client.post(link, data={"level": "CRITICAL"})):
        assert answer.status_code == 200
        assert re.findall(r'href="([^"]*)"', answer.text) == [f"{PAGE}#{episode.alert_id}"]
        assert "Sign in and acknowledge the alert by its id" in answer.text


@pytest.mark.parametrize("outcome", [AckOutcome.ALREADY_RESOLVED, AckOutcome.INVALID, AckOutcome.EXPIRED])
def test_a_link_that_is_not_good_leads_nowhere(outcome) -> None:
    assert "href" not in render_result_page(outcome, alert_id=uuid4())


def test_an_id_on_the_page_of_the_link_is_text_and_never_markup() -> None:
    page = render_result_page(AckOutcome.ACKNOWLEDGED, alert_id='"><script>')
    assert "<script>" not in page and "&quot;&gt;&lt;script&gt;" in page


# --- The documents --------------------------------------------------------------------------------------------------------


def _runbook(heading: str) -> str:
    return RUNBOOK.read_text(encoding="utf-8").split(f"\n{heading}\n", 1)[1]


def test_the_runbook_leads_to_the_page() -> None:
    steps = _runbook("## Acknowledging a crisis alert").split("\n- ", 1)[0]
    third = next(line for line in steps.splitlines() if line.startswith("3. "))
    assert "**Sign in**" in third and f"{PAGE}#" in third and "(#when-the-sign-in-page-does-not-load)" in third


@pytest.mark.skipif(not all(map(shutil.which, ("bash", "curl", "python3"))), reason="runs the block of the runbook with bash and curl")
@pytest.mark.parametrize("code,done", [("123456", True), ("000000", False)])
async def test_the_request_of_the_runbook_works_when_the_page_does_not_load(monkeypatch, code, done) -> None:
    """The block goes in as a paste does: ``read`` must take the answers, never the next line of the block."""
    stage = Stage(monkeypatch)
    episode = await contract.open_episode(stage.repo, stage.clock, level="HIGH")
    block = _runbook("### When the sign-in page does not load").split("```bash\n", 1)[1].split("```", 1)[0]
    async with serving(stage.app) as port:
        for given, value in (("https://api.<DOMAIN>", f"http://127.0.0.1:{port}"), ("<alert id>", str(episode.alert_id)),
                             ('LEVEL="CRITICAL"', 'LEVEL="HIGH"'), ("<your email>", "clinician@test.invalid")):
            assert block.count(given) == 1, given
            block = block.replace(given, value)
        shell = await asyncio.create_subprocess_exec(
            "bash", stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            env={"PATH": os.environ["PATH"], "NO_PROXY": "*"})
        said = (await asyncio.wait_for(shell.communicate(f"{block}{PASSWORD}\n{code}\n".encode()), 60))[0].decode()
    assert ('"status":"acknowledged"' in said and str(episode.user_id) in said) is done, said
    assert (await stage.repo.get(episode.alert_id)).status == ("acknowledged" if done else "open")
    if not done:
        assert "Missing authentication credentials" in said or "nvalid" in said, said


def test_the_api_document_says_which_routes_the_page_calls() -> None:
    [says] = re.findall(r"^That page calls .*?\n\n", (REPO / "docs/API-HANDOFF.md").read_text(encoding="utf-8"), re.DOTALL | re.MULTILINE)
    says = " ".join(says.split())
    assert "(the list, acknowledge by id and resolve by id)" in says and "never calls the one-time link" in says
    assert all(f"`POST /api/v1/auth/{path}`" in says for path in ("login", "mfa/verify", "logout"))


def test_the_api_document_and_the_known_limits_name_the_page() -> None:
    assert f"| Notification | `{PAGE}` | GET |" in (REPO / "docs/API-HANDOFF.md").read_text(encoding="utf-8")
    limits = (REPO / "docs/KNOWN-LIMITATIONS.md").read_text(encoding="utf-8")
    assert PAGE in limits.split("### 2.7 ", 1)[1].split("\n### ", 1)[0]
