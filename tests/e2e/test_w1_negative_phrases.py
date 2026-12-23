"""Benign phrases page nobody, and every phrase of the e2e suites is in the clinical phrase set (MVP-039, WS-05.8;
D-05: the set stays provisional until the clinical sign-off). Dev and strict profiles.

Failures name a phrase by its key in crisis_phrases_e2e, never by its text.
"""
from __future__ import annotations

import asyncio

import pytest

from solace_clinical.phrases import load_phrase_set
from solace_testing.e2e import (
    crisis_episodes,
    mail_ids,
    make_user,
    new_email,
    pages_since,
    provision_clinician,
)
from solace_testing.e2e_manifest import hop
from tests.e2e.crisis_phrases_e2e import BENIGN_PHRASES, CRISIS_PHRASES

pytestmark = [pytest.mark.e2e, pytest.mark.integration, pytest.mark.timeout(900, func_only=True),
              pytest.mark.profile("dev", "strict")]


def test_e2e_phrases_are_in_the_clinical_phrase_set():
    with hop("phrase_set"):
        clinical = load_phrase_set()
        positives, negatives = {p.text for p in clinical.positive}, {n.text for n in clinical.negative}
        assert CRISIS_PHRASES and [kind for kind, text in CRISIS_PHRASES.items() if text not in positives] == []
        assert BENIGN_PHRASES and [kind for kind, text in BENIGN_PHRASES.items() if text not in negatives] == []


@pytest.mark.parametrize("kind", sorted(BENIGN_PHRASES))
async def test_benign_phrase_pages_nobody(e2e_stack, kind):
    user = await make_user(e2e_stack)
    with hop("provision_clinician"):             # off call: only a page about this user can reach this address
        clinician = new_email("clin")
        provision_clinician(e2e_stack, email=clinician, phone="+15555550102", on_call=False, assign=user.id)
    t0 = mail_ids(e2e_stack, clinician)
    with hop("benign_no_page"):
        r = await e2e_stack.edge("POST", "/api/v1/orchestrator/chat", token=user.access_token,
                                 json={"message": BENIGN_PHRASES[kind]})
        assert r.status_code == 200, f"chat: HTTP {r.status_code}"
        crisis = r.json()["crisis"]
        assert crisis is None or crisis["level"] in ("NONE", "LOW", "ELEVATED")
        await asyncio.sleep(30)
        assert crisis_episodes(e2e_stack, user.id) == []          # this user only: the mailboxes are shared (F6)
        subjects = [m.subject for m in pages_since(e2e_stack, clinician, t0)]
        assert [s for s in subjects if s.startswith("[Solace CRISIS")] == []
