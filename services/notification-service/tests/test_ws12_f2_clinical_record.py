"""WS-12.F2: sections 11.5 and 11.10 of docs/CLINICAL-VALIDATION.md, which the clinician signs, match the pager.

The orchestrator and safety half is in tests/clinical/test_ws12_f2_clinical_record.py (both are package ``src``).
"""
from pathlib import Path
from uuid import uuid4

import pytest

from src.domain import crisis_paging
from src.domain.alert_settings import AlertSettings
from src.domain.crisis_paging import NONE_REPORTED, NOT_CLASSIFIED
from src.domain.recipients import CareTeam
from src.domain.templates import TemplateRegistry, TemplateType

DOC = (Path(__file__).resolve().parents[3] / "docs" / "CLINICAL-VALIDATION.md").read_text(encoding="utf-8")
# How the record writes the values of a page.
PLACEHOLDERS = {
    "level": "<level>", "categories": "<categories>", "sources": "<services>", "detected_at": "<time>",
    "patient_line": "<patient>", "alert_id": "<alert id>", "alert_ref": "<ref>",
}


def _flat(text: str) -> str:
    return " ".join(text.split())


def _section(heading: str) -> str:
    """The subsection ``### <heading>``, up to the next heading of level 2 or 3, with its white space collapsed."""
    start = DOC.index(f"\n### {heading} ")
    ends = [DOC.find(marker, start + 5) for marker in ("\n### ", "\n## ")]
    return _flat(DOC[start:min(end for end in ends if end != -1)])


def _default(name: str) -> int:
    """The field default: an instance would read the environment."""
    return AlertSettings.model_fields[name].default


def _page(ack_url: str) -> str:
    return TemplateRegistry().render_template(TemplateType.CRISIS_ALERT, {**PLACEHOLDERS, "ack_url": ack_url}).body


def test_the_record_states_the_window_and_the_repages_of_the_code() -> None:
    section = _section("11.5")
    for said in (
        f"within {_default('alert_coalesce_seconds')} s of the last one",
        f"paged again every {_default('repage_after_seconds')} s, at most {_default('max_repages')} times",
        f"one update per {_default('alert_coalesce_seconds')} s",
    ):
        assert said in section


def test_the_record_states_how_an_undelivered_page_is_tried_again() -> None:
    section = _section("11.5")
    assert (f"every {crisis_paging.CRISIS_PAGE_RETRY_SWEEP_SECONDS} s for "
            f"{crisis_paging.FAST_RETRY_PERIOD_SECONDS // 60} minutes, then every "
            f"{crisis_paging.SLOW_RETRY_INTERVAL_SECONDS} s") in section


@pytest.mark.parametrize("ack_url", ["https://<link>", ""], ids=["link", "no_link"])
def test_the_closing_sentence_of_a_page_is_in_the_record(ack_url: str) -> None:
    sentence = _page(ack_url).splitlines()[-1]
    assert sentence.endswith(".") and sentence in _section("11.10")


def test_the_whole_page_and_the_whole_update_are_in_the_record() -> None:
    page = TemplateRegistry().render_template(
        TemplateType.CRISIS_ALERT, {**PLACEHOLDERS, "ack_url": "https://<link>", "page_note": " (re-page <n>)"})
    update = TemplateRegistry().render_template(TemplateType.CRISIS_UPDATE, PLACEHOLDERS)
    section = _section("11.10")
    for mail in (page, update):  # a whole block: nothing is missing before or after it
        assert f"```text {_flat(mail.subject)} {_flat(mail.body)} ```" in section
    assert "The update has no link." in section and "http" not in update.body


def test_a_page_without_a_code_has_one_wording() -> None:
    """WS-13.13: no page says that nothing was reported, so the clinician does not sign that it can."""
    section = _section("11.10")
    assert NOT_CLASSIFIED in section
    assert NONE_REPORTED not in section and NONE_REPORTED not in _section("11.5")


@pytest.mark.parametrize("team", [
    None,
    CareTeam(user_id=uuid4(), display_name="<name>", contact_email=None, contact_phone_e164=None,
             crisis_contact_consent=False, clinicians=()),
], ids=["lookup_failed", "no_consent"])
def test_the_texts_that_replace_the_patient_are_in_the_record(team: CareTeam | None) -> None:
    assert crisis_paging._patient_line(team) in _section("11.10")


STATEMENTS = [
    # Episodes and pages
    "HIGH and CRITICAL detections of one user are one episode",
    "the window slides with every new detection",
    "after a clinician resolved the episode, a new detection opens a new episode with its own page",
    "the old one keeps its own re-pages",
    "to every backup on call and the fallback mailbox",
    "A higher level always pages again and starts the count of re-pages anew. It also reopens an acknowledged episode:",
    "the link that was used no longer acknowledges, and an unused link asks for a new confirmation of the higher level",
    "an open episode sends nothing more, and an acknowledged one sends one update per 900 s and no page",
    "After the third re-page the service is silent until a new detection comes. That detection starts a new page",
    "once the last page is older than the window",
    "ELEVATED pages nobody. The primary clinicians on call, or else the fallback mailbox, get one monitoring summary",
    # Who gets them
    "Page 1 goes to the care team. A patient without a care team: to the primaries on call.",
    "When no mail of this first tier was accepted, page 1 goes to the primaries on call who were not tried yet.",
    "The fallback mailbox gets page 1 too, as soon as the first tier fails.",
    "When a care-team mailbox accepted page 1, the primary on call is not paged",
    "A re-page does not go to the primary either, unless nobody accepted it",
    "an open point of D-06 (`docs/runbooks/crisis-escalation.md`)",
    "The backups get page 1 at once when no other clinician is left to try",
    "When the care team and the primaries both failed, the next sweep (within 15 s) adds the backups",
    "also goes to who acknowledged and, at CRITICAL, the primaries on call",
    "An update goes to who acknowledged. A link does not say who that is; then it goes to the first tier of page 1.",
    "it goes to the other primary and on-call clinicians and the fallback mailbox",
    "The backups join by the same rule as for page 1",
    "only the fallback mailbox gets the page, and the service goes on trying the clinicians",
    # When mail fails
    "A page that no clinician got stays pending, also when the fallback mailbox has it.",
    "until a clinician has it or the episode is resolved. An update that no clinician got is tried again in the same way.",
    "A re-page ends only with a backup or the fallback mailbox, never with a primary clinician alone",
    "When no backup and no fallback mailbox exists, a primary ends it.",
    "ends a re-page only when a clinician already had the page that it repeats",
    "An earlier page for a lower level does not count",
    "A re-page that nobody accepted is tried again, then also at the clinicians of page 1.",
    "each one counts when it is due, whether or not it arrives",
    "everybody gets one mail and then the service is silent",
]


@pytest.mark.parametrize("statement", STATEMENTS, ids=range(len(STATEMENTS)))
def test_the_record_states_who_is_paged_and_when(statement: str) -> None:
    """The review compares the wording with the code; the behaviour has its own tests (named in the report)."""
    assert statement in _section("11.5").replace("**", "")


def test_each_rule_of_11_5_is_checked_here() -> None:
    """A new or reworded rule needs its own check."""
    rules = _section("11.5").replace("**", "").split(" - ")[1:]
    assert len(rules) >= 16
    assert [rule[:40] for rule in rules if not any(statement in rule for statement in STATEMENTS)] == []


@pytest.mark.parametrize("statement", [
    "A page holds codes and times, never what the user wrote.",
    "This holds for every page, re-page, update and monitoring summary.",
    "It does not mean that there was no reason for the alert.",
    "gives a name and a contact only with the patient's crisis-contact consent",
])
def test_the_record_states_what_a_page_says(statement: str) -> None:
    assert statement in _section("11.10")


@pytest.mark.parametrize("ruling", [1, 2, 3, 9, 10, 11])
def test_the_paging_rulings_are_recorded(ruling: int) -> None:
    assert f"ruling {ruling})" in _section("11.5")


def test_an_outage_that_uses_up_the_repages_is_as_long_as_the_record_says() -> None:
    minutes = _default("repage_after_seconds") * _default("max_repages") // 60
    assert f"After an outage of {minutes} minutes or more" in _section("11.5")
    assert f"After the third re-page, about {minutes} minutes," in _section("11.10") and _default("max_repages") == 3
