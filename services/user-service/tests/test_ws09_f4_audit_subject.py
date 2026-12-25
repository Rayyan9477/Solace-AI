"""WS-09.F4: every spelling of an id that GET /users/{user_id} accepts puts the same person in the audit row."""
from __future__ import annotations

import pytest
from test_mvp_120_user_lookup_scoping import (  # noqa: F401 - the fixture is found by name
    _get,
    _token,
    world,
)

from solace_security.audit import AuditEventType

SPELLINGS = {"canonical": str, "upper": lambda u: str(u).upper(), "hex": lambda u: u.hex}
REFUSED = {"urn": lambda u: u.urn, "braces": lambda u: f"{{{u}}}"}


@pytest.mark.parametrize("spelling", SPELLINGS.values(), ids=SPELLINGS)
def test_ws09_f4_an_accepted_spelling_names_the_person(world, spelling) -> None:  # noqa: F811
    patient = world.patient.user_id
    assert _get(world, spelling(patient), _token(patient, "user")).status_code == 200
    [(event_type, row)] = world.audits
    assert (event_type, row["subject_user_id"]) == (AuditEventType.PHI_READ, str(patient))


@pytest.mark.parametrize("spelling", REFUSED.values(), ids=REFUSED)
def test_ws09_f4_a_spelling_the_route_does_not_take_reaches_nobodys_data(world, spelling) -> None:  # noqa: F811
    patient = world.patient.user_id
    assert _get(world, spelling(patient), _token(patient, "user")).status_code == 404
    assert world.audits == [] and world.reads == []
