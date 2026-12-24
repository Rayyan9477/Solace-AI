"""MVP-202: an empty start context never invents a diagnosis, and greetings name none."""
from __future__ import annotations

from uuid import uuid4

import pytest

from services.therapy_service.src.domain.service import UNSPECIFIED_DIAGNOSIS, TherapyOrchestrator
from services.therapy_service.src.domain.session_manager import SessionManager
from services.therapy_service.src.domain.technique_selector import TechniqueSelector
from services.therapy_service.src.domain.treatment_planner import TreatmentPlanner


async def _orch(planner: bool = True) -> TherapyOrchestrator:
    orch = TherapyOrchestrator(technique_selector=TechniqueSelector(), session_manager=SessionManager(),
                               treatment_planner=TreatmentPlanner() if planner else None)
    await orch.initialize()
    return orch


@pytest.mark.asyncio
@pytest.mark.parametrize("planner", [True, False])
async def test_mvp_202_empty_context_plan_has_no_diagnosis(planner) -> None:
    orch = await _orch(planner)
    start = await orch.start_session(uuid4(), uuid4(), {})
    assert (await orch.get_treatment_plan(start.session_id)).primary_diagnosis == UNSPECIFIED_DIAGNOSIS == "unspecified"
    assert "Depression" not in start.initial_message


@pytest.mark.asyncio
@pytest.mark.parametrize("planner", [True, False])
@pytest.mark.parametrize("supplied", [None, "", "   ", 7, ["Depression"]])
async def test_mvp_202_blank_or_non_string_diagnosis_is_unspecified(planner, supplied) -> None:
    orch = await _orch(planner)
    start = await orch.start_session(uuid4(), uuid4(), {"diagnosis": supplied})
    assert (await orch.get_treatment_plan(start.session_id)).primary_diagnosis == UNSPECIFIED_DIAGNOSIS


@pytest.mark.asyncio
@pytest.mark.parametrize("planner", [True, False])
async def test_mvp_202_supplied_diagnosis_is_kept_in_the_plan(planner) -> None:
    orch = await _orch(planner)
    start = await orch.start_session(uuid4(), uuid4(), {"diagnosis": "Bipolar disorder"})
    assert (await orch.get_treatment_plan(start.session_id)).primary_diagnosis == "Bipolar disorder"


@pytest.mark.asyncio
@pytest.mark.parametrize("planner", [True, False])
async def test_mvp_202_greeting_never_names_a_supplied_diagnosis(planner) -> None:
    start = await (await _orch(planner)).start_session(uuid4(), uuid4(), {"diagnosis": "Bipolar disorder"})
    assert "Bipolar" not in start.initial_message
