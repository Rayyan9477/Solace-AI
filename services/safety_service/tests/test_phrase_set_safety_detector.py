"""IF-07: the composed safety detector passes the shared clinician-reviewed phrase set."""
import pytest

from services.safety_service.src.domain.factory import build_crisis_detector
from solace_clinical.phrases import check_detector_async

pytestmark = pytest.mark.clinical


async def test_safety_detector_passes_the_shared_phrase_set():
    detector = build_crisis_detector(llm_assessor=None)

    async def detect(text):
        result = await detector.detect(text)
        return result.crisis_level, set(result.trigger_indicators)

    failures = await check_detector_async(detect)
    assert not failures, f"{len(failures)} failures: {sorted({f.kind for f in failures})}"
