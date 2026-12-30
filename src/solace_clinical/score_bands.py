"""The published score bands of the questionnaires: one table for every service (WS-15.F7; docs/CLINICAL-VALIDATION.md
sections 1.1 to 1.3). The 10-item screener of the diagnosis service is another instrument than the PCL-5 here, and has
halved cutoffs of its own."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType

# Of each band the first score and the name, from the lowest score up.
SCORE_BANDS: Mapping[str, tuple[tuple[int, str], ...]] = MappingProxyType({
    "phq9": ((0, "minimal"), (5, "mild"), (10, "moderate"), (15, "moderately_severe"), (20, "severe")),
    "gad7": ((0, "minimal"), (5, "mild"), (10, "moderate"), (15, "severe")),
    "pcl5": ((0, "below_clinical"), (33, "clinical")),
})


def band_of(score: float, bands: Sequence[tuple[float, str]]) -> str:
    """The name of the last of ``bands`` whose first score is not above ``score``; the lowest one for anything less."""
    return next((name for first, name in reversed(bands) if score >= first), bands[0][1])


def score_band(questionnaire: str, score: float) -> str:
    """The published band of a total score. ``ValueError`` for a fraction: the items are whole numbers, so such a score
    is no total of them, and nobody published what lies between two bands."""
    if not float(score).is_integer():
        raise ValueError(f"a {questionnaire} score must be a whole number")
    return band_of(score, SCORE_BANDS[questionnaire])
