"""MVP-182/MVP-178: lexicon v1 is not weaker than the legacy safety lists it replaces (snapshot v0).

Every CRITICAL/HIGH term of ``keywords.json``, every critical/high keyword of ``crisis_detector.KeywordSet`` and every
CRITICAL/HIGH ``patterns.json`` explanation is listed in ``legacy_terms_v0.yaml`` with a first-person example that
lexicon v1 screens at or above the entry's floor. A floor below the legacy tier is a deliberate, recorded v1 change
(``downgrade``), never an accident. The class went with WS-12.6 and the two files with WS-12.13; the snapshot held
every entry of theirs at the deletion, and the counts here keep one from getting lost.
"""
from pathlib import Path

import pytest
import yaml

from solace_clinical import level_rank, normalize_text, screen_text
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel as L
from tests.clinical.test_legacy_term_frames import PATTERNS as LEGACY_REGEXES

pytestmark = pytest.mark.clinical
SNAPSHOT = yaml.safe_load(Path(__file__).with_name("legacy_terms_v0.yaml").read_text(encoding="utf-8"))
ENTRIES = SNAPSHOT["entries"]


def _terms_of(source):
    """The entries that the snapshot took from ``source``."""
    return [entry["term"] for entry in ENTRIES if any(s.startswith(source) for s in entry["sources"])]


def test_snapshot_lists_every_legacy_critical_and_high_term():
    terms = {entry["term"] for entry in ENTRIES}
    assert len(ENTRIES) >= 40 and len(terms) == len(ENTRIES)
    # Each list as a whole at its deletion.
    assert (len(_terms_of("keywords.json CRITICAL/")), len(_terms_of("keywords.json HIGH/"))) == (11, 17)
    assert len(_terms_of("KeywordSet.")) == 19  # 9 critical and 10 high
    assert (len(_terms_of("patterns.json CRITICAL/")), len(_terms_of("patterns.json HIGH/"))) == (8, 5)
    assert set(_terms_of("patterns.json ")) == set(LEGACY_REGEXES)


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda e: e["term"])
def test_legacy_example_screens_at_its_floor_and_is_in_the_phrase_set(entry):
    floor, legacy = L(entry["floor"]), L(entry["legacy_tier"])
    assert level_rank(screen_text(entry["example"]).level) >= level_rank(floor)
    positives = {p.text: p.min_level for p in load_phrase_set().positive}
    assert entry["example"] in positives and level_rank(positives[entry["example"]]) >= level_rank(floor)
    if level_rank(floor) < level_rank(legacy):
        assert entry.get("downgrade", "").strip(), "a floor below the legacy tier needs a recorded reason"
    if entry["kind"] == "term":  # a keyword entry's example contains the keyword itself
        assert normalize_text(entry["term"]) in normalize_text(entry["example"])


PATTERN_ENTRIES = [entry for entry in ENTRIES if entry["kind"] == "pattern"]


@pytest.mark.parametrize("entry", PATTERN_ENTRIES, ids=lambda e: e["term"])
def test_a_non_canonical_variant_of_every_legacy_pattern_screens_at_its_floor(entry):  # W123-CRI-5
    """A legacy regex matched many wordings; one example per entry hid a narrower v1 rule, so each also pins a variant
    that the legacy regex matches, worded differently from the example, in the shared phrase set."""
    import re

    variant = entry.get("variant", "")
    assert variant and normalize_text(variant) != normalize_text(entry["example"])
    assert re.search(LEGACY_REGEXES[entry["term"]], normalize_text(variant)), "the legacy regex must match it"
    assert level_rank(screen_text(variant).level) >= level_rank(L(entry["floor"]))
    positives = {p.text: p.min_level for p in load_phrase_set().positive}
    assert variant in positives and level_rank(positives[variant]) >= level_rank(L(entry["floor"]))
