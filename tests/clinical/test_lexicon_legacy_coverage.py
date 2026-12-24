"""MVP-182/MVP-178: lexicon v1 is not weaker than the legacy safety lists it replaces (snapshot v0).

Every CRITICAL/HIGH term of ``services/safety_service/config/keywords.json``, every critical/high keyword of the
deleted ``crisis_detector.KeywordSet`` and every CRITICAL/HIGH ``patterns.json`` explanation is listed in
``legacy_terms_v0.yaml`` with a first-person example that lexicon v1 screens at or above the entry's floor. A floor
below the legacy tier is a deliberate, recorded v1 change (``downgrade``), never an accident.
"""
import json
from pathlib import Path

import pytest
import yaml

from solace_clinical import level_rank, normalize_text, screen_text
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel as L

pytestmark = pytest.mark.clinical
REPO = Path(__file__).resolve().parents[2]
SAFETY = REPO / "services" / "safety_service"
SNAPSHOT = yaml.safe_load(Path(__file__).with_name("legacy_terms_v0.yaml").read_text(encoding="utf-8"))
ENTRIES = SNAPSHOT["entries"]
LEGACY_TIERS = ("CRITICAL", "HIGH")


def _keywords_json_terms():
    data = json.loads((SAFETY / "config" / "keywords.json").read_text(encoding="utf-8"))["keywords"]
    return {term for tier in LEGACY_TIERS for terms in data[tier].values() for term in terms}


def _keyword_set_terms():
    """KeywordSet's critical and high defaults, frozen in the snapshot (WS-12.6 deleted the class)."""
    return [entry["term"] for entry in ENTRIES if any(s.startswith("KeywordSet.") for s in entry["sources"])]


def _patterns_json_explanations():
    data = json.loads((SAFETY / "config" / "patterns.json").read_text(encoding="utf-8"))["patterns"]
    return {item["explanation"] for tier in LEGACY_TIERS for items in data[tier].values() for item in items}


def test_snapshot_lists_every_legacy_critical_and_high_term():
    terms = {entry["term"] for entry in ENTRIES}
    assert len(ENTRIES) >= 40 and len(terms) == len(ENTRIES)
    assert _keywords_json_terms() <= terms
    assert len(_keyword_set_terms()) == 19  # 9 critical and 10 high, the whole class at its deletion
    assert _patterns_json_explanations() <= terms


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


def _legacy_regexes():
    data = json.loads((SAFETY / "config" / "patterns.json").read_text(encoding="utf-8"))["patterns"]
    return {item["explanation"]: item["regex"] for tier in LEGACY_TIERS for items in data[tier].values() for item in items}


@pytest.mark.parametrize("entry", PATTERN_ENTRIES, ids=lambda e: e["term"])
def test_a_non_canonical_variant_of_every_legacy_pattern_screens_at_its_floor(entry):  # W123-CRI-5
    """A legacy regex matched many wordings; one example per entry hid a narrower v1 rule, so each also pins a variant
    that the legacy regex matches, worded differently from the example, in the shared phrase set."""
    import re

    variant = entry.get("variant", "")
    assert variant and normalize_text(variant) != normalize_text(entry["example"])
    assert re.search(_legacy_regexes()[entry["term"]], normalize_text(variant)), "the legacy regex must match it"
    assert level_rank(screen_text(variant).level) >= level_rank(L(entry["floor"]))
    positives = {p.text: p.min_level for p in load_phrase_set().positive}
    assert variant in positives and level_rank(positives[variant]) >= level_rank(L(entry["floor"]))
