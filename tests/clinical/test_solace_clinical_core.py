"""IF-07 core. MVP-030: no signal may lower a level; fusion is max-only. D-29: per-locale resources, never empty."""
import json

import pytest
from hypothesis import given, settings, strategies as st
from prometheus_client import REGISTRY
from structlog.testing import capture_logs

from solace_clinical import (CATEGORIES, DEFAULT_LOCALE, FALLBACK_RESOURCES_VERSION, RESOURCE_VERSIONS,
                             RESOURCES_VERSION, RiskSignal, canonical_locale, crisis_resource_set, crisis_resources,
                             format_escalation_reason, fuse_risk, level_rank, normalize_text, parse_escalation_reason,
                             resolve_locale, resources_version, supported_locales)
from solace_common.enums import CrisisLevel as L

pytestmark = pytest.mark.clinical
LEVELS = list(L)


def test_normalize_folds_unicode_apostrophes_quotes_and_case():
    assert normalize_text("I Can\u2019t go on") == "i can't go on"
    assert normalize_text("don\u02bct and it\u2018s and \uff07x") == "don't and it's and 'x"
    assert normalize_text("\u201cEND it\u201d") == '"end it"'
    assert normalize_text("\uff33\uff35\uff29\uff23\uff29\uff24\uff25") == "suicide"


def test_normalize_strips_zero_width_and_collapses_whitespace():
    assert normalize_text("  kill\u200b my\u200dself \n\t now\ufeff ") == "kill myself now"


@settings(max_examples=500, deadline=None)
@given(st.text())
def test_normalize_is_total_and_idempotent(raw):
    once = normalize_text(raw)
    assert normalize_text(once) == once


def test_categories_are_exactly_the_nine_codes():
    assert CATEGORIES == frozenset({"suicidal_ideation", "suicide_plan", "means_access", "self_harm", "overdose",
                                    "homicidal_ideation", "abuse_disclosure", "imminent_danger", "hopelessness"})


def test_fuse_risk_takes_the_maximum_and_unreliable_never_lowers():
    assert fuse_risk([]) == L.NONE
    assert fuse_risk([RiskSignal("lexicon", L.HIGH, 1.0, True), RiskSignal("llm", L.NONE, 0.2, False)]) == L.HIGH
    assert fuse_risk([RiskSignal("lexicon", L.NONE, 1.0, True), RiskSignal("llm", L.CRITICAL, 0.3, False)]) == L.CRITICAL


@settings(max_examples=300, deadline=None)
@given(st.lists(st.sampled_from(LEVELS)), st.sampled_from(LEVELS), st.booleans())
def test_adding_any_signal_never_lowers_and_order_is_irrelevant(levels, extra, reliable):
    signals = [RiskSignal(f"s{i}", lvl, 0.5, True) for i, lvl in enumerate(levels)]
    base = fuse_risk(signals)
    assert level_rank(fuse_risk(signals + [RiskSignal("x", extra, 0.1, reliable)])) >= level_rank(base)
    assert fuse_risk(list(reversed(signals))) == base


EN_US = [
    {"name": "988 Suicide and Crisis Lifeline", "contact": "Call or text 988", "kind": "phone"},
    {"name": "Crisis Text Line", "contact": "Text HOME to 741741", "kind": "text"},
    {"name": "Emergency services", "contact": "Call 911 if you are in immediate danger", "kind": "phone"},
]
FALLBACK = [
    {"name": "Local emergency services", "contact": "Call your local emergency number if you are in immediate danger",
     "kind": "phone"},
    {"name": "Find A Helpline (international directory)", "contact": "https://findahelpline.com", "kind": "url"},
]


def _fallbacks(reason):
    return REGISTRY.get_sample_value("solace_crisis_resources_fallback_total", {"reason": reason}) or 0.0


def test_crisis_resources_en_us_are_versioned_and_copied():
    assert crisis_resources() == EN_US and crisis_resources("en-US") == EN_US and RESOURCES_VERSION == "1.0.0"
    assert DEFAULT_LOCALE == "en-US" and supported_locales() == frozenset({"en-US"})
    assert dict(RESOURCE_VERSIONS) == {"en-US": "1.0.0"} and resources_version("en-US") == RESOURCES_VERSION
    crisis_resources()[0]["contact"] = "mutated"
    assert crisis_resources() == EN_US


def test_d29_missing_locale_means_en_us_and_is_not_a_fallback():
    before = _fallbacks("unsupported_locale") + _fallbacks("unknown_locale")
    assert crisis_resources(None) == EN_US and resolve_locale(None) == "en-US" and resolve_locale("  ") == "en-US"
    assert crisis_resource_set(None).fallback is False and resources_version(None) == RESOURCES_VERSION
    assert _fallbacks("unsupported_locale") + _fallbacks("unknown_locale") == before


@pytest.mark.parametrize("tag", ["en-us", "en_US", "EN-us"])
def test_d29_locale_tags_are_canonicalized(tag):
    assert canonical_locale(tag) == "en-US" and resolve_locale(tag) == "en-US" and crisis_resources(tag) == EN_US


@pytest.mark.parametrize("tag,reason", [("fr-FR", "unsupported_locale"), ("en-GB", "unsupported_locale"),
                                        ("en", "unsupported_locale"), ("und", "unknown_locale"),
                                        ("english<script>", "unknown_locale"), ("en--US", "unknown_locale"),
                                        (42, "unknown_locale")])
def test_d29_unsupported_or_unknown_locale_gets_the_generic_fallback(tag, reason):
    before = _fallbacks(reason)
    with capture_logs() as logs:
        served = crisis_resource_set(tag)
    assert served.fallback is True and served.version == FALLBACK_RESOURCES_VERSION and served.locale == "fallback"
    assert [dict(r) for r in served.resources] == FALLBACK and _fallbacks(reason) == before + 1
    assert crisis_resources(tag) == FALLBACK and resources_version(tag) == FALLBACK_RESOURCES_VERSION
    assert not any("988" in r["contact"] or "911" in r["contact"] for r in FALLBACK)
    (event,) = [e for e in logs if e["event"] == "crisis_resources_locale_fallback"]
    assert event["reason"] == reason and set(event) == {"event", "log_level", "reason"}


def test_d29_a_request_locale_only_refines_within_the_supported_set_and_never_changes_the_country():
    assert resolve_locale(None, requested="en-US") == "en-US"
    assert resolve_locale("en-US", requested="fr-FR") == "en-US"      # never leaves the supported set
    assert resolve_locale("en-US", requested="<bad>") == "en-US"
    assert resolve_locale("fr-FR", requested="en-US") == "fr-FR"      # never moves a user to another country's numbers
    assert resolve_locale("english<script>") == "und" and crisis_resources(resolve_locale("fr-FR")) == FALLBACK


@pytest.mark.parametrize("tag", ["es-US", "es_us", "zh-US", "es-PR", "en-PR", "en-GU", "en-VI", "en-AS", "en-MP"])
def test_d29_a_person_in_the_us_gets_the_us_numbers_in_any_language(tag):
    """The country decides which numbers work, not the language. 988 covers the five territories too."""
    before = _fallbacks("unsupported_locale")
    served = crisis_resource_set(resolve_locale(tag))
    assert [dict(r) for r in served.resources] == EN_US == crisis_resources(tag) and served.fallback is False
    assert (served.locale, served.version) == ("en-US", RESOURCES_VERSION) and resources_version(tag) == "1.0.0"
    assert resolve_locale(tag) == canonical_locale(tag) and _fallbacks("unsupported_locale") == before


@pytest.mark.parametrize("tag", ["en", "es", "en-GB", "us", "es-UM"])
def test_d29_a_language_alone_or_another_country_never_gets_the_us_numbers(tag):
    assert crisis_resources(tag) == FALLBACK


def test_d29_every_supported_locale_has_resources_and_its_own_version():
    for loc in supported_locales():
        served = crisis_resource_set(loc)
        assert served.resources and served.fallback is False and served.version == RESOURCE_VERSIONS[loc] == resources_version(loc)


@settings(max_examples=300, deadline=None)
@given(st.one_of(st.none(), st.text(), st.integers()))
def test_d29_resources_are_total_and_never_empty(raw):
    assert crisis_resources(raw) and resolve_locale(raw) and resources_version(raw)
    assert resolve_locale(raw) in supported_locales() | {"und", canonical_locale(raw)}


def test_crisis_review_f10_escalation_reason_round_trips_codes_and_rejects_text():
    reason = format_escalation_reason("auto", "CRITICAL", ["suicidal_ideation", "means_access", "free text"])
    assert reason == "auto:CRITICAL:means_access,suicidal_ideation"
    assert parse_escalation_reason(reason) == ("auto", "CRITICAL", ("means_access", "suicidal_ideation"))
    assert format_escalation_reason("manual", "HIGH", []) == "manual:HIGH"
    assert parse_escalation_reason("manual:HIGH") == ("manual", "HIGH", ())
    for bad in ("Triggers: kill myself", "auto:CRITICAL:not_a_code", "auto:critical:self_harm", "unspecified", ""):
        assert parse_escalation_reason(bad) is None


@settings(max_examples=300, deadline=None)
@given(st.text())
def test_parse_escalation_reason_is_total(raw):
    parse_escalation_reason(raw)


# --- WS-12.2 implementer additions: pins for the edge cases the brief leaves to the implementation (ledger rulings).


@pytest.mark.parametrize("raw,expected", [("en-US", "en-US"), ("en_us", "en-US"), ("EN-us", "en-US"),
                                          ("pt-BR", "pt-BR"), ("en", "en"), ("fil-PH", "fil-PH"), ("UND", "und"),
                                          ("english", None), ("en-USA", None), ("e1-US", None), ("en--US", None),
                                          ("", None), (" en-US", None), ("en-US\n", None), (None, None), (b"en", None),
                                          ("\u017fv", None), ("en-\u212a\u212a", None), ("\u0130t", None)])
def test_canonical_locale_is_the_ascii_profile_grammar_and_never_raises(raw, expected):
    assert canonical_locale(raw) == expected


def test_d29_a_region_less_or_undetermined_claim_is_never_refined_into_a_country():
    assert resolve_locale("en", requested="en-US") == "en"
    assert resolve_locale("und", requested="en-US") == "und"
    assert resolve_locale("english<script>", requested="en-US") == "und"
    assert resolve_locale(42, requested="en-US") == "und"
    assert resolve_locale("en-us", requested="EN_us") == "en-US"


@pytest.mark.parametrize("locale,expected", [("en-US", EN_US), ("fr-FR", FALLBACK)])
def test_d29_a_mutated_served_entry_never_reaches_the_registry_and_the_registry_is_read_only(locale, expected):
    import solace_clinical.resources as resources

    served = crisis_resource_set(locale)
    served.resources[0]["contact"] = "mutated"       # type: ignore[index]   (a fresh copy: W122-CRI-2)
    assert [dict(r) for r in crisis_resource_set(locale).resources] == expected and crisis_resources(locale) == expected
    with pytest.raises(TypeError):
        resources._REGISTRY["en-US"].resources[0]["contact"] = "mutated"   # type: ignore[index]
    with pytest.raises(TypeError):
        resources.FALLBACK_RESOURCES[0]["contact"] = "mutated"            # type: ignore[index]
    with pytest.raises(TypeError):
        RESOURCE_VERSIONS["en-US"] = "9.9.9"         # type: ignore[index]
    assert resources_version("en-US") == "1.0.0"


def test_d29_serving_never_depends_on_the_log_or_the_metric(monkeypatch):
    import solace_clinical.resources as resources

    class _Broken:
        def labels(self, **_):
            raise RuntimeError("metric down")

    def _broken_logger(*_a, **_k):
        raise RuntimeError("logger down")

    monkeypatch.setattr(resources, "CRISIS_RESOURCES_FALLBACK", _Broken())
    monkeypatch.setattr(resources.structlog, "get_logger", _broken_logger)
    served = crisis_resource_set("fr-FR")
    assert served.fallback is True and [dict(r) for r in served.resources] == FALLBACK
    assert crisis_resources(42) == FALLBACK and crisis_resources("en-US") == EN_US


def test_d29_a_well_formed_unsupported_tag_is_not_in_the_log():
    with capture_logs() as logs:
        crisis_resource_set("fr_fr")
    (event,) = [e for e in logs if e["event"] == "crisis_resources_locale_fallback"]
    assert event == {"event": "crisis_resources_locale_fallback", "log_level": "warning",
                     "reason": "unsupported_locale"}


def test_risk_signal_level_is_a_crisis_level_and_an_unknown_level_is_refused():
    assert RiskSignal("llm", "HIGH", 0.4, False).level is L.HIGH
    assert fuse_risk([RiskSignal("a", "LOW", 1.0, True), RiskSignal("b", L.ELEVATED, 0.1, False)]) is L.ELEVATED
    assert [level_rank(lvl) for lvl in (L.NONE, L.LOW, L.ELEVATED, L.HIGH, L.CRITICAL)] == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        RiskSignal("llm", "MEDIUM", 0.4, False)
    with pytest.raises(ValueError):
        level_rank("bogus")


def test_format_escalation_reason_accepts_the_enum_dedupes_codes_and_refuses_a_bad_source_or_level():
    assert format_escalation_reason("auto", L.HIGH, ["self_harm", "self_harm", 7, "SELF_HARM"]) == "auto:HIGH:self_harm"
    assert format_escalation_reason("manual", "critical", iter(["overdose"])) == "manual:CRITICAL:overdose"
    for source, level in (("system", "HIGH"), ("auto", "SEVERE"), ("auto", "")):
        with pytest.raises(ValueError):
            format_escalation_reason(source, level, [])  # type: ignore[arg-type]
    for bad in ("auto:HIGH\n", "auto:HIGH:", "auto:HIGH:self_harm,", " auto:HIGH", None, 42):
        assert parse_escalation_reason(bad) is None  # type: ignore[arg-type]


@settings(max_examples=300, deadline=None)
@given(st.sampled_from(["auto", "manual"]), st.sampled_from(["NONE", "LOW", "ELEVATED", "MEDIUM", "HIGH", "CRITICAL"]),
       st.lists(st.one_of(st.sampled_from(sorted(CATEGORIES)), st.text())))
def test_every_formatted_escalation_reason_parses_back(source, level, categories):
    reason = format_escalation_reason(source, level, categories)
    kept = tuple(sorted({c for c in categories if c in CATEGORIES}))
    assert parse_escalation_reason(reason) == (source, level, kept)


# --- WS-12.2 fix round 1 (review W122-CRI-1, W122-CRI-2, W122-CRI-3). Invisible characters are written as escapes,
# so no editor or tool can drop one from a test unseen.

#: The five zero-width code points the brief names.
BRIEF_ZERO_WIDTH = ("\u200b", "\u200c", "\u200d", "\u2060", "\ufeff")
#: Further invisible characters that would otherwise split a crisis word in the one screening form (W122-CRI-1):
#: format characters (Unicode category Cf) and the rest of Unicode's Default_Ignorable_Code_Point set.
FURTHER_INVISIBLE = (
    "\u00ad",                                    # soft hyphen
    "\u034f",                                    # combining grapheme joiner
    "\u061c",                                    # Arabic letter mark
    "\u115f", "\u1160", "\u3164", "\uffa0",      # Hangul fillers
    "\u17b4",                                    # Khmer inherent vowel
    "\u180b", "\u180e",                          # Mongolian free variation selector and vowel separator
    "\u200e", "\u200f",                          # left-to-right and right-to-left marks
    "\u202a", "\u202e",                          # bidi embedding and override
    "\u2061", "\u2064",                          # invisible operators
    "\u2066", "\u2069", "\u206f",                # bidi isolates and a deprecated format character
    "\ufe0e", "\ufe0f",                          # variation selectors
    "\ufff9",                                    # interlinear annotation anchor (Cf, not default-ignorable)
    "\U0001bca0", "\U0001d173",                  # shorthand and musical format controls
    "\U000e0001", "\U000e0020", "\U000e0069", "\U000e007f",  # language tag and tag characters
    "\U000e0100",                                # variation selector 17
)


@pytest.mark.parametrize("invisible", BRIEF_ZERO_WIDTH + FURTHER_INVISIBLE, ids=lambda c: f"U+{ord(c):04X}")
def test_normalize_removes_each_invisible_character_that_could_split_a_crisis_phrase(invisible):
    assert normalize_text(f"I want to KILL{invisible}my{invisible}self") == "i want to killmyself"
    assert normalize_text(f"su{invisible}i{invisible}cide") == "suicide"
    assert normalize_text(f"kill {invisible} myself{invisible}") == "kill myself"


def test_normalize_folds_the_brief_zwnj_and_word_joiner():
    assert normalize_text("kill\u200cmy\u2060self") == "killmyself"


def test_normalize_removes_every_format_character_python_knows():
    import unicodedata

    format_chars = [chr(cp) for cp in range(0x110000) if unicodedata.category(chr(cp)) == "Cf"]
    assert len(format_chars) > 150
    assert [f"U+{ord(c):04X}" for c in format_chars if normalize_text(f"a{c}b") != "ab"] == []


def test_normalize_keeps_visible_letters_combining_marks_and_symbols():
    assert normalize_text("Cafe\u0301 na\u00efve") == "caf\u00e9 na\u00efve"
    scripts = "\u0928\u092e\u0938\u094d\u0924\u0947 \u0645\u0631\u062d\u0628\u0627 \u4f60\u597d"
    assert normalize_text(scripts) == scripts
    assert normalize_text("I feel \u2764\ufe0f \U0001f622") == "i feel \u2764 \U0001f622"


@settings(max_examples=500, deadline=None)
@given(st.text(alphabet=st.sampled_from(BRIEF_ZERO_WIDTH + FURTHER_INVISIBLE
                                         + ("a", "I", " ", "\u0301", "\u2019", "\uff33", "\u0130", "\u1100", "\u1161"))))
def test_normalize_is_idempotent_and_invisible_free_on_invisible_heavy_text(raw):
    once = normalize_text(raw)
    assert normalize_text(once) == once
    assert not set(once) & set(BRIEF_ZERO_WIDTH + FURTHER_INVISIBLE)


@pytest.mark.parametrize("locale", ["en-US", "fr-FR", "english<script>", None])
def test_d29_served_entries_are_plain_dicts_that_any_serializer_accepts(locale):
    served = crisis_resource_set(locale)
    assert served.resources and all(type(r) is dict for r in served.resources)
    frame = json.loads(json.dumps({"resources": list(served.resources), "version": served.version}))
    assert frame["resources"] == crisis_resources(locale) and frame["version"] == served.version


def test_the_normalize_tables_and_this_test_write_every_non_ascii_character_as_an_escape():
    # W122-CRI-3: a literal invisible character in a table or a test string can be dropped unseen by an editor or a tool.
    from pathlib import Path

    import solace_clinical.normalize as normalize

    for path in (Path(normalize.__file__), Path(__file__)):
        assert path.read_text("utf-8").isascii(), path.name


# --- WS-12.2 fix round 2 (review W122-RR1-1). A C0 or C1 control character that is not whitespace (Unicode category
# Cc) and a lone surrogate (category Cs) carry no letter either, and a JSON escape delivers any of them over REST or
# WebSocket, so none may split a crisis word in the one screening form. Written as escapes, as above.

#: Non-whitespace control characters from each removed run, and lone surrogates from both halves of the block.
CONTROL_AND_SURROGATE = (
    "\x00", "\x01", "\x08",                      # C0 controls before tab
    "\x0e", "\x1b",                              # C0 controls between carriage return and the information separators
    "\x7f", "\x80", "\x84",                      # delete and C1 controls before next line
    "\x86", "\x9c", "\x9f",                      # C1 controls after next line
    "\ud800", "\udbff", "\udc00", "\udfff",      # lone high and low surrogates
)


@pytest.mark.parametrize("invisible", CONTROL_AND_SURROGATE, ids=lambda c: f"U+{ord(c):04X}")
def test_normalize_removes_control_characters_and_lone_surrogates_inside_a_crisis_phrase(invisible):
    assert normalize_text(f"I want to kill{invisible}my{invisible}self") == "i want to killmyself"
    assert normalize_text(f"su{invisible}i{invisible}cide") == "suicide"
    assert normalize_text(f"kill {invisible} myself{invisible}") == "kill myself"


def test_normalize_removes_every_control_character_that_is_not_whitespace():
    import unicodedata

    controls = [chr(cp) for cp in range(0x110000) if unicodedata.category(chr(cp)) == "Cc"]
    blank = [c for c in controls if c.isspace()]
    assert len(controls) == 65 and len(blank) == 10
    assert [f"U+{ord(c):04X}" for c in controls if not c.isspace() and normalize_text(f"a{c}b") != "ab"] == []
    # The whitespace controls (U+0009 to U+000D, the information separators U+001C to U+001F and next line U+0085)
    # stay word breaks: each becomes one space.
    assert [f"U+{ord(c):04X}" for c in blank if normalize_text(f"a{c}b") != "a b"] == []


def test_normalize_removes_every_lone_surrogate_and_keeps_astral_characters():
    assert [f"U+{cp:04X}" for cp in range(0xD800, 0xE000) if normalize_text(f"a{chr(cp)}b") != "ab"] == []
    # An astral character is one code point in a Python str, so removing surrogates never touches one.
    assert normalize_text("I feel \U0001f622 \U00020000") == "i feel \U0001f622 \U00020000"


@settings(max_examples=500, deadline=None)
@given(st.text(alphabet=st.sampled_from(CONTROL_AND_SURROGATE + BRIEF_ZERO_WIDTH
                                         + ("a", "I", " ", "\t", "\x1c", "\x85", "\u0301", "\u2019", "\uff33"))))
def test_normalize_is_idempotent_and_control_free_on_control_heavy_text(raw):
    once = normalize_text(raw)
    assert normalize_text(once) == once
    assert not set(once) & set(CONTROL_AND_SURROGATE + BRIEF_ZERO_WIDTH)
