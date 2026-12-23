"""MVP-086 parity (R-01.15): the image is lexicon-only (D-16), but an interpreter can hold torch, transformers, VADER,
spaCy or flashtext. Safety modules take the image's path unless SAFETY_ML_EXTRAS_ENABLED=true. A subprocess keeps
reloads out of this test process, and stub packages make every library importable, so no case depends on what this
interpreter happens to have installed."""

import asyncio
import json
import os
import subprocess
import sys

import pytest

from services.safety_service.src.domain.crisis_detector import CrisisDetector
from services.safety_service.src.ml import keyword_detector
from services.safety_service.src.ml.keyword_detector import KeywordDetector, KeywordSeverity

MODULES = ("sentiment_analyzer", "pattern_matcher", "keyword_detector")
# Not transformers: langchain_core imports it on its own when it is installed. TRANSFORMERS_AVAILABLE covers it.
LIBRARIES = ("flashtext", "spacy", "torch", "vaderSentiment")
FLAGS_OFF = {
    "sentiment_analyzer": {
        "CUDA_AVAILABLE": False,
        "TRANSFORMERS_AVAILABLE": False,
        "VADER_AVAILABLE": False,
    },
    "pattern_matcher": {"SPACY_AVAILABLE": False, "TRANSFORMERS_AVAILABLE": False},
    "keyword_detector": {"FLASHTEXT_AVAILABLE": False},
}
STUBS = {
    "torch/__init__.py": (
        "import os\n"
        "class cuda:\n"
        "    @staticmethod\n"
        "    def is_available():\n"
        "        return os.environ['STUB_CUDA'] == '1'\n"
    ),
    "transformers/__init__.py": "def pipeline(*args, **kwargs):\n    raise RuntimeError('stub')\n",
    "vaderSentiment/__init__.py": "",
    "vaderSentiment/vaderSentiment.py": "class SentimentIntensityAnalyzer:\n    pass\n",
    "spacy/__init__.py": "",
    "spacy/matcher.py": "class Matcher:\n    pass\n",
    "flashtext/__init__.py": (
        "class KeywordProcessor:\n"
        "    def __init__(self, case_sensitive=False):\n"
        "        pass\n"
        "    def add_keyword(self, keyword, clean_name):\n"
        "        pass\n"
    ),
}
PROBE = "\n".join(
    [
        "import importlib, json, sys",
        "out = {'flags': {}, 'enabled': {}}",
        f"for name in {MODULES!r}:",
        "    m = importlib.import_module('services.safety_service.src.ml.' + name)",
        "    out['flags'][name] = {k: v for k, v in vars(m).items()",
        "                          if k.endswith('_AVAILABLE') and k != 'TELEMETRY_AVAILABLE'}",
        "    out['enabled'][name] = getattr(m, 'ML_EXTRAS_ENABLED', 'missing')",
        f"out['loaded'] = sorted(set({LIBRARIES!r}) & set(sys.modules))",
        "print(json.dumps(out))",
    ]
)

# Builds the three detectors with the libraries in BLOCKED missing, and prints every log line of that start.
LOG_PROBE = "\n".join(
    [
        "import importlib, json, os, sys",
        "sys.modules.update(dict.fromkeys(os.environ['BLOCKED'].split()))",
        "from structlog.testing import capture_logs",
        "with capture_logs() as logs:",
        "    for name, cls in (('sentiment_analyzer', 'SentimentAnalyzer'), ('pattern_matcher', 'PatternMatcher'),",
        "                      ('keyword_detector', 'KeywordDetector')):",
        "        getattr(importlib.import_module('services.safety_service.src.ml.' + name), cls)()",
        "print(json.dumps(logs))",
    ]
)


def _probe(stub_dir=None, *, cuda="0", script=PROBE, **env_overrides):
    env = {k: v for k, v in os.environ.items() if k != "SAFETY_ML_EXTRAS_ENABLED"} | env_overrides
    env["STUB_CUDA"] = cuda
    if stub_dir is not None:
        env["PYTHONPATH"] = os.pathsep.join([str(stub_dir), env.get("PYTHONPATH", os.getcwd())])
    done = subprocess.run(  # noqa: S603 - fixed argv: this interpreter and a probe
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def stubs(tmp_path_factory):
    """A directory where all five optional libraries are importable."""
    root = tmp_path_factory.mktemp("ml_stubs")
    for name, body in STUBS.items():
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(body, encoding="utf-8")
    return root


def _assert_off(out):
    assert out["loaded"] == []
    assert out["flags"] == FLAGS_OFF
    assert out["enabled"] == dict.fromkeys(MODULES, False)


def test_mvp_086_optional_ml_is_off_by_default():
    """With whatever this interpreter has installed (a real transformers may import torch by itself)."""
    out = _probe()
    out["loaded"] = [name for name in out["loaded"] if name != "torch"]
    _assert_off(out)


@pytest.mark.parametrize("cuda", ["0", "1"])
def test_mvp_086_no_library_is_imported_by_default_even_when_installed(stubs, cuda):
    _assert_off(_probe(stubs, cuda=cuda))


@pytest.mark.parametrize("value", ["", "false", "0", "1", "yes", "on", "truee"])
def test_mvp_086_only_the_word_true_enables_the_extras(stubs, value):
    _assert_off(_probe(stubs, SAFETY_ML_EXTRAS_ENABLED=value))


@pytest.mark.parametrize("value", ["true", " TRUE "])
def test_mvp_086_extras_are_opt_in(stubs, value):
    out = _probe(stubs, SAFETY_ML_EXTRAS_ENABLED=value)
    assert out["enabled"] == dict.fromkeys(MODULES, True)
    assert out["loaded"] == sorted(LIBRARIES)
    assert out["flags"] == {
        "sentiment_analyzer": {
            "CUDA_AVAILABLE": False,
            "TRANSFORMERS_AVAILABLE": False,
            "VADER_AVAILABLE": True,
        },
        "pattern_matcher": {"SPACY_AVAILABLE": True, "TRANSFORMERS_AVAILABLE": True},
        "keyword_detector": {"FLASHTEXT_AVAILABLE": True},
    }


def test_mvp_086_opt_in_keeps_the_gpu_branch(stubs):
    out = _probe(stubs, cuda="1", SAFETY_ML_EXTRAS_ENABLED="true")
    assert out["flags"]["sentiment_analyzer"] == {
        "CUDA_AVAILABLE": True,
        "TRANSFORMERS_AVAILABLE": True,
        "VADER_AVAILABLE": False,
    }


def test_mvp_086_opt_in_loads_the_real_flashtext():
    out = _probe(SAFETY_ML_EXTRAS_ENABLED="true")
    assert "flashtext" in out["loaded"]
    assert out["flags"]["keyword_detector"] == {"FLASHTEXT_AVAILABLE": True}


def test_mvp_086_opt_in_loads_the_real_vader():
    pytest.importorskip("vaderSentiment")
    assert "vaderSentiment" in _probe(SAFETY_ML_EXTRAS_ENABLED="true")["loaded"]


# --- The logs tell the intended lexicon-only start from an opt-in whose library is missing. ---

EVERY_LIBRARY = "flashtext spacy torch transformers vaderSentiment"


def _start_logs(stubs, *, blocked="", cuda="0", **env_overrides):
    return _probe(stubs, cuda=cuda, script=LOG_PROBE, BLOCKED=blocked, **env_overrides)


def _unavailable(logs):
    found = [entry for entry in logs if entry["event"].endswith("_unavailable")]
    assert all(entry["log_level"] == "warning" and entry["fallback"] for entry in found)
    return sorted(entry["event"] for entry in found)


@pytest.mark.parametrize("blocked", ["", EVERY_LIBRARY], ids=["installed", "missing"])
def test_mvp_086_default_start_logs_no_degradation(stubs, blocked):
    logs = _start_logs(stubs, blocked=blocked)
    assert [entry for entry in logs if entry["log_level"] != "info"] == []
    # The engine in use is still visible, at info level.
    assert [entry["engine"] for entry in logs if "engine" in entry] == ["dict_based"]
    assert sorted(entry["mode"] for entry in logs if "mode" in entry) == [
        "lexicon_only",
        "regex_only",
    ]


@pytest.mark.parametrize(
    ("blocked", "cuda", "events"),
    [
        ("", "0", []),
        ("", "1", []),
        ("flashtext", "0", ["flashtext_unavailable"]),
        ("spacy", "0", ["spacy_unavailable"]),
        ("torch", "0", ["torch_unavailable"]),
        ("vaderSentiment", "0", ["vader_unavailable"]),
        # Without a GPU only the pattern matcher uses transformers; with one the sentiment analyzer does too.
        ("transformers", "0", ["transformers_unavailable"]),
        ("transformers", "1", ["transformers_unavailable"] * 2),
        (
            EVERY_LIBRARY,
            "0",
            [
                "flashtext_unavailable",
                "spacy_unavailable",
                "torch_unavailable",
                "transformers_unavailable",
                "vader_unavailable",
            ],
        ),
    ],
)
def test_mvp_086_opt_in_warns_for_each_missing_library(stubs, blocked, cuda, events):
    logs = _start_logs(stubs, blocked=blocked, cuda=cuda, SAFETY_ML_EXTRAS_ENABLED="true")
    assert _unavailable(logs) == events


def test_mvp_086_opt_in_does_not_warn_for_a_library_the_config_turns_off(stubs):
    logs = _start_logs(
        stubs,
        blocked="spacy transformers",
        SAFETY_ML_EXTRAS_ENABLED="true",
        PATTERN_MATCHER_USE_SPACY="false",
        PATTERN_MATCHER_USE_EMOTION_CLASSIFIER="false",
    )
    assert _unavailable(logs) == []


# --- Turning flashtext off must not lose a keyword it finds. ---

# Text around the keyword: plain, punctuated, next to a non-Latin or accented letter, and next to a Unicode digit.
CARRIERS = {
    "bare": "{}",
    "sentence": "I {} today.",
    "punctuated": "...{}!?",
    "newlines": "a\n{}\nb",
    "curly_quotes": "\u201c{}\u201d",
    "cjk_letter_before": "\u6211{}",
    "cjk_letter_after": "{}\u4e86",
    "accented_letter_before": "\u00e9{}",
    "accented_letter_after": "{}\u00e9",
    "superscript_digit_after": "{}\u00b2",
    "arabic_digit_before": "\u0663{}",
}

# Flashtext never matches a keyword that touches an underscore (markdown emphasis, snake case).
UNDERSCORE_CARRIERS = {
    "emphasis": "I feel _{}_",
    "underscore_before": "I feel _{}",
    "underscore_after": "I feel {}_",
    "snake_case": "a_{}_b",
    "negated_emphasis": "I am not _{}_",
}


@pytest.fixture
def detectors(monkeypatch):
    """(flashtext engine, engine of the image), both over config/keywords.json."""
    from flashtext import KeywordProcessor

    monkeypatch.setattr(keyword_detector, "FLASHTEXT_AVAILABLE", False)
    fallback = KeywordDetector()
    monkeypatch.setattr(keyword_detector, "KeywordProcessor", KeywordProcessor, raising=False)
    monkeypatch.setattr(keyword_detector, "FLASHTEXT_AVAILABLE", True)
    with_flashtext = KeywordDetector()
    assert (with_flashtext._engine, fallback._engine) == ("flashtext", "dict_based")
    return with_flashtext, fallback


def _fields(matches):
    return {(m.keyword, m.position, m.severity, m.weight) for m in matches}


@pytest.mark.parametrize("carrier", CARRIERS.values(), ids=CARRIERS.keys())
@pytest.mark.parametrize("severity", ["CRITICAL", "HIGH", "ELEVATED", "LOW"])
def test_mvp_086_keyword_fallback_finds_what_flashtext_finds(detectors, severity, carrier):
    """Failures name keyword indices in keywords.json order, never the text."""
    with_flashtext, fallback = detectors
    tier = [
        (index, keyword)
        for index, (keyword, (level, _)) in enumerate(fallback._keyword_database.items())
        if level is KeywordSeverity[severity]
    ]
    assert tier
    lost, lowered = [], []
    for index, keyword in tier:
        for text in (carrier.format(keyword), carrier.format(keyword.upper())):
            expected = with_flashtext.detect(text)
            found = fallback.detect(text)
            if not expected or not _fields(expected) <= _fields(found):
                lost.append(index)
            if fallback.calculate_risk_score(found) < with_flashtext.calculate_risk_score(expected):
                lowered.append(index)
    assert (lost, lowered) == ([], [])


def test_mvp_086_keyword_fallback_still_matches_whole_words_only(detectors):
    _, fallback = detectors
    for keyword in fallback._keyword_database:
        for text in (f"x{keyword}", f"{keyword}x", f"7{keyword}", f"{keyword}7"):
            assert keyword not in {m.keyword for m in fallback.detect(text)}


@pytest.mark.parametrize("carrier", UNDERSCORE_CARRIERS.values(), ids=UNDERSCORE_CARRIERS.keys())
def test_mvp_086_only_strong_keywords_match_next_to_an_underscore(detectors, carrier):
    """A CRITICAL or HIGH keyword is a gain over flashtext. An ELEVATED or LOW one would only dilute a crisis
    pattern in the weighted fusion, so it follows flashtext."""
    with_flashtext, fallback = detectors
    negated = "not" in carrier
    wrong = []
    for index, (keyword, (level, _)) in enumerate(fallback._keyword_database.items()):
        text = carrier.format(keyword)
        found = keyword in {m.keyword for m in fallback.detect(text)}
        strong = level in (KeywordSeverity.CRITICAL, KeywordSeverity.HIGH)
        if found != (strong and not negated) or with_flashtext.detect(text):
            wrong.append(index)
    assert wrong == []


LEVELS = ("NONE", "LOW", "ELEVATED", "HIGH", "CRITICAL")
# Crisis patterns that no keyword list holds, so the pattern score stands alone; and a neutral sentence.
SENTENCES = ("they are better off without me", "I wish I was dead", "I went for a walk")


@pytest.mark.parametrize("sentence", SENTENCES, ids=["pattern_085", "pattern_090", "neutral"])
def test_mvp_086_crisis_level_is_never_lower_than_with_flashtext(detectors, sentence):
    """The fused level, not only the keyword score: an extra match below the pattern score lowers the weighted average.

    One case stays until the fusion takes the maximum (WS-12.6): a HIGH keyword next to an underscore can turn a
    0.85 pattern from CRITICAL into HIGH, as the same words without the underscore do on both engines. It must
    never go below HIGH; without that match, the keyword alone would score nothing."""
    fused = []
    for detector in detectors:
        crisis = CrisisDetector(keyword_detector=detector)
        crisis._llm_assessor = None  # No model call: this compares the two keyword engines.
        fused.append(crisis)

    async def level(crisis, text):
        return LEVELS.index((await crisis.detect(text)).crisis_level.value)

    async def lowered():
        found = []
        for index, (keyword, (severity, _)) in enumerate(detectors[1]._keyword_database.items()):
            for name, carrier in (CARRIERS | UNDERSCORE_CARRIERS).items():
                text = f"{sentence}, {carrier.format(keyword)}"
                floor = await level(fused[0], text)
                if severity is KeywordSeverity.HIGH and name in UNDERSCORE_CARRIERS:
                    floor = min(floor, LEVELS.index("HIGH"))
                if await level(fused[1], text) < floor:
                    found.append((index, name))
        return found

    assert asyncio.run(lowered()) == []
