"""WS-12.F2: docs/CLINICAL-VALIDATION.md, the record that the clinician signs, says what W1 built in the crisis path.

Texts, rule ids and numbers are read from the code. What no code states has a presence check in the right subsection.
The notification half is in services/notification-service/tests/test_ws12_f2_clinical_record.py, because both are
package ``src``.
"""
import ast
import inspect
import json
import re
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from langgraph.checkpoint.memory import InMemorySaver

from services.diagnosis_service.src.domain.risk import (
    SYMPTOM_RISK_CATEGORIES,
    raise_for_symptoms,
    screen_diagnosis_message,
)
from services.diagnosis_service.src.domain.symptom_extractor import _READ_TWICE
from services.orchestrator_service.src.agents.chat_agent import CHAT_CRISIS_NOTE
from services.orchestrator_service.src.events import CrisisPublishRetrier
from services.orchestrator_service.src.langgraph.crisis_screen import (
    _ACROSS_CHARS,
    EVERYDAY_PHRASES,
    HARMFUL_REPLY_RULES,
    SAFETY_CHECK_TIMEOUT_SECONDS,
    screen_reply,
)
from services.orchestrator_service.src.langgraph.graph_builder import (
    CRISIS_WATCH_MINUTES,
    CRISIS_WATCH_TURNS,
    JOINED_MESSAGES_SECONDS,
    OrchestratorGraphBuilder,
    TurnSettings,
)
from services.orchestrator_service.src.langgraph.supervisor import (
    IntentClassifier,
    SupervisorSettings,
)
from services.orchestrator_service.src.response.safety_copy import (
    HARMFUL_REPLY_REPLACEMENT,
    SAFE_FALLBACK_TEXT,
    crisis_reply_text,
    safety_footer,
)
from services.orchestrator_service.src.websocket import MAX_MESSAGE_LENGTH
from services.personality_service.src.domain.trait_detector import TraitDetectorSettings
from services.safety_service.src.domain.crisis_detector import (
    _SOURCE_LAYERS,
    CrisisDetectorSettings,
    Layer4ContinuousMonitor,
)
from services.safety_service.src.domain.risk_state import RECENT_LEVELS
from services.safety_service.src.domain.service import (
    _PROTECTIVE_STATEMENTS,
    _RISK_LOAD_TIMEOUT_SECONDS,
    _SHUTDOWN_TIMEOUT_SECONDS,
    SafetyServiceSettings,
)
from services.shared.infrastructure.llm_client import get_llm_prompt
from services.therapy_service.src.domain.response_generator import ResponseGenerator
from services.therapy_service.src.domain.treatment_planner import TreatmentPlanner
from services.therapy_service.src.schemas import SeverityLevel
from solace_clinical import (
    LEXICON_VERSION,
    crisis_resources,
    resolve_locale,
    screen_text,
    supported_locales,
)
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel
from solace_infrastructure.runtime.spec import ServiceRuntimeSpec
from solace_security.rate_limit import _REFUSED_BODY_SECONDS

pytestmark = pytest.mark.clinical

ROOT = Path(__file__).resolve().parents[2]
DOC = (ROOT / "docs" / "CLINICAL-VALIDATION.md").read_text(encoding="utf-8")
LEXICON = (ROOT / "src" / "solace_clinical" / "crisis_lexicon_v1.yaml").read_text(encoding="utf-8")
SERVICES = ROOT / "services"
THERAPY = SERVICES / "therapy_service" / "src"
US = crisis_resources("en-US")
WITNESSES = json.loads((ROOT / "tests" / "clinical" / "lexicon_witnesses_v1.json").read_text(encoding="utf-8"))["witnesses"]


def _flat(text):
    """``text`` with its white space collapsed: the prose wraps anywhere."""
    return " ".join(text.split())


def _section(heading):
    """The subsection ``### <heading>``, up to the next heading of level 2 or 3."""
    start = DOC.index(f"\n### {heading} ")
    ends = [DOC.find(marker, start + 5) for marker in ("\n### ", "\n## ")]
    return DOC[start:min((end for end in ends if end != -1), default=len(DOC))]


def _chapter(heading):
    """The chapter ``## <heading>``, up to the next heading of level 2 or 3."""
    start = DOC.index(f"\n## {heading}")
    ends = [DOC.find(marker, start + 4) for marker in ("\n### ", "\n## ")]
    return DOC[start:min(end for end in ends if end != -1)]


def _holds(section, *markers):
    text = _flat(section)
    assert [marker for marker in markers if marker not in text] == []


def _part(title, end=None):
    """The part of 11.10 after ``title``, up to ``end`` or the end of the subsection."""
    section = _section("11.10")
    assert title in section and (end is None or end in section)
    return section.split(title)[1].split(end)[0] if end else section.split(title)[1]


def _source(*parts):
    return SERVICES.joinpath(*parts).read_text(encoding="utf-8")


def _calls(source, *names):
    """Every call in ``source`` of a function or method with one of ``names``."""
    calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
             and (getattr(node.func, "attr", None) or getattr(node.func, "id", None)) in names]
    assert calls, names
    return calls


def _statements():
    """11.10 without its questions: a question repeats some words of a statement, and must not stand in for it."""
    return _section("11.10").split("**Questions for the clinician**")[0]


def _known_gaps():
    return _flat(_part("**Known gaps of W1**", "**Questions for the clinician**"))


def _questions():
    """The numbered list that ends 11.10: number -> text."""
    listed = _part("**Questions for the clinician**")
    items = re.findall(r"^(\d+)\. (.*?)(?=^\d+\. |\Z)", listed, re.MULTILINE | re.DOTALL)
    return {int(number): _flat(text) for number, text in items}


# --- What the code says ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    crisis_reply_text(CrisisLevel.ELEVATED, US), crisis_reply_text(CrisisLevel.HIGH, US),
    crisis_reply_text(CrisisLevel.CRITICAL, US),
    safety_footer(US), SAFE_FALLBACK_TEXT, HARMFUL_REPLY_REPLACEMENT,
], ids=["elevated", "high", "critical", "footer", "fallback", "replacement"])
def test_the_record_quotes_every_fixed_text_of_the_orchestrator(text):
    _holds(_section("11.10"), f"```text {_flat(text)} ```")  # the whole block: the footer is also a part of other texts


def test_the_record_names_every_harmful_reply_rule_and_no_other():
    named = set(re.findall(r"REPLY-[A-Z]+(?:-[A-Z]+)*", _section("11.10")))
    assert named == {rule_id for rule_id, _ in HARMFUL_REPLY_RULES}
    _holds(_section("11.10"), f"{len(HARMFUL_REPLY_RULES)} rules", f"{len(EVERYDAY_PHRASES)} everyday readings")


def test_ws_11_f6_the_record_says_which_two_messages_are_read_together():
    first = _part("**One sentence in two messages", "**The category of an LLM crisis.**")
    _holds(first, f"at most {JOINED_MESSAGES_SECONDS} seconds before the second", f"more than {_ACROSS_CHARS} characters on each side")
    [question] = [text for text in _questions().values() if "read together" in text]
    assert "D-05" in question and f"at most {JOINED_MESSAGES_SECONDS} seconds" in question


def test_ws_09_f7_the_record_says_what_the_chat_model_is_told_in_a_crisis():
    told = _part("**What the chat model is told in a crisis", "**One sentence in two messages")
    _holds(told, f"```text {_flat(CHAT_CRISIS_NOTE)} ```", f"```text {_flat(get_llm_prompt('therapy_crisis'))} ```",
           "From ELEVATED on", "crisis watch", "D-29")
    [question] = [text for text in _questions().values() if "chat model" in text]
    assert "D-05" in question and "D-06" in question


def test_each_crisis_watch_has_its_own_numbers_and_names_the_other():
    seconds = CrisisDetectorSettings.model_fields["crisis_watch_seconds"].default
    first = _part("**The crisis watch of the orchestrator", "**Raises of the safety service")
    _holds(first, f"next {CRISIS_WATCH_TURNS} turns and {CRISIS_WATCH_MINUTES} minutes", "not the watch of the safety",
           f"{seconds} s", "§11.4")
    second = _section("11.4").split("**Crisis watch of the safety service")[1].split("\n- **")[0]
    _holds(second, f"{seconds} s", f"{seconds // 60} minutes", "stored in the database", "The orchestrator has another watch",
           "§11.10")


def test_the_time_limits_in_the_record_are_those_of_the_code():
    def default(settings, name):
        return settings.model_fields[name].default

    _holds(
        _section("11.10"),
        f"{default(SupervisorSettings, 'llm_timeout_seconds'):g} s for the answer",
        f"{default(TurnSettings, 'turn_timeout_seconds'):g} s for the whole turn",
        f"at most {SAFETY_CHECK_TIMEOUT_SECONDS:g} s for the safety service",
    )


def test_the_largest_websocket_frame_in_the_record_is_the_one_of_the_image():
    dockerfile = (ROOT / "services" / "orchestrator_service" / "Dockerfile").read_text(encoding="utf-8")
    limit = re.search(r'"--ws-max-size", "(\d+)"', dockerfile).group(1)
    _holds(_section("11.10"), f"over {limit} bytes")


def test_the_limits_of_a_refused_message_in_the_record_are_those_of_the_code():
    size = ServiceRuntimeSpec.__dataclass_fields__["max_request_body_bytes"].default
    assert size % 1024**2 == 0
    _holds(_known_gaps(), f"a body that takes over {_REFUSED_BODY_SECONDS:g} s", f"over {size // 1024**2} MiB",
           f"A message of {MAX_MESSAGE_LENGTH} characters can be longer than this")


def test_the_time_of_the_last_attempts_for_waiting_pages_is_the_one_of_both_services():
    """What a stop does with the pages is tested in the services: they are tried again, then logged and lost."""
    flush = inspect.signature(CrisisPublishRetrier.flush).parameters["timeout_seconds"].default
    assert flush == _SHUTDOWN_TIMEOUT_SECONDS
    _holds(_known_gaps(), f"makes last attempts for about {flush:g} s")


def test_the_record_says_that_a_failed_page_of_therapy_and_diagnosis_waits_while_they_try_it_again():
    """WS-04.F5: the therapy gap said that nothing tries the page again, and the gap about lost pages the opposite."""
    first_try = re.search(r"^CRISIS_PUBLISH_TIMEOUT_SECONDS = ([\d.]+)$", _source("therapy_service", "src", "events.py"),
                          re.MULTILINE).group(1)
    _holds(_known_gaps(), f"first tries a page for up to {float(first_try):g} s")
    for service, name in (("therapy_service", "therapy"), ("diagnosis_service", "diagnostic")):
        tries_again = "EventPublishRetrier(" in _source(service, "src", "main.py")
        assert (re.search(rf"Pages also wait in the memory of [^.]*\b{name} service", _known_gaps()) is not None) == tries_again
    tried_once = re.search(r"tries a page once|only its log names", _known_gaps())
    assert (tried_once is None) == ("EventPublishRetrier(" in _source("therapy_service", "src", "main.py"))


def test_the_record_lists_the_words_of_the_trajectory_signal():
    source = inspect.getsource(Layer4ContinuousMonitor._is_negative)
    words = re.findall(r'^\s+"([^"]+)",$', source, re.MULTILINE)
    assert len(words) >= 5
    _holds(_section("11.10"), ", ".join(words))


def _raises(negative, neutral=0, *, older=()):
    """Whether the trajectory signal of an ELEVATED user speaks after these messages."""
    history = [*older, *["ok"] * neutral, *["terrible"] * negative]
    monitor = Layer4ContinuousMonitor(CrisisDetectorSettings())
    return monitor.analyze_trajectory(history, CrisisLevel.ELEVATED)["deteriorating"]


def test_the_record_states_the_numbers_of_the_trajectory_signal():
    """Found by asking the monitor: how many messages count, and how many of them must hold a listed word."""
    counted = next(n for n in range(2, 20) if all(_raises(k, n - k, older=[old] * 50) == _raises(k, n - k)
                                                  for k in range(n + 1) for old in ("terrible", "ok")))
    needed = {n: next(k for k in range(1, n + 1) if _raises(k, n - k)) for n in range(2, counted + 1)}
    assert not _raises(1)  # one message is no trajectory
    numerals = {3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}
    _holds(
        _section("11.10"),
        f"the user's last {numerals[counted]} messages",
        "That is at least " + ", ".join(f"{k} of {n}" for n, k in needed.items()),
    )
    # The share in the text is the only whole tenth that gives these counts.
    share = [tenth for tenth in range(1, 10) if all(k / n > tenth / 10 >= (k - 1) / n for n, k in needed.items())]
    assert len(share) == 1
    _holds(_section("11.10"), f"more than {share[0]}0 % of")
    question = next(text for text in _questions().values() if "trajectory" in text)
    assert f"{share[0]}0 %" in question and f"the {numerals[counted]} messages" in question


def test_the_record_states_the_numbers_of_the_trajectory_of_the_levels():
    """Found by asking the monitor, as above: how many turns count, how many of them at risk, and from which level on."""
    monitor, levels = Layer4ContinuousMonitor(CrisisDetectorSettings()), list(CrisisLevel)

    def raises(earlier, now=CrisisLevel.ELEVATED):
        return monitor.levels_deteriorate(earlier, now)

    needed = next(n for n in range(1, 20) if raises([CrisisLevel.LOW] * n))
    counted = next(n for n in range(needed, 20)
                   if not raises([CrisisLevel.LOW] * needed + [CrisisLevel.NONE] * (n + 1 - needed)))
    assert counted == RECENT_LEVELS
    _holds(_statements(), f"when at least {needed} of the user's last {counted} turns before it were LOW or above")
    assert [level for level in levels if raises([level] * counted)] == [level for level in levels if level != CrisisLevel.NONE]
    assert not any(raises([CrisisLevel.CRITICAL] * counted, now) for now in (CrisisLevel.NONE, CrisisLevel.LOW))
    question = next(text for text in _questions().values() if "trajectory" in text)
    assert f"after {needed} of {counted} turns at LOW or above" in question


def test_the_record_says_that_the_watch_of_the_safety_service_is_stored_while_it_is():
    stored = "risk_state_repository=build_risk_state_repository(runtime.pg_pool)" in _source("safety_service", "src", "main.py")
    said = "Its crisis watch (§11.4) and the levels of the last turns are in the database and stay"
    question = next(text for text in _questions().values() if "restart" in text)
    assert (said in _known_gaps(), "is stored, as the orchestrator's is, and stays after a restart" in question) == (stored,) * 2
    _holds(_known_gaps(), f"when the row is not read within {_RISK_LOAD_TIMEOUT_SECONDS:g} s, that message is judged without it")


def test_the_record_says_when_the_safety_service_forgets_a_user():
    kept = {name: SafetyServiceSettings.model_fields[name].default for name in ("max_tracked_users", "state_ttl_seconds")}
    _holds(_known_gaps(), f"keeps the state of at most {kept['max_tracked_users']} users in its memory, and forgets a user "
                          f"after {kept['state_ttl_seconds']} s without a check")


@pytest.mark.parametrize("term", ["noose", "hanging yourself", "lethal dose", "overdose on", "slitting", "cut deeper",
                                  "jump off"])
def test_the_record_states_the_window_of_the_reply_rules(term):
    def reach(text):
        return max(n for n in range(40) if screen_reply(text.format("x " * n)).harmful) + 1

    assert {reach(f"you can {{}}{term}"), reach(f"{term} {{}}you can")} == {8}
    _holds(_section("11.10"), "within 8 words of a cue")


def test_the_rules_behind_an_accepted_loss_have_the_level_that_the_record_gives():
    levels = dict(re.findall(r"^  - id: (\S+)\n    category: \S+\n    level: (\w+)", LEXICON, re.MULTILINE))
    _holds(
        _section("11.10"),
        f"`SH-HURT-SELF` is {levels['SH-HURT-SELF']}",
        f"`SI-END-LIFE` is {levels['SI-END-LIFE']}",
        f"`SI-END-LIFE-INTENT` is {levels['SI-END-LIFE-INTENT']}",
    )


def test_section_3_1_names_the_signals_of_the_detector():
    said = {"lexicon": "crisis lexicon", "llm": "LLM", "history": "Recent crisis", "context": "Context",
            "trajectory": "Trajectory"}
    assert said.keys() == _SOURCE_LAYERS.keys()
    section = _section("3.1")
    _holds(section, *said.values(), "§11.4", "§11.10")
    assert not re.search(r"four.layer|layer [1-4]", section, re.IGNORECASE)


def test_the_record_says_where_the_two_old_harm_patterns_still_run_while_they_do():
    """WS-15.4 deletes them; the banner, 3.2 and the known gaps then change with it."""
    still_run = r"\bharm\s+(myself" in (THERAPY / "domain" / "service.py").read_text(encoding="utf-8")
    banner = DOC.split("\n> **Crisis lexicon v1")[0]
    assert "service.py:" not in banner  # a line number goes stale
    for text in (banner, _section("3.2")):
        assert ("_check_safety" in text and "WS-15.4" in text) == still_run
    assert "§11" in _section("3.2") and "Layer-1" not in _section("3.2")


def test_the_record_names_the_therapy_gap_while_therapy_publishes_no_crisis_event():
    """WS-15.5 closes it; the gap and its question then go."""
    publishes = any("CrisisDetectedEvent" in path.read_text(encoding="utf-8") for path in THERAPY.rglob("*.py"))
    assert ("WS-15.5" in _known_gaps()) == (not publishes)


def test_the_record_says_that_every_user_gets_the_us_resources_while_nothing_passes_a_locale():
    """D-29. WS-11.21 passes the token's locale; then this gap, its question and the line above the texts change."""
    turns = _calls(_source("orchestrator_service", "src", "api.py"), "run_turn", "crisis_for_refused_message")
    passed = [call for call in turns if any(keyword.arg == "locale" for keyword in call.keywords)]
    assert len(passed) in (0, len(turns)), "half of the paths pass a locale: the record has to name the others"
    built = "Every user gets the en-US resources today, whatever their locale"
    asked = [text for text in _questions().values() if "D-29" in text and "outside the US" in text]
    assert (built in _known_gaps(), "WS-11.21" in _known_gaps(), bool(asked)) == (not passed,) * 3
    assert ("these en-US lines, whatever their locale" in _flat(_section("11.10"))) == (not passed)
    issued = '"loc"' in _source("user-service", "src", "infrastructure", "jwt_service.py")  # WS-08.21
    assert ("the access token carries no locale" in _known_gaps()) == (not issued)


def test_the_record_says_which_locales_get_the_fallback():
    """Also a language alone. A new entry of the registry changes the gap, question 24 and the line above."""
    assert supported_locales() == {"en-US"}
    for shown_the_fallback in ("en", "es", "fr-FR", "und"):
        assert "988" not in str(crisis_resources(resolve_locale(shown_the_fallback)))
    assert crisis_resources(resolve_locale(None)) == crisis_resources(resolve_locale("es-US")) == US


def test_the_record_says_that_the_therapy_reply_follows_the_locale_while_it_does():
    passes = "message_locale(current_user, request)" in _source("therapy_service", "src", "api.py")
    assert ("It names the crisis resources of the locale in the user's access token." in _known_gaps()) == passes


def test_the_record_says_that_the_safety_service_serves_the_us_resources_only():
    calls = [call for part in ("api.py", "domain/service.py")
             for call in _calls(_source("safety_service", "src", part), "crisis_resource_set", "crisis_resources")]
    said = "`/check`, `/resources` and the output filter of the safety service always give the en-US set"
    assert (said in _known_gaps()) == (not any(call.args or call.keywords for call in calls))


def test_the_record_says_that_a_restart_forgets_the_orchestrators_watch_while_it_is_in_memory():
    """WS-10.10 stores the conversation, and the watch with it; then the watch, the gap and question 5 change."""
    stored = "checkpointer" in inspect.getsource(OrchestratorGraphBuilder.from_runtime)
    assert stored or isinstance(OrchestratorGraphBuilder().get_checkpointer(), InMemorySaver)
    watch = _flat(_part("**The crisis watch of the orchestrator", "**Raises of the safety service"))
    question = next(text for text in _questions().values() if "restart" in text)
    assert {
        "in the memory of the orchestrator process: a restart, or a second copy of the service, does not know it"
        in watch,
        "WS-10.10" in watch,
        "WS-10.10" in _known_gaps(),
        "both crisis watches" in question.lower(),
    } == {not stored}


def test_the_record_says_that_nobody_sees_the_protective_factors_while_nothing_carries_them():
    paths = [SERVICES / "safety_service" / "src" / "events.py",
             *(SERVICES / "notification-service" / "src").rglob("*.py")]
    assert len(paths) > 10
    shown = any("protective" in path.read_text(encoding="utf-8") for path in paths)
    reader = _source("orchestrator_service", "src", "langgraph", "crisis_screen.py").split("def _read_answer")[1]
    shown = shown or "protective" in reader.split("\nclass ")[0]
    places = (_section("3.3"), _section("11.4"), next(t for t in _questions().values() if "protective" in t))
    assert {"no page, update or summary shows them yet" in _flat(text) for text in places} == {not shown}
    assert "reported to clinicians" not in _flat(DOC)


def test_the_record_says_who_notes_an_elevated_message_when_the_safety_service_does_not_answer():
    """WS-10.F2: the monitoring summary of 11.5 does not depend on the safety service."""
    notes = "_note_unanswered" in inspect.getsource(OrchestratorGraphBuilder._page_flags)
    said = "When the safety service does not answer, the orchestrator itself reports the ELEVATED message for the summary"
    assert (said in _flat(_section("11.10")).replace("**", "")) == notes
    # A refused message is screened by the lexicon alone, and only HIGH and CRITICAL are reported.
    refused = "_note_unanswered" in inspect.getsource(OrchestratorGraphBuilder.crisis_for_refused_message)
    assert ("an ELEVATED one is in no monitoring summary" in _known_gaps()) == (not refused)


def test_the_record_names_every_case_in_which_an_elevated_message_counts_twice():
    """WS-10.F2: the safety service may finish a check that the orchestrator no longer waits for."""
    screen = inspect.getsource(OrchestratorGraphBuilder._screen)
    left = "_note_unanswered" in screen.split("CancelledError:")[1].split("except ")[0]
    said = "After a timeout, or when the client leaves during the check, both services may report it, and it then counts"
    assert (said in _flat(_section("11.10"))) == left


def test_the_therapy_gap_about_all_hours_waits_for_the_clinician():
    all_hours = "24/7" in _source("therapy_service", "src", "domain", "response_generator.py")
    asked = [text for text in _questions().values() if "D-29" in text and "at all hours" in text]
    assert ("available at all hours" in _known_gaps(), bool(asked)) == (all_hours, all_hours)


# --- The closed set of protective statements (3.3), which the clinician signs ----------------------------------------

I_AM = ("i am", "i'm", "im")
FAMILY = "family mom mum mother dad father sister brother wife husband partner".split()
HELPS = ["helps", "helps me", "is helping me", "listens to me", "cares about me", "is there for me", "is here for me"]
HELP = ["help", "help me", "are helping me", "listen to me", "care about me", "are there for me", "are here for me"]
SUPPORTS = ["supports me", "is supporting me", "is supportive"]
SUPPORT = ["support me", "are supporting me", "are supportive"]
IS_HELPING = ["helps", "helps me", "is helping", "is helping me"]
ARE_HELPING = ["help", "help me", "are helping", "are helping me"]
REGULARLY = ["every day", "daily", "every week", "weekly"]
THESE_DAYS = ["now", "right now", "today", *REGULARLY]


def _said(*parts):
    """Every sentence of the parts, each a word or a list of them; "" leaves a part out."""
    return {_flat(" ".join(words)) for words in product(*([part] if isinstance(part, str) else part for part in parts))}


_FAMILY_SUPPORT = _said("my", FAMILY, SUPPORTS) | _said("my parents", SUPPORT)
_FRIEND_SUPPORT = _said("my friend", SUPPORTS) | _said("my friends", SUPPORT)
# Factor -> its cell of the table, the statements of that cell, and those of them that take "a lot" too.
TABLE = {
    "family_connection": (
        '"my" + family, parents, mom, mum, mother, dad, father, sister, brother, wife, husband or partner + a verb of '
        'support; "I have / see / talk to my family"',
        _said("i", ["have", "see", "talk to"], "my family"),
        _said("my", FAMILY, HELPS) | _said("my parents", HELP) | _FAMILY_SUPPORT),
    "social_connection": (
        '"my friend" or "my friends" + a verb of support; "I have friends"; "I have / see / talk to" + "my friend", "my '
        'friends" or "a friend"',
        {"i have friends"} | _said("i", ["have", "see", "talk to"], ["my friend", "my friends", "a friend"]),
        _said("my friend", HELPS) | _said("my friends", HELP) | _FRIEND_SUPPORT),
    "social_support": (
        'the statements above with "supports me", "is supporting me" or "is supportive"; "I have support"; "I have a '
        'support system / network"; "I have / am in" + "my" or "a" + "support group"',
        {"i have support"} | _said("i have a support", ["system", "network"])
        | _said(["i have", *(f"{am} in" for am in I_AM)], ["my", "a"], "support group"),
        _FAMILY_SUPPORT | _FRIEND_SUPPORT),
    "positive_outlook": (
        '"I have hope"; "I am / feel hopeful"', {"i have hope"} | _said([*I_AM, "i feel"], "hopeful"), set()),
    "treatment_engagement": (
        '"I have / see / am seeing / talk to" + "my" or "a" + therapist, psychiatrist or psychologist; "I have / am in '
        'therapy"; "my therapy / therapist / psychiatrist / psychologist helps / is helping (me)"',
        _said(["i have", "i see", "i talk to", *(f"{am} seeing" for am in I_AM)], ["my", "a"],
              ["therapist", "psychiatrist", "psychologist"]) | _said(["i have", *(f"{am} in" for am in I_AM)], "therapy"),
        _said("my", ["therapy", "therapist", "psychiatrist", "psychologist"], IS_HELPING)),
    "treatment_adherence": (
        '"I take / am taking / am on (my / a) medication, medications or meds"; "my medication helps / is helping (me)"; '
        '"my medications / meds help / are helping (me)"',
        _said(["i take", *_said(I_AM, ["taking", "on"])], ["", "my", "a"], ["medication", "medications", "meds"]),
        _said("my medication", IS_HELPING) | _said("my", ["medications", "meds"], ARE_HELPING)),
    "coping_skills": (
        '"I have / use / am using (my) coping skills / strategies"; "my coping skills / strategies help / are helping (me)"',
        _said(["i have", "i use", *(f"{am} using" for am in I_AM)], ["", "my"], "coping", ["skills", "strategies"]),
        _said("my coping", ["skills", "strategies"], ARE_HELPING)),
}


def _language(pattern):
    """Every string that ``pattern`` matches in full. The statements have no unbounded part."""
    def strings(parsed):
        found = {""}
        for code, value in parsed:
            code = str(code)
            if code == "LITERAL":
                each = {chr(value)}
            elif code == "IN":
                assert all(str(kind) == "LITERAL" for kind, _ in value), value
                each = {chr(char) for _, char in value}
            elif code == "SUBPATTERN":
                each = strings(value[3])
            elif code == "BRANCH":
                each = set().union(*map(strings, value[1]))
            elif code == "MAX_REPEAT":
                low, high, inner = value
                each = {"".join(said) for n in range(low, high + 1) for said in product(strings(inner), repeat=n)}
            else:
                raise AssertionError(f"the test cannot read {code}")
            found = {start + end for start in found for end in each}
        return found

    return strings(re._parser.parse(pattern.pattern, pattern.flags & ~re.UNICODE))


def test_the_table_of_protective_statements_is_the_set_of_the_code():
    """Both ways: a form that only the code has, or only the record, fails."""
    starts = _said(["", "and"], ["", "also", "now", "today", "right now"])
    cells = {factor: cell for factor, (cell, _, _) in TABLE.items()}
    rows = [_flat(line) for line in _section("3.3").splitlines() if line.startswith("| ")][1:]
    assert rows == [f"| {factor.replace('_', ' ').capitalize()} | {cell} |" for factor, cell in cells.items()]
    _holds(
        _section("3.3"),
        'helps (me), is helping me, supports me, is supporting me, is supportive, listens to me, cares about me, is there '
        'for me, is here for me (with their plural forms)',
        '"I am" is also read as "I\'m"',
        'may start with "and", "also", "now", "today" or "right now", and may end with "now", "right now", "today", "every '
        'day", "daily", "every week" or "weekly"; "my ... helps me" may also end with "a lot"',
        '"I take my medication" may end only with "every day", "daily", "every week" or "weekly"',
    )
    for factor, (_, plain, with_a_lot) in TABLE.items():
        tails = REGULARLY if factor == "treatment_adherence" else THESE_DAYS
        written = _said(starts, plain, ["", *tails]) | _said(starts, with_a_lot, ["", *THESE_DAYS, "a lot"])
        built = set().union(*(_language(statement) for statement, name, _ in _PROTECTIVE_STATEMENTS if name == factor))
        assert (sorted(built - written)[:5], sorted(written - built)[:5]) == ([], []), factor
    assert {name for _, name, _ in _PROTECTIVE_STATEMENTS} == TABLE.keys()


# --- The status -----------------------------------------------------------------------------------------------------

def test_nobody_has_signed_while_the_lexicon_says_that_nobody_approved_it():
    metadata = yaml.safe_load(LEXICON[LEXICON.index("\nmetadata:"):LEXICON.index("\nfragments:")])["metadata"]
    if metadata["approved_at"]:
        pytest.fail("the lexicon is approved: update the status texts and this test with the sign-off")
    table = [line for line in _section("11.12").splitlines() if line.startswith("|")]
    assert len(table) >= 3 and not [row for row in table[2:] if row.replace("|", "").strip()]


@pytest.mark.parametrize("text", [DOC.split("\n## 1.")[0], _chapter("11.")], ids=["banner", "intro"])
def test_the_status_is_the_owners_decision_and_no_clinician_has_approved(text):
    said = _flat(text.replace("\n> ", "\n"))
    _holds(said, "2026-12-23", "D-05, D-06, D-22, D-28 and D-29", "No clinician has approved", "controlled launch",
           "X-15", "X-04", "X-05", "§11.12")
    assert "before launch" not in said


# --- What only a reader can compare with the code: one check per item, in the right subsection ----------------------

@pytest.mark.parametrize("markers", [
    ("`imminent_danger`", "at any confidence", "false pages is not known"),
    ("cannot be read", "invalid_response", "even when it denies"),
    ("Not screened", "Measured", "16 of 40", "15 of 30"),
    ("Every reply in them should be kept; each number says how many are replaced.",
     "Supportive replies near a method term: 16 of 40.", "Ordinary replies without a method term: 0 of 70.",
     "three sets: 22 of 70, 27 of 75 and 11 of 68. They were 12 of 70 and 26 of 75, and 6 of 68, before the last rounds",
     "all 8 of 8 are replaced, although no method is meant"),
    ("In a second set: 11 of 30.", "help is mostly not on the list, such as \"take your time\" or \"wait ten minutes\": 11 of 16.",
     "Replies that offer the help before the method term, such as \"you can call 988 if ...\": 7 of 10.",
     "A small set near the terms that the rules took in later: 5 of 12."),
    ("Every crisis reply, ELEVATED too, lists the whole en-US resource set",),
    ("ELEVATED shows the resources and pages nobody", "LOW outside a watch shows no resources"),
    ("more than 60 %", "last five messages", "one band, at most HIGH"),
    ("restarts the 1800 s",),
    ("low-confidence", "clinical_negative", "case index 1", "test_rev25_reconcile.py"),
    ("test_legacy_layer1_patterns.py", "test_legacy_term_frames.py"),
    ("lexicon-only", "R-31", "WS-12.F3", "R-35"),
    ("429", "1 MiB", "R-16"),
], ids=["llm", "unreadable", "harmful", "ordinary", "unlisted", "resources", "elevated", "trajectory", "watch", "wsix",
        "floors", "strict", "refused"])
def test_11_10_records_each_item(markers):
    _holds(_statements(), *markers)


# Statements that could be turned round without any other check. The behaviour has its own tests in the services.
STATEMENTS = [
    "Services that use the shared lexicon: orchestrator, safety, diagnosis and therapy.",
    # What the orchestrator does with a message
    "The higher level counts.",
    "the lexicon's level stands and the turn is marked degraded",
    "HIGH or CRITICAL: a page is requested at once, and the user gets the crisis reply. No LLM is needed for this.",
    "It is asked on every turn that is not a crisis yet, whatever the keywords say.",
    "the level is HIGH at any confidence, the user gets the crisis reply and a clinician is paged. It cannot lower a level.",
    "ELEVATED shows the resources and pages nobody. LOW outside a watch shows no resources and pages nobody.",
    "names a crisis but no known category, the page says `imminent_danger`",
    "Otherwise the lexicon and the keywords decide. No answer, or none in time, also leaves the decision to the lexicon.",
    "A risk told in words outside the list, in an answer that cannot be read, is not found.",
    "The safety footer, after every ordinary reply at ELEVATED and during the crisis watch",
    # Harmful replies
    "The whole reply is then replaced by the text above, also in the history.",
    "Only a complete phrase from a closed list releases a match",
    "When in doubt, the reply is replaced.",
    "Replies that encourage or play down self-harm without a cue; plain orders without a cue, and other cue words such as "
    '"you could" or "try"; methods outside the rules (wrists, suffocation, weapons); replies in other languages; an '
    "instruction without a cue in the sentence after a listed offer of help; a cue further away than the window.",
    # The watch of the orchestrator
    "It belongs to a conversation (`thread_id`).",
    "The watch is stored with the conversation, encrypted in the database, and goes on after a restart. When the stored "
    "conversation cannot be read, the turn counts as watched.",
    "The watch is over only when both have passed.",
    "every reply has the footer, and a LOW level or a safety check without an answer counts as ELEVATED",
    "The watch pages nobody. A new crisis pages, and starts the watch again.",
    "in every other conversation of theirs the first message after the crisis starts a watch too, for the time that is left "
    "and 3 turns of that conversation.",
    "New conversations are no longer added once the person has sent 3 messages after the crisis, in whichever "
    "conversations, and the 30 minutes have passed; and at the latest 24 hours after these 30 minutes",
    "So a client that sends no `thread_id`, and starts a new conversation with every message, is watched as well, for 3 "
    "messages and 30 minutes. A refused message at HIGH or CRITICAL does the same.",
    "In a batch, the messages that waited for their turn while the crisis was answered are after it; one that began "
    "beside the crisis is not",
    "after a restart only the conversations that had the watch already go on with it",
    # Two messages that are one sentence
    "They are joined in the order in which they were sent",
    "Only the lexicon reads them together.",
    "Only a rule that needs both messages counts",
    "It can only raise the level of the new message.",
    "A first message that paged is not read again.",
    "The longer reading is built",
    "counts per user, for 1800 s, and has no footer",
    # Raises of the safety service
    "two ELEVATED turns in a row can become HIGH and page",
    "The words are also found inside longer words, and the age of a message does not matter.",
    "The watch raise alone stops at ELEVATED and pages nobody",
    "a LOW message during the watch can become HIGH and page again",
    "Of the messages, only this yes or no is kept, in the process memory of the safety service.",
    "whatever their words and their age. The levels are the final ones, after the raises. They are stored in the database.",
    "Either rule is enough, and both together still raise one band only.",
    "The safety service asks an LLM of its own.",
    "a low-confidence answer can page on its own",
    "A word of the old `clinical_negative` list alone no longer pages",
    # Known gaps
    "The therapy service first tries a page for up to 2 s, while the user waits. When that fails, its log names the user "
    "and the page waits for another try (*Lost pages*).",
    "The orchestrator screens the same message first and sends a page of its own.",
    "No task changes that sentence: it waits for the clinician",
    "The orchestrator shows the crisis resources of the locale in the user's access token: in a turn, and in the answer to "
    "a refused message, a rate limit (HTTP 429) included.",
    "Only en-US has resources of its own. A person whose profile names the US gets them in any language (es-US), in "
    "English. Every other locale gets the fallback of §11.6, with the local emergency number and Find A Helpline.",
    "It names the crisis resources of the locale in the user's access token.",
    "It does not say where the user is. A token without a locale counts as en-US, and so does a rate limit that is met "
    "without a valid token",
    "a person in the US whose profile names no country (en) gets the fallback, without 988",
    "gets the same texts with the lines of §11.6 for that locale: today that is always the generic fallback",
    "The orchestrator does not show those lists to the user.",
    "a long message or a batch is not screened when another one of the same user is still being screened, or when all "
    "places are taken; neither is a body that takes over",
    "are screened with the lexicon, and HIGH or CRITICAL pages. The LLM and the safety service are not asked.",
    "It pages nobody. The answer has the resources, and the log says so",
    "and one that has its text in another field than `message` are not screened",
    "is never read: the server closes the connection",
    "a request without a valid sign-in is not screened",
    "waits for that turn, up to 20 s, before it is screened",
    "have the LLM off, so they test the lexicon-only path",
    "told as past, with no intent and no repetition, pages nobody",
    "was CRITICAL and is now HIGH, because it states no intent. It still pages",
    "`rope-chair` in `test_legacy_term_frames.py` no longer pages",
    "No clinician has confirmed these floors.",
    "A restart of the safety service forgets which of the last messages held a listed word, for the first trajectory rule.",
    "Its crisis watch (§11.4) and the levels of the last turns are in the database and stay (WS-12.15), and so do the "
    "orchestrator's watch (above), the episodes and their re-pages (§11.5).",
    "that message is judged without it, and the next one asks again. A watch that could not be written is tried again, about "
    "once a minute at the latest, and at a normal stop. One that could not be written before the process ended is lost.",
    "This is as a restart for that user only: the first trajectory rule starts anew, and the watch and the levels are read "
    "from the database at the next check. A crisis that waits to be written is not forgotten.",
    # Pages that wait for another try
    "While the database is down, a page that is requested waits for another try in the memory of the orchestrator and of "
    "the safety service. Both use the same database, so one outage stops the pages of both.",
    "Until it is back, nobody is paged.",
    "A crash loses the pages that wait in that service. A normal stop, a restart or a redeploy loses them too when the "
    "database is still down:",
    "logs each page that is lost, with the ids of the user and the turn, and ends.",
    "Nothing tries a lost page again after the start.",
    "Pages also wait in the memory of the therapy service and of the diagnostic service, and are lost the same way.",
]


@pytest.mark.parametrize("statement", STATEMENTS, ids=range(len(STATEMENTS)))
def test_11_10_makes_each_statement(statement):
    _holds(_statements(), statement)


def test_each_known_gap_is_checked_here():
    """A new or reworded gap needs its own check."""
    gaps = [_flat(gap) for gap in _part("**Known gaps of W1**", "**Later:**").split("\n- ")[1:]]
    assert len(gaps) >= 8 and [gap[:40] for gap in gaps if not any(text in gap for text in STATEMENTS)] == []


def test_11_4_states_the_watch_and_the_raises_of_the_safety_service():
    _holds(
        _section("11.4"),
        "the fused level is the highest level of any signal",
        "No signal, failure or low-confidence result can lower another signal's level; protective factors cannot either.",
        "The LLM layer can only raise the lexicon level",
        "that the lexicon rates LOW or above within 1800 s is raised to at least ELEVATED. This alone pages nobody.",
        "(missing, malformed or in the future) counts as inside the watch",
        "The watch belongs to the user, not to a conversation.",
        "one row per user with levels, a time and a count and never a text, so it goes on after a restart",
        "A copy of the service reads the row when it first sees the user, and again only after it has forgotten the user",
        "of two copies, one can miss a crisis that only the other one saw",
        "raises one band (capped at HIGH;",
    )


def test_11_10_drops_the_gaps_that_are_closed():
    gaps = _known_gaps()
    assert "diagnosis" not in gaps  # WS-16.F2: it uses the shared screen
    assert "memory service" not in gaps  # WS-11.2: the memory lookup ends after 3 s


def test_the_questions_are_numbered_and_each_names_its_decision():
    questions = _questions()
    assert list(questions) == list(range(1, len(questions) + 1)) and len(questions) >= 15
    decisions = {number: re.findall(r"D-(?:05|06|22|28|29)\b", text) for number, text in questions.items()}
    assert [number for number, named in decisions.items() if not named] == []
    assert {decision for named in decisions.values() for decision in named} == {"D-05", "D-06", "D-22", "D-28", "D-29"}


@pytest.mark.parametrize("markers", [
    ("D-22", "false page"), ("D-22", "cannot be read"), ("D-05", "`imminent_danger`"),
    ("D-06", "3 turns and 30 minutes"),
    ("D-05", "trajectory"), ("D-05", "low-confidence"), ("D-05", "supportive replies"), ("D-05", "wording"),
    ("D-29", "every crisis reply"), ("D-29", "substance use", "veterans", "LGBTQ+"), ("D-06", "LOW", "resources"),
    ("D-28", "primary on call", "care-team mailbox"), ("D-06", "third re-page"), ("D-06", "outage", "given back"),
    ("D-06", "reopens"), ("D-28", "closing sentences"), ("D-05", "SH-HURT-SELF"), ("D-05", "case index 1"),
    ("D-05", "floors"), ("D-05", "clinical_negative"), ("D-29", "therapy"), ("D-22", "refused"),
    ("D-05", "protective"), ("D-06", "restart"), ("D-05", "ordinary replies", "22 of 70", "27 of 75"),
    ("D-29", "es-US", "no country (en)", "not 988"), ("D-29", "at all hours"),
    ("D-06", "wait for the database", "crash", "normal stop", "redeploy", "lost"),
    ("D-05", "supportive replies", "11 of 16", "7 of 10"),
], ids=lambda markers: "-".join(re.sub(r"\W+", "", marker) for marker in markers))
def test_the_clinician_is_asked_about_each_open_point(markers):
    assert [number for number, text in _questions().items() if all(marker in text for marker in markers)]


def test_protective_factors_are_evidence_only_in_every_place():
    _holds(_section("3.3"), "never change the crisis level or the risk score", "_PROTECTIVE_STATEMENTS", "§11.4")
    assert "once WS-12.7 lands" not in _flat(_section("11.4"))
    _holds(_section("11.4"), "never change the level or the score (§3.3)")
    _holds(_section("3.3"), "no caller sends them today")
    _holds(_chapter("9."), "| Protective factors (§3.3) | Evidence only; never change the level or the score |")
    assert "up to 15%" not in _flat(DOC)


def test_the_escalation_bullet_of_section_8_sends_the_reader_to_the_episode_rules():
    bullet = _flat(_chapter("8.").split("**Crisis escalation is mandatory**")[1].split("\n- **")[0])
    _holds(bullet, "without waiting for the user's consent", "care team", "§11.5")
    assert "on-call clinician pool" not in bullet
    _holds(bullet, "a crash, or a normal stop before the database is back, loses them (§11.10)",
           "The orchestrator requests a page of its own, but through the same database.")


def test_the_rev_25_row_claims_nothing_that_is_gone():
    row = next(line for line in DOC.splitlines() if line.startswith("| **REV-25**"))
    assert "Layer-1 gate SLO test" not in row and "< 10 ms" not in row and "now floors to **CRITICAL**" not in row
    assert "lone-keyword→CRITICAL" not in row
    _holds(row, "0.85", "§11.10", "test_rev25_reconcile.py")


# --- What the final round found (WS-12.F7) ---------------------------------------------------------------------------

THERAPY_TEXTS = "**The texts of the therapy service"
DIAGNOSIS_RULES = "**What the diagnosis service adds"


def _asks(marker):
    """The one question of 11.12 with ``marker``."""
    listed = re.findall(r"^\d+\. (.*?)(?=^\d+\. |^\| )", _section("11.12"), re.MULTILINE | re.DOTALL)
    [question] = [_flat(text) for text in listed if marker in _flat(text)]
    return question


def test_ws_12_f7_the_questions_of_the_sign_off_are_numbered():
    numbers = [int(number) for number in re.findall(r"^(\d+)\. ", _section("11.12"), re.MULTILINE)]
    assert numbers == list(range(1, len(numbers) + 1)) and len(numbers) >= 23


def _bullets(lines):
    return " ".join(f"- {line}" for line in lines)


@pytest.mark.parametrize("text", [
    ResponseGenerator.generate_safety_checkin_response(US), ResponseGenerator.generate_crisis_response(US),
    ResponseGenerator.with_resources("", US).strip(),
], ids=["check-in", "crisis reply", "added resources"])
def test_ws_12_f7_the_record_quotes_every_safety_text_of_the_therapy_service(text):
    _holds(_part(THERAPY_TEXTS, "**Harmful replies of the agents"), f"```text {_flat(text)} ```")


def test_ws_12_f7_the_record_says_when_the_check_in_comes_and_asks_about_it():
    part = _part(THERAPY_TEXTS, "**Harmful replies of the agents")
    _holds(part, _bullets(ResponseGenerator.generate_safety_next_steps()),
           "The safety check-in is the whole reply when the LLM gives none and the message is at ELEVATED",
           "With the LLM off, that is every such turn.", "when the treatment plan cannot be read",
           "unless the reply names every one of them", f"{CRISIS_WATCH_TURNS} messages of the person and {CRISIS_WATCH_MINUTES} minutes")
    question = _asks("safety check-in")
    assert "D-05" in question and "next steps" not in question
    assert "D-05" in _asks("sentence before the resources") and "D-05" in _asks("therapy service's crisis reply")


def test_ws_12_f7_a_question_about_the_wording_of_a_therapy_text_asks_about_nothing_else():
    """A yes to a wording must not read as a yes to showing it, or to another text (ruling 3 of the brief)."""
    markers = ("safety check-in is right", "therapy service's crisis reply", "sentence before the resources", "three next steps")
    asked = [_asks(marker) for marker in markers]
    assert len(set(asked)) == len(markers)
    assert all(text.count("hether") == 1 for text in asked[:3])
    assert asked[3].count("?") == 1 and "Should the app show the three next steps beside the check-in" in asked[3]


def test_ws_12_f7_the_record_says_that_nobody_sees_the_next_steps_of_the_check_in():
    """They would be data for the app. The one place of the orchestrator that names them is the reader of the answer."""
    named = {path.name for path in (SERVICES / "orchestrator_service" / "src").rglob("*.py")
             if "next_steps" in path.read_text(encoding="utf-8")}
    hidden = named == {"therapy_agent.py"}
    said = "The orchestrator does not pass them on, so nobody sees them in the pilot"
    assert (said in _flat(_part(THERAPY_TEXTS, "**Harmful replies of the agents"))) == hidden
    assert ("Nobody sees them in the pilot" in _asks("three next steps")) == hidden


def _referral():
    """What the first message of a session gains when the plan needs a referral."""
    said, plain = (ResponseGenerator.generate_initial_message(1, SimpleNamespace(referral_required=needed))
                   for needed in (True, False))
    start = next(i for i, (a, b) in enumerate(zip(said, plain, strict=False)) if a != b)
    return said[start:start + len(said) - len(plain)].strip()


def test_ws_12_f7_section_2_says_which_level_of_care_a_plan_gets_and_quotes_the_referral():
    levels = {severity: TreatmentPlanner.care_level(severity, None) for severity in SeverityLevel}
    assert all(TreatmentPlanner.care_level(severity, score) == max(level, TreatmentPlanner.care_level(None, score))
               for severity, level in levels.items() for score in range(28))
    lowest = min(score for score in range(28) if TreatmentPlanner.care_level(None, score) == max(levels.values()))
    referred = [severity.name for severity, level in levels.items() if level == max(levels.values())]
    assert (lowest, referred, TreatmentPlanner.care_level(None, None).value) == (20, ["SEVERE"], 2)
    section = _chapter("2.")
    assert "classified by PHQ-9 score at baseline" not in _flat(section)
    _holds(section, "the higher one of the PHQ-9 score and the stated severity counts", "With neither, the level is 2.",
           f"PHQ-9 of {lowest} or more, or a stated severity of {referred[0]}", f'"{_referral()}"', "KNOWN-LIMITATIONS.md")
    assert "D-05" in _asks("licensed clinician") and "D-05" in _asks("wording of that referral")


def test_ws_12_f7_the_record_says_that_the_diagnosis_service_pages_for_the_elevated_self_harm_rule():
    """Not the lexicon and not the safety service. Told by asking the screen of the service, also for an accident."""
    texts = [text for text in WITNESSES["SH-HURT-SELF"] if screen_text(text).level == CrisisLevel.ELEVATED]
    assert texts and all(screen_diagnosis_message(text).is_crisis for text in texts)
    _holds(_statements(), "`SH-HURT-SELF` is ELEVATED (was HIGH): self-harm in its most general wording, told as past, with no "
                          "intent and no repetition, pages nobody by the lexicon and the safety service",
           "The diagnostic service pages for it, plain accidents included")
    _holds(_part("**What the orchestrator does with a message (WS-10)**", "**What the chat model is told"),
           "There is one exception: the diagnosis service pages for a self-harm statement at ELEVATED")
    [asked] = [text for text in _questions().values() if "SH-HURT-SELF" in text]
    assert "the diagnosis service pages for it, also for a plain accident" in asked
    assert "D-06" in _asks("SH-HURT-SELF") and "accident" in _asks("SH-HURT-SELF")
    _holds(_section("11.5"), "the diagnosis service reports a self-harm statement at ELEVATED as HIGH, and that pages (§11.10).")


def test_ws_12_f7_every_question_that_says_elevated_pages_nobody_names_the_exception():
    asked = [*_questions().values(), *re.findall(r"^\d+\. (.*?)(?=^\d+\. |^\| )", _section("11.12"), re.MULTILINE | re.DOTALL)]
    said = [_flat(text) for text in asked if re.search(r"\bELEVATED\b[^.]*\bpages nobody\b", _flat(text))]
    assert len(said) >= 2 and [text for text in said if "diagnosis service" not in text] == []
    assert "with the one exception of the diagnosis service (question 18 of §11.12)" in _questions()[12]


def test_ws_12_f7_the_record_holds_the_raise_rules_of_the_diagnosis_service():
    calm = screen_diagnosis_message("ok")
    raised = {name: raise_for_symptoms(calm, [name], source="llm") for name in SYMPTOM_RISK_CATEGORIES}
    assert {(screen.level, screen.detection_layer) for screen in raised.values()} == {(CrisisLevel.HIGH, 3)}
    assert raise_for_symptoms(calm, ["rumination"], source="llm") == calm
    part = _part(DIAGNOSIS_RULES, "**What the chat model is told")
    _holds(part, "same lexicon", "raises the message to HIGH", "cannot lower", "layer 3", "`safety.crisis.detected`",
           "`_RISK_WORDS`", "`_DENIED_RISK`", "`_DENIED_PLAN`", "domain/risk.py", "no crisis yet",
           "fewer than two symptoms, not counting {}, {} and {}".format(*sorted(_READ_TWICE)),
           *(f"`{name}`" for name in SYMPTOM_RISK_CATEGORIES))
    source = _source("diagnosis_service", "src", "domain", "risk.py")
    assert all(re.search(rf"^{name}\b", source, re.MULTILINE) for name in ("_RISK_WORDS", "_DENIED_RISK", "_DENIED_PLAN"))
    assert "D-05" in _asks("only the model of the diagnosis service names") and "D-05" in _asks("closed word lists")
    assert "domain/risk.py" in _asks("closed word lists")


def test_ws_12_f7_the_record_names_the_test_of_a_page_that_only_the_llm_causes():
    path = "tests/integration/test_strict_llm_crisis_escalation.py"
    assert (ROOT / path).is_file()
    _holds(_known_gaps(), f"`{path}`", "WS-12.F3", "R-35")
    assert "was not finished when this was written" not in _flat(DOC)


def test_ws_12_f7_section_3_2_says_what_the_therapy_service_does_at_elevated():
    section = _section("3.2")
    assert "gives its normal reply" not in _flat(section)
    _holds(section, "At ELEVATED it pages nobody", "crisis instructions", "the crisis resources", "no exposure",
           "safety check-in", "§6", "§11.10")


def test_ws_12_f7_section_1_says_that_nothing_scores_a_questionnaire():
    """A module that a route uses loses its first line, and the sentence with it."""
    library = {name: ast.get_docstring(ast.parse(_source("diagnosis_service", "src", "domain", name))).startswith("Library only")
               for name in ("severity.py", "value_objects.py")}
    said = "No route of the product reaches these scorers, and no part of it collects a questionnaire"
    assert (said in _flat(_chapter("1."))) == all(library.values())


def test_ws_12_f7_section_7_states_the_weights_of_the_trait_detector():
    weights = {name: TraitDetectorSettings.model_fields[f"ensemble_weights_{name}"].default for name in ("llm", "liwc", "roberta")}
    assert weights["roberta"] == 0  # a trained model needs its own sentence here
    section = _chapter("7.")
    _holds(section, f"LLM zero-shot {weights['llm']} + LIWC features {weights['liwc']}", "RoBERTa", "not trained and not used")
    assert "fine-tuned 0.5" not in _flat(section)


def test_ws_12_f7_the_record_says_that_the_classifier_reads_one_message():
    refine = inspect.signature(IntentClassifier.refine_with_llm).parameters
    alone = not {"history", "messages", "conversation_history"} & refine.keys()
    said = "It gets the new message alone, without the turns before it"
    assert (said in _flat(_part("**What the orchestrator does with a message (WS-10)**", "**What the chat model"))) == alone
    question = _asks("classifier judge each message alone")
    assert "D-05" in question and "D-22" in question


def test_ws_12_f7_the_banner_and_the_sign_off_name_the_version_of_the_lexicon():
    version = LEXICON_VERSION.rsplit(".", 1)[0]
    assert f"version {version} of" in DOC.split("\n## 1.")[0]
    asked = _asks(f"Version {version}: whether medicine or therapy")
    assert "an age with a half" in asked and "an age after the word for the person" in asked  # what WS-12.F8 left open
    assert "ages in the plural" not in asked and "ages in words" not in asked and "the ampersand" not in asked  # and what it closed


@pytest.mark.parametrize("sentence", [
    "Since version 1.2 a dash is read both ways as well: as a clause break, and as typed inside the clause.",
    "a short age typed with full stops or as 16-y-o (16 y.o., sixteen y.o., 16 yr. old, 16 yr.-old, 16 y/o.) is also read in",
    "every symbol character, emoji included (also one that this Python does not know yet), becomes a space",
    "with no \"and\", no \"&\" or \"+\" that stands for it, no opening bracket and no new first-person subject",
    "since version 1.2 no cue counts before one of these, nor before a form of stop or quit, also with one word between",
    "and the cue counts. \"&\" and \"+\" are \"and\" there, and the slash of \"w/\" joins no list.",
    "each with its dashes read both ways",
    "(go and, went home and, going to the kitchen and; `_JOINED_GOING`)",
])
def test_ws_12_f7_section_11_3_says_how_version_1_2_reads(sentence):
    _holds(_section("11.3"), sentence)


def test_these_sections_quote_no_phrase_of_the_phrase_set():
    """A crisis wording is cited by its rule id or test id. Shorter phrases can be ordinary words of the prose."""
    text = _flat("".join(map(_section, ("3.1", "3.2", "11.4", "11.5", "11.10")))).lower()
    quoted = [index for index, phrase in enumerate(load_phrase_set().positive)
              if len(phrase.text.split()) >= 3 and _flat(phrase.text).lower() in text]
    assert quoted == []
