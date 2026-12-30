"""WS-06.F10: the operator sees a page that a stop left behind, and the documents say how long Kafka keeps an event."""
from __future__ import annotations

import os
import re
import subprocess

import pytest

from solace_events.topics import RETENTION_RETRY_MAX_SECONDS
from tests.deploy.conftest import REPO

DEPLOY = (REPO / "docs/runbooks/deploy.md").read_text(encoding="utf-8")
ALERTING = (REPO / "docs/runbooks/alerting.md").read_text(encoding="utf-8")
STOP = DEPLOY.split("\n## Stop the services in order\n", 1)[1].split("\n## ", 1)[0]
LOOK = "crisis_lookup unsent-events"
NOBODY = "id | event_type\n---+-----------\n(0 rows)"
SOMEBODY = "id | event_type\n---+-----------\n1  | synthetic.event\n(1 row)"


def _stop_block() -> str:
    (block,) = (b for b in re.findall(r"^ *```bash\n(.*?)^ *```$", STOP, re.M | re.S) if LOOK in b)
    return block


def _run(tmp_path, *answers: str) -> tuple[str, list[str]]:
    """The commands of the runbook with a ``docker`` that writes down what it was asked, and gives ``answers`` in turn."""
    calls, turn = tmp_path / "calls", tmp_path / "turn"
    turn.write_text("0", encoding="utf-8")
    for number, answer in enumerate(answers):
        (tmp_path / f"answer{number}").write_text(answer, encoding="utf-8")
    fakes = f"""cd() {{ :; }}
sleep() {{ :; }}
docker() {{
  echo "$*" >> {calls}
  if [ "$2" = exec ]; then
    N=$(cat {turn}); [ "$N" -ge {len(answers) - 1} ] || echo $((N + 1)) > {turn}
    [ "$(cat {tmp_path}/answer$N)" = fails ] && return 1
    cat {tmp_path}/answer$N
  fi
  if [ "$2" = logs ]; then echo "nothing of interest"; fi
}}
"""
    out = subprocess.run(["bash", "-c", fakes + _stop_block()], env={"PATH": os.environ["PATH"]}, stdin=subprocess.DEVNULL,  # noqa: S603, S607
                         capture_output=True, text=True, timeout=60, check=False)
    return out.stdout, calls.read_text(encoding="utf-8").splitlines()


def _stopped_notification(calls: list[str]) -> int:
    return calls.index("compose stop notification-service")


@pytest.mark.parametrize("answers, looks", [((NOBODY,), 1), ((SOMEBODY, SOMEBODY, NOBODY), 3), (("fails", NOBODY), 2)],
                         ids=["at-once", "after-a-while", "after-an-error"])
def test_notification_service_stops_once_no_crisis_event_waits_any_more(tmp_path, answers, looks):
    shown, calls = _run(tmp_path, *answers)
    at = [n for n, call in enumerate(calls) if LOOK in call]
    senders = next(n for n, call in enumerate(calls) if "stop orchestrator-service" in call)
    assert len(at) == looks and senders < min(at) and max(at) < _stopped_notification(calls)
    assert "STILL WAIT" not in shown


@pytest.mark.parametrize("answer", [SOMEBODY, "fails", ""], ids=["rows", "error", "nothing"])
def test_an_event_that_still_waits_is_shown_and_the_wait_ends(tmp_path, answer):
    shown, calls = _run(tmp_path, answer)
    assert "CRISIS EVENTS STILL WAIT" in shown and ("synthetic.event" in shown) is (answer == SOMEBODY)
    assert 3 <= sum(LOOK in call for call in calls) <= 12 and _stopped_notification(calls)
    flat = " ".join(STOP.split())
    assert re.search(r"- `CRISIS EVENTS STILL WAIT`.{0,250}`user_id`.{0,80}by phone", flat)


def test_the_stop_section_tells_a_lost_notice_from_a_lost_page():
    (line,) = (line for line in re.split(r"\n   - ", STOP) if "`safety_assessment_publish_retry_abandoned`" in line)
    flat = " ".join(line.split())
    assert "no page" in flat and "clinical lead" in flat and "`user_id`" in flat
    (page,) = (line for line in re.split(r"\n   - ", STOP) if line.startswith("`safety_crisis_record_lost`"))
    assert "`safety_crisis_record_retry_full`" in page and "or `_retry_full`" not in page


def test_the_alerting_runbook_names_the_line_of_a_notice_that_was_not_stored():
    section = ALERTING.split("\n## CrisisEventPublishFailures\n", 1)[1].split("\n## ", 1)[0]
    (line,) = (line for line in section.splitlines() if "`safety_assessment_publish_failed`" in line)
    for needle in ("ELEVATED", "`safety_assessment_publish_retry_abandoned`", "`safety_assessment_publish_retry_full`",
                   "user id", "clinical lead", "monitoring summary"):
        assert needle in line, needle


def test_the_documents_name_how_long_kafka_keeps_the_events_of_an_erased_account():
    limits = " ".join((REPO / "docs/KNOWN-LIMITATIONS.md").read_text(encoding="utf-8").split())
    (sentence,) = re.findall(r"\*\*The events of an erased account stay in Kafka\*\*[^*]*", limits)
    assert "7 days" in sentence and "6 hours" in sentence and "D-24" in sentence
    decisions = (REPO / "docs/mvp/DECISIONS.md").read_text(encoding="utf-8")
    (built,) = (line for line in decisions.split("\n### D-24\n", 1)[1].split("\n### ", 1)[0].splitlines()
                if line.startswith("- **Default (as built):**"))
    assert "every Kafka topic with events of users" in built and "7 days" in built and "erasure lag" in built
    topics = ALERTING.split("\n## A Kafka topic is missing\n", 1)[1].split("\n## ", 1)[0]
    assert "`kafka_topic_retention_not_shortened`" in topics and "No service alters a topic that exists" not in topics


def test_the_runbook_says_that_the_services_try_a_retention_again_by_themselves():
    topics = ALERTING.split("\n## A Kafka topic is missing\n", 1)[1].split("\n## ", 1)[0]
    (part,) = (line for line in topics.splitlines() if "`kafka_topic_retention_not_shortened`" in line)
    assert f"tries again by itself, at the latest after {RETENTION_RETRY_MAX_SECONDS / 60:.0f} minutes" in part
    assert "no restart is needed" in part and "erased account" in part and "owner of the platform" in part
