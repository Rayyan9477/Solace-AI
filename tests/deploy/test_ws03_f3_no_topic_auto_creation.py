"""WS-03.F3: Kafka never creates a topic by itself; topics come from TOPIC_CONFIGS only.

A broker that auto-creates gives a topic one partition when a producer or consumer touches it before
``ensure_topics`` runs, and it keeps that partition count for good. On ``solace.safety`` that removes the isolation
between crisis events of different users (found by WS-06.14).
"""
from __future__ import annotations

import ast
import asyncio
import contextlib
import re
import shlex
from pathlib import Path

import pytest
from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
from aiokafka.admin import AIOKafkaAdminClient, NewTopic

from solace_events.config import TOPIC_CONFIGS, KafkaSettings, SolaceTopic
from solace_events.schemas import _TOPIC_MAP
from solace_events.topics import ensure_topics
from tests.deploy.conftest import REPO, _free_port

SETTING = "KAFKA_AUTO_CREATE_TOPICS_ENABLE"
COMPOSE_FILES = sorted([*REPO.glob("docker-compose*.yml"), *REPO.glob("infrastructure/**/compose/*.yml")])
REGISTERED = {config.name for config in TOPIC_CONFIGS.values()}
# strings that look like a topic and never reach Kafka: the default of a memory-service setting that nothing reads
NOT_TOPICS = {
    ("solace.", "services/memory_service/src/config.py"),
    ("solace.v1", "services/orchestrator_service/src/websocket.py"),  # the WebSocket subprotocol
    ("solace.v1", "src/solace_testing/e2e.py"),  # the same, offered by the client of the end-to-end tests
}
RUNBOOKS = sorted((REPO / "docs" / "runbooks").glob("*.md"))


def topics_named_in(source: str) -> set[str]:
    """The ``solace.*`` strings of a Python source: each one is the name of a topic, or the start of one.

    Not ``<registered topic>.dlq``: that is a label of the dead-letter rows in PostgreSQL, never a Kafka topic.
    """
    names = set()
    for node in ast.walk(ast.parse(source)):
        value = node.value if isinstance(node, ast.Constant) else None
        # every character that Kafka allows in a topic name; an f-string has its fixed start as such a constant
        if isinstance(value, str) and re.fullmatch(r"solace\.[A-Za-z0-9._-]*", value):
            if not (value.endswith(".dlq") and value.removesuffix(".dlq") in REGISTERED):
                names.add(value)
    return names


def kafka_commands() -> list[str]:
    """Every Kafka command-line tool that a runbook tells an operator to run, as written."""
    return [match.group(0).strip() for path in RUNBOOKS
            for match in re.finditer(r"[^`\n]*\bkafka-[a-z-]+ --[^`\n]*", path.read_text(encoding="utf-8"))]


def runbook_section(title: str) -> str:
    doc = (REPO / "docs/runbooks/alerting.md").read_text(encoding="utf-8")
    return doc.split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]


def own_ports(path: Path) -> tuple[Path, str]:
    """A compose fragment for a broker beside another stack, and that broker's address on the host.

    The dev file publishes Kafka and ZooKeeper on fixed host ports, which only one stack can have.
    """
    port = _free_port()
    path.write_text(f"""services:
  zookeeper:
    ports: !reset []
  kafka:
    environment:
      KAFKA_ADVERTISED_LISTENERS: PLAINTEXT://kafka:9092,PLAINTEXT_HOST://localhost:{port}
    ports: !override
      - "127.0.0.1:{port}:{port}"
""", encoding="utf-8")
    return path, f"localhost:{port}"


async def partitions(bootstrap: str) -> dict[str, int]:
    admin = AIOKafkaAdminClient(bootstrap_servers=bootstrap)
    try:
        await admin.start()
        return {t["topic"]: len(t["partitions"]) for t in await admin.describe_topics()}
    finally:
        await admin.close()


@pytest.mark.parametrize("profile", ["dev", "strict"])
def test_every_rendered_profile_turns_topic_auto_creation_off(render, profile):
    kafka = render(profile, profiles=("dev", "vector")).services["kafka"]
    assert kafka["environment"].get(SETTING) == "false"


def test_no_compose_file_turns_topic_auto_creation_on_again():
    # the end-to-end overlays do not render without their per-run variables, so read every compose file as text
    assert REPO / "docker-compose.yml" in COMPOSE_FILES
    found = [(path.name, line.strip()) for path in COMPOSE_FILES
             for line in path.read_text(encoding="utf-8").splitlines()
             if SETTING in line and not line.lstrip().startswith("#")]
    assert found == [("docker-compose.yml", f'{SETTING}: "false"')]


def test_every_topic_named_in_service_code_is_in_the_registry():
    """Nothing may depend on auto-creation: every ``solace.*`` string in the code is a registered topic."""
    named: set[tuple[str, str]] = set()
    for root in (REPO / "services", REPO / "src", REPO / "scripts"):
        for path in root.rglob("*.py"):
            if "tests" not in path.relative_to(REPO).parts:
                where = path.relative_to(REPO).as_posix()
                named |= {(name, where) for name in topics_named_in(path.read_text(encoding="utf-8-sig"))}
    assert {"solace.safety", "solace.users"} <= {name for name, _ in named}  # the scan sees the code
    assert {(name, where) for name, where in named if name not in REGISTERED} == NOT_TOPICS
    assert set(_TOPIC_MAP.values()) <= REGISTERED
    assert {topic.value for topic in SolaceTopic} == REGISTERED


@pytest.mark.parametrize("source, found", [
    ('T = "solace.safety"', {"solace.safety"}),
    ('T = "solace.safety.retry"', {"solace.safety.retry"}),
    ('T = "solace.crisis_v2"', {"solace.crisis_v2"}),
    ('T = "solace.Crisis-Events"', {"solace.Crisis-Events"}),
    ('T = f"solace.{name}"', {"solace."}),  # a name made at run time cannot be checked, so it is refused
    ('T = f"solace.safety.{user}"', {"solace.safety."}),
    ('T = "solace.unknown.dlq"', {"solace.unknown.dlq"}),
    ('T = "solace.safety.dlq"', set()),
    ('T = "solace.safety has 4 partitions"', set()),
])
def test_the_registry_scan_misses_no_form_of_a_topic_name(source, found):
    assert topics_named_in(source) == found


def test_a_kafka_command_of_a_runbook_names_the_broker_and_sets_a_small_heap():
    # without the first it exits 1; without the second its JVM inherits the broker's 512m heap in the same container
    commands = kafka_commands()
    assert any("--alter" in command for command in commands)
    for command in commands:
        assert "--bootstrap-server localhost:9092 " in command, command
        assert "docker compose exec -e KAFKA_HEAP_OPTS='-Xms32m -Xmx96m' kafka kafka-" in command, command


def test_every_alert_about_undelivered_events_leads_to_the_repair_of_a_missing_topic():
    # nothing creates a topic while the services run, and publish errors then say TimeoutError only
    for alert in ("CrisisOutboxBacklog", "CrisisEventPublishFailures", "DLQUnresolved", "CrisisMetricMissing"):
        checks = runbook_section(alert).split("**First checks**")[1].split("**Escalate**")[0]
        assert "(#a-kafka-topic-is-missing)" in checks, alert
    repair = runbook_section("A Kafka topic is missing")
    assert "error_type=TopicNotFound" in repair and "docker compose restart " in repair
    assert any("--list" in command for command in kafka_commands() if command in repair)


def test_the_broker_of_these_tests_takes_no_fixed_host_port(render, tmp_path):
    fragment, bootstrap = own_ports(tmp_path / "ports.yml")
    services = render("dev", fragments=[fragment]).services
    assert not services["zookeeper"].get("ports")
    published = [(p["host_ip"], p["published"]) for p in services["kafka"]["ports"]]
    port = bootstrap.removeprefix("localhost:")
    assert published == [("127.0.0.1", port)] and port != "29092"
    assert services["kafka"]["environment"]["KAFKA_ADVERTISED_LISTENERS"].endswith(f"PLAINTEXT_HOST://{bootstrap}")


@pytest.fixture
def broker(compose_project, tmp_path):
    """A throwaway broker of the dev file: the project, and the broker's address on the host."""
    fragment, bootstrap = own_ports(tmp_path / "ports.yml")
    compose_project.files.append(str(fragment))
    compose_project.up(["kafka"])
    return compose_project, bootstrap


@pytest.mark.realinfra
@pytest.mark.integration
@pytest.mark.e2e
async def test_a_client_that_comes_first_cannot_make_a_one_partition_crisis_topic(broker):
    """A producer and a consumer reach the broker before the topics task, as on a first boot."""
    _, bootstrap = broker
    topic = SolaceTopic.SAFETY.value

    producer = AIOKafkaProducer(bootstrap_servers=bootstrap, request_timeout_ms=5000)
    await producer.start()
    try:
        with contextlib.suppress(Exception):  # a missing topic: a timeout or "unknown topic"
            await asyncio.wait_for(producer.send_and_wait(topic, b"{}"), timeout=10)
    finally:
        await producer.stop()
    consumer = AIOKafkaConsumer(topic, bootstrap_servers=bootstrap, request_timeout_ms=5000)
    try:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(consumer.start(), timeout=20)
    finally:
        await consumer.stop()
    assert (await partitions(bootstrap)).get(topic) is None, "a client made the crisis topic by itself"

    await ensure_topics(KafkaSettings(bootstrap_servers=bootstrap))
    assert (await partitions(bootstrap))[topic] == TOPIC_CONFIGS[SolaceTopic.SAFETY].partitions == 4


@pytest.mark.realinfra
@pytest.mark.integration
@pytest.mark.e2e
async def test_the_runbook_repairs_a_one_partition_crisis_topic(broker):
    """A broker from before this setting: ``ensure_topics`` never alters a topic, so an operator must."""
    project, bootstrap = broker
    topic, wanted = SolaceTopic.SAFETY.value, TOPIC_CONFIGS[SolaceTopic.SAFETY].partitions
    admin = AIOKafkaAdminClient(bootstrap_servers=bootstrap)
    try:
        await admin.start()
        await admin.create_topics([NewTopic(topic, 1, 1)])
    finally:
        await admin.close()
    await ensure_topics(KafkaSettings(bootstrap_servers=bootstrap))
    assert (await partitions(bootstrap))[topic] == 1

    for command in kafka_commands():
        words = shlex.split(command.replace("<name>", topic).replace("<n>", str(wanted)))
        assert words[:3] == ["docker", "compose", "exec"], command
        done = await asyncio.to_thread(project._call, ["exec", "-T", *words[3:]], timeout=120)
        assert done.returncode == 0, f"{command}: {done.stderr[-500:]}"
        if "--list" in words:
            assert topic in done.stdout.split()
    assert (await partitions(bootstrap))[topic] == wanted
