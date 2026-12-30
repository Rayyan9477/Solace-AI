"""MVP-355 (compose half, WS-03.17): every third-party image is pinned by digest, built images are tagged
solace/<service>:${SOLACE_IMAGE_TAG}, and postgres everywhere is the WS-02 POSTGRES_IMAGE."""
from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path

import pytest

from scripts.db.images import POSTGRES_IMAGE
from solace_testing.realinfra import load_compose_yaml
from tests.deploy.conftest import DEV_SECRETS_FILE, REPO

# a glob, so that a later compose file cannot bring in a floating tag unseen
FILES = tuple(sorted(p.relative_to(REPO).as_posix()
                     for pattern in ("docker-compose*.y*ml", "infrastructure/test/compose/*.y*ml")
                     for p in REPO.glob(pattern)))
TEST_OVERLAY = "docker-compose.test.yml"   # test only: it builds its test doubles and pins mailpit by digest alone
PINNED = re.compile(r"^[a-z0-9./_-]+:[A-Za-z0-9._-]+@sha256:[0-9a-f]{64}$")
DIGEST_ONLY = re.compile(r"^[a-z0-9./_-]+@sha256:[0-9a-f]{64}$")


def _services(name):
    return load_compose_yaml((REPO / name).read_text(encoding="utf-8")).get("services", {}) or {}


def test_every_image_is_digest_pinned_or_built_here():
    assert {"docker-compose.yml", "docker-compose.prod.yml", "docker-compose.observability.yml",
            "docker-compose.backup.yml", TEST_OVERLAY} <= set(FILES)
    built = {spec["image"] for f in FILES for spec in _services(f).values() if "build" in spec and spec.get("image")}
    offenders = []
    for f in FILES:
        services = _services(f)
        for svc, spec in services.items():
            image = (spec or {}).get("image")
            if "build" in (spec or {}):
                # services that share one build (pg-restore with pg-backup) share its tag
                names = [s for s, other in services.items() if other.get("build") == spec["build"]]
                ok = image in {f"solace/{s}:${{SOLACE_IMAGE_TAG:-dev}}" for s in names}
                ok = ok or (image is None and f == TEST_OVERLAY)
            elif image and image.startswith("solace/"):
                ok = image in built
            else:
                ok = image is None or bool(PINNED.match(image))
                ok = ok or (f == TEST_OVERLAY and bool(DIGEST_ONLY.match(image)))
            if not ok:
                offenders.append(f"{f}:{svc}={image}")
    assert offenders == []


def test_postgres_is_the_platform_image():
    assert _services("docker-compose.yml")["postgres"]["image"] == POSTGRES_IMAGE
    assert _services("docker-compose.prod.yml").get("postgres", {}).get("image", POSTGRES_IMAGE) == POSTGRES_IMAGE
    dockerfile = (REPO / "deploy/backup/Dockerfile").read_text(encoding="utf-8")
    assert re.findall(r"^ARG POSTGRES_IMAGE=(\S+)$", dockerfile, re.M) == [POSTGRES_IMAGE]
    gosu, *rest = re.findall(r"^FROM (\S+)", dockerfile, re.M)   # WS-01.F6: the first stage only builds gosu
    assert rest == ["${POSTGRES_IMAGE}"] and re.fullmatch(r"golang:\S+@sha256:[0-9a-f]{64}", gosu)


@pytest.mark.integration
@pytest.mark.realinfra
def test_postgres_has_the_security_releases():
    """D-16 (ruling of 2026-12-26): the pin may not go back behind 16.16, whatever its tag says."""
    # S603/S607: a docker argv list (no shell) over the reference of scripts/db/images.py
    out = subprocess.run(["docker", "run", "--rm", "--network", "none", "--entrypoint", "postgres",  # noqa: S603, S607
                          POSTGRES_IMAGE, "--version"], capture_output=True, text=True, timeout=900)
    version = re.search(r"\(PostgreSQL\) 16\.(\d+)", out.stdout)
    assert version and int(version[1]) >= 16, (out.stdout, out.stderr[-500:])


def test_the_cloud_build_stand_in_replaces_the_pinned_base():
    """BuildKit's source policy matches a reference literally, digest included (local test builds only)."""
    policy = REPO / "docs/mvp/exec-state/tools/cloud/images/source-policy.json"
    selectors = {r["selector"]["identifier"] for r in json.loads(policy.read_text(encoding="utf-8"))["rules"]}
    assert f"docker-image://docker.io/library/{POSTGRES_IMAGE}" in selectors
    stand_in = (policy.parent / "backup-base/Dockerfile").read_text(encoding="utf-8")
    assert re.findall(r"^FROM (\S+)", stand_in, re.M)[-1] == POSTGRES_IMAGE


# the only references that may differ from compose, per file, so that nothing else in these files is hidden
EXEMPT = {
    # inline compose text that these files parse; nothing is started from it
    "tests/realinfra/realinfra-harness-e2e/test_mvp_039_component_fixtures.py":
        {"postgres:16-alpine", "redis:7-alpine", "confluentinc/cp-kafka:7.5.0"},
    "tests/solace_testing/test_mvp_039_e2e_helpers.py":
        {"postgres:16-alpine", "redis:7-alpine", "confluentinc/cp-kafka:7.5.0"},
}


def _image_of(ref, images):
    """The name in ``images`` that this string refers to, or None when it is not an image reference."""
    found = re.fullmatch(r"([a-z0-9./_-]+?)(?::([A-Za-z0-9._-]+))?(@sha256:[0-9a-f]{64})?", ref)
    if not found or found[1] == ref or found[1] not in images:
        return None
    name, tag, digest = found.groups()
    # host:port of a service; a tag that is only a major version (16, 7) is far below any port in use
    if "/" not in name and not digest and tag.isdecimal() and int(tag) >= 80:
        return None
    return name


# name and suffix apart, so that the scan below does not read these cases as copies
@pytest.mark.parametrize("name,suffix,is_image", [
    ("redis", ":6379", False), ("postgres", ":5432", False), ("caddy", ":80", False), ("caddy", ":443", False),
    ("redis", ":16379", False), ("redis", "", False), ("redis", ":6379/0", False), ("other", ":7-alpine", False),
    ("postgres", ":16", True), ("redis", ":7", True), ("caddy", ":2", True), ("postgres", ":latest", True),
    ("postgres", ":16-alpine", True), ("redis", ":7.2", True), ("prom/prometheus", ":9090", True),
    ("redis", "@sha256:" + "0" * 64, True), ("redis", ":6379@sha256:" + "0" * 64, True)])
def test_a_service_address_is_not_an_image_reference(name, suffix, is_image):
    """postgres, redis and caddy are also host names on the compose network."""
    assert _image_of(name + suffix, {"postgres", "redis", "caddy", "prom/prometheus"}) == (name if is_image else None)


def test_the_tests_run_the_images_that_compose_runs():
    """A reference copied into a test follows a bump: no old digest and no floating tag of an image of compose."""
    deployed = {}
    for f in FILES:
        for spec in _services(f).values():
            image = (spec or {}).get("image") or ""
            if PINNED.match(image):
                deployed.setdefault(image.partition("@")[0].rpartition(":")[0], set()).add(image)
    assert {"postgres", "prom/prometheus", "prom/alertmanager", "prom/node-exporter", "caddy"} <= set(deployed)
    copies, offenders = set(), []
    for path in sorted((REPO / "tests").rglob("*.py")):
        name = path.relative_to(REPO).as_posix()
        text = path.read_text(encoding="utf-8")
        # this file: EXEMPT repeats the references of other files
        exempt = set().union(*EXEMPT.values()) if path == Path(__file__) else EXEMPT.get(name, set())
        if not any(f"{image}:" in text or f"{image}@" in text for image in deployed):
            continue
        for node in ast.walk(ast.parse(text)):
            ref = node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ""
            image = _image_of(ref, deployed)
            if image is None:
                continue
            copies.add(image)
            if ref not in deployed[image] | exempt:
                offenders.append(f"{name}:{node.lineno}={ref}")
    assert offenders == [] and {"prom/prometheus", "caddy"} <= copies


def test_weaviate_is_new_enough_for_the_locked_client():
    """weaviate-client 4.19.2 refuses a server older than 1.27.0 (strict memory-service would not start)."""
    image = _services("docker-compose.yml")["weaviate"]["image"]
    version = re.match(r"^semitechnologies/weaviate:(\d+)\.(\d+)\.(\d+)@", image)
    assert version and tuple(map(int, version.groups())) >= (1, 27, 0), image


def _rendered(render, profile):
    fragments = ["docker-compose.observability.yml", "docker-compose.backup.yml"]
    if profile == "dev":
        fragments.insert(0, DEV_SECRETS_FILE)
    # these have no default on purpose (WS-04.7, WS-03.9), and the dev registry rows leave them out; nothing is mounted
    required = {"ALERTMANAGER_EMAIL_TO": "ops@example.test", "ALERTMANAGER_SMTP_SMARTHOST": "smtp.example.test:587",
                "BACKUP_TARGET_DIR": "/nonexistent-backup-target"}
    # every profile: vector, restore, ops, and dev (mailhog, kafka-ui)
    return render(profile, fragments=fragments, profiles=["*"], overrides=required).services


@pytest.mark.parametrize("profile", ["dev", "strict"])
def test_rendered_images_have_no_floating_tag(render, profile):
    services = _rendered(render, profile)
    assert {"weaviate", "pg-restore", "backup"} <= set(services) and (profile != "dev" or {"mailhog", "kafka-ui"} <= set(services))
    assert [f"{s}={d.get('image')}" for s, d in services.items()
            if not (d.get("image", "").startswith("solace/") or PINNED.match(d.get("image", "")))] == []


@pytest.mark.integration
@pytest.mark.realinfra
def test_every_pinned_reference_pulls(render):
    refs = sorted({d["image"] for prof in ("dev", "strict") for d in _rendered(render, prof).values()
                   if PINNED.match(d.get("image", ""))})
    assert refs
    for ref in refs:
        # S603/S607: a docker argv list (no shell) over references read from the compose files
        out = subprocess.run(["docker", "pull", "-q", ref], capture_output=True, text=True, timeout=900)  # noqa: S603, S607
        assert out.returncode == 0, (ref, out.stderr[-500:])
