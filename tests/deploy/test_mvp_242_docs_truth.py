"""MVP-242/MVP-308: the README, design summary, bring-up and deploy runbooks and the limitations describe the delivered system.

Legacy settings that nothing uses are marked in the env contract, not removed: by the owner's rule nothing is deleted only
because it is unused, so their removal is one hand-off to WS-12.13.
"""
import ast
import re

import pytest
import yaml

from deploy.env.env_readers import collect_env_readers
from scripts.ci.suites import REALINFRA_PATHS, SUITES
from tests.deploy.conftest import REPO

DOCS = ["README.md", "docs/SYSTEM-DESIGN-SUMMARY.md", "docs/STAGING-BRINGUP.md", "docs/KNOWN-LIMITATIONS.md",
        "docs/runbooks/deploy.md"]
OVERVIEW = "docs/PRODUCT-OVERVIEW.md"
UNUSED = "Unused: "
# The scan sees each of these names in a settings class, but no value of it changes what a service does: the field reads
# another name (validation_alias), or nothing acts on the field. The two Fernet keys are in the second half of the check.
READ_BY_NAME_ONLY = {
    "THERAPY_CONTEXT_MEMORY_SERVICE_URL", "USER_SERVICE_NOTIFICATION_SERVICE_URL", "ORCHESTRATOR_SAFETY_AGENT_SERVICE_URL",
    "ORCHESTRATOR_THERAPY_AGENT_SERVICE_URL", "ORCHESTRATOR_DIAGNOSIS_AGENT_SERVICE_URL",
    "ORCHESTRATOR_PERSONALITY_AGENT_SERVICE_URL", "ORCHESTRATOR_ASSESSMENT_AGENT_SERVICE_URL", "SERVICE_TREATMENT_SERVICE_URL",
    "CONSUMER_KAFKA_ENABLED", "CONSUMER_KAFKA_BOOTSTRAP_SERVERS", "USER_KAFKA_ENABLE", "USER_KAFKA_BOOTSTRAP_SERVERS",
    "MEMORY_KAFKA_BOOTSTRAP_SERVERS", "SAFETY_EVENTS_KAFKA_BOOTSTRAP_SERVERS",
}


def _read(p):
    return (REPO / p).read_text(encoding="utf-8")


def _flat(text):
    return " ".join(text.split())


def _section(text, title):
    return _flat(re.split(r"\n#{2,3} ", text.split(title, 1)[1], maxsplit=1)[0])


def test_readme_describes_the_microservices_not_the_legacy_app():
    text = _read("README.md")
    assert "Streamlit" not in text and "launch_api.py" not in text and "Gemini" not in text
    assert "deploy.env.generate_dev_env" in text and "docker compose up -d --build" in text
    assert "http://api.localhost:8088" in text and "run_suites.py" in text
    # dev publishes the services on 127.0.0.1 only, and strict publishes Caddy alone; no step migrates by hand
    assert "make migrate" not in text and "curl http://localhost:8000/health" not in text
    for link in ("docs/runbooks/deploy.md", "docs/KNOWN-LIMITATIONS.md", "docs/release/PRR.md", "docs/MVP-ISSUE-REGISTER.md",
                 "docs/PRODUCT-OVERVIEW.md"):
        assert f"({link})" in text, link
    for folder in (REPO / "services").iterdir():
        if folder.is_dir() and (folder / "src").is_dir():
            assert folder.name in text, folder.name
    for folder in (REPO / "src").iterdir():
        if folder.name.startswith("solace_"):
            assert folder.name in text, folder.name


def test_the_old_readme_moved_whole_and_says_that_it_is_old():
    text = _read(OVERVIEW)
    first = text.splitlines()[0]
    assert "2026-12-24" in first and "does not describe the system of today" in first
    for heading in ("Core Clinical Capabilities", "System Architecture", "Project Structure", "Technology Stack",
                    "Getting Started & Local Development", "Testing & Quality Assurance", "CI/CD Pipelines",
                    "Security, Privacy & Compliance", "Documentation Hub", "Clinical Disclaimer"):
        assert re.search(rf"^## .*{re.escape(heading)}", text, re.M), heading
    assert "AMIE-Inspired Diagnostic Reasoning" in text and "```mermaid" in text


def test_bringup_uses_the_migrate_job_and_no_host_ports():
    text = _read("docs/STAGING-BRINGUP.md")
    assert not re.search(r"001\s*(\.\.|→|->)\s*006", text)
    assert "migrate" in text and "localhost:5432" not in text
    assert not re.search(r"for p in 8000 8001", text)
    assert "docker compose ps" in text and re.search(r"docker compose exec \S+ python -c", text)
    assert "curl " not in text      # no probe of a port that strict does not publish


def test_bringup_says_how_an_outside_monitor_and_strict_behave():
    text = _flat(_read("docs/STAGING-BRINGUP.md"))
    assert re.search(r"monitor[^.]*`/live`", text) and "`/ready` and `/health` are 404" in text
    assert "exactly `staging` or `production`" in text
    assert re.search(r"CORS_ALLOWED_ORIGINS`[^.]*`https`[^.]*not `localhost`", text)


def test_bringup_documents_the_bedrock_route_and_no_portkey_key():
    text = _read("docs/STAGING-BRINGUP.md")
    for needle in ("LLM_PROVIDER=bedrock", "BEDROCK_REGION", "BEDROCK_MODEL_ID", "list-foundation-models",
                   "list-inference-profiles", "LLM_PHI_EGRESS_APPROVED", "AWS Artifact", "instance role"):
        assert needle in text, needle
    assert not re.search(r"^\s*PORTKEY_API_KEY\s*=", text, re.M)
    assert "until the owner accepts" not in text      # the BAA is recorded (X-02); the switch is the owner's


def test_design_summary_claims_match_delivery():
    text = _read("docs/SYSTEM-DESIGN-SUMMARY.md")
    assert "No integration tests or Docker build in pipeline" not in text
    assert "alerting rules all coded" not in text
    assert "RS256" in text and "AUTH_ACCEPT_LEGACY_HS256" in text
    assert "design intent" in _section(text, "\n## Implementation Status")
    for design_only in ("Kong", "Istio", "Kubernetes", "mTLS", "Vault"):
        row, = (line for line in text.splitlines() if line.startswith(f"| {design_only} |"))
        assert "Design intent" in row, row


def test_design_summary_lists_no_route_that_is_not_there():
    text = _read("docs/SYSTEM-DESIGN-SUMMARY.md")
    external = text.split("### External REST API", 1)[1].split("\n### ", 1)[0]
    listed = re.findall(r"^\| (/api/v1/\S+) \|", external, re.M)
    routes = set()
    for service in (REPO / "services").iterdir():
        for file in (service / "src").rglob("*.py") if (service / "src").is_dir() else ():
            routes |= {node.value for node in ast.walk(ast.parse(file.read_text(encoding="utf-8")))
                       if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("/")}
    assert listed and not re.search(r"/assessment/(phq9|gad7)", text)
    for path in listed:
        assert any(path.endswith(route) for route in routes if len(route) > 1), path


def test_limitations_no_longer_say_secrets_live_in_env_prod():
    assert "Secrets live in `.env.prod`" not in _read("docs/KNOWN-LIMITATIONS.md")


def test_limitations_record_the_d29_locale_registry_and_fallback():
    text = _read("docs/KNOWN-LIMITATIONS.md")
    for needle in ("D-29", "en-US", "Find A Helpline", "CrisisResourcesLocaleFallback", "D-31"):
        assert needle in text, needle
    assert not re.search(r"US-only|outside the pilot", text, re.I)


def test_every_alert_that_the_limitations_name_exists():
    rules = yaml.safe_load(_read("infrastructure/prometheus/rules/solace.yml"))
    alerts = {rule["alert"] for group in rules["groups"] for rule in group["rules"] if "alert" in rule}
    named = set(re.findall(r"`((?:[A-Z][a-z0-9]+){2,})`", _read("docs/KNOWN-LIMITATIONS.md")))
    named = {n for n in named if re.search(r"Fallback|Unhealthy|NotReady|Stale|Failed|Backlog|Missing", n)}
    assert named and named <= alerts, named - alerts


@pytest.mark.parametrize("needles", [
    ("requires_clinical_review", "no person is told"),
    ("LOW or withheld", "CLINICAL-VALIDATION.md"),
    ("referral", "pilot chat"),
    ("never ends a therapy or memory session",),
    ("14 days", "encrypted"),
    ("Archival of memories is off", "MEMORY_SERVICE_ENABLE_DECAY_ARCHIVAL"),
    ("15 seconds", "first start", "no mail"),
    ("not JSON", "not screened", "WebSocket"),
    ("100 new crisis pages a minute", "fallback mailbox"),
    ("provisional", "English", "United States"),
    ("skills_practiced", "are encrypted", "modality", "in clear"),
    ("Push notifications are not built",),
    ("SMS_ENABLED", "stays `false`"),
    ("second factor", "operator"),
    ("session.message.received",),
    ("docs/release/PRR.md",),
], ids=lambda needles: needles[0])
def test_limitations_name_the_limit(needles):
    text = _flat(_read("docs/KNOWN-LIMITATIONS.md"))
    for needle in needles:
        assert needle.replace("docs/", "") in text, needle


def test_limitations_say_what_stays_in_redis_of_a_risk():
    text = _flat(_section(_read("docs/KNOWN-LIMITATIONS.md"), "### 2.5"))
    said = text.split("the risk of a person", 1)[1].split(" - ", 1)[0]
    for needle in ("level", "codes", "times", "14 days", "encrypted", "nothing of what the person wrote"):
        assert needle in said, needle


def test_the_limits_that_name_a_default_match_the_env_contract(registry):
    values = {v.name: v.strict_default for v in registry}
    assert int(values["THERAPY_SESSION_STORE_SESSION_TTL"]) == 14 * 86400
    assert values["MEMORY_SERVICE_ENABLE_DECAY_ARCHIVAL"] == values["SMS_ENABLED"] == values["PUSH_ENABLED"] == "false"


def test_limitations_name_every_user_table_without_row_rules():
    tree = ast.parse(_read("tests/migrations/test_chain_real_pg.py"))
    deferred, = (ast.literal_eval(n.value.args[0]) for n in ast.walk(tree)
                 if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "RLS_DEFERRED")
    text = _section(_read("docs/KNOWN-LIMITATIONS.md"), "### 3.5")
    assert "3 of" not in _read("docs/KNOWN-LIMITATIONS.md")
    for table in deferred:
        assert f"`{table}`" in text, table


def test_limitations_drop_the_claims_that_no_longer_hold():
    text = _read("docs/KNOWN-LIMITATIONS.md")
    assert "Loki integration planned" not in text and "Hetzner" not in text
    assert "not yet invoked at service startup" not in _section(text, "### 3.7")
    assert "Portkey gateway, anthropic" not in text and "in all 8 services" not in _section(text, "## 8.")


def test_section_8_does_not_contradict_what_2_8_says_of_the_technique_names():
    """They are encrypted (WS-15.F4). What a plan or a session keeps in clear is listed once, in 2.8."""
    text = _read("docs/KNOWN-LIMITATIONS.md")
    claims = _section(text, "## 8.")
    assert "technique" not in claims and "2.8 lists what" in claims


# The words of 2.8 for every column that therapy writes in clear. None: a key or a version, nothing about the person.
_THERAPY_IN_CLEAR = {
    "treatment_plans": {
        "id": None, "user_id": None, "version": None, "encryption_key_id": None,
        "severity": "severity", "stepped_care_level": "care level", "primary_modality": "modality",
        "adjunct_modalities": "modality", "current_phase": "phase", "phase_sessions_completed": "number of sessions",
        "total_sessions_completed": "number of sessions", "session_frequency_per_week": "how often",
        "response_status": "response to the treatment", "baseline_phq9": "questionnaire scores",
        "latest_phq9": "questionnaire scores", "baseline_gad7": "questionnaire scores", "latest_gad7": "questionnaire scores",
        "created_at": "dates", "updated_at": "dates", "target_completion": "dates", "review_date": "dates",
        "is_active": "whether a plan is active",
    },
    "therapy_sessions": {
        "id": None, "user_id": None, "treatment_plan_id": None, "version": None, "encryption_key_id": None,
        "session_number": "number of sessions", "current_phase": "phase", "started_at": "dates", "ended_at": "dates",
        "created_at": "dates", "updated_at": "dates", "mood_rating_start": "mood", "mood_rating_end": "mood",
        "current_risk": "risk", "session_rating": "rating of a session", "alliance_score": "alliance",
    },
    "outcome_measures": {
        "id": None, "user_id": None, "session_id": None, "encryption_key_id": None,
        "instrument": "questionnaire scores", "raw_score": "questionnaire scores", "recorded_at": "dates",
    },
}


@pytest.mark.parametrize("table", _THERAPY_IN_CLEAR)
def test_2_8_names_everything_that_therapy_stores_in_clear(table):
    """The columns come from the INSERT of the repository: a new one is sealed, or gets its words here and in 2.8."""
    from services.therapy_service.src.infrastructure.postgres_repository import THERAPY_PHI_FIELDS

    source = _read("services/therapy_service/src/infrastructure/postgres_repository.py")
    repository = source.split(f'    TABLE = "{table}"\n', 1)[1].split("\nclass ", 1)[0]
    insert, = re.findall(r"INSERT INTO \{self\._table\} \(([^)]+)\)", repository)
    words = _THERAPY_IN_CLEAR[table]
    assert set(re.findall(r"\w+", insert)) - set(THERAPY_PHI_FIELDS[table]) == set(words)
    clear, = re.findall(r"- ([^`]*? stored in clear[^`]*?)(?= - |$)", _section(_read("docs/KNOWN-LIMITATIONS.md"), "### 2.8"))
    assert "behind the row rules only" in clear
    missing = {column for column, word in words.items() if word and word not in clear}
    assert not missing


@pytest.mark.parametrize("doc", DOCS)
def test_no_document_waits_for_a_task_that_is_done(doc):
    for task in re.findall(r"\buntil (WS-\d+\.\w+)", _flat(_read(doc)), re.I):
        assert not (REPO / f"docs/mvp/exec-state/reports/{task}-report.md").exists(), task


def test_limitations_say_what_the_role_of_the_host_can_reach(cfn_template):
    statements = [s for r in cfn_template["Resources"].values() if r["Type"] == "AWS::IAM::RolePolicy"
                  for s in r["Properties"]["PolicyDocument"]["Statement"] if s["Effect"] == "Allow"]
    granted = {a for s in statements for a in ([s["Action"]] if isinstance(s["Action"], str) else s["Action"])
               if "BackupBucket" in str(s["Resource"]) or a.startswith("cloudwatch:")}
    # another right on the backups or on the metrics needs another sentence here
    assert granted == {"s3:PutObject", "s3:GetObject", "s3:ListBucket", "cloudwatch:PutMetricData"}
    text = _section(_read("docs/KNOWN-LIMITATIONS.md"), "### 3.2")
    role = text.split("**Every container can reach the instance role.**", 1)[1].split("- **", 1)[0]
    for needle in ("list, read and add", "backup bucket", "`BACKUP_ENCRYPTION_KEY`", "not delete", "metrics"):
        assert needle in role, needle


def test_limitations_describe_the_backups_of_the_host_that_the_template_makes(cfn_template):
    resources = cfn_template["Resources"]
    assert {"DataVolume", "BackupBucket", "BackupKmsKey"} <= set(resources)
    rule, = resources["BackupBucket"]["Properties"]["LifecycleConfiguration"]["Rules"]
    # 35 days and one more; S3 rounds each step up, so about 37 (DEPLOY.md 6.1)
    assert rule["ExpirationInDays"] + rule["NoncurrentVersionExpiration"]["NoncurrentDays"] == 36
    text = _section(_read("docs/KNOWN-LIMITATIONS.md"), "### 3.8")
    assert "one volume" not in text
    for needle in ("data volume", "root disk", "`BACKUP_S3_URI`", "not proved", "about 37 days"):
        assert needle in text, needle
    recipients = re.findall(r"^age1", _read("deploy/secrets/escrow-recipients.txt"), re.M)
    assert recipients or ("escrow list is empty" in text and "X-07" in text)


def test_limitations_name_only_the_value_that_stored_data_needs_as_fixed(registry):
    text = _section(_read("docs/KNOWN-LIMITATIONS.md"), "### 3.2")
    assert {"FERNET_FIELD_KEY", "USER_SERVICE_FIELD_ENCRYPTION_KEY"} <= {v.name for v in registry if v.notes.startswith(UNUSED)}
    # the only cipher of FERNET_TOKEN_KEY is the token service, and nothing asks that service for a token
    sources = {p.name: p.read_text(encoding="utf-8") for p in (REPO / "services/user-service/src").rglob("*.py")}
    makers = re.findall(r"def (generate_\w+)", sources.pop("token_service.py"))
    assert makers and not [m for m in makers if any(f"token_service.{m}(" in s for s in sources.values())]
    assert "Four values" not in text and "three user-service keys" not in text
    fixed, others = text.split("cannot be rotated", 1)[1].split("no stored", 1)
    assert "`ENCRYPTION_SEARCH_HASH_SALT`" in fixed
    for name in ("FERNET_TOKEN_KEY", "FERNET_FIELD_KEY", "USER_SERVICE_FIELD_ENCRYPTION_KEY"):
        assert f"`{name}`" in others and name not in fixed.rsplit(". ", 1)[0], name


def test_limitations_say_that_no_trace_arrives():
    text = _section(_read("docs/KNOWN-LIMITATIONS.md"), "### 4.1")
    compose = "".join(p.read_text(encoding="utf-8") for p in REPO.glob("docker-compose*.yml"))
    assert not re.search(r"TELEMETRY_OTLP_ENDPOINT|OTEL_EXPORTER_OTLP_ENDPOINT", compose)
    assert "samples every request" not in text and "no service sends" in text


def _quarantined():
    """Every test with an xfail marker, as (file, name). A string that holds such code does not count."""
    for root in ("services", "tests"):
        for file in (REPO / root).rglob("test_*.py"):
            for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) and any(
                        "mark.xfail" in ast.unparse(d) for d in node.decorator_list):
                    yield file.relative_to(REPO).as_posix(), node.name


def test_limitations_name_every_quarantined_test():
    text = _section(_read("docs/KNOWN-LIMITATIONS.md"), "### 5.2")
    found = sorted(_quarantined())
    for file, name in found:
        assert file in text and name in text, (file, name)
    # and it says so when there is none, so that a marker that goes leaves no old name behind (WS-03.F6)
    assert ("No test is marked as an expected failure" in text) is not bool(found)
    if not found:
        assert "test_days_until_review" not in text and "test_request_tracking_headers" not in text
    assert "isted by name in `CLAUDE.md`" not in text and "ledger/progress.md" in text


def _container_suites():
    """The suites with a test marked realinfra or e2e, as the directory below tests/ or services/."""
    for root in ("services", "tests"):
        for file in (REPO / root).rglob("test_*.py"):
            for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                marks = node.decorator_list if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) else (
                    [node.value] if isinstance(node, ast.Assign) and "pytestmark" in ast.unparse(node.targets[0]) else [])
                if any(re.search(r"mark\.(realinfra|e2e)\b", ast.unparse(m)) for m in marks):
                    yield "/".join(file.relative_to(REPO).parts[:2])


def test_limitations_say_which_tests_need_a_broker():
    text = _section(_read("docs/KNOWN-LIMITATIONS.md"), "### 5.1")
    assert "tests/solace_infrastructure" in {s.path for s in SUITES}
    assert "excluded" not in text and "localhost:9092" not in text and "SOLACE_REQUIRE_REALINFRA=1" in text
    found = set(_container_suites())
    assert set(REALINFRA_PATHS) | {"tests/deploy", "tests/bootstrap"} <= found
    for path in sorted(found):
        assert f"`{path}`" in text, path


def test_limitations_say_which_container_tests_wait_for_a_variable():
    """Docker alone does not start them: the realinfra tier sets the variable for them (WS-03.F6)."""
    text = _section(_read("docs/KNOWN-LIMITATIONS.md"), "### 5.1")
    waiting = {p.parent.relative_to(REPO).as_posix() for p in (REPO / "tests").glob("*/conftest.py")
               if "SOLACE_RUN_DOCKER_TESTS" in p.read_text(encoding="utf-8")}
    assert waiting == {"tests/bootstrap", "tests/deploy"} and waiting <= set(REALINFRA_PATHS)
    sentence, = (s for s in re.split(r"(?<=[.:]) ", text) if "`SOLACE_RUN_DOCKER_TESTS=1`" in s)
    for needle in (*waiting, "SOLACE_REQUIRE_REALINFRA=1", "with Docker"):
        assert needle in sentence, needle
    tier, = (s for s in re.split(r"(?<=[.:]) ", text) if "`run_suites.py --tier realinfra`" in s)
    for path in REALINFRA_PATHS:
        assert f"`{path}`" in tier, path
    assert "`SOLACE_RUN_DOCKER_TESTS`" in tier and "in no tier" not in text
    readme = _section(_read("README.md"), "\n## Tests")
    assert "in no tier" not in readme
    assert re.search(r"realinfra tier[^.]*`tests/deploy`, `tests/bootstrap` and `tests/solace_testing`", readme)


def test_limitations_name_the_container_tests_that_fail_without_docker():
    text = _section(_read("docs/KNOWN-LIMITATIONS.md"), "### 5.1")
    file = "tests/migrations/test_mvp_010_tls_real_pg.py"
    assert (REPO / file).is_file()
    assert re.search(rf"[Ff]our TLS cases[^.]*`{re.escape(file)}`[^.]*\bfail\b", text)


def test_deploy_runbook_puts_the_release_gate_on_the_aws_host():
    text = _read("docs/runbooks/deploy.md")
    assert "MedCodex-Local" in text and "solace-staging-deployer-policy.json" in text
    assert "aws ssm start-session" in text and "release gate" in text
    flat = _flat(text)
    assert "stops for the owner" in flat and "never falls back" in flat
    assert "release_gate.ps1" in text and "(../release/PRR.md)" in text


def test_deploy_runbook_has_upgrade_rollback_and_teardown():
    text = _read("docs/runbooks/deploy.md")
    for heading in ("Bring-up", "Upgrade", "Rollback", "Teardown"):
        assert re.search(rf"^## .*{heading}", text, re.M), heading
    rollback = text.split("\n## Rollback", 1)[1].split("\n## ", 1)[0]
    assert "SOLACE_IMAGE_TAG" in rollback and "backup-restore.md" in rollback
    upgrade = text.split("\n## Upgrade", 1)[1].split("\n## ", 1)[0]
    assert upgrade.index("backup backup-now") < upgrade.index("docker compose up -d --force-recreate")
    # a removed volume is a removed database
    assert not re.search(r"down\s+(-v|--volumes)", "\n".join(re.findall(r"^ *```bash\n(.*?)^ *```$", text, re.M | re.S)))


def _part(title):
    return _read("docs/runbooks/deploy.md").split(f"\n## {title}", 1)[1].split("\n## ", 1)[0]


def _blocks(text):
    return [[line.strip() for line in block.splitlines() if line.strip()]
            for block in re.findall(r"^ *```bash\n(.*?)^ *```$", text, re.M | re.S)]


def test_the_upgrade_says_which_services_change_together():
    """WS-15.F6: an older therapy service has no route for the reports of the orchestrator, and memory makes its summaries
    only when the orchestrator asks for them (WS-15.F5)."""
    upgrade = _flat(_part("Upgrade"))
    assert "`therapy-service` before `orchestrator-service`, or both together" in upgrade
    assert "`memory-service` together with `orchestrator-service`" in upgrade
    # The one command of the step does it by itself.
    needs = yaml.safe_load(_read("docker-compose.yml"))["services"]["orchestrator-service"]["depends_on"]
    assert {"therapy-service", "memory-service"} <= set(needs)


def test_every_compose_block_goes_to_the_directory_of_the_release_that_runs():
    """Shipping renames /opt/solace. A shell that was in it stays in the renamed one, and compose there names another project."""
    text = _read("docs/runbooks/deploy.md")
    blocks = [b for b in _blocks(text) if any(line.startswith("docker compose") for line in b)]
    assert len(blocks) >= 5
    for block in blocks:
        here = False
        for line in block:
            if line == "cd /opt/solace":
                here = True
            elif "mv /opt/solace" in line:
                here = False
            assert here or not line.startswith("docker compose"), (line, block)
    # a command in the running text would run in whatever directory the shell is in
    assert not re.search(r"`docker compose (run|up|build|stop)\b", text)
    before_the_build = _part("Upgrade").split("docker compose build", 1)[0]
    for needle in ("docker compose config | head -1", "must print `name: solace`", "/opt/solace.old"):
        assert needle in before_the_build, needle


def test_the_upgrade_notes_the_time_that_a_restore_needs():
    upgrade, = (b for b in _blocks(_part("Upgrade")) if "docker compose up -d --force-recreate" in b)
    time, = (i for i, line in enumerate(upgrade) if line.startswith("date -u +%Y-%m-%dT%H:%M:%SZ"))
    assert time < upgrade.index("docker compose up -d --force-recreate")
    text = _part("Upgrade")
    # the services write their last lines while they stop (WS-13.F9): the time comes after that too
    assert text.index("docker compose build") < text.index("(#stop-the-services-in-order)") < text.index("date -u +")
    assert text.index("backup backup-now") < text.index("date -u +")
    assert "--target-time YYYY-MM-DDTHH:MM:SSZ" in _read("deploy/backup/solace-restore.sh")


def test_a_repeated_start_keeps_the_time_and_the_release_that_a_rollback_needs():
    """The first start applies the migration. A later time lies after it, and a second shipping replaces the release before."""
    upgrade = _part("Upgrade")
    after = _flat(upgrade.split("docker compose up -d --force-recreate", 1)[1])
    assert re.search(r"repeat[^.]*keep the time of the first one", after)
    again, = (b for b in _blocks(upgrade) if any("mv /opt/solace.old /opt/solace" in line for line in b))
    assert "test -d /opt/solace.old" in again[0] and "before you ship" in after
    assert "rm -rf /opt/solace.old && mv /opt/solace /opt/solace.old" in _read("infrastructure/aws-staging/DEPLOY.md")
    restore = _flat(_part("Rollback").split("**Only after a schema change:**", 1)[1].split("```", 1)[0])
    assert "before the first start of the new release" in restore


def test_a_corrected_release_keeps_the_migrations_that_a_start_applied():
    """The database carries the revision of the first start: a release without that file has no way to go on from it."""
    correct = _flat(_part("Upgrade").split("To correct the code of a release", 1)[1])
    assert re.search(r"must still contain every migration that an earlier start applied, unchanged", correct)
    assert "only with a further migration" in correct and "Can't locate revision" in correct
    # a rollback finds the release before in /opt/solace.old, also when the correction is given up after the renames
    assert "test ! -e /opt/solace.old && mv /opt/solace /opt/solace.old && mv /opt/solace.failed /opt/solace" in correct


def test_the_rollback_asks_the_database_which_schema_it_has():
    """A corrected release may lack the migration that the first one applied, and a third shipping deletes the tree that had it."""
    question = _part("Rollback").split("**Did the release change the database schema?**", 1)[1].split("\n2. ", 1)[0]
    block, = _blocks(question)
    assert block[0] == "cd /opt/solace"
    asked, = (line for line in block if "psql -U postgres -d solace" in line)
    assert "SELECT version_num FROM alembic_version" in asked
    expected, = (line for line in block if line.startswith("grep "))
    pattern, path = re.fullmatch(r'grep "([^"]+)" /opt/solace\.old/(\S+)', expected).groups()
    shown = [line for line in _read(path).splitlines() if re.search(pattern, line)]
    assert len(shown) == 1 and shown[0].endswith(f'"{max(f.stem for f in (REPO / "migrations/versions").glob("0*.py"))}"')
    assert not any(line.startswith("diff ") for line in block)
    flat = _flat(question)
    assert re.search(r"same revision[^.]*leave step 4 out", flat) and "Do not guess" in flat


def test_the_rollback_restores_to_the_time_before_the_migration():
    text = _part("Rollback")
    restore, = (b for b in _blocks(text) if any("pg-restore" in line for line in b))
    run, = (i for i, line in enumerate(restore) if line.startswith("docker compose run --rm pg-restore --wipe --target-time "))
    assert restore.index("docker compose stop") < run
    flat = _flat(text)
    assert re.search(r"[Ww]ithout `--target-time`[^.]*`--backup-id`[^.]*migration again", flat)
    assert "on-call clinical lead first" in flat and "nobody is paged" in flat
    assert "backup-restore.md#before-the-services-start-again" in text and "backup-restore.md#choose-the-point" in text
    # the older release starts only after the database fits it
    assert text.index("pg-restore --wipe") < text.index("docker compose up -d --force-recreate")
    assert "migrations/versions" in text and (REPO / "migrations/versions").is_dir()


def test_a_rollback_with_a_restore_starts_the_services_in_the_order_of_the_backup_runbook():
    """A plain start of everything would open Caddy with the erased accounts and the old passwords alive (WS-03.F7)."""
    text = _part("Rollback")
    steps = re.split(r"\n(?=\d\. )", text.split("\n### ", 1)[0])
    schema, leave, restore, start = steps[1], steps[2], steps[4], steps[5]
    assert "/opt/solace.old/scripts/restore_list.py" in schema     # the older release must have the commands
    assert (leave.index("docker compose stop caddy") < leave.index("scripts.restore_list --since <TIME_BEFORE_THE_START>")
            < leave.index("backup backup-now")) and "backup-restore.md#choose-the-point" in leave
    assert "--force-recreate" not in restore and re.search(r"[Ss]kip step 5", _flat(restore))
    assert _flat(start).startswith("5. **Without a restore:**")
    way = text.split("\n### When the new release keeps Postgres from starting\n", 1)[1]
    assert "scripts.restore_list --since <TIME_BEFORE_THE_START>" in way and "umask 077" in way


def test_the_rollback_keeps_the_newer_secrets():
    text = _part("Rollback")
    copy = "cp -a /opt/solace.failed/deploy/secrets/. /opt/solace/deploy/secrets/"
    assert copy in text and "ever render the older file" in _flat(text)
    assert text.index("mv /opt/solace.old /opt/solace") < text.index(copy) < text.index("docker compose up -d --force-recreate")


@pytest.mark.parametrize("doc", [*DOCS, "infrastructure/aws-staging/DEPLOY.md", "docs/runbooks/secrets.md"])
def test_docs_name_the_secrets_mechanism_in_use(doc):
    assert not re.search(r"aws secretsmanager|get-secret-value|ssm get-parameter", _read(doc), re.I), doc
    if doc in ("docs/STAGING-BRINGUP.md", "infrastructure/aws-staging/DEPLOY.md"):
        assert "sops" in _read(doc).lower(), doc


@pytest.mark.parametrize("doc", [*DOCS, OVERVIEW, "system-design/README.md"])
def test_relative_links_resolve(doc):
    base = (REPO / doc).parent
    for target in re.findall(r"\]\(([^)#:]+)(?:#[^)]*)?\)", _read(doc)):
        assert (base / target).exists(), (doc, target)


def test_the_design_folder_says_that_it_is_design_intent():
    head = _flat(_read("system-design/README.md").split("\n## ", 1)[0])
    assert "design intent" in head and "MVP-ISSUE-REGISTER.md" in head and "✅ Complete" not in _read("system-design/README.md")


def test_every_legacy_setting_that_nothing_uses_is_marked(registry):
    readers = collect_env_readers([REPO / "src", REPO / "services"])
    marked = {v.name for v in registry if v.notes.startswith(UNUSED)}
    unread = {v.name for v in registry if v.group == "legacy" and not v.retired and v.name not in readers}
    assert unread and unread <= marked, sorted(unread - marked)
    assert READ_BY_NAME_ONLY <= marked, sorted(READ_BY_NAME_ONLY - marked)
    # no mark on a name that a service uses: apart from the list above, the scan finds no reader of a marked name
    assert sorted(marked - READ_BY_NAME_ONLY) == sorted(marked - READ_BY_NAME_ONLY - set(readers))
    assert {"FERNET_FIELD_KEY", "USER_SERVICE_FIELD_ENCRYPTION_KEY"} <= marked


def test_every_mark_names_the_task_that_waits_for_the_owner(registry):
    marked = [v for v in registry if v.notes.startswith(UNUSED)]
    assert marked and all("WS-12.13" in v.notes for v in marked)
    assert not any(v.retired for v in marked)


def test_the_contract_notes_say_what_holds_today(registry):
    notes = {v.name: v.notes for v in registry}
    assert "refuses" in notes["WEAVIATE_ENABLED"] and "strict" in notes["WEAVIATE_ENABLED"].lower()
    for name in ("AUTH_ALGORITHM", "AUTH_ACCEPT_LEGACY_HS256"):
        assert notes[name].startswith("development only"), name


def test_the_checklist_points_at_the_one_copy_of_the_rollback():
    """Its own steps rendered the older secrets and restored with no target time (WS-03.F6)."""
    text = _read("docs/release/PRR.md").split("\n## Rollback steps", 1)[1].split("\n## ", 1)[0]
    assert "(../runbooks/deploy.md#rollback)" in text
    assert not re.search(r"^ *\d+\. ", text, re.M) and "Render the secrets again" not in text
    flat = _flat(text)
    assert re.search(r"[Nn]ever render the older secrets file", flat)
    assert re.search(r"`--target-time`[^.]*before the first start of the new release", flat)
    assert "- [ ] The rollback steps above were rehearsed on the host. Ruling:" in text


def test_the_rollback_goes_on_when_the_new_release_keeps_postgres_from_starting():
    """Step 1 asks a running database, and a faulty release can be what keeps it from running (WS-03.F6)."""
    rollback = _part("Rollback")
    title = "### When the new release keeps Postgres from starting"
    assert "(#when-the-new-release-keeps-postgres-from-starting)" in rollback.split("\n2. ", 1)[0]
    way = rollback.split(f"\n{title}\n", 1)[1].split("\n### ", 1)[0]
    flat = _flat(way)
    assert re.search(r"[Dd]o step 3 first", flat) and re.search(r"before step 4 or 5", flat)
    block = [line for lines in _blocks(way) for line in lines]
    order = ["cd /opt/solace", "export SOLACE_IMAGE_TAG=<PREVIOUS_TAG>", "docker compose up -d --wait postgres",
             "SELECT version_num FROM alembic_version", 'grep "^SCHEMA_HEAD" /opt/solace/src/',
             "docker compose run --rm backup backup-now", "FROM erasure_requests"]
    at = [next(i for i, line in enumerate(block) if needle in line) for needle in order]
    assert at == sorted(at), block
    # the release before is in /opt/solace by now, and /opt/solace.old is gone
    assert not any("/opt/solace.old" in line or "--force-recreate" in line for line in block)
    # nothing but the database starts, and it is a service that waits for no other
    services = yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    assert "depends_on" not in services["postgres"]
    path = "src/solace_infrastructure/database/schema_check.py"
    assert (REPO / path).is_file() and f"/opt/solace/{path}" in way


def test_the_secrets_runbook_says_which_of_the_fixed_keys_protects_stored_data():
    row, = (line for line in _read("docs/runbooks/secrets.md").splitlines()
            if line.startswith("|") and "**Do not change**" in line)
    why = row.split("**Do not change**", 1)[1]
    assert "Only `ENCRYPTION_SEARCH_HASH_SALT` protects stored data" in why
    assert re.search(r"[Nn]othing reads `FERNET_FIELD_KEY` and `USER_SERVICE_FIELD_ENCRYPTION_KEY`", why)
    assert re.search(r"nothing is stored under `FERNET_TOKEN_KEY`", why)
    assert re.search(r"older backup asks for", why) and "stored user data would be lost" not in why


def test_the_host_runbook_runs_the_gate_from_a_commit_and_names_the_checklist():
    section = _read("infrastructure/aws-staging/DEPLOY.md").split("\n### 0.5 ", 1)[1].split("\n## ", 1)[0]
    assert "checkpoint tree" not in section and "<tree>" not in section
    assert "artifacts/<commit id>.zip" in section and "gate/<commit id>/" in section
    assert "docs/release/PRR.md" in section


def test_limitations_say_that_no_memory_decay_runs(registry):
    """WS-18.F2: decay runs only when a caller of POST /consolidate or /session/end asks, and nothing calls them."""
    section = _section(_read("docs/KNOWN-LIMITATIONS.md"), "\n### 2.5 ")
    assert "still lose strength" not in section
    assert "No memory decay runs in the pilot" in section and "MEMORY_SERVICE_ENABLE_DECAY_ARCHIVAL" in section
    assert "has no effect" in section
    note = next(e for e in yaml.safe_load(_read("deploy/env/env-contract.yaml"))["variables"]
                if e["name"] == "MEMORY_SERVICE_ENABLE_DECAY_ARCHIVAL")["notes"]
    assert "has no effect" in note
