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


def test_limitations_say_what_has_to_be_done_before_the_service_grows():
    """WS-04.F6: nothing warns before Redis is full, and what it holds is sessions, the risk of a person and revoked tokens."""
    prod = _read("docker-compose.prod.yml").split("\n  redis:\n", 1)[1].split("\n\n", 1)[0]
    assert "memory: 512M" in prod and "maxmemory" not in "".join(p.read_text(encoding="utf-8") for p in REPO.glob("docker-compose*.yml"))
    text = _flat(_section(_read("docs/KNOWN-LIMITATIONS.md"), "### 4.5"))
    for needle in ("Redis", "512 MB", "no alert", "no limit", "therapy sessions", "revoked", "before the service grows beyond the pilot"):
        assert needle in text, needle


def test_limitations_say_that_no_dashboard_is_provisioned():
    assert sorted(p.name for p in (REPO / "infrastructure/grafana/provisioning").iterdir()) == ["datasources"]
    text = _flat(_section(_read("docs/KNOWN-LIMITATIONS.md"), "### 4.4"))
    assert "Dashboards are not provisioned" in text and "dashboards" in text and "error line" in text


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
    upgrade, = (b for b in _blocks(_part("Upgrade")) if "docker compose up -d --force-recreate --no-build" in b)
    time, = (i for i, line in enumerate(upgrade) if line.startswith("date -u +%Y-%m-%dT%H:%M:%SZ"))
    assert time < upgrade.index("docker compose up -d --force-recreate --no-build")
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
    run, = (i for i, line in enumerate(restore) if line.startswith("docker compose run --rm --quiet-build pg-restore --wipe --target-time "))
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
             "docker compose run --rm --quiet-build backup backup-now", "FROM erasure_requests"]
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


# --- What the final round found (WS-12.F7) ---------------------------------------------------------------------------

USER_README = "services/user-service/README.md"
SAFETY_README = "services/safety_service/README.md"


def _contract(service):
    """The settings that the env contract gives ``service``, without those that it calls unused."""
    rows = yaml.safe_load(_read("deploy/env/env-contract.yaml"))["variables"]
    return {row["name"] for row in rows if service in row["services"] and not str(row.get("notes")).startswith(UNUSED)}


def _sources(service):
    return {p.relative_to(REPO / service).as_posix(): p.read_text(encoding="utf-8")
            for p in (REPO / service / "src").rglob("*.py")}


def _listed_settings(text, title):
    """The names that open the items of the section about the settings."""
    names = [name for item in re.findall(r"^- ((?:`[A-Z][A-Z0-9_]+`(?:, | and )?)+)", text.split(title, 1)[1].split("\n## ", 1)[0], re.M)
             for name in re.findall(r"`([^`]+)`", item)]
    assert len(names) >= 8
    return names


def test_limitations_say_what_the_clear_times_of_a_chat_give_away():
    """WS-10.F1: the text of a checkpoint is encrypted; the times are not, and rows of two tables can be put together by them."""
    table = _read("migrations/versions/016_orchestrator_threads.py")
    assert all(re.search(rf"^\s+{column} +\S", table, re.M) for column in ("user_id", "created_at", "last_turn_at"))
    text = _section(_read("docs/KNOWN-LIMITATIONS.md"), "### 3.5")
    for needle in ("`orchestrator_threads`", "`created_at` and `last_turn_at`", "`ts`", "crisis handler ran", "`crisis_alerts`",
                   "accepted for the pilot"):
        assert needle in text, needle


# What the log filter leaves readable, each form with a synthetic value. One that gets masked leaves this list and 4.6.
_READABLE = {
    "a date as MM-DD-YYYY with hyphens": "04-17-1990", "`MRN=`": "MRN=12345678", "`?mrn=`": "?mrn=12345678",
    "`555 - 867 - 5309`": "555 - 867 - 5309", "`tel0044...`": "tel00442079460123",
    "an address whose domain has letters outside ASCII": "jane@b\u00fccher.example",
    "a card number joined by plus signs": "card=4111+1111+1111+1111",
    "a plus sign, a space and eight digits": "+ 29012345", "a plus sign, a country code, a full stop": "+ 45.12345678",
}
_MASKED = ("04/17/1990", "1990-04-17", "MRN: 12345678", "555-867-5309")


def test_limitations_name_what_the_log_filter_leaves_readable():
    from solace_security.phi_protection import LogEventSanitizer, PHISanitizer

    def shown(text):
        return LogEventSanitizer(PHISanitizer()).sanitize_event({"path": text})["path"] == text

    assert not [text for text in _MASKED if shown(text)]
    text = _section(_read("docs/KNOWN-LIMITATIONS.md"), "### 4.6")
    wrong = [name for name, value in _READABLE.items() if (name in text) != shown(value)]
    assert wrong == [] and "31 days" in text


def test_limitations_say_that_one_orchestrator_runs():
    """tests/test_mvp_170 of the orchestrator holds the Dockerfile and the compose files to one process."""
    text = _section(_read("docs/KNOWN-LIMITATIONS.md"), "### 3.9")
    for needle in ("exactly one orchestrator process", "--scale orchestrator-service=2`", "at the same time", "watch",
                   "POST-MVP-BACKLOG.md"):
        assert needle in text, needle
    row, = (line for line in _read("docs/POST-MVP-BACKLOG.md").splitlines() if line.startswith("| More than one orchestrator |"))
    for needle in ("advisory lock", "sticky", "test_mvp_170_one_orchestrator_process_is_deployed"):
        assert needle in row, needle


def test_the_open_items_name_the_day_on_which_each_accepted_advisory_ends():
    """The gate turns red on that day with no change of the code (scripts/ci/supply_chain.py)."""
    entries = yaml.safe_load(_read("scripts/ci/accepted_vulns.yaml"))["accepted"]
    row, = (line for line in _read("docs/mvp/OPEN-ITEMS.md").splitlines() if "accepted_vulns.yaml" in line)
    days = {str(entry["expires"]) for entry in entries}
    assert days and not [day for day in days if day not in row] and "| `open` |" in row


def test_the_open_item_about_unscreened_messages_names_what_is_left():
    from services.orchestrator_service.src.websocket import MAX_MESSAGE_LENGTH
    from solace_infrastructure.runtime.spec import ServiceRuntimeSpec
    from solace_security.rate_limit import _REFUSED_BODY_SECONDS

    row, = (line for line in _read("docs/mvp/OPEN-ITEMS.md").splitlines() if line.startswith("| R-16 |"))
    frame = re.search(r'"--ws-max-size", "(\d+)"', _read("services/orchestrator_service/Dockerfile")).group(1)
    body = ServiceRuntimeSpec.__dataclass_fields__["max_request_body_bytes"].default // 1024**2
    assert "over 8 KB" not in row and "gets no resources and no page" not in row and MAX_MESSAGE_LENGTH == 4000
    for needle in (f"over {frame} bytes", f"over {body} MiB", "no JSON", "11.10", f"takes over {_REFUSED_BODY_SECONDS:g} s to arrive",
                   "a long message or a batch while another one of the same user is still being screened, or while all places"):
        assert needle in row, needle


def test_the_list_for_the_owner_names_what_nothing_uses():
    """AUD-WS-10-6 and AUD-WS-01-2. Nothing is deleted before the owner's word; what is gone leaves the list."""
    task = _read("docs/superpowers/plans/2026-10-18-mvp-remediation/WS-12-safety-detection-lexicon.md").split(
        "### Task WS-12.13:", 1)[1].split("\n### Task ", 1)[0]
    listed = task.split("**Also for the owner's word", 1)[1].split("\n\n- [ ] **Step 1", 1)[0]
    unused = {
        "services/orchestrator_service/src/agents/safety_agent.py": (
            "SafetyServiceClient", "trigger_escalation", "enable_escalation", "escalation_threshold",
            "include_resources_threshold", "fallback_on_service_error"),
        "services/orchestrator_service/src/langgraph/graph_builder.py": (
            "enable_safety_precheck", "enable_safety_postcheck", "enable_parallel_processing", "max_iterations",
            "safety_timeout_ms", "agent_timeout_ms"),
        "requirements.in": ("langchain-anthropic", "flashtext"),
        "services/user-service/src/auth.py": ("AuthenticationService",),
        "services/user-service/src/infrastructure/token_service.py": ("generate_password_reset_token",),
        "services/user-service/src/infrastructure/encryption_service.py": ("EncryptionService",),
        "services/user-service/src/domain/service.py": ("get_on_call_clinicians",),
    }
    for path, names in unused.items():
        assert path in listed, path
        source = _read(path)
        for name in names:
            assert f"`{name}`" in listed and name in source, (path, name)
    assert "WS-12.13" in next(line for line in _read("docs/mvp/OPEN-ITEMS.md").splitlines() if "Say whether" in line)


def test_the_user_service_readme_lists_only_settings_that_it_reads():
    text, sources = _read(USER_README), _sources("services/user-service")
    read = _contract("user-service") | set(collect_env_readers([REPO / "services/user-service/src"]))
    names = _listed_settings(text, "\n## Environment Variables")
    code = "".join(source for name, source in sources.items() if name != "src/config.py")
    unknown = [name for name in names if name not in read]
    no_effect = [name for name in names if name.startswith("SECURITY_") and name != "SECURITY_JWT_SECRET"
                 and f".security.{name.removeprefix('SECURITY_').lower()}" not in code]
    assert (unknown, no_effect) == ([], [])
    assert {"POSTGRES_HOST", "REDIS_URL", "KAFKA_BOOTSTRAP_SERVERS", "USER_SERVICE_FRONTEND_URL",
            "SERVICE_NOTIFICATION_SERVICE_URL"} <= set(names)
    assert not re.search(r"\bDB_HOST|\bREDIS_HOST|KAFKA_TOPIC_USERS|SECURITY_PASSWORD_MIN_LENGTH", text)


def test_the_user_service_readme_lists_the_events_that_it_publishes():
    from solace_events import schemas

    made = {name for path in ("service.py", "erasure.py")
            for name in re.findall(r"\b(\w+KafkaEvent)\(", _read(f"services/user-service/src/domain/{path}"))}
    published = {getattr(schemas, name).model_fields["event_type"].default for name in made}
    text = _read(USER_README).split("\n## Domain Events", 1)[1].split("\n## ", 1)[0]
    assert published == {"user.deleted", "user.consent_changed"}
    assert set(re.findall(r"^- `(user\.[a-z_.]+)`", text, re.M)) == published


def test_the_user_service_readme_describes_the_sign_in_of_today():
    minutes = re.search(r"^PASSWORD_RESET_TTL_MINUTES = (\d+)", _read("services/user-service/src/password_reset.py"), re.M).group(1)
    raw = _read(USER_README)
    text = _flat(raw)
    for needle in (f"{minutes} minutes", "`password_reset.py`", "`mfa.py`", "(../../docs/api/auth.md)", "sha256", "second factor",
                   "no route uses its tokens", "erasure"):
        assert needle in text, needle
    for gone in ("1-hour", "generate_password_reset_token", "refresh_access_token", "soft delete", "Soft delete",
                 "comprehensive tests", "94.30%"):
        assert gone not in text, gone
    assert "token_service." not in "".join(s for n, s in _sources("services/user-service").items() if not n.endswith("token_service.py"))
    for name in re.findall(r"`((?:infrastructure/|domain/)?[a-z_]+\.py)`", raw):
        assert (REPO / "services/user-service/src" / name).is_file(), name


def test_the_safety_service_readme_names_the_routes_and_the_bodies_of_the_service():
    import json

    from services.safety_service.src import api

    text = _read(SAFETY_README)
    routes = {f"{method} /api/v1/safety{route.path}": route for route in api.router.routes for method in route.methods}
    named = set(re.findall(r"^\| `((?:GET|POST) /api/v1/safety/[^`]+)` \|", text, re.M))
    assert named == set(routes)
    assert set(re.findall(r"/api/v1/safety/[a-z/-]+", text)) == {name.split(" ", 1)[1] for name in routes}
    bodies = re.findall(r"^(POST /api/v1/safety/\S+)\n(?:.+\n)*\n(\{\n(?:.+\n)+?\})", text, re.M)
    assert {name for name, _ in bodies} >= {f"POST /api/v1/safety/{path}" for path in ("check", "detect-crisis", "escalate")}
    for name, body in bodies:
        model = routes[name].body_field.field_info.annotation
        sent = json.loads(body)
        assert not set(sent) - set(model.model_fields), name
        model.model_validate(sent)
    port = re.search(r"SERVICE_PORT=(\d+)", _read("services/safety_service/Dockerfile")).group(1)
    assert set(re.findall(r"(?<![\w-])80\d\d(?![\w-])", text)) == {port}


def test_the_safety_service_readme_claims_only_what_runs():
    raw = _read(SAFETY_README)
    text = _flat(raw)
    for gone in ("SMS", "load balancing", "394", "Production-ready", "Transformer", "spaCy", "VADER", "Contraindication check",
                 "Clinician pool", "<10ms"):
        assert gone not in text, gone
    for needle in ("`solace_clinical`", "can only raise", "notification-service", "does not contact anybody", "CLINICAL-VALIDATION.md",
                   "`service:read:safety`", "`service:escalate`", "No route calls these modules"):
        assert needle in text, needle
    assert not [name for name in _listed_settings(raw, "\n## Settings") if name not in _contract("safety-service")]
    code = "".join(p.read_text(encoding="utf-8") for root in ("src/solace_infrastructure", "src/solace_events", "services/safety_service/src")
                   for p in (REPO / root).rglob("*.py"))
    metrics = set(re.findall(r"`((?:solace_|safety_|crisis_|escalations_|layer_)\w+_(?:total|seconds))`", text))
    assert metrics and not [name for name in metrics if name not in code]
    for name in re.findall(r"`(src/[a-z_/]+(?:\.py)?)`", raw):
        assert (REPO / "services/safety_service" / name).exists(), name
    from services.safety_service.src import events

    made = set(re.findall(r"\b([A-Z]\w+Event)\(", _read("services/safety_service/src/domain/service.py")))
    published = {getattr(events, name).model_fields["event_type"].default.value for name in made}
    published = {name.replace("safety.check.completed", "safety.assessment.completed") for name in published}  # its name in Kafka
    assert len(published) >= 4 and set(re.findall(r"`(safety\.[a-z_.]+)`", text)) == published


def test_the_safety_service_readme_says_which_texts_have_a_limit_and_which_routes_an_audit_row():
    from services.safety_service.src import api

    text = _flat(_read(SAFETY_README))
    posts = {route.path: route for route in api.router.routes if "POST" in route.methods}
    models = {path: route.body_field.field_info.annotation for path, route in posts.items()}
    # The field that each route judges, checks or keeps nothing of. A new route has to be placed here.
    fields = {"/check": "content", "/detect-crisis": "content", "/assess": "messages", "/filter-output": "original_response",
              "/escalate": "reason"}
    limits = {}
    for path, name in fields.items():
        schema = models[path].model_json_schema()["properties"][name]
        limits[path] = schema.get("items", schema).get("maxLength")
    assert set(posts) == set(fields)
    assert limits == {"/check": 10000, "/detect-crisis": 10000, "/assess": 10000, "/filter-output": None, "/escalate": 1000}
    for needle in ("A text of `/check`, `/detect-crisis` and `/assess` has at most 10000 characters", "`/filter-output` has no such limit"):
        assert needle in text, needle
    unaudited = [path for path, route in posts.items() if not route.dependencies]
    assert unaudited == ["/filter-output"] and "Every other route that takes a person's id writes an audit row; `/filter-output` writes none" in text
    source = _read("services/safety_service/src/api.py")
    assert 'logger.info("output_filter_requested", user_id=' in source
    assert "Its log line has the person's id at every call, and its event when it changes a reply." in text
    assert "only its event has the id" not in text


def test_the_safety_service_readme_says_at_which_level_an_escalation_by_hand_pages():
    from services.safety_service.src.domain.escalation import EscalationPriority

    assert {one.value for one in EscalationPriority if one.pages} == {"HIGH", "CRITICAL"}
    raw = _read(SAFETY_README)
    row, = (line for line in raw.splitlines() if line.startswith("| `POST /api/v1/safety/escalate`"))
    assert "by hand, which pages" not in row
    for needle in ("pages at HIGH and CRITICAL only", "`priority_override`", "monitoring summary"):
        assert needle in row, needle
    for needle in ("The text of `reason` is not stored, and no page shows it", "A 201 below HIGH pages nobody"):
        assert needle in _flat(raw), needle


def test_the_user_service_readme_names_every_consent_that_chat_needs():
    source = _read("services/user-service/src/domain/value_objects.py")
    block = re.search(r"^REQUIRED_CONSENTS[^(]*\((.*?)^\)", source, re.M | re.S).group(1)
    names = {re.search(rf'^    {name} = "(\w+)"', source, re.M).group(1) for name in re.findall(r"ConsentType\.(\w+)", block)}
    text = _read(USER_README)
    rule = _flat(text.split("### Consent\n1. ", 1)[1].split("\n2. ", 1)[0])
    assert len(names) == 5 and set(re.findall(r"`([a-z][a-z0-9_]+)`", rule)) == names
    assert "18 or older" in rule and "no birth date" in rule
    assert "chat needs the five required ones" in _flat(text.split("\n## Compliance", 1)[1])
    assert "four required" not in text


def test_the_documents_say_what_an_erasure_leaves_in_the_database():
    """D-24: what a service keeps of an erased account on purpose. No document may promise that nothing is left."""
    assert '"crisis_episodes_pseudonymized"' in _read("services/notification-service/src/domain/erasure.py")
    assert "escalation_repo.pseudonymize_user" in _read("services/safety_service/src/infrastructure/gdpr.py")
    erasure = _read("services/user-service/src/domain/erasure.py")
    assert "is RETAINED, scrubbed of PII" in _flat(erasure) and "``consent_records``: immutable audit trail retained" in erasure
    kept, = (item for item in re.split(r"\n- ", _read("docs/KNOWN-LIMITATIONS.md").split("\n### 2.8 ", 1)[1].split("\n---", 1)[0])
             if item.startswith("**An erased account leaves some rows"))
    kept = _flat(kept)
    for needle in ("`escalations`", "`crisis_alerts`", "pseudonym", "`consent_records`", "`audit_events`", "`users`", "`erasure_requests`",
                   "`personality_erasure_tombstones`", "goes on being paged", "D-24", "X-06"):
        assert needle in kept, needle
    readme = _flat(_read(USER_README))
    assert "its rows and those of the other services go" not in readme and "Every service erases its data and" not in readme
    for section in (_read(USER_README).split("### User Account", 1)[1].split("\n### ", 1)[0],
                    _read(USER_README).split("\n## Compliance", 1)[1].split("\n## ", 1)[0]):
        for needle in ("consent", "audit trail", "pseudonym", "D-24", "KNOWN-LIMITATIONS.md"):
            assert needle in _flat(section), needle
    safety = _flat(_read(SAFETY_README))
    assert "the service erases its data on" not in safety
    assert "the escalation records stay, under a pseudonym (D-24)" in safety
    deletion = _read("docs/api/auth.md").split("### `DELETE /api/v1/users/me`", 1)[1].split("\n### ", 1)[0]
    assert "KNOWN-LIMITATIONS.md" in deletion and "pseudonym" in deletion


# Every table of the migrations, by what an erasure does with its rows. A new table has to be placed here.
_KEPT_BY_AN_ERASURE = {
    "users", "consent_records", "audit_events", "erasure_requests", "personality_erasure_tombstones", "escalations", "crisis_alerts",
}
# The rows with the user id go. Those of the messages about an open episode that are sent afterwards have its pseudonym and stay.
_KEPT_OF_LATER_PAGES = {"notifications", "delivery_attempts"}
_KEPT_UNTIL_SENT = {"event_outbox", "event_dead_letter"}  # a crisis page that no clinician got yet, and for a time afterwards
_ERASED = {
    "user_preferences", "clinician_patient_assignments", "account_tokens", "user_mfa_factors", "mfa_recovery_codes",
    "password_reset_tokens", "oauth_accounts", "registration_admissions",
    "safety_events", "safety_assessments", "safety_plans", "risk_factors", "contraindication_checks", "safety_user_risk_state",
    "treatment_plans", "therapy_sessions", "therapy_interventions", "homework_assignments", "outcome_measures",
    "diagnosis_sessions", "diagnosis_symptoms", "diagnosis_hypotheses", "diagnosis_records",
    "memory_records", "memory_user_profiles", "session_summaries", "therapeutic_events",
    "personality_profiles", "trait_assessments", "profile_snapshots",
    "risk_alert_windows",
    "orchestrator_threads", "checkpoints", "checkpoint_blobs", "checkpoint_writes",
}
_NAMES_NOBODY = {
    "crisis_alert_ack_tokens", "processed_events", "erasure_service_completions", "checkpoint_migrations",
    "system_configurations", "safety_resources", "clinical_references", "therapy_techniques", "contraindication_rules",
    "rule_alternatives", "rule_prerequisites",
}
_NEVER_WRITTEN = {"audit_logs", "user_notification_preferences", "notification_batches"}


def _tables_of_the_migrations():
    source = "".join(p.read_text(encoding="utf-8") for p in sorted((REPO / "migrations/versions").glob("*.py")))
    return set(re.findall(r'(?:op\.create_table\(\s*"|CREATE TABLE (?:IF NOT EXISTS )?)(\w+)', source))


def _bullets_of_2_8():
    text = _read("docs/KNOWN-LIMITATIONS.md").split("\n### 2.8 ", 1)[1].split("\n---", 1)[0]
    return [_flat(item) for item in re.split(r"\n- ", text)]


def test_2_8_names_every_table_that_keeps_a_row_of_an_erased_account():
    placed = [_KEPT_BY_AN_ERASURE, _KEPT_OF_LATER_PAGES, _KEPT_UNTIL_SENT, _ERASED, _NAMES_NOBODY, _NEVER_WRITTEN]
    assert _tables_of_the_migrations() == set().union(*placed) and sum(map(len, placed)) == len(set().union(*placed))
    kept, = (item for item in _bullets_of_2_8() if item.startswith("**An erased account leaves some rows"))
    assert set(re.findall(r"`([a-z_]+)`", kept)) == _KEPT_BY_AN_ERASURE | _KEPT_OF_LATER_PAGES
    events, = (item for item in _bullets_of_2_8() if item.startswith("**The events of an erased account stay in Kafka"))
    for table in _KEPT_UNTIL_SENT:
        assert f"`{table}`" in events, table


def test_2_8_says_when_the_kept_event_rows_go():
    """Sent or closed only makes a row old enough to go one day; the purge deletes it, by these two times."""
    from solace_events.retention import (
        CRISIS_PAGE_EVENT_TYPES,
        DLQ_RESOLVED_RETENTION,
        OUTBOX_PUBLISHED_RETENTION,
        PROTOCOL_EVENT_TYPES,
    )

    assert CRISIS_PAGE_EVENT_TYPES and PROTOCOL_EVENT_TYPES
    events, = (item for item in _bullets_of_2_8() if item.startswith("**The events of an erased account stay in Kafka"))
    for needle in ("a crisis page that no clinician got yet, with the user id", "the events of the erasure itself",
                   "Each stays until it is sent or a person closes it, and then for up to "
                   f"{OUTBOX_PUBLISHED_RETENTION.days} days more (outbox), or {DLQ_RESOLVED_RETENTION.days} days more "
                   "when it was a dead letter"):
        assert needle in events, needle


def test_2_8_says_what_a_page_after_the_erasure_leaves():
    """A delivery record takes the id that its episode has at that moment, and the erasure looks for the user id only."""
    service = _sources("services/notification-service")
    send = service["src/domain/crisis_paging.py"].split("async def _send(", 1)[1].split("\n    async def ", 1)[0]
    assert "subject_user_id=episode.user_id" in send
    deletes = [line.strip() for text in service.values() for line in text.splitlines()
               if re.search(r"DELETE FROM (?:public\.)?(?:notifications|delivery_attempts)", line)]
    assert deletes == ['deleted = await conn.execute("DELETE FROM notifications WHERE subject_user_id = $1 OR user_id = $1", user_id)']
    assert "deliveries.erase_subject(UUID(user_id))" in service["src/domain/erasure.py"]
    minutes = int(re.search(r"^    second_minutes: int = Field\(default=(\d+)", _read("services/user-service/src/config.py"), re.M).group(1))
    assert minutes % 60 == 0
    kept, = (item for item in _bullets_of_2_8() if item.startswith("**An erased account leaves some rows"))
    for needle in ("sent after the erasure leave their delivery records (`notifications`, `delivery_attempts`) under the same pseudonym",
                   "a hash of the recipient",
                   f"A page that goes out only after the last repeat of the erasure, {minutes // 60} hours after the request, "
                   "opens an episode with the user id itself"):
        assert needle in kept, needle


def test_the_documents_say_that_the_audit_trail_undoes_the_pseudonym():
    """The rows of a page and the episode share the alert id, and an erasure changes neither the id nor an audit row."""
    paging = _read("services/notification-service/src/domain/crisis_paging.py").split("async def _audit_page(", 1)[1].split("\n\n\n", 1)[0]
    for needle in ("resource_id=str(episode.alert_id)", "subject_user_id=str(episode.user_id)", '"level": episode.max_level'):
        assert needle in paging, needle
    erasure = _read("services/notification-service/src/infrastructure/crisis_alert_repository.py")
    assert "UPDATE crisis_alerts SET user_id = $2, pseudonymized_at = $3 WHERE user_id = $1" in erasure
    assert "audit_events_no_update AS ON UPDATE" in _read("migrations/versions/011_audit_trail.py")
    # One pseudonym for both tables, so the way back leads to the escalation records too.
    for path in ("services/notification-service/src/main.py", "services/safety_service/src/domain/escalation.py"):
        assert "import" in _read(path) and "crisis_pseudonym" in _read(path), path
    kept, = (item for item in _bullets_of_2_8() if item.startswith("**An erased account leaves some rows"))
    for needle in ("names each crisis page of the account, with the user id, the number of the episode and its level",
                   "can therefore tell whose episode it is",
                   "The pseudonym hides the person only from somebody who reads the crisis tables alone"):
        assert needle in kept, needle
    said = "the audit trail still ties"
    for name, text in (("user", _read(USER_README).split("\n## Compliance", 1)[1]),
                       ("rule", _read(USER_README).split("### User Account", 1)[1].split("\n### ", 1)[0]),
                       ("safety", _read(SAFETY_README)),
                       ("api", _read("docs/api/auth.md").split("### `DELETE /api/v1/users/me`", 1)[1].split("\n### ", 1)[0]),
                       ("open item", next(row for row in _read("docs/mvp/OPEN-ITEMS.md").splitlines() if row.startswith("| R-15 |")))):
        assert said in _flat(text), name


def test_the_user_service_readme_says_which_rows_hold_a_retired_key():
    """A second factor is under the master key too. A sealed table that is not named here turns this red."""
    sealed = {name for name, source in _sources("services/user-service").items() if "encryption_key_id" in source}
    assert sealed == {"src/infrastructure/postgres_repository.py", "src/infrastructure/mfa_repository.py"}
    rule = _flat(_read(USER_README).split("**Key rotation:**", 1)[1].split("\n\n", 1)[0])
    for needle in ("`users.encryption_key_id`", "`user_mfa_factors.encryption_key_id`",
                   "moves only when the factor is taken off (`scripts/reset_mfa.py`) and set up again", "other services",
                   "(../../docs/runbooks/secrets.md)"):
        assert needle in rule, needle
    # Setting it up again alone moves nothing: a confirmed factor is never replaced.
    assert "It is never replaced" in _read("services/user-service/src/mfa.py") and (REPO / "scripts/reset_mfa.py").exists()


def test_the_user_service_readme_says_where_the_address_of_a_client_is_kept():
    """A consent record has it. The durable audit trail has no column and no detail for it."""
    from solace_security.audit_runtime import ALLOWED_DETAIL_KEYS

    assert not [key for key in ALLOWED_DETAIL_KEYS if key in ("ip", "client_ip") or "address" in key]
    columns = re.findall(r"^            (\w+) ", _read("migrations/versions/011_audit_trail.py"), re.M)
    assert "actor_id" in columns and not [column for column in columns if "address" in column or column == "ip"]
    text = _flat(_read(USER_README).split("\n## Compliance", 1)[1].split("\n## ", 1)[0])
    assert "writes an audit row, with ids and codes only" in text and "with the address of the client" not in text
    assert "a consent record also has the network address and the browser" in text
