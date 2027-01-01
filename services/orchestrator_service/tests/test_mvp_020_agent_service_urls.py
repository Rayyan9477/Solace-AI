"""MVP-020: agents read SERVICE_*_SERVICE_URL (what compose sets); strict boots refuse localhost peers."""
from __future__ import annotations
import ast
import pathlib
import re
import pytest
from services.orchestrator_service.src.agents.assessment_agent import AssessmentAgentSettings
from services.orchestrator_service.src.agents.diagnosis_agent import DiagnosisAgentSettings
from services.orchestrator_service.src.agents.personality_agent import PersonalityAgentSettings
from services.orchestrator_service.src.agents.therapy_agent import TherapyAgentSettings

PEERS = {"SERVICE_SAFETY_SERVICE_URL": "http://safety-service:8002", "SERVICE_THERAPY_SERVICE_URL": "http://therapy-service:8006",
         "SERVICE_DIAGNOSIS_SERVICE_URL": "http://diagnosis-service:8004", "SERVICE_MEMORY_SERVICE_URL": "http://memory-service:8005",
         "SERVICE_PERSONALITY_SERVICE_URL": "http://personality-service:8007"}
AGENTS = [
    pytest.param(TherapyAgentSettings, "THERAPY", "SERVICE_THERAPY_SERVICE_URL", "http://localhost:8006", id="therapy"),
    pytest.param(DiagnosisAgentSettings, "DIAGNOSIS", "SERVICE_DIAGNOSIS_SERVICE_URL", "http://localhost:8004", id="diagnosis"),
    pytest.param(AssessmentAgentSettings, "ASSESSMENT", "SERVICE_DIAGNOSIS_SERVICE_URL", "http://localhost:8004", id="assessment"),
    pytest.param(PersonalityAgentSettings, "PERSONALITY", "SERVICE_PERSONALITY_SERVICE_URL", "http://localhost:8007", id="personality"),
]


@pytest.fixture
def compose_env(monkeypatch):
    for k, v in PEERS.items():
        monkeypatch.setenv(k, v)
    for k in ("THERAPY", "DIAGNOSIS", "PERSONALITY", "ASSESSMENT"):
        monkeypatch.delenv(f"ORCHESTRATOR_{k}_AGENT_SERVICE_URL", raising=False)


def _refusal(environment: str) -> str:
    from solace_infrastructure.runtime import StartupDependencyError
    from services.orchestrator_service.src.infrastructure.clients import assert_peer_endpoints
    with pytest.raises(StartupDependencyError) as exc:
        assert_peer_endpoints(environment)
    return str(exc.value)


def test_mvp_020_agents_read_compose_service_urls(compose_env):
    assert TherapyAgentSettings().service_url == "http://therapy-service:8006"
    assert DiagnosisAgentSettings().service_url == "http://diagnosis-service:8004"
    assert AssessmentAgentSettings().service_url == "http://diagnosis-service:8004"
    assert PersonalityAgentSettings().service_url == "http://personality-service:8007"


@pytest.mark.parametrize("settings,name,variable,default", AGENTS)
def test_mvp_020_legacy_agent_url_names_are_retired(monkeypatch, settings, name, variable, default):
    monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv(f"ORCHESTRATOR_{name}_AGENT_SERVICE_URL", "http://legacy:1")
    assert settings().service_url == default
    assert settings(service_url="http://argument:2").service_url == "http://argument:2"


@pytest.mark.parametrize("settings,name,variable,default", AGENTS)
def test_mvp_020_a_bare_service_url_never_wins_over_the_compose_name(compose_env, monkeypatch, settings, name, variable, default):
    monkeypatch.setenv("SERVICE_URL", "http://stray:1")
    assert settings().service_url == PEERS[variable]


# The assessment agent has no other setting.
@pytest.mark.parametrize("settings,variable,field", [
    pytest.param(TherapyAgentSettings, "ORCHESTRATOR_THERAPY_AGENT_ENABLE_HOMEWORK", "enable_homework", id="therapy"),
    pytest.param(DiagnosisAgentSettings, "ORCHESTRATOR_DIAGNOSIS_AGENT_ENABLE_DIFFERENTIAL", "enable_differential", id="diagnosis"),
    pytest.param(PersonalityAgentSettings, "ORCHESTRATOR_PERSONALITY_AGENT_ENABLE_STYLE_ADAPTATION", "enable_style_adaptation",
                 id="personality"),
])
def test_mvp_020_other_agent_settings_keep_their_prefix(monkeypatch, settings, variable, field):
    monkeypatch.setenv(variable, "false")
    assert getattr(settings(), field) is False


@pytest.mark.parametrize("env", ["production", "staging"])
def test_mvp_020_strict_boot_refuses_localhost_peers(monkeypatch, env):
    for k in PEERS:
        monkeypatch.delenv(k, raising=False)
    reason = _refusal(env)
    assert [k for k in PEERS if k not in reason] == []


def test_mvp_020_strict_boot_accepts_compose_peers(compose_env):
    from services.orchestrator_service.src.infrastructure.clients import assert_peer_endpoints
    assert assert_peer_endpoints("production") is None


@pytest.mark.parametrize("variable", list(PEERS))
def test_mvp_020_strict_boot_names_only_the_peer_that_is_missing(compose_env, monkeypatch, variable):
    monkeypatch.delenv(variable)
    reason = _refusal("production")
    assert [k for k in PEERS if k in reason] == [variable]


@pytest.mark.parametrize("url", [
    "http://localhost:8005", "http://LOCALHOST:8005", "http://localhost.:8005", "http://127.0.0.1:8005", "http://127.0.0.2:8005",
    "http://[::1]:8005", "http://0.0.0.0:8005", "", "memory-service:8005", "//memory-service:8005", "http://:8005", "http://[broken",
    "http://127.1:8005", "http://2130706433:8005", "http://0x7f.1:8005", "http://0:8005", "http://[::ffff:127.0.0.1]:8005",
    "http://[::ffff:0.0.0.0]:8005",
])
def test_mvp_020_strict_boot_refuses_a_url_that_names_no_other_host(compose_env, monkeypatch, url):
    monkeypatch.setenv("SERVICE_MEMORY_SERVICE_URL", url)
    assert "SERVICE_MEMORY_SERVICE_URL" in _refusal("production")


@pytest.mark.parametrize("url", [
    # httpx sends a login as Basic auth, in place of the service token.
    "http://svc:pw@memory-service:8005", "http://svc@memory-service:8005", "http://@memory-service:8005",
    # The API path would land in the query or the fragment.
    "http://memory-service:8005?x=1", "http://memory-service:8005?", "http://memory-service:8005#x", "http://memory-service:8005#",
    # No request can be made.
    " http://memory-service:8005", "http://memory-service:8005 ", "http://memory-service:8005\n", "http://memory\t-service:8005",
    "http://memory-service:abc", "http://memory-service:99999", "http://memory-service:-1", "http://memory-service:0",
    "http://memory service:8005", "http://memory-service,other:8005", "http://${MEMORY_HOST}:8005", "http://memory..service:8005",
    "http://%6cocalhost:8005", "http://memory-service\\x:8005", "'http://memory-service:8005'", "http://loc\u0430lhost:8005",
])
def test_mvp_020_strict_boot_refuses_a_url_that_the_clients_cannot_use(compose_env, monkeypatch, url):
    monkeypatch.setenv("SERVICE_MEMORY_SERVICE_URL", url)
    reason = _refusal("production")
    assert [k for k in PEERS if k in reason] == ["SERVICE_MEMORY_SERVICE_URL"]


@pytest.mark.parametrize("url", [
    "https://memory-service:8005", "https://memory.internal.example", "http://memory-service", "http://memory-service:8005/",
    "http://gateway:8080/memory", "HTTP://Memory_Service:8005", "http://memory.internal.example.:8005", "http://10.0.4.17:8005",
    "http://[fd00::17]:8005",
])
def test_mvp_020_strict_boot_accepts_every_plain_url_of_another_host(compose_env, monkeypatch, url):
    from services.orchestrator_service.src.infrastructure.clients import assert_peer_endpoints
    monkeypatch.setenv("SERVICE_MEMORY_SERVICE_URL", url)
    assert assert_peer_endpoints("production") is None


def test_mvp_020_strict_boot_accepts_https_peers(monkeypatch):
    from services.orchestrator_service.src.infrastructure.clients import assert_peer_endpoints
    for k, v in PEERS.items():
        monkeypatch.setenv(k, v.replace("http://", "https://"))
    assert assert_peer_endpoints("production") is None


def test_mvp_020_the_refusal_quotes_no_url(compose_env, monkeypatch):
    monkeypatch.setenv("SERVICE_MEMORY_SERVICE_URL", "http://someone:hunter2@localhost:8005")
    assert "hunter2" not in _refusal("production")


def test_mvp_020_a_strict_bare_environment_is_enough(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("SERVICE_MEMORY_SERVICE_URL", raising=False)
    assert "SERVICE_MEMORY_SERVICE_URL" in _refusal("development")


@pytest.mark.parametrize("env", ["development", "test"])
def test_mvp_020_dev_and_test_boot_on_the_defaults(monkeypatch, env):
    from services.orchestrator_service.src.infrastructure.clients import assert_peer_endpoints
    monkeypatch.setenv("ENVIRONMENT", env)
    for k in PEERS:
        monkeypatch.delenv(k, raising=False)
    assert assert_peer_endpoints(env) is None


def test_orchestrator_clients_use_versioned_provider_prefixes():
    # moved here from WS-05.7's tests/alignment check (WS-05 request 15): the agents and the graph nodes name the paths
    src = pathlib.Path(__file__).resolve().parents[1] / "src"
    paths = [n.value for package in ("agents", "langgraph") for source in sorted((src / package).glob("*.py"))
             for n in ast.walk(ast.parse(source.read_text(encoding="utf-8")))
             if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith("/api/")]
    providers = {p.split("/")[3] for p in paths}
    assert providers == {"safety", "therapy", "diagnosis", "memory", "personality"}, "a provider's paths were not found"
    assert [p for p in paths if not re.match(r"^/api/v1/(safety|therapy|diagnosis|memory|personality)/", p)] == []
