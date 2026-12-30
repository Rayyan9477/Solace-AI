"""D-04: strict LLM traffic goes only to Bedrock with a deploy-time model id; the fake-LLM endpoint and the Portkey and
direct Anthropic keys never reach a strict container; no container is given static AWS credentials."""
import re

import pytest

from deploy.env.registry import DENIED_NAMES, LLM_SERVICES
from tests.deploy.conftest import REPO

STATIC_AWS = {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE",
              "AWS_BEARER_TOKEN_BEDROCK"}   # botocore also signs Bedrock calls with this static API key
DEV_ONLY = ("BEDROCK_ENDPOINT_URL", "LLM_PORTKEY_API_KEY", "LLM_PORTKEY_GATEWAY_URL", "LLM_ANTHROPIC_API_KEY")
PROFILED = {"weaviate", "mailhog", "kafka-ui"}   # services behind a compose profile; a plain render leaves them out
OBSERVABILITY = "docker-compose.observability.yml"   # WS-04.7's strict fragment, rendered once the file exists

def _all_containers(render, profile, **kwargs):
    """{service: environment} of every container a stack of this profile can start, whatever --profile is given."""
    fragments = (OBSERVABILITY,) if profile == "strict" and (REPO / OBSERVABILITY).is_file() else ()
    services = render(profile, profiles=("*",), fragments=fragments, **kwargs).services
    assert PROFILED <= set(services), profile   # the guards below must see them
    return {s: d.get("environment") or {} for s, d in services.items()}

def test_llm_services_and_denied_names(registry):
    assert set(LLM_SERVICES) == {"orchestrator-service", "safety-service", "therapy-service",
                                 "diagnosis-service", "personality-service"}
    assert STATIC_AWS <= set(DENIED_NAMES)
    # every IF-02 LLM row goes to exactly LLM_SERVICES, so the registry's service set and the tuple cannot drift
    assert {v.name: set(v.services) for v in registry if v.group == "llm" and set(v.services) != set(LLM_SERVICES)} == {}

@pytest.mark.parametrize("environment", ["staging", "production"])
def test_strict_routes_every_llm_service_to_bedrock(render, environment):
    r = render("strict", environment=environment,
               overrides={"LLM_PROVIDER": "portkey", "BEDROCK_ENDPOINT_URL": "http://fake-llm:8080",
                          "BEDROCK_MODEL_ID": "synthetic-model-id-not-real"})
    for svc in LLM_SERVICES:
        env = r.services[svc]["environment"]
        assert env["LLM_PROVIDER"] == "bedrock", svc
        assert env["BEDROCK_MODEL_ID"] == "synthetic-model-id-not-real", svc
        assert env["BEDROCK_REGION"] == "us-east-1" and env["BEDROCK_TIMEOUT_SECONDS"] == "20", svc
        assert not [k for n in DEV_ONLY for k in (n, f"{n}_FILE") if env.get(k)], svc

def test_strict_render_without_a_model_id_keeps_the_llm_off(render):
    r = render("strict", drop=["BEDROCK_MODEL_ID"])
    for svc in LLM_SERVICES:
        env = r.services[svc]["environment"]
        assert (env["BEDROCK_MODEL_ID"], env["LLM_PHI_EGRESS_APPROVED"]) == ("", "false"), svc

def test_dev_can_point_bedrock_at_the_fake_llm(render):
    r = render("dev", environment="development",
               overrides={"LLM_PROVIDER": "bedrock", "BEDROCK_ENDPOINT_URL": "http://fake-llm:8080"})
    for svc in LLM_SERVICES:
        env = r.services[svc]["environment"]
        assert (env["LLM_PROVIDER"], env["BEDROCK_ENDPOINT_URL"]) == ("bedrock", "http://fake-llm:8080"), svc

def test_dev_defaults_keep_portkey_and_no_endpoint(render):
    r = render("dev", environment="development", drop=["LLM_PROVIDER", "BEDROCK_ENDPOINT_URL", "BEDROCK_MODEL_ID"])
    for svc in LLM_SERVICES:
        env = r.services[svc]["environment"]
        assert env["LLM_PROVIDER"] == "portkey" and env["BEDROCK_ENDPOINT_URL"] == "", svc
        assert env["BEDROCK_MODEL_ID"] == "", svc   # X-08: compose commits no model id, not even as a dev default

@pytest.mark.parametrize("profile", ["dev", "strict"])
def test_no_container_is_given_static_aws_credentials(render, registry, profile):
    containers = _all_containers(render, profile, overrides={n: "synthetic-not-a-key" for n in STATIC_AWS})
    leaked = {s: sorted(STATIC_AWS & set(env)) for s, env in containers.items()}
    assert {s: v for s, v in leaked.items() if v} == {}
    assert not STATIC_AWS & ({v.name for v in registry} | {v.source for v in registry})
    example = (REPO / ".env.example").read_text(encoding="utf-8")
    assert [n for n in STATIC_AWS if re.search(rf"^{n}=", example, re.M)] == []

def test_strict_drops_operator_values_for_the_dev_only_names(render):
    # a dev env file reused on a strict host: the names are absent, not only empty
    containers = _all_containers(render, "strict", overrides={
        n: "http://synthetic.invalid" if n.endswith("_URL") else "synthetic-not-a-key" for n in DEV_ONLY})
    leaked = {s: sorted(set(DEV_ONLY) & set(env)) for s, env in containers.items()}
    assert {s: v for s, v in leaked.items() if v} == {}

def test_only_the_llm_services_get_provider_settings(render):
    names = {"LLM_PROVIDER", "BEDROCK_REGION", "BEDROCK_MODEL_ID", "BEDROCK_TIMEOUT_SECONDS"}
    for profile, environment in (("dev", "development"), ("strict", "production")):
        containers = _all_containers(render, profile, environment=environment)
        assert {s for s, env in containers.items() if names & set(env)} == set(LLM_SERVICES), profile

def test_no_model_id_is_committed(registry):
    # X-08: the model id is chosen at deploy; the example is a placeholder no Bedrock id can match
    placeholder = "REPLACE_AT_DEPLOY_FROM_LIST_FOUNDATION_MODELS"
    rows = [v for v in registry if "BEDROCK_MODEL_ID" in (v.name, v.source)]
    assert [(v.dev_default, v.strict_default, v.example, v.required_in_strict) for v in rows] == [("", None, placeholder, False)]
    # the line is blank, so a copied file keeps the LLM off and fails startup once egress is approved (WS-09.4),
    # instead of passing that check with a placeholder
    assert "\nBEDROCK_MODEL_ID=\n" in (REPO / ".env.example").read_text(encoding="utf-8")

@pytest.mark.parametrize(("profile", "environment"), [("dev", "development"), ("strict", "production")])
def test_ws09_f7_the_request_settings_reach_every_llm_service(render, registry, profile, environment):
    """The defaults of the code, which every present model takes, and what the operator sets for another model."""
    from services.shared.infrastructure.llm_client import BedrockSettings
    default = {"BEDROCK_SEND_TEMPERATURE": "false", "BEDROCK_EFFORT": "", "BEDROCK_REASONING_TOKENS": "2000"}
    chosen = {"BEDROCK_SEND_TEMPERATURE": "true", "BEDROCK_EFFORT": "low", "BEDROCK_REASONING_TOKENS": "500"}
    fields = BedrockSettings.model_fields
    assert (fields["send_temperature"].default, fields["effort"].default, fields["reasoning_tokens"].default) == (False, "", 2000)
    rows = {v.name: v for v in registry if v.name in default}
    assert {name: row.dev_default for name, row in rows.items()} == default
    unset = render(profile, environment=environment, drop=list(default))
    for expected, rendered in ((default, unset), (chosen, render(profile, environment=environment, overrides=chosen))):
        for svc in LLM_SERVICES:
            env = rendered.services[svc]["environment"]
            assert {name: env.get(name) for name in default} == expected, svc

def test_ws09_f7_the_room_of_the_safety_assessor_can_be_set(render, registry):
    # The ruling of WS-12.5 names this remedy for a cut assessment, so the variable has to reach the container.
    from services.safety_service.src.ml.llm_assessor import LLMAssessorConfig
    [row] = [v for v in registry if v.name == "LLM_ASSESSOR_MAX_TOKENS"]
    assert row.services == ("safety-service",) and row.dev_default == str(LLMAssessorConfig.model_fields["max_tokens"].default)
    for overrides, expected in (({}, "300"), ({"LLM_ASSESSOR_MAX_TOKENS": "600"}, "600")):
        env = render("strict", overrides=overrides).services["safety-service"]["environment"]
        assert env.get("LLM_ASSESSOR_MAX_TOKENS") == expected

def test_ws09_f7_the_model_check_asks_with_the_shape_of_our_client():
    """DEPLOY.md 0.4 tries a model with the limits that the callers really send, and without a sampling setting."""
    from services.orchestrator_service.src.agents.chat_agent import ChatAgentSettings
    from services.safety_service.src.ml.llm_assessor import LLMAssessorConfig
    from services.shared.infrastructure.llm_client import BedrockSettings, LLMClientSettings
    text = (REPO / "infrastructure/aws-staging/DEPLOY.md").read_text(encoding="utf-8")
    section = text.split("\n### 0.4 ", 1)[1].split("\n### ", 1)[0]
    room = BedrockSettings.model_fields["reasoning_tokens"].default
    supervisor = (REPO / "services/orchestrator_service/src/langgraph/supervisor.py").read_text(encoding="utf-8")
    [intent] = re.findall(r"max_tokens=(\d+)", supervisor)
    limits = [int(intent), LLMAssessorConfig.model_fields["max_tokens"].default,
              ChatAgentSettings.model_fields["max_response_length"].default, LLMClientSettings.model_fields["max_tokens"].default]
    assert [int(n) for n in re.findall(r"^ask (\d+)", section, re.M)] == [limit + room for limit in limits]
    call = section.split("ask() {", 1)[1].split("\n}", 1)[0]
    assert "temperature" not in call and "--system" in call and "stopReason" in call
    assert all(name in section for name in ("BEDROCK_SEND_TEMPERATURE", "BEDROCK_EFFORT", "BEDROCK_REASONING_TOKENS", "end_turn"))
