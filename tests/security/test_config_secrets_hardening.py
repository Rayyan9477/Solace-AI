"""
Phase C config-secrets cluster - structural contract tests.

These lock in the compose / prod-override / .dockerignore / .env hardening for findings
P1-8, P1-9, P2-12, P2-15, P2-16. They are pure file-content assertions (no Docker needed);
real behaviour (fail-fast on a missing secret, per-service ``settings.environment`` binding
under real containers) is Stage-3 / staging verified. The exact bind of each service's
runtime settings class is proven by the per-service tests under each service's tests/ dir.
"""
from __future__ import annotations

import ast
import re
import shutil
from collections.abc import Callable, Mapping
from functools import cache
from pathlib import Path
from types import MappingProxyType

import pytest
import yaml

from deploy.env.registry import load_registry
from scripts.ci import dockerfiles


def _repo_root() -> Path:
    p = Path(__file__).resolve()
    for parent in p.parents:
        if (parent / "docker-compose.yml").exists():
            return parent
    raise AssertionError("docker-compose.yml not found walking up from test file")


REPO = _repo_root()
BASE = (REPO / "docker-compose.yml").read_text(encoding="utf-8")
PROD = (REPO / "docker-compose.prod.yml").read_text(encoding="utf-8")
_COMPOSE_FILES = ("docker-compose.yml", "docker-compose.prod.yml")


# ---------------------------------------------------------------------------
# P1-9 - base compose env-var names must MATCH each service's runtime settings
#        env_prefix, and must be overridable (${VAR:-development}).
# ---------------------------------------------------------------------------

def test_p1_9_memory_environment_var_is_correct_and_overridable():
    # runtime gate: MemoryServiceAppSettings(env_prefix="MEMORY_").environment
    assert "MEMORY_ENVIRONMENT: ${ENVIRONMENT:-development}" in BASE
    # the old name bound nothing and must be gone
    assert "MEMORY_SERVICE_ENV:" not in BASE


def test_p1_9_notification_env_var_is_correct_and_overridable():
    # runtime gate: ServiceConfig(env_prefix="NOTIFICATION_SERVICE_").env
    assert "NOTIFICATION_SERVICE_ENV: ${ENVIRONMENT:-development}" in BASE
    # must no longer be a bare, non-overridable literal
    assert "NOTIFICATION_SERVICE_ENV: development" not in BASE


def test_p1_9_analytics_env_var_is_correct_and_overridable():
    # runtime gate: ServiceConfig(env_prefix="ANALYTICS_SERVICE_").env
    assert "ANALYTICS_SERVICE_ENV: ${ENVIRONMENT:-development}" in BASE
    assert "ANALYTICS_SERVICE_ENV: development" not in BASE


def test_p1_9_prod_pins_the_three_gates_to_global_environment():
    # prod override wires each gate to the global ENVIRONMENT so a single
    # ENVIRONMENT=production in .env.prod drives all three (defence in depth vs a
    # forgotten per-service var), with a fail-fast :? guard.
    assert "MEMORY_ENVIRONMENT: ${ENVIRONMENT:?" in PROD
    assert "NOTIFICATION_SERVICE_ENV: ${ENVIRONMENT:?" in PROD
    assert "ANALYTICS_SERVICE_ENV: ${ENVIRONMENT:?" in PROD


# ---------------------------------------------------------------------------
# P1-8 - prod compose must set/enforce the global ENVIRONMENT and AUDIT_HMAC_KEY
#        with fail-fast ${VAR:?} guards.
# ---------------------------------------------------------------------------

def test_p1_8_global_environment_guarded_in_prod():
    assert "ENVIRONMENT: ${ENVIRONMENT:?" in PROD


def _strict_secret_is_a_file_without_a_fallback(source: str) -> None:
    """MVP-349: strict replaces the dev content of a secret by a host file, so a missing one fails the deploy:
    compose cannot start a container whose file does not exist, and no line of an env file stands in for it."""
    config = yaml.load(PROD, Loader=_ComposeLoader)["configs"][source]  # noqa: S506 (a SafeLoader)
    assert config == {"file": f"${{SOLACE_SECRETS_DIR:?SOLACE_SECRETS_DIR must be set}}/{source}"}
    assert f"  {source}: !override" in PROD and f"${{{source}" not in PROD


def test_p1_8_audit_hmac_key_guarded_in_prod():
    assert "AUDIT_HMAC_KEY_FILE: /run/secrets/AUDIT_HMAC_KEY" in BASE
    _strict_secret_is_a_file_without_a_fallback("AUDIT_HMAC_KEY")


# ---------------------------------------------------------------------------
# P2-12 - orchestrator behind Caddy needs TRUSTED_PROXY_HOPS=1.
# ---------------------------------------------------------------------------

def test_p2_12_trusted_proxy_hops_set_in_prod():
    orchestrator = PROD.split("\n  orchestrator-service:\n", 1)[1].split("\n  user-service:\n", 1)[0]
    assert '      TRUSTED_PROXY_HOPS: "1"\n' in orchestrator


# ---------------------------------------------------------------------------
# P2-16 - Weaviate must fail the prod deploy on a missing/default API key.
# ---------------------------------------------------------------------------

def test_p2_16_weaviate_api_key_guarded_in_prod():
    # one file for the server's allowed key and the client's
    assert "AUTHENTICATION_APIKEY_ALLOWED_KEYS_FILE: /run/secrets/WEAVIATE_API_KEY" in BASE
    assert "WEAVIATE_API_KEY_FILE: /run/secrets/WEAVIATE_API_KEY" in BASE
    _strict_secret_is_a_file_without_a_fallback("WEAVIATE_API_KEY")


# ---------------------------------------------------------------------------
# P2-15 - .dockerignore excludes .env from all build contexts; debug is off by default.
# ---------------------------------------------------------------------------

def test_p2_15_dockerignore_excludes_env():
    dockerignore = REPO / ".dockerignore"
    assert dockerignore.exists(), ".dockerignore must exist at repo root (single shared build context)"
    lines = {ln.strip() for ln in dockerignore.read_text(encoding="utf-8").splitlines()}
    assert ".env" in lines


_CODE_GLOBS = ("services/*/src/**/*.py", "src/**/*.py")
_DOCKERFILE_GLOBS = ("services/*/Dockerfile", "docker/*.Dockerfile")
_DEBUG_OFF = frozenset({"", "0", "false", "f", "no", "n", "off"})
_DEBUG_LEVELS = frozenset({"DEBUG", "TRACE", "NOTSET"})  # NOTSET logs everything
_DEBUG_ARGUMENTS = re.compile(
    r"(?<![\w-])(--reload|--debug|--log-level[\s=]+(?:debug|trace))(?![\w-])", re.IGNORECASE)
_ASSIGNMENT = re.compile(r"(?<![\w-])([A-Za-z_]\w*)=([^\s;&|()]*)")
# innermost ${NAME}, ${NAME-default}, ${NAME:?message}, ...; "$$" is compose's literal dollar
_INTERPOLATION = re.compile(r"(?<!\$)\$\{([A-Za-z_]\w*)(?:(:?[-+?])([^${}]*))?\}")
_UNBRACED = re.compile(r"(?<!\$)\$([A-Za-z_]\w*)")


def _committed_default(value: object, known: Mapping[str, str] = MappingProxyType({})) -> str:
    """What a value renders to when the operator sets nothing; ``known`` holds a Dockerfile's own variables."""
    text = str(value).lower() if isinstance(value, bool) else "" if value is None else str(value)

    def render(match: re.Match[str]) -> str:
        name, operator, alternative = match.groups()
        if operator and operator[-1] == "+":
            return alternative  # never the variable's own value; it applies as soon as the source is set
        return known.get(name) or (alternative if operator and operator[-1] == "-" else "")

    found = 1
    while found:
        text, found = _INTERPOLATION.subn(render, text)
    return text.strip().strip("'\"").strip()


def _turns_debug_on(name: str, value: object) -> bool:
    name, text = name.upper(), _committed_default(value)
    if "DEBUG" in name or name.endswith("_RELOAD"):  # UVICORN_RELOAD is uvicorn's --reload
        return text.lower() not in _DEBUG_OFF
    return name.endswith("LOG_LEVEL") and text.upper() in _DEBUG_LEVELS


def _env_file_pairs(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip().removeprefix("export ").strip()
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            yield name.strip(), re.split(r"\s#", value, maxsplit=1)[0]


class _ComposeLoader(yaml.SafeLoader):
    """SafeLoader that reads through compose's merge tags, so their content is still inspected."""


def _construct_tagged(loader: yaml.SafeLoader, node: yaml.Node):
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node)


for _tag in ("!override", "!reset"):
    _ComposeLoader.add_constructor(_tag, _construct_tagged)


def _compose_findings(path: Path):
    # S506: _ComposeLoader is a SafeLoader
    config = yaml.load(path.read_text(encoding="utf-8"), Loader=_ComposeLoader)  # noqa: S506
    for service in config["services"].values():
        build = service.get("build")
        for variables in (service.get("environment"), build.get("args") if isinstance(build, dict) else None):
            if isinstance(variables, list):  # a bare "NAME" entry has no committed value
                variables = dict(entry.partition("=")[::2] for entry in variables)
            yield from (name for name, value in (variables or {}).items() if _turns_debug_on(name, value))
        for key in ("command", "entrypoint"):
            # "$$" is the container shell's own "$", so its ${NAME:-default} is resolved too
            yield from _argv_findings(service.get(key), lambda text: _committed_default(text.replace("$$", "$")))


def _argv_findings(argv: object, render: Callable[[str], str]):
    """Debug flags and ``NAME=value`` assignments in a start command (a list, a string or None)."""
    text = " ".join(map(str, argv)) if isinstance(argv, list) else str(argv or "")
    text = re.sub(r"[\"'\\]", "", render(text))
    yield from _DEBUG_ARGUMENTS.findall(text)
    yield from (name for name, value in _ASSIGNMENT.findall(text) if _turns_debug_on(name, value))


def _dockerfile_findings(path: Path):
    """ARG and ENV values, CMD and ENTRYPOINT of every stage, since a later stage can inherit an earlier one."""
    known: dict[str, str] = {}

    def render(text: str) -> str:
        return _committed_default(_UNBRACED.sub(r"${\1}", text), known)

    for line in dockerfiles._logical_lines(path.read_text(encoding="utf-8")):
        instruction, argument = (*line.split(None, 1), "")[:2]
        if instruction.upper() in ("ARG", "ENV"):
            for name, value in dockerfiles._parse_env(argument).items():
                known[name] = render(value)
                if _turns_debug_on(name, known[name]):
                    yield name
        elif instruction.upper() in ("CMD", "ENTRYPOINT"):
            yield from _argv_findings(dockerfiles._exec_form(argument), render)


def _names_debug_level(node: ast.AST) -> bool:
    """``"DEBUG"``, ``LogLevel.DEBUG`` or ``logging.DEBUG`` anywhere in an expression."""
    return any(isinstance(part, ast.Constant) and str(part.value).strip().upper() in _DEBUG_LEVELS
               or isinstance(part, ast.Attribute) and part.attr in _DEBUG_LEVELS for part in ast.walk(node))


def _field_turns_debug_on(name: str, default: ast.expr | None) -> bool:
    """A class field; a debug field must default to a literal off value."""
    if isinstance(default, ast.Call):  # Field(default=...), Field(default_factory=...) or Field(...)
        keywords = {k.arg: k.value for k in default.keywords}
        default = keywords.get("default", keywords.get("default_factory", default.args[0] if default.args else None))
    if "debug" in name.lower():
        return not isinstance(default, ast.Constant) or _turns_debug_on(name, default.value)
    return name.lower().endswith("log_level") and default is not None and _names_debug_level(default)


def _call_findings(call: ast.Call):
    """``debug=True`` or ``log_level="DEBUG"`` passed literally, and a debug default of an environment read."""
    for keyword in call.keywords:
        name = keyword.arg or ""
        if isinstance(keyword.value, ast.Constant):
            if _turns_debug_on(name, keyword.value.value):
                yield name
        elif isinstance(keyword.value, ast.Attribute) and name.lower().endswith("log_level"):
            if keyword.value.attr in _DEBUG_LEVELS:
                yield name
    reader = getattr(call.func, "attr", getattr(call.func, "id", None))
    if reader in ("getenv", "get", "setdefault") and len(call.args) == 2:
        name, default = (getattr(arg, "value", None) if isinstance(arg, ast.Constant) else None for arg in call.args)
        if isinstance(name, str) and _turns_debug_on(name, default):
            yield name


@cache  # the mutation cases scan the same sources again and again
def _source_findings(source: str) -> tuple[str, ...]:
    if not re.search(r"debug|log_level|reload", source, re.IGNORECASE):
        return ()
    tree = ast.parse(source)
    # Direct runs only (`python main.py`): images and compose start uvicorn on the app object.
    direct_run = {id(node) for block in tree.body
                  if isinstance(block, ast.If) and ast.unparse(block.test) == "__name__ == '__main__'"
                  for node in ast.walk(block)}
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            found += [field.target.id for field in node.body
                      if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name)
                      and _field_turns_debug_on(field.target.id, field.value)]
        elif isinstance(node, ast.Call):
            found += _call_findings(node)
            found += ["reload" for keyword in node.keywords
                      if keyword.arg == "reload" and id(node) not in direct_run
                      and isinstance(keyword.value, ast.Constant) and keyword.value.value]
    return tuple(found)


def _code_default_findings(path: Path):
    """Debug, log level and reload defaults written in the code."""
    yield from _source_findings(path.read_text(encoding="utf-8"))


def _debug_findings(root: Path) -> list[str]:
    """``file: variable`` for every committed source that turns debug on (names only, no values)."""
    contract = "deploy/env/env-contract.yaml"
    found = [(".env.example", name) for name, value in _env_file_pairs(root / ".env.example")
             if _turns_debug_on(name, value)]
    found += [(contract, row.name) for row in load_registry(root / contract)
              if any(_turns_debug_on(row.name, v) for v in (row.dev_default, row.strict_default, row.example))]
    found += [(name, variable) for name in _COMPOSE_FILES for variable in _compose_findings(root / name)]
    found += [(path.relative_to(root).as_posix(), variable)
              for patterns, scan in ((_CODE_GLOBS, _code_default_findings), (_DOCKERFILE_GLOBS, _dockerfile_findings))
              for pattern in patterns for path in sorted(root.glob(pattern))
              for variable in scan(path)]
    return [f"{name}: {variable}" for name, variable in found]


def test_p2_15_env_debug_disabled():
    # P2-15 is proven from committed sources only; a developer's .env is private and never opened.
    findings = _debug_findings(REPO)
    assert not findings, "a committed source turns debug on: " + "; ".join(findings)


def _copy_committed_sources(dst: Path) -> Path:
    sources = [REPO / name for name in (".env.example", "deploy/env/env-contract.yaml", *_COMPOSE_FILES)]
    sources += [path for pattern in (*_CODE_GLOBS, *_DOCKERFILE_GLOBS) for path in REPO.glob(pattern)]
    for source in sources:
        target = dst / source.relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return dst


def _mutate(root: Path, name: str, old: str, new: str) -> None:
    path = root / name
    text = path.read_text(encoding="utf-8")
    assert old in text, f"mutation anchor missing in {name}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def _contract_row(**fields: str) -> str:
    body = ", ".join(f"{key}: {value}" for key, value in fields.items())
    return f"variables:\n  - {{services: [safety-service], group: legacy, {body}}}\n"


@pytest.mark.parametrize(
    ("name", "old", "new", "variable"),
    [
        (".env.example", "ENVIRONMENT=", "DEBUG=true\nENVIRONMENT=", "DEBUG"),
        (".env.example", "ENVIRONMENT=", "export SAFETY_DEBUG='1'\nENVIRONMENT=", "SAFETY_DEBUG"),
        (".env.example", "ENVIRONMENT=", "LOG_LEVEL=debug\nENVIRONMENT=", "LOG_LEVEL"),
        ("deploy/env/env-contract.yaml", "variables:\n",
         _contract_row(name="SAFETY_DEBUG", dev_default='"true"'), "SAFETY_DEBUG"),
        ("deploy/env/env-contract.yaml", "variables:\n",
         _contract_row(name="MEMORY_DEBUG", source="MEMORY_DEBUG", strict_default='"on"'), "MEMORY_DEBUG"),
        ("docker-compose.yml", "\n  safety-service:\n",
         "\n  zz-mutant:\n    environment:\n      SAFETY_DEBUG: ${SAFETY_DEBUG:-true}\n  safety-service:\n",
         "SAFETY_DEBUG"),
        ("docker-compose.yml", "x-app-environment: &app-env\n",
         "x-app-environment: &app-env\n  DEBUG: ${A:-${B-yes}}\n", "DEBUG"),
        ("docker-compose.prod.yml", "\nservices:\n",
         "\nservices:\n  zz-mutant:\n    environment:\n      - THERAPY_DEBUG=true\n", "THERAPY_DEBUG"),
        ("docker-compose.prod.yml", "\nservices:\n",
         "\nservices:\n  zz-mutant:\n    command: [uvicorn, app, --reload]\n", "--reload"),
        ("services/safety_service/src/main.py", "debug: bool = Field(default=False)",
         "debug: bool = Field(default=True)", "debug"),
    ],
    ids=["env-debug", "env-export-quoted", "env-log-level", "contract-dev", "contract-strict",
         "base-default", "base-anchor-nested", "prod-list", "prod-reload", "code-default"],
)
def test_p2_15_debug_turned_on_is_reported(tmp_path, name, old, new, variable):
    root = _copy_committed_sources(tmp_path)
    assert _debug_findings(root) == []
    _mutate(root, name, old, new)
    findings = _debug_findings(root)
    assert any(finding.startswith(f"{name}: ") and finding.endswith(variable) for finding in findings), findings


_SAFETY_MAIN = "services/safety_service/src/main.py"
_SAFETY_DOCKERFILE = "services/safety_service/Dockerfile"
_SHARED_SPEC = "src/solace_infrastructure/runtime/spec.py"
_LOG_LEVEL_FIELD = 'log_level: str = Field(default="INFO")'


def _mutant(setting: str) -> str:
    return f"\nservices:\n  zz-mutant:\n    {setting}\n"


@pytest.mark.parametrize(
    ("name", "old", "new", "variable"),
    [
        # a compose command gets the flag from an interpolation default, an inline assignment or a build arg
        ("docker-compose.yml", "\nservices:\n", _mutant("command: uvicorn x --log-level ${L:-debug}"),
         "--log-level debug"),
        ("docker-compose.prod.yml", "\nservices:\n",
         _mutant('command: [uvicorn, x, "--log-level=${A:-${B-Debug}}"]'), "--log-level=Debug"),
        ("docker-compose.yml", "\nservices:\n", _mutant("entrypoint: uvicorn x ${FLAGS:---reload}"), "--reload"),
        ("docker-compose.yml", "\nservices:\n",
         _mutant("command: [sh, -c, 'uvicorn x --log-level \"$${L:-debug}\"']"), "--log-level debug"),
        ("docker-compose.yml", "\nservices:\n",
         _mutant("command: sh -c 'SAFETY_DEBUG=\"${D:-true}\" exec uvicorn x'"), "SAFETY_DEBUG"),
        ("docker-compose.yml", "\nservices:\n", _mutant("build: {context: ., args: {APP_DEBUG: '1'}}"), "APP_DEBUG"),
        ("docker-compose.yml", "\nservices:\n", _mutant("environment: {LOG_LEVEL: NOTSET}"), "LOG_LEVEL"),
        # code defaults, in a service and in the shared runtime
        (_SAFETY_MAIN, _LOG_LEVEL_FIELD, 'log_level: str = Field(default="DEBUG")', "log_level"),
        (_SAFETY_MAIN, _LOG_LEVEL_FIELD, 'log_level: str = "trace"', "log_level"),
        (_SAFETY_MAIN, _LOG_LEVEL_FIELD, "log_level: LogLevel = Field(default=LogLevel.DEBUG)", "log_level"),
        (_SAFETY_MAIN, _LOG_LEVEL_FIELD, 'log_level: str = Field(default_factory=lambda: "DEBUG")', "log_level"),
        (_SAFETY_MAIN, "debug=_SETTINGS.debug", "debug=True", "debug"),
        (_SAFETY_MAIN, "log_level=_SETTINGS.log_level", 'log_level="DEBUG"', "log_level"),
        (_SAFETY_MAIN, "reload=settings.debug", "reload=True", "reload"),
        (_SAFETY_MAIN, "debug=_SETTINGS.debug", 'debug=os.getenv("SAFETY_DEBUG", "true")', "SAFETY_DEBUG"),
        (_SHARED_SPEC, "debug: bool = False", "debug: bool = True", "debug"),
        (_SHARED_SPEC, 'log_level: str = "INFO"', 'log_level: str = "DEBUG"', "log_level"),
        # the image: ENV, ARG, CMD and ENTRYPOINT
        (_SAFETY_DOCKERFILE, "SERVICE_NAME=safety-service", "SERVICE_NAME=safety-service SAFETY_DEBUG=true",
         "SAFETY_DEBUG"),
        (_SAFETY_DOCKERFILE, "USER appuser\n", "ENV LOG_LEVEL debug\nUSER appuser\n", "LOG_LEVEL"),
        (_SAFETY_DOCKERFILE, "USER appuser\n", "ARG FLAG=1\nENV SAFETY_DEBUG=${FLAG}\nUSER appuser\n", "SAFETY_DEBUG"),
        (_SAFETY_DOCKERFILE, '"--log-level", "warning"', '"--log-level", "debug"', "--log-level debug"),
        (_SAFETY_DOCKERFILE, '"--proxy-headers"', '"--proxy-headers", "--reload"', "--reload"),
        (_SAFETY_DOCKERFILE, "USER appuser\n",
         "ENV LEVEL=debug\nUSER appuser\nCMD uvicorn x --log-level $LEVEL\n", "--log-level debug"),
        (_SAFETY_DOCKERFILE, 'ENTRYPOINT ["/app/docker/entrypoint.sh"]',
         'ENTRYPOINT ["env", "SAFETY_DEBUG=true", "/app/docker/entrypoint.sh"]', "SAFETY_DEBUG"),
        ("docker/migrate.Dockerfile", "USER appuser\n", "ENV DEBUG=1\nUSER appuser\n", "DEBUG"),
        # ":+" and "+" give the alternative, not the variable's own value, once the variable is set
        (_SAFETY_DOCKERFILE, "USER appuser\n", "ARG A=1\nENV LOG_LEVEL=${A:+debug}\nUSER appuser\n", "LOG_LEVEL"),
        (_SAFETY_DOCKERFILE, "USER appuser\n", "ARG A=0\nENV SAFETY_DEBUG=${A+1}\nUSER appuser\n", "SAFETY_DEBUG"),
        (_SAFETY_DOCKERFILE, "USER appuser\n",
         "ENV A=1\nUSER appuser\nCMD uvicorn x ${A:+--reload}\n", "--reload"),
        # uvicorn reads each option from UVICORN_<OPTION> too, so this is --reload in another form
        ("docker-compose.yml", "\nservices:\n", _mutant("environment: {UVICORN_RELOAD: 'true'}"), "UVICORN_RELOAD"),
        ("docker-compose.prod.yml", "\nservices:\n", _mutant("environment: [UVICORN_RELOAD=1]"), "UVICORN_RELOAD"),
        ("docker-compose.yml", "\nservices:\n",
         _mutant("command: sh -c 'UVICORN_RELOAD=${R:-yes} exec uvicorn x'"), "UVICORN_RELOAD"),
        (_SAFETY_DOCKERFILE, "USER appuser\n", "ENV UVICORN_RELOAD=true\nUSER appuser\n", "UVICORN_RELOAD"),
        (".env.example", "ENVIRONMENT=", "UVICORN_RELOAD=true\nENVIRONMENT=", "UVICORN_RELOAD"),
        ("deploy/env/env-contract.yaml", "variables:\n",
         _contract_row(name="UVICORN_RELOAD", dev_default='"true"'), "UVICORN_RELOAD"),
    ],
    ids=["command-default", "command-list-nested", "entrypoint-default", "command-shell-default", "command-assignment",
         "build-arg", "env-notset", "field-log-level", "field-bare-trace", "field-enum", "field-factory", "spec-debug",
         "spec-log-level", "run-reload", "getenv-default", "shared-spec-debug", "shared-spec-log-level",
         "image-env", "image-env-legacy", "image-arg", "image-cmd-level", "image-cmd-reload", "image-cmd-variable",
         "image-entrypoint", "migrate-image-env", "image-set-alternative", "image-plus-alternative",
         "image-cmd-alternative", "base-reload", "prod-reload-list", "command-reload-assignment", "image-reload",
         "env-reload", "contract-reload"],
)
def test_p2_15_debug_in_a_start_command_code_default_or_image_is_reported(tmp_path, name, old, new, variable):
    root = _copy_committed_sources(tmp_path)
    assert _debug_findings(root) == []
    _mutate(root, name, old, new)
    assert f"{name}: {variable}" in _debug_findings(root)


@pytest.mark.parametrize(
    ("name", "old", "new"),
    [
        ("docker-compose.yml", "\nservices:\n",
         _mutant("command: sh -c 'DEBUG=${D:-false} uvicorn x --log-level ${L:-info} --reload-dir y'")),
        (_SAFETY_MAIN, "debug=_SETTINGS.debug", "debug=False"),
        (_SAFETY_DOCKERFILE, "USER appuser\n",
         "ARG FLAG=false\nENV SAFETY_DEBUG=$FLAG LOG_LEVEL=info\nUSER appuser\n"),
        (_SAFETY_DOCKERFILE, "USER appuser\n", "ARG A=1\nENV SAFETY_DEBUG=${A:+false}\nUSER appuser\n"),
        ("docker-compose.yml", "\nservices:\n",
         _mutant("environment: {UVICORN_RELOAD: 'false', HOT_RELOAD_ENABLED: 'true'}")),
    ],
    ids=["command", "code", "image", "image-alternative", "reload"],
)
def test_p2_15_debug_off_commands_code_and_images_are_not_reported(tmp_path, name, old, new):
    root = _copy_committed_sources(tmp_path)
    _mutate(root, name, old, new)
    assert _debug_findings(root) == []


@pytest.mark.parametrize("value", ["false", "0", "off", "${SAFETY_DEBUG:-false}", "${SAFETY_DEBUG}", "''"])
def test_p2_15_debug_off_values_are_not_reported(tmp_path, value):
    root = _copy_committed_sources(tmp_path)
    _mutate(root, "docker-compose.yml", "\nservices:\n",
            f"\nservices:\n  zz-mutant:\n    environment:\n      SAFETY_DEBUG: {value}\n")
    assert _debug_findings(root) == []
