"""WS-01.F6: what the first real scan of our images found, and what keeps it out."""
from __future__ import annotations

import http.server
import json
import re
import shutil
import subprocess
import sys
import threading
import tomllib
from datetime import date, timedelta
from pathlib import Path

import pytest
import yaml

from scripts.ci import dockerfiles
from scripts.ci.images import IMAGES, probe_env

ROOT = Path(__file__).resolve().parents[2]
CLOUD = ROOT / "docs/mvp/exec-state/tools/cloud/images"
APP_IMAGES = [i for i in IMAGES if i.module]
SOPS, BACKUP = "deploy/sops/Dockerfile", "deploy/backup/Dockerfile"
SLIM = sorted([*(i.dockerfile for i in IMAGES), SOPS])  # the shipped images on the Debian base
#: The packages of the base that no code of ours uses, and that the scan had findings in.
UNUSED = {"apt", "libapt-pkg7.0", "libseccomp2", "sqv", "libsqlite3-0", "liblastlog2-2"}
#: In no image and in no lock: each has a finding that cannot be fixed at our pins, and nothing of ours needs it.
EXCLUDED = {"orjson": "orjson", "langgraph-sdk": "langgraph_sdk"}
PURGE = re.compile(r"dpkg --purge --force-remove-protected --force-depends ([a-z0-9. -]+)")


def _text(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def _runtime(path: str) -> str:
    """The text of the final stage, from its FROM."""
    return re.split(r"(?m)^(?=FROM )", _text(path))[-1]


# --- the base -----------------------------------------------------------------------------------------------------


def test_one_python_base_for_every_image_and_for_the_cloud_stand_in() -> None:
    pins = {ref for path in (*SLIM, "infrastructure/test/stub-oidc/Dockerfile")
            for ref in dockerfiles.parse(ROOT / path).from_images if ref.startswith("python:")}
    assert len(pins) == 1, pins
    base = pins.pop()
    policy = json.loads((CLOUD / "source-policy.json").read_text(encoding="utf-8"))
    assert f"docker-image://docker.io/library/{base}" in {r["selector"]["identifier"] for r in policy["rules"]}
    assert dockerfiles.parse(CLOUD / "base/Dockerfile").from_images[-1] == base


@pytest.mark.parametrize("path", SLIM)
def test_no_image_installs_a_debian_package_or_curl(path: str) -> None:
    code = "\n".join(line for line in _text(path).splitlines() if not line.lstrip().startswith("#"))
    assert "apt-get" not in code and not re.search(r"\bcurl\b", code)


@pytest.mark.parametrize("path", SLIM)
def test_each_runtime_stage_drops_the_unused_packages_as_root(path: str) -> None:
    stage = _runtime(path)
    purge = PURGE.search(stage)
    assert purge and set(purge[1].split()) == UNUSED
    assert "USER " not in stage[:purge.start()]


@pytest.mark.integration
@pytest.mark.realinfra
def test_the_pinned_base_works_without_the_unused_packages() -> None:
    base = dockerfiles.parse(ROOT / SLIM[0]).from_images[-1]
    purge = PURGE.search(_runtime(SLIM[0]))
    assert purge
    script = "\n".join((
        "set -eu", purge[0], "ldconfig", "echo ---", "dpkg-query -W -f '${Package}\\n'", "echo ---",
        "python -c 'import bz2, ctypes, curses, lzma, readline, ssl, uuid, zlib; ssl.create_default_context()'",
        # the programs of the entry script, and useradd, that miss a library now
        'for f in sh env sed sort cat tr wc groupadd useradd; do ldd "$(command -v $f)"; done | grep "not found" || true'))
    done = subprocess.run(["docker", "run", "--rm", "--network", "none", base, "sh", "-c", script],  # noqa: S603, S607
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    _, installed, rest = done.stdout.split("---\n")
    assert len(installed.split()) > 50 and not UNUSED & set(installed.split())
    assert rest == ""


# --- the healthcheck, without curl ----------------------------------------------------------------------------------


def _healthcheck(path: str) -> str:
    check = dockerfiles.parse(ROOT / path).healthcheck
    assert check
    return check.split(" CMD ", 1)[1]


def _probe(command: str, port: int) -> int:
    # `python` is the one of the image's venv; here it is the one that runs the tests
    return subprocess.run(["sh", "-c", command], env={"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin",
                          "SERVICE_PORT": str(port)}, capture_output=True, timeout=30).returncode


def test_every_service_has_the_same_healthcheck() -> None:
    assert len({_healthcheck(i.dockerfile) for i in APP_IMAGES}) == 1


@pytest.mark.parametrize(("status", "code"), [(200, 0), (404, 1), (500, 1), (503, 1)])
def test_the_healthcheck_reports_the_answer_of_live(status: int, code: int) -> None:
    asked = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            asked.append(self.path)
            self.send_response(status)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    with http.server.HTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            assert _probe(_healthcheck(APP_IMAGES[0].dockerfile), server.server_port) == code
        finally:
            server.shutdown()
        port = server.server_port
    assert asked == ["/live"]
    assert _probe(_healthcheck(APP_IMAGES[0].dockerfile), port) == 1  # nobody listens any more


def test_no_runbook_runs_curl_in_an_image_of_ours() -> None:
    names = "|".join(re.escape(i.name) for i in IMAGES)
    for path in sorted((ROOT / "docs").glob("*.md")) + sorted((ROOT / "docs/runbooks").glob("*.md")):
        hits = re.findall(rf"(?:exec|run) [^\n|]*\b(?:{names}) curl\b", path.read_text(encoding="utf-8"))
        assert hits == [], path.name


# --- orjson and langgraph-sdk ----------------------------------------------------------------------------------------


def test_the_locks_leave_the_unfixable_packages_out() -> None:
    for name in ("requirements.lock", "requirements-dev.lock"):
        pinned = set(re.findall(r"^([A-Za-z0-9][\w.-]*)", _text(name), re.M))
        assert "langgraph" in pinned and not set(EXCLUDED) & pinned, name
    # uv reads this at every compile, so a recompile keeps them out too
    overrides = tomllib.loads(_text("pyproject.toml"))["tool"]["uv"]["override-dependencies"]
    assert sorted(overrides) == sorted(f"{name} ; python_version < '3'" for name in EXCLUDED)


#: what a blocked import raises is what a missing package raises: ImportError
BLOCK = f"import sys; sys.modules.update(dict.fromkeys({[*EXCLUDED.values(), 'sqlite3', '_sqlite3']!r}));"


def _python(code: str, app: Path | None = None, pythonpath: str | None = None) -> subprocess.CompletedProcess:
    env = {"PATH": "/usr/bin:/bin", "ENVIRONMENT": "test", "TELEMETRY_ENABLED": "false", **probe_env(),
           "PYTHONPATH": pythonpath or f"{ROOT}:{ROOT / 'src'}"}
    return subprocess.run([sys.executable, "-c", BLOCK + code], cwd=app or ROOT, env=env, capture_output=True,
                          text=True, timeout=300)


@pytest.mark.parametrize("image", IMAGES, ids=lambda i: i.name)
def test_every_image_imports_without_the_excluded_packages(image, tmp_path: Path) -> None:
    df = dockerfiles.parse(ROOT / image.dockerfile)
    app = dockerfiles.replicate_runtime_layout(df, ROOT, tmp_path / "app", dockerignore=ROOT / ".dockerignore")
    for module in filter(None, (image.module, *image.probes)):
        done = _python(f"import {module}", app, dockerfiles.pythonpath_for(df, app))
        assert done.returncode == 0, done.stderr[-2000:]
    shutil.rmtree(app)


def test_the_libraries_that_wanted_orjson_use_the_standard_library() -> None:
    done = _python("""
import json
import bm25s, langchain_core.tracers.langchain
from bm25s.utils import json_functions
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import StateGraph
from langsmith._internal import _orjson, _serde
deep = []
for _ in range(200):  # nested arrays: what overflows the buffer of orjson.dumps
    deep = [deep]
assert _orjson.loads.__module__ == _orjson.dumps.__module__ == 'langsmith._internal._orjson'
assert json.loads(_serde.dumps_json({'a': deep})) == {'a': deep}
assert json_functions.loads(json_functions.dumps({'a': deep})) == {'a': deep}
""")
    assert done.returncode == 0, done.stderr[-2000:]


def test_no_code_of_ours_imports_an_excluded_package() -> None:
    names = "|".join([*EXCLUDED.values(), "sqlite3", "aiosqlite"])
    hits = [p.relative_to(ROOT).as_posix() for base in ("src", "services", "scripts", "migrations", "infrastructure")
            for p in (ROOT / base).rglob("*.py")
            if re.search(rf"^\s*(?:import|from)\s+(?:{names})\b", p.read_text(encoding="utf-8"), re.M)]
    assert hits == []


# --- the Go programs: built from pinned sources with a fixed Go ---------------------------------------------------------

GO_BASE = re.compile(r"golang:1\.\d+\.\d+-alpine@sha256:[0-9a-f]{64}")


def _go_mod(path: str) -> dict[str, str]:
    return dict(re.findall(r"^\s*(?:require )?([\w./-]+\.[\w./-]+) (v\S+)", _text(path), re.M))


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", text.split("-")[0]))


@pytest.mark.parametrize(("path", "module"), [(SOPS, "deploy/sops"), (BACKUP, "deploy/backup/gosu")])
def test_the_go_programs_are_built_from_a_checked_module_file(path: str, module: str) -> None:
    text = _text(path)
    go = dockerfiles.parse(ROOT / path).from_images[0]
    assert GO_BASE.fullmatch(go) and _version(go.split(":")[1]) >= (1, 27, 5)
    assert f"COPY {module}/go.mod {module}/go.sum " in text
    assert "GONOSUMDB" not in text and "GOFLAGS" not in text and "GONOSUMCHECK" not in text and "GOPROXY" not in text
    sums, wanted = _text(f"{module}/go.sum"), _go_mod(f"{module}/go.mod")
    assert wanted and all(f"{name} {version}/go.mod h1:" in sums for name, version in wanted.items())
    policy = json.loads((CLOUD / "source-policy.json").read_text(encoding="utf-8"))
    assert f"docker-image://docker.io/library/{go}" in {r["selector"]["identifier"] for r in policy["rules"]}


def test_sops_and_age_are_the_pinned_versions_on_fixed_modules() -> None:
    have, tools = _go_mod("deploy/sops/go.mod"), json.loads(_text("deploy/sops/tools.json"))
    assert have["github.com/getsops/sops/v3"] == f"v{tools['sops']['version']}"  # deploy/render_secrets.py checks it
    assert have["filippo.io/age"] == f"v{tools['age']['version']}"
    for name, fixed in {"github.com/go-jose/go-jose/v4": "4.1.6", "golang.org/x/crypto": "0.59.0", "golang.org/x/net": "0.64.0",
                        "golang.org/x/text": "0.41.0", "google.golang.org/grpc": "1.83.2"}.items():
        assert _version(have[name]) >= _version(fixed), name


def test_the_backup_image_upgrades_alpine_and_replaces_gosu() -> None:
    stage = _runtime(BACKUP)
    assert re.search(r"apk upgrade --no-cache && apk add --no-cache gnupg aws-cli", stage)
    assert re.search(r"^COPY --from=\w+ /out/gosu /usr/local/bin/gosu$", stage, re.M)


def test_dependabot_watches_every_module_of_the_go_programs() -> None:
    """All of them are "// indirect" in go.mod, and by default Dependabot raises direct ones only."""
    updates = yaml.safe_load(_text(".github/dependabot.yml"))["updates"]
    go, = (u for u in updates if u["package-ecosystem"] == "gomod")
    assert set(go["directories"]) == {f"/{p.parent.relative_to(ROOT).as_posix()}" for p in (ROOT / "deploy").rglob("go.mod")}
    assert {"dependency-type": "all"} in go["allow"] and "ignore" not in go
    # as a group: with one pull request for each module, the limit of five would hold most of them back
    assert [g["patterns"] for g in go["groups"].values()] == [["*"]]


def test_the_date_of_the_alpine_packages_is_an_input_of_their_layer() -> None:
    from scripts.ci import supply_chain as sc

    stage = _runtime(BACKUP)
    arg, run = stage.index(f"\nARG PACKAGES_DATE={sc.packages_date()}\n"), stage.index("apk upgrade")
    assert arg < run


def test_the_urgent_fix_of_alpine_reaches_the_running_agent() -> None:
    """A build changes the image only; the agent runs on from the old one until its container is replaced."""
    found = 0
    for path in sorted((ROOT / "docs").glob("*.md")) + sorted((ROOT / "docs/runbooks").glob("*.md")):
        for service, rest in re.findall(r"docker compose build --no-cache ([\w-]+)([^`\n]*)", path.read_text(encoding="utf-8")):
            assert rest == f" && docker compose up -d --no-deps {service}", path.name
            found += service == "pg-backup"
    assert found == 1


@pytest.mark.parametrize(("age", "problems"), [(0, 0), (30, 0), (31, 1), (-1, 1)])
def test_the_gate_wants_alpine_packages_of_the_last_30_days(tmp_path: Path, monkeypatch, capsys, age: int, problems: int) -> None:
    from scripts.ci import supply_chain as sc

    today = date(2027, 3, 1)
    monkeypatch.setattr(sc, "packages_date", lambda: today - timedelta(days=age))
    for lock in sc.LOCKS:
        sc.audit_report(tmp_path, lock).write_text(
            json.dumps({"dependencies": [{"name": "httpx", "version": "1", "vulns": []}]}), encoding="utf-8")
    for name in sc.scanned_images():
        sc.scan_report(tmp_path, name).write_text(
            json.dumps({"SchemaVersion": 2, "Results": [{"Class": "os-pkgs"}]}), encoding="utf-8")
    assert sc.run_gate(tmp_path, False, today) == problems
    assert ("PACKAGES_DATE" in capsys.readouterr().out) == bool(problems)
    assert sc.run_gate(tmp_path, True, today) == 0  # --locks-only says nothing about an image


@pytest.mark.parametrize("text", ["FROM a\n", "ARG PACKAGES_DATE=soon\n", "ARG PACKAGES_DATE\n"])
def test_a_backup_image_without_a_date_of_its_packages_is_a_failure(tmp_path: Path, monkeypatch, text: str) -> None:
    from scripts.ci import supply_chain as sc

    (tmp_path / "Dockerfile").write_text(text, encoding="utf-8")
    monkeypatch.setitem(sc.EXTRA_IMAGES, "pg-backup", str(tmp_path / "Dockerfile"))
    with pytest.raises(sc.SupplyChainError):
        sc.packages_date()


# --- the accepted findings ----------------------------------------------------------------------------------------------


def test_no_acceptance_is_left_for_what_is_no_longer_there() -> None:
    from scripts.ci.supply_chain import ACCEPTED, load_acceptances

    assert [a.id for a in load_acceptances(ACCEPTED) if a.target in EXCLUDED] == []


def test_every_acceptance_of_an_image_finding_says_why_it_cannot_be_reached() -> None:
    ours = _image_entries()
    assert all("no fix" in a.reason.lower() and len(a.reason) > 80 for a in ours)
    assert len({(a.id, a.target) for a in ours}) == len(ours)


def _image_entries():
    """The entries of today. An entry goes when Debian fixes its finding, so no test may need one of them, or any."""
    from scripts.ci.supply_chain import ACCEPTED, IMAGE_PREFIX, load_acceptances

    return [a for a in load_acceptances(ACCEPTED) if a.target.startswith(IMAGE_PREFIX)]


def _own_entry():
    """An entry that is in no file, for the rules of the gate that hold whatever is accepted today."""
    from scripts.ci.supply_chain import ANY_IMAGE, Acceptance

    return Acceptance("CVE-2026-1", ANY_IMAGE, "No fix upstream.", "ops", date(2027, 2, 28), "HIGH", ("debian:libc6",))


def _problems(entry, image: str = "user-service", kind: str = "", package: str = "", **vulnerability: str) -> list[str]:
    """What the gate says to a report of Trivy with the finding of this entry, as changed by the arguments."""
    from scripts.ci import supply_chain as sc

    own_kind, own_package = entry.packages[0].split(":", 1)
    found = {"VulnerabilityID": entry.id, "PkgName": package or own_package, "Severity": entry.severity,
             "Status": "affected", **vulnerability}
    report = {"SchemaVersion": 2, "Results": [
        {"Class": "os-pkgs", "Type": kind or own_kind, "Vulnerabilities": [{k: v for k, v in found.items() if v}]}]}
    return sc.gate(sc.parse_trivy(json.dumps(report), f"solace/{image}"), [entry], entry.expires - timedelta(days=1))


def test_an_acceptance_covers_only_the_finding_that_was_judged() -> None:
    for entry in (_own_entry(), *_image_entries()):
        assert _problems(entry) == [], entry.id
        for change in ({"FixedVersion": "9.9-1"}, {"FixedVersion": "9.9-1", "Status": "fixed"}, {"Status": "fixed"},
                       {"Status": ""}, {"Status": "end_of_life"}, {"Severity": "CRITICAL"}, {"package": "openssl"},
                       {"kind": "alpine", "image": "pg-backup"}, {"kind": "python-pkg"}):
            assert len(_problems(entry, **change)) == 1, (entry.id, change)


def test_the_gate_names_the_package_and_the_version_with_the_fix() -> None:
    line, = _problems(_own_entry(), "pg-backup", "alpine", "krb5-libs", FixedVersion="1.22.5-r0", Status="fixed")
    assert "solace/pg-backup" in line and "alpine:krb5-libs" in line and "1.22.5-r0" in line


@pytest.mark.integration
@pytest.mark.realinfra
def test_the_reason_for_libacl_names_every_program_that_links_it() -> None:
    script = 'for f in /usr/bin/* /usr/sbin/*; do ldd "$f" 2>/dev/null | grep -q libacl && basename "$f"; done; true'
    base = dockerfiles.parse(ROOT / SLIM[0]).from_images[-1]
    done = subprocess.run(["docker", "run", "--rm", "--network", "none", base, "sh", "-c", script],  # noqa: S603, S607
                          capture_output=True, text=True, timeout=600, check=True)
    programs = done.stdout.split()
    assert "useradd" in programs
    for reason in (a.reason for a in _image_entries() if a.id == "CVE-2026-54369"):  # none is left once Debian fixes it
        assert [p for p in programs if not re.search(rf"\b{p}\b", reason)] == []
