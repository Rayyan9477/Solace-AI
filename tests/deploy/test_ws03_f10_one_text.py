"""WS-03.F10: the documents, the owner's tool, the host script and the gate name the same commands, files, sections and order.

A person who is no engineer copies what a page or a screen shows. So every command in the documents is parsed by the real tool, and
every section that a text points to is looked up in the page that it names."""
import os
import re
import shlex
import subprocess
import textwrap

import pytest

from deploy.aws import __main__ as tool
from deploy.aws import preflight
from scripts.test import release_gate
from tests.deploy.conftest import REPO

GUIDE = "infrastructure/aws-staging/DEPLOY.md"
DOCS = [GUIDE, "docs/STAGING-BRINGUP.md", "docs/release/PRR.md", "docs/mvp/OPEN-ITEMS.md", "docs/KNOWN-LIMITATIONS.md",
        *sorted(p.relative_to(REPO).as_posix() for p in (REPO / "docs/runbooks").glob("*.md"))]
PROGRAMS = ["scripts/test/release_gate.py", "scripts/test/release_gate.ps1", "infrastructure/aws-staging/owner-settings.example.yaml",
            *sorted(p.relative_to(REPO).as_posix() for folder, kinds in (("deploy/aws", "*.py"), ("deploy/host", "*"), ("infrastructure/aws-staging", "*.yaml"))
                    for p in (REPO / folder).glob(kinds) if p.is_file())]
VALUES = {"<commit>": "0" * 40, "<change set>": "owner-20261227120000", "<id>": "us.vendor.model-v1:0", "COMMIT": "0" * 40}


def _read(name):
    return (REPO / name).read_text(encoding="utf-8")


def _flat(text):
    return " ".join(text.split())


def _parses(arguments):
    for placeholder, value in VALUES.items():
        arguments = arguments.replace(placeholder, value.replace(" ", ""))
    try:
        tool._parser().parse_args(shlex.split(arguments))
    except SystemExit:
        return False
    return True


# --- the commands ---------------------------------------------------------------------------------------------------


def _typed(name):
    """What stands behind ``-m deploy.aws`` in a document, on one line or in a sentence."""
    return [re.split(r"`|$", found, maxsplit=1)[0].strip() for found in re.findall(r"-m deploy\.aws ([^`\n]+)", _read(name))]


def _named():
    """The commands in the text of the guide, such as `stack grant` or `preflight --for ship`."""
    words = "|".join(tool._parser()._subparsers._group_actions[0].choices)
    return [found for found in re.findall(r"`([^`\n]+)`", _read(GUIDE)) if re.match(rf"(?:{words})(?: |$)", found)]


def test_every_command_of_the_tool_in_the_documents_parses():
    typed = [(name, command) for name in DOCS for command in _typed(name) if not command.startswith(("...", "<command>"))]
    assert len(typed) > 20 and {name for name, _ in typed} >= {GUIDE, "docs/runbooks/secrets.md", "docs/runbooks/deploy.md"}
    assert [found for found in typed if not _parses(found[1])] == []


def test_every_command_that_the_guide_names_in_a_sentence_parses():
    # `ship` or `models` alone is the name of the command, and what stands behind it is in the block below it
    whole = [name for name in _named() if " " in name]
    shown = {"stack <name> --plan", "stack <name> --execute <change set>"}
    assert len(whole) > 10 and shown <= set(whole)
    assert [name for name in whole if name not in shown and not _parses(name)] == []


def test_every_command_of_the_gate_in_the_documents_and_the_texts_has_parameters_that_exist():
    declared = set(re.findall(r"^    \[\w+(?:\(\))?\]\$(\w+)", _read("scripts/test/release_gate.ps1"), re.M))
    assert {"Rev", "Environment", "TimeoutHours", "AwsProfile", "Rehearsal"} <= declared
    calls = [(name, line) for name in (*DOCS, *PROGRAMS) for line in re.findall(r"release_gate\.ps1( -[^`\n]+)", _read(name))]
    assert len(calls) > 5
    assert [found for found in calls if set(re.findall(r" -([A-Z]\w+)", found[1])) - declared] == []
    # Windows runs no script file until somebody allows it
    for text in (_read(GUIDE), _read("docs/runbooks/deploy.md")):
        assert "Set-ExecutionPolicy -Scope Process Bypass" in text


def test_every_command_of_the_host_script_in_the_texts_exists():
    usage = re.search(r"usage: solace-host\.sh ([a-z|-]+)", _read("deploy/host/solace-host.sh"))[1].split("|")
    named = {(name, word) for name in (*DOCS, *PROGRAMS) for word in re.findall(r"solace-host\.sh ([a-z]+(?:-[a-z]+)*)", _read(name))}
    assert len(named) > 8 and [found for found in named if found[1] not in usage] == []


# --- the sections ---------------------------------------------------------------------------------------------------

NUMBER = r"\d+(?:\.\d+)?"
LIST = rf"{NUMBER}(?:(?:, (?:and )?| and | to ){NUMBER})*"


def _pointers(name):
    """The numbers of sections of DEPLOY.md that a file points to."""
    text = _flat(re.sub(r"(?m)^\s*(?:#|//)\s?", "", _read(name)))
    link = r"DEPLOY\.md\]?(?:\([^)]*\))?`?\)?[,:]?"
    found = re.findall(rf"{link} (?:sections? )?({LIST})", text)
    if name == GUIDE:
        found += re.findall(rf"[Ss]ections? ({LIST})", re.sub(r"STAGING-BRINGUP\.md`, section \d", "", text))
    return [number for numbers in found for number in re.findall(NUMBER, numbers)]


def test_every_section_of_the_guide_that_a_text_points_to_exists():
    exist = set(re.findall(rf"^#{{2,3}} ({NUMBER})[. ]", _read(GUIDE), re.M))
    assert {"0.1", "2.1", "3.1", "6.5", "8"} <= exist
    pointers = [(name, number) for name in (*DOCS, *PROGRAMS) for number in _pointers(name)]
    assert len(pointers) > 80 and {name for name, _ in pointers} >= {"deploy/aws/stacks.py", "deploy/host/solace-host.sh", "docs/release/PRR.md"}
    assert [found for found in pointers if found[1] not in exist] == []


def _headings(page):
    return {re.sub(r"[`*]", "", h) for h in re.findall(r"^#+ (.+)$", _read(page), re.M)} | {
        re.sub(r"[`*,:.]+$", "", h) for h in re.findall(r"^\*\*(.+?)\*\*", _read(page), re.M)}


def test_every_part_of_a_runbook_that_a_program_names_exists():
    """Such as `docs/runbooks/deploy.md, Upgrade` or `docs/runbooks/secrets.md, "On Windows"`."""
    named = []
    for name in PROGRAMS:
        text = _flat(re.sub(r'"\s*\n\s*f?"', "", re.sub(r"(?m)^\s*#\s?", "", _read(name))).replace('\\"', '"'))
        named += [(name, page, part) for page, part in re.findall(r'(docs/runbooks/[a-z-]+\.md), "([^"]+)"', text)]
        named += [(name, page, part) for part, page in re.findall(r'"([A-Z][^"]+)" (?:of|in) (docs/runbooks/[a-z-]+\.md)', text)]
    assert len(named) >= 5
    assert [found for found in named if found[2] not in _headings(found[1])] == []


# --- the order ------------------------------------------------------------------------------------------------------


def _order():
    first = _read(GUIDE).split("\n## ", 2)[1]
    return first, {int(number): (step, needs) for number, step, needs in re.findall(r"^\| (\d+) \| (.+) \| (.+) \|$", first, re.M)}


def test_every_step_that_the_guide_points_to_is_in_its_order():
    _, order = _order()
    steps = [int(n) for numbers in re.findall(r"\b[Ss]teps? (\d+(?:(?:, | and | to )\d+)*)", _flat(_order()[0])) for n in re.findall(r"\d+", numbers)]
    assert len(steps) > 10 and set(steps) <= set(order)


def test_the_order_uses_every_check_of_the_tool_before_the_step_that_it_is_for():
    _, order = _order()
    where = {stage: [n for n, (step, _) in order.items() if f"`preflight --for {stage}`" in step] for stage in ("gate", "ship", "start", "pilot")}
    uses = {"gate": "release_gate.ps1", "ship": "`ship --rev", "start": "`session`", "pilot": "readiness review"}
    for stage, numbers in where.items():
        assert numbers, stage
        step = order[numbers[0]][0]
        assert step.index(f"--for {stage}") < step.index(uses[stage]), stage
    assert set(where) <= set(preflight.STAGES)


def test_the_gate_passes_for_the_commit_that_goes_live():
    """The encrypted file of production is a new commit, so the gate of step 8 has not seen the commit that step 10 would ship."""
    _, order = _order()
    live = order[14][0]
    places = [live.index(words) for words in ("section 8", "`environment: production`", "step 6", "step 9", "commit the encrypted file", "step 8", "steps 10 to 12")]
    assert places == sorted(places) and "before anything is started" in live


def test_the_hours_of_the_gate_are_the_same_everywhere():
    hours = release_gate.TIMEOUT_HOURS
    _, order = _order()
    assert f"up to {hours} hours; -TimeoutHours allows up to 48" in order[8][1]
    for name in (*DOCS, *PROGRAMS):
        assert not re.search(r"(?:up to|for) 8 hours|\(8 hours", _read(name)), name


def test_the_gate_never_runs_beside_the_product_or_without_memory():
    part = _flat(_read(GUIDE).split("### 0.5 ", 1)[1].split("\n## ", 1)[0])
    assert "must not run on the host" in part and "12 GB" in part and "deploy.md#when-a-gate-was-cut-off" in part and "-AwsProfile" in part


# --- the shell for the secrets --------------------------------------------------------------------------------------


def _windows():
    return _read("docs/runbooks/secrets.md").split("#### On Windows", 1)[1].split("\n### ", 1)[0]


def test_the_secrets_page_describes_the_shell_that_the_tool_opens():
    """The tool keeps its copies in /run/solace and names the key by itself; a new key needs `load_keys`, and never /dev/shm."""
    from deploy.aws import sops_shell

    way = _flat(_windows().split("By hand", 1)[0])
    assert "secrets-shell" in way and "/run/solace/" in sops_shell.SHELL and "load_keys" in sops_shell.SHELL
    assert "`SOPS_AGE_KEY_FILE` is set already" in way and "/dev/shm" not in way                    # noqa: S108  the text of a document
    after, = re.findall(r"load_keys && export SOPS_AGE_KEY_FILE=([^\s`]+)", way)
    assert after == "/run/solace/staging.agekey" and "every block that makes a key" in way
    assert "write `/run/solace/`" in way and "`/plain`" in way
    # the shell and the mail login take the key by the name of the environment, also after a re-key made `staging-2.agekey`
    assert "then `staging-2.agekey` to `staging.agekey`" in way and "/run/solace/{environment}.agekey" in _read("deploy/aws/sops_shell.py")
    # what the screen says when the shell opens is the same line
    assert "load_keys && export SOPS_AGE_KEY_FILE=/run/solace/{environment}.agekey" in _read("deploy/aws/sops_shell.py")


def test_the_secrets_page_leaves_the_mail_login_to_the_tool_and_names_the_one_of_the_alert_relay():
    make = _flat(_read("docs/runbooks/secrets.md").split("### Create the file of an environment", 1)[1].split("#### On Windows", 1)[0])
    before = make.split("type_secret() {", 1)[0]
    assert "smtp-credentials --apply" in before and "leave the two lines `EMAIL_SMTP_` out" in before
    assert "`type_secret ALERTMANAGER_SMTP_PASSWORD`" in make and "`alert_relay_user`" in make


def test_old_crisis_events_have_a_way_on():
    part = _flat(_read(GUIDE).split("### 6.4 ", 1)[1].split("\n### ", 1)[0])
    assert "somebody checks whether the people behind them were helped. When they may be sent, `solace-host.sh first-start --events-decided` goes on." in part


@pytest.mark.parametrize("name,part", [("deploy/host/solace-host.sh", r"^unlock\(\) \{.*?^\}"), ("deploy/host/solace-host.sh", r"^refuse_a_running_stack\(\) \{.*?^\}"),
                                       ("deploy/aws/stacks.py", r"^def _say_how_to_stop.*?^def ")], ids=["unlock", "first-start", "replace-host"])
def test_who_is_told_to_stop_a_running_product_hears_of_the_watcher(name, part):
    text = re.search(part, _read(name), re.M | re.S)[0]
    assert "top the services in order" in text and "3.1" in text


# --- what is typed, as it stands ------------------------------------------------------------------------------------


def _blocks_of(kind, text):
    return [textwrap.dedent(b) for b in re.findall(rf"^ *```{kind}\n(.*?)^ *```$", text, re.M | re.S)]


def test_the_first_step_can_be_typed_in_powershell():
    """The README's block is for bash, and a new Windows computer has neither the Python nor the right to run a script."""
    first, order = _order()
    make = _blocks_of("powershell", first)[0]
    lines = make.splitlines()
    assert [line.split()[:2] for line in lines[:3]] == [["py", "-3.12"]] * 3 and "-m venv .venv" in make
    assert r"uv pip sync --python .venv\Scripts\python.exe --require-hashes requirements-dev.lock" in make and (REPO / "requirements-dev.lock").is_file()
    assert re.search(r'"uv==[\d.]+"', make)[0] == re.search(r'"uv==[\d.]+"', _read("README.md"))[0]
    assert first.index(make) < first.index("-m deploy.aws init")            # nothing of the tool runs before it
    assert "Python 3.12" in order[1][0] and "README" not in order[1][0] and "first block above" in order[1][0]


def test_no_block_for_powershell_holds_what_only_bash_knows():
    blocks = [(name, line) for name in DOCS for block in _blocks_of("powershell", _read(name)) for line in block.splitlines()]
    assert len(blocks) > 15
    # Windows PowerShell 5.1 has no `&&`, no `source`, no `export` and no line that ends with a backslash; and it refuses the .ps1 of a venv
    assert [found for found in blocks if re.search(r"&&|\|\||^\s*(?:source|export|cd /)\b|\\$|Activate|<<|\$\(id", found[1])] == []


def _typed_in(block, tmp_path, answer, **names):
    """The block in bash, line after line as a terminal takes it, with a recorder for aws. ``answer`` is the shell text of the recorder."""
    box = tmp_path / "bin"
    box.mkdir(parents=True)
    (box / "aws").write_text(f'#!/bin/bash\necho "$*" >> "{tmp_path}/calls"\n{answer}\n', encoding="utf-8")
    (box / "aws").chmod(0o755)
    subprocess.run(["bash"], input=block, text=True, capture_output=True, timeout=30, check=False,  # noqa: S603, S607
                   env={"PATH": f"{box}:{os.environ['PATH']}", "PROFILE": "deployer", "ADMIN": "admin", **names})
    return [" ".join(call.split()[:2]) for call in (tmp_path / "calls").read_text(encoding="utf-8").splitlines()]


def _teardown():
    return _blocks_of("bash", _read(GUIDE).split("\n## 8. ", 1)[1].split("These stay:", 1)[0])


def test_the_teardown_deletes_nothing_while_the_host_still_runs(tmp_path):
    """The instance came from a block that somebody with the tool never types, and the deletion stood behind a stop that had failed."""
    stop, = (b for b in _teardown() if "stop-instances" in b)
    delete, = (b for b in _teardown() if "delete-stack" in b)
    assert "delete" not in stop and "stop-instances" not in delete
    found = 'case "$*" in *describe-stacks*) echo i-0123456789abcdef0 ;; esac'
    whole = ["cloudformation describe-stacks", "ec2 stop-instances", "ec2 wait", "cloudformation describe-stack-resource"]
    assert _typed_in(stop, tmp_path / "good", found) == whole
    assert "stop-instances --instance-ids i-0123456789abcdef0 " in (tmp_path / "good/calls").read_text(encoding="utf-8")
    assert _typed_in(stop, tmp_path / "refused", f'{found}\ncase "$*" in *stop-instances*) exit 254 ;; esac') == whole[:2]
    assert _typed_in(stop, tmp_path / "signed-out", "exit 255") == whole[:1]
    assert _typed_in(delete, tmp_path / "delete", 'case "$*" in *delete-stack*) exit 254 ;; esac') == ["cloudformation delete-stack"]
    between = _flat(_read(GUIDE).split(stop.rstrip("\n").splitlines()[-1], 1)[1].split("delete-stack", 1)[0])
    assert "the host is stopped" in stop and "the host is stopped" in between and "DELETE_FAILED" in _read(GUIDE)


def test_every_block_of_the_guide_sets_the_names_that_it_uses():
    """`PROFILE` and `ADMIN` aside, which are set first in every window. A name from another section is empty for whoever did not type that one."""
    blocks = _blocks_of("bash", _read(GUIDE))
    missing = []
    for number, block in enumerate(blocks):
        used = set(re.findall(r"\$\{?([A-Z][A-Z_]+)\b", block)) - {"PROFILE", "ADMIN", "PWD", "HOME"}
        before = "\n".join(blocks[max(0, number - 1):number + 1])       # a block may go on with the one right before it
        missing += [(name, block[:60]) for name in sorted(used) if not re.search(rf"(?:^|[\s;(]){name}=|for {name} in|read -r {name}", before)]
    assert missing == []


#: the sentence that makes a block for staging one for production
FOR_PRODUCTION = re.compile(r"`production(?:\.env)?` in place of `staging|use `production` everywhere")


@pytest.mark.parametrize("name", [GUIDE, "docs/runbooks/deploy.md", "docs/runbooks/secrets.md"])
def test_every_block_with_a_file_of_staging_can_be_typed_for_production(name):
    """The host of the pilot has only /etc/solace/production.env. The words stand before the block, in its section or at the top of the page."""
    top, *sections = re.split(r"\n(?=## )", _read(name))
    seen, silent = 0, []
    for part in (top, *sections):
        for found in re.finditer(r"^ *```bash\n(.*?)^ *```$", part, re.M | re.S):
            if re.search(r"/etc/solace/staging\.env|/run/secrets/staging|--env staging|\bstaging\.sops\.yaml|/keys/staging", found[1]):
                seen += 1
                if not FOR_PRODUCTION.search(_flat("" if part is top else top) + " " + _flat(part[:found.start()])):
                    silent.append((part.splitlines()[0], found[1][:70]))
    assert seen and silent == []


def test_the_name_of_the_stack_stays_when_the_files_are_those_of_production():
    """`solace-staging` is the stack of the pilot too, so nobody may change every `staging` of the block that ships."""
    ship = _flat(_read(GUIDE).split("\n## 5. ", 1)[1].split("TREE=<TREE_ID>", 1)[0])
    assert "the stack is called `solace-staging` there too" in ship


def test_the_proof_of_the_watcher_has_its_commands_and_the_way_back():
    guide = _read(GUIDE)
    part = _read("docs/runbooks/deploy.md").split("\n### Prove that the watcher works\n", 1)[1].split("\n## ", 1)[0]
    stop, start = (b for b in _blocks_of("bash", part) if "alertmanager" in b)
    exports = re.findall(r"^export .*$", _blocks_of("bash", guide.split("\n### 6.5 ", 1)[1])[0], re.M)[:2]
    for block, action in ((stop, "docker compose stop alertmanager"), (start, "docker compose start alertmanager")):
        lines = block.splitlines()
        assert lines[0] == "cd /opt/solace" and lines[1:3] == exports and lines[3] == action
    # each block has its own words, because a person comes back half an hour later for the second one
    before, between = part.split(stop, 1)[0], part.split(stop, 1)[1].split(start, 1)[0]
    assert all(FOR_PRODUCTION.search(_flat(text)) for text in (before, between))
    words = _flat(part)
    assert "also when no mail came" in words and "25 minutes" in words and "`status`" in words and "OK" in words.split("start alertmanager", 1)[1]
    _, order = _order()
    step = order[12][0]
    assert "deploy.md#prove-that-the-watcher-works" in step and step.index("start it again") < step.index("test alert")
    assert "deploy.md#prove-that-the-watcher-works" in _flat(guide.split("\n### 6.4 ", 1)[1].split("\n### ", 1)[0])


# --- a block whose compose does not answer --------------------------------------------------------------------------

COMPOSE_REFUSES = 'echo "couldn\'t find env file: $COMPOSE_ENV_FILES" >&2\nexit 1'
COMPOSE_BLOCKS = [(name, number, block) for name in (GUIDE, "docs/runbooks/deploy.md", "docs/runbooks/secrets.md")
                  for number, block in enumerate(_blocks_of("bash", _read(name))) if "docker compose " in block]


def _host(tmp_path):
    """Two releases, the settings and a mount point, as the blocks find them on a host; every path of a block is led in here."""
    for name, text in (("opt/solace/REL", "new"), ("opt/solace/deploy/secrets/staging.sops.yaml", "newer"), ("opt/solace.old/REL", "old"),
                       ("opt/solace.old/deploy/secrets/staging.sops.yaml", "older"), ("opt/solace.failed/REL", "earlier"), ("etc/solace/production.env", "A=b")):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path


def _tree(host):
    return {p.relative_to(host).as_posix(): p.read_bytes() if p.is_file() else None for p in host.rglob("*") if p.relative_to(host).parts[0] != "bin"}


def _on_the_host(block, host, docker):
    """The block as a terminal takes it. Only docker answers; every other program that could reach out of the folder is a stand-in that does nothing."""
    box = host / "bin"
    box.mkdir()
    for name, text in (("docker", f'echo "docker $*" >> "{host}/bin/calls"\n{docker}'),
                       *((quiet, "exit 0") for quiet in ("sleep", "systemctl", "journalctl", "mount", "umount", "python", "aws", "flock", "pkill", "curl"))):
        (box / name).write_text(f"#!/bin/bash\n{text}\n", encoding="utf-8")
        (box / name).chmod(0o755)
    here = re.sub(r"<[A-Za-z_ ]+>", "synthetic", re.sub(r"(?<![\w.}/])/(?=(?:opt|etc|run|mnt|root|srv|var|tmp|dev/shm)\b)", f"{host}/", block))
    return subprocess.run(["bash"], input=here, cwd=host, text=True, capture_output=True, timeout=60, check=False,  # noqa: S603, S607
                          env={"PATH": f"{box}:{os.environ['PATH']}", "COMPOSE_ENV_FILES": f"{host}/etc/solace/staging.env"})


@pytest.mark.parametrize("block", [b for _, _, b in COMPOSE_BLOCKS], ids=[f"{name.rsplit('/', 1)[-1]}-{number}" for name, number, _ in COMPOSE_BLOCKS])
def test_a_block_moves_and_deletes_nothing_after_a_compose_that_did_not_work(block, tmp_path):
    """With the name of the other environment in the export, `down` did nothing, and the lines behind it swapped the releases all the same."""
    host = _host(tmp_path)
    before = _tree(host)
    done = _on_the_host(block, host, COMPOSE_REFUSES)
    assert "couldn't find env file" in done.stdout + done.stderr
    assert _tree(host) == before


def _swap():
    rollback = _read("docs/runbooks/deploy.md").split("\n## Rollback\n", 1)[1].split("\n### ", 1)[0]
    block, = (b for b in _blocks_of("bash", rollback) if "docker compose down" in b)
    return block, _flat(rollback.split("docker compose down", 1)[1])


def test_the_rollback_says_when_the_release_before_is_back(tmp_path):
    block, after = _swap()
    said = "the release before is back"
    host = _host(tmp_path / "good")
    done = _on_the_host(block, host, "exit 0")
    assert (host / "bin/calls").read_text(encoding="utf-8") == "docker compose down\n" and said in done.stdout
    kept = {name: (host / name).read_text(encoding="utf-8") for name in ("opt/solace/REL", "opt/solace.failed/REL", "opt/solace/deploy/secrets/staging.sops.yaml")}
    assert list(kept.values()) == ["old", "new", "newer"] and not (host / "opt/solace.old").exists()
    # typed a second time it takes nothing back
    (host / "bin").rename(host.parent / "typed-before")
    assert said not in _on_the_host(block, host, "exit 0").stdout and (host / "opt/solace/REL").read_text(encoding="utf-8") == "old"
    assert said not in _on_the_host(block, _host(tmp_path / "wrong"), COMPOSE_REFUSES).stdout
    assert f"Go on only when the last line says `{said}`" in after


def test_a_rollback_whose_answer_was_lost_can_go_on(tmp_path):
    """The window closed after the releases were swapped. The block typed again never says its line, and the stack is down."""
    block, after = _swap()
    host = _host(tmp_path / "host")
    _on_the_host(block, host, "exit 0")
    done, = re.findall(r"When `/opt/solace\.old` is gone and `/opt/solace\.failed` is there, an earlier run has already put the release before back: "
                       r"run `([^`]+)` and go on", after)
    (host / "opt/solace/deploy/secrets/staging.sops.yaml").write_text("older", encoding="utf-8")   # it broke off before the copy
    (host / "bin").rename(host.parent / "typed-before")
    _on_the_host(done, host, "exit 0")
    assert [(host / name).read_text(encoding="utf-8") for name in ("opt/solace/REL", "opt/solace/deploy/secrets/staging.sops.yaml")] == ["old", "newer"]
    assert "fails and `/opt/solace.old` is still there" in after


def test_windows_users_are_sent_to_commands_that_powershell_knows():
    first = "The order for the owner"
    assert f"## {first}" in _read("infrastructure/aws-staging/DEPLOY.md")
    for name in ("deploy/aws/__main__.py", "README.md"):
        text = _read(name)
        assert "infrastructure/aws-staging/DEPLOY.md" in text and first in text, name


def test_the_other_environment_is_named_where_the_backup_commands_start():
    start = _flat(_read("docs/runbooks/backup-restore.md").split("\n## Commands\n", 1)[1])[:1500]
    assert "On a production host write `production.env` in place of `staging.env`" in start


def test_the_bring_up_looks_whether_the_word_list_was_compiled():
    bring_up = _flat(_read("docs/runbooks/deploy.md").split("\n## Bring-up\n", 1)[1].split("\n## ", 1)[0])
    assert "`crisis_lexicon_loaded`" in bring_up and "`compiled=used`" in bring_up and "`crisis_lexicon_loaded_in_full`" in bring_up


def test_the_top_of_the_page_promises_only_what_one_command_did():
    top = _flat(_read("docs/runbooks/deploy.md").split("\n## ", 1)[0])
    said = top.split("couldn't find env file", 1)[1]
    assert "nothing was done" not in said and "that command did nothing" in said and "The other commands of the block may have run" in said
