"""WS-03.F10: production comes after staging (DEPLOY.md, step 14), so the blocks of docs/runbooks/secrets.md run where the files of staging are.

The blocks run as they stand, in bash, with `production` in place of `staging`. sops and age are stand-ins that keep the two rules that matter: age-keygen
overwrites no key, and sops encrypts a file only when a creation rule names it. The last case has the real ones."""
import os
import re
import subprocess
import sys

import pytest
import yaml

from tests.deploy.conftest import REPO

PAGE = (REPO / "docs/runbooks/secrets.md").read_text(encoding="utf-8")
CUSTODIANS = ["age1" + letter * 58 for letter in "qp"]
AGE_KEYGEN = """#!/usr/bin/env python3
import hashlib, os, sys
flag, path = sys.argv[1:]
if flag == "-o":
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
elif os.path.exists(path):
    print("age1" + hashlib.sha256(os.path.basename(path).encode()).hexdigest()[:58].translate(str.maketrans("1bio", "qpzr")))
else:
    sys.exit(1)
"""
SOPS = """#!/usr/bin/env python3
import re, sys, yaml
words = sys.argv[1:]
path = words[words.index("--filename-override") + 1]
rules = yaml.safe_load(open(words[words.index("--config") + 1]))["creation_rules"]
given = sys.stdin.read()
rule = next((r for r in rules if re.search(r["path_regex"], path)), None)
if rule is None:
    sys.exit("error loading config: no matching creation rules found")
print(yaml.safe_dump({"names": sorted(yaml.safe_load(given)), "sops": rule["age"].split(",")}))
"""


def _blocks(heading):
    section = re.split(r"\n#{2,4} ", PAGE.split(f" {heading}\n", 1)[1], maxsplit=1)[0]
    return re.findall(r"^```bash\n(.*?)^```$", section, re.M | re.S)


CREATE = _blocks("Create the file of an environment")
RULE, FILE = CREATE[1:3]
ESCROW, = (b for b in _blocks("Escrow") if "updatekeys" in b)


class Shell:
    """The folder that the shell of the tools image shows as /src, and the folder of the keys."""

    def __init__(self, base):
        self.base, self.secrets, self.keys = base, base / "src/deploy/secrets", base / "keys"
        for folder in (self.secrets, self.keys, base / "bin"):
            folder.mkdir(parents=True)
        (base / "bin/python").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n', encoding="utf-8")
        (base / "bin/python").chmod(0o755)
        for name, text in (("age-keygen", AGE_KEYGEN), ("sops", SOPS)):
            (base / "bin" / name).write_text(text.replace("/usr/bin/env python3", sys.executable), encoding="utf-8")
            (base / "bin" / name).chmod(0o755)
        self.custodians(*CUSTODIANS)

    def custodians(self, *keys):
        (self.secrets / "escrow-recipients.txt").write_text("".join(f"{key}\r\n" for key in ("# synthetic", *keys)), encoding="utf-8")

    def type(self, environment, *blocks):
        script = "\n".join(blocks).replace("staging", environment).replace("/keys/", f"{self.keys}/")
        done = subprocess.run(["bash"], input=script, cwd=self.base / "src", text=True, capture_output=True, timeout=120, check=False,  # noqa: S603, S607
                              env={"PATH": f"{self.base}/bin:{os.environ['PATH']}", "PYTHONPATH": f"{REPO}:{REPO}/src"})
        return done.stdout + done.stderr

    def rules(self):
        return [(r["path_regex"], r["age"].split(",")) for r in yaml.safe_load((self.secrets / ".sops.yaml").read_text(encoding="utf-8"))["creation_rules"]]

    def files(self):
        return {p.name for p in self.secrets.iterdir()} - {"escrow-recipients.txt"}


@pytest.fixture
def shell(tmp_path):
    return Shell(tmp_path)


def test_the_second_environment_gets_a_rule_and_a_file_of_its_own(shell):
    for environment in ("staging", "production"):
        said = shell.type(environment, RULE, FILE)
        assert "NOT" not in said, said
    (first, keys), (second, others) = shell.rules()
    assert first == r"staging\.sops\.yaml$" and second == r"production\.sops\.yaml$"
    assert keys[1:] == others[1:] == CUSTODIANS and keys[0] != others[0] and keys[0].startswith("age1") and others[0].startswith("age1")
    assert shell.files() == {".sops.yaml", "staging.sops.yaml", "production.sops.yaml"}
    made = yaml.safe_load((shell.secrets / "production.sops.yaml").read_text(encoding="utf-8"))
    assert made["sops"] == others and "AUTH_SECRET_KEY" in made["names"]


def test_a_block_that_is_typed_twice_changes_nothing(shell):
    shell.type("staging", RULE, FILE)
    before = {name: (shell.secrets / name).read_bytes() for name in shell.files()}
    said = shell.type("staging", RULE, FILE)
    assert said.count("NOT written: ") == 2 and before == {name: (shell.secrets / name).read_bytes() for name in shell.files()}


def test_without_custodians_nothing_is_made_and_the_same_blocks_work_afterwards(shell):
    shell.custodians()
    said = shell.type("staging", RULE, FILE)
    assert "NOT written: the escrow list is empty" in said and "staging.sops.yaml" not in shell.files()
    assert not (shell.secrets / ".sops.yaml").exists() or shell.rules() == []
    shell.custodians(*CUSTODIANS)
    assert "NOT" not in shell.type("staging", RULE, FILE)
    assert [name for name, _ in shell.rules()] == [r"staging\.sops\.yaml$"] and "staging.sops.yaml" in shell.files()


def test_a_failed_encryption_leaves_no_empty_file_in_the_way(shell):
    shell.type("staging", RULE, FILE)
    said = shell.type("production", FILE)                       # the rule was forgotten
    assert "NOT written: " in said and "no matching creation rules" in said and shell.files() == {".sops.yaml", "staging.sops.yaml"}
    assert "NOT" not in shell.type("production", RULE, FILE) and "production.sops.yaml" in shell.files()


def test_a_new_custodian_changes_the_rule_of_one_environment_only(shell):
    """Step 2 of Escrow replaced the `age:` line of every rule, so staging got the key of production or the other way round."""
    for environment in ("staging", "production"):
        shell.type(environment, RULE)
    before = dict(shell.rules())
    third = "age1" + "z" * 58
    shell.custodians(CUSTODIANS[0], third)
    shell.type("production", "export SOPS_AGE_KEY_FILE=/keys/staging.agekey", ESCROW)
    after = dict(shell.rules())
    assert after[r"staging\.sops\.yaml$"] == before[r"staging\.sops\.yaml$"]
    assert after[r"production\.sops\.yaml$"] == [before[r"production\.sops\.yaml$"][0], CUSTODIANS[0], third]


def test_step_14_and_the_page_say_how_the_second_environment_goes():
    guide = (REPO / "infrastructure/aws-staging/DEPLOY.md").read_text(encoding="utf-8")
    step, = re.findall(r"^\| 14 \| .*$", guide, re.M)
    assert "docs/runbooks/secrets.md#create-the-file-of-an-environment" in step and "`production` in place of `staging`" in step
    assert "by hand" not in PAGE.split("### Create the file of an environment", 1)[1].split("```bash\nexport SOPS_AGE_KEY_FILE", 1)[0]


@pytest.mark.integration
@pytest.mark.realinfra
def test_real_sops_makes_the_files_of_both_environments(sops_tools, tmp_path):
    (tmp_path / "secrets").mkdir()
    (tmp_path / "keys").mkdir()
    blocks = "\n".join((RULE + FILE + "python -m deploy.render_secrets --check --env staging --sops-file deploy/secrets/staging.sops.yaml || true\n"
                        "sops decrypt --output-type json deploy/secrets/staging.sops.yaml | python -c 'import json, sys; print(len(json.load(sys.stdin)))'\n")
                       .replace("staging", environment) for environment in ("staging", "production")).replace("deploy/secrets/", "/work/secrets/")
    done = sops_tools("trap 'chmod -R a+rwX /work' EXIT; ln -s /work/keys /keys\n"
                      "age-keygen 2>/dev/null | age-keygen -y > /work/secrets/escrow-recipients.txt\n" + blocks, work=tmp_path)
    shown = done.stdout + done.stderr
    assert done.returncode == 0 and "NOT" not in shown, shown[-2000:]
    names = [int(line) for line in done.stdout.splitlines() if line.isdigit()]
    assert len(names) == 2 and names[0] == names[1] > 20 and "AGE-SECRET-KEY" not in shown
