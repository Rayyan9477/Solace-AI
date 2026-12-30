#!/usr/bin/python3
"""Tell the watcher outside the host whether alerts, mails and the edge work (WS-05.F5; DEPLOY.md section 3).

    python3 /opt/solace/deploy/host/heartbeat.py [--dry-run]

``solace-heartbeat.timer`` runs it every five minutes as root. It sends three metrics to CloudWatch, each 1 or 0 and never a
text; the alarms of the stack ``solace-staging-watch`` read them, and take a missing one for a 0:

    AlertPathOk   Prometheus evaluated all its rules in the last 2 minutes, and reaches Alertmanager
    MailRelayOk   both mail relays take the login (no mail is sent), and Alertmanager did not fail to send since the last time
    EdgeOk        the API and the login answer under their public names

What cannot be asked counts as broken. The settings and the files with the logins are those of the running stack, read from
``docker compose config``. The output names a check and the kind of an error, never a value, because it goes to the journal.

It runs with the Python 3.9 of the host: standard library only. ``--dry-run`` shows the result, and sends and keeps nothing; its
exit code is 1 when something is broken. Otherwise 1 means that CloudWatch did not get the heartbeat.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import smtplib
import socket
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from calendar import timegm
from contextlib import contextmanager
from pathlib import Path

ROOT = Path("/opt/solace")
SETTINGS = Path("/etc/solace")
#: how many mails Alertmanager had failed to send at the last heartbeat
COUNT = Path("/var/lib/solace-heartbeat/failed-mails")
FILES = "docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml"
REGION, NAMESPACE = "us-east-1", "SolaceStaging"
#: the stack of the host. Its name is fixed (DEPLOY.md section 2), and the alarms go by it
STACK = "solace-staging"

RULES_AGE_SECONDS = 120
ANSWER_SECONDS = 15     # one answer of a relay or a site
# together less than TimeoutStartSec of the unit
CHECK_SECONDS = 60      # one of the three checks
DOCKER_SECONDS = 30     # the settings of the stack
SEND_SECONDS = 40


class Broken(Exception):  # noqa: N818 - a finding, not a fault of this script
    """What is wrong, in fixed words: no value, no address and no answer of a server."""


class TooLate(Exception):  # noqa: N818
    """The time of a whole check is over; a relay or a site that is silent has its own limit."""


@contextmanager
def at_most(seconds):
    def late(*_):
        raise TooLate

    signal.signal(signal.SIGALRM, late)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)


def compose(*arguments):
    """The output of a docker compose command about the running stack."""
    found = [f for f in (SETTINGS / "staging.env", SETTINGS / "production.env") if f.is_file()]
    if len(found) != 1:
        raise Broken("there is not exactly one settings file in /etc/solace")
    env = {**os.environ, "COMPOSE_ENV_FILES": str(found[0]), "COMPOSE_FILE": FILES, "COMPOSE_PROJECT_NAME": "solace"}
    # S603, S607: an argv list (no shell) of this file's own words
    done = subprocess.run(["docker", "compose", *arguments], cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,  # noqa: S603, S607
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    if done.returncode:
        raise Broken(f"docker compose {arguments[0]} failed")
    return done.stdout.decode("utf-8", "replace")


def from_prometheus(url):
    """What Prometheus gets from ``url``. No monitoring port is open on the host, and this is also the way of an alert."""
    return compose("exec", "-T", "prometheus", "wget", "-q", "-T", str(ANSWER_SECONDS), "-O", "-", url)


# --- the three checks ---------------------------------------------------------------------------------------------


def alert_path(_stack):
    groups = json.loads(from_prometheus("http://localhost:9090/api/v1/rules"))["data"]["groups"]
    if not groups:
        raise Broken("Prometheus has no rules")
    for group in groups:
        # in UTC, with nanoseconds that Python cannot read. A group that was never evaluated has the year 1
        at = timegm(time.strptime(re.sub(r"(\.\d+)?Z$", "Z", group["lastEvaluation"]), "%Y-%m-%dT%H:%M:%SZ"))
        if time.time() - at > RULES_AGE_SECONDS:
            raise Broken("Prometheus did not evaluate its rules in the last 2 minutes")
        if any(rule.get("health") == "err" for rule in group["rules"]):
            raise Broken("Prometheus cannot evaluate a rule")
    from_prometheus("http://alertmanager:9093/-/ready")


def login(host, port, user, password, mode):
    """Log in to a relay as the stack does, over verified TLS, and leave. ``mode``: tls from the start, or starttls."""
    context = ssl.create_default_context()
    if mode == "tls":
        relay = smtplib.SMTP_SSL(host, port, timeout=ANSWER_SECONDS, context=context)
    else:
        relay = smtplib.SMTP(host, port, timeout=ANSWER_SECONDS)
    with relay:
        if mode != "tls":
            relay.starttls(context=context)     # an error when the relay does not offer it
        relay.ehlo()
        if user:
            relay.login(user, password)


def secret(stack, name):
    """A secret from the file that the stack mounts; it may be empty."""
    text = Path(stack["configs"][name]["file"]).read_text(encoding="utf-8")
    return text[:-1] if text.endswith("\n") else text


def crisis_relay(stack):
    settings = stack["services"]["notification-service"]["environment"]
    mode, user = settings["EMAIL_SMTP_TLS_MODE"], secret(stack, "EMAIL_SMTP_USERNAME")
    if mode not in ("tls", "starttls") or not user:
        raise Broken("no TLS or no login is set")
    login(settings["EMAIL_SMTP_HOST"], int(settings["EMAIL_SMTP_PORT"]), user, secret(stack, "EMAIL_SMTP_PASSWORD"), mode)


def alert_relay(stack):
    settings = stack["services"]["alertmanager"]["environment"]
    host, _, port = settings["ALERTMANAGER_SMTP_SMARTHOST"].rpartition(":")
    if settings["ALERTMANAGER_SMTP_REQUIRE_TLS"] != "true":
        raise Broken("no TLS is set")
    # Alertmanager speaks TLS from the start on 465 and on no other port. Without a user name it does not log in
    login(host.strip("[]"), int(port), settings["ALERTMANAGER_SMTP_USERNAME"], secret(stack, "ALERTMANAGER_SMTP_PASSWORD"),
          "tls" if port == "465" else "starttls")


def failed_mails(keep):
    """The count begins at 0 when Alertmanager starts again. The first heartbeat has nothing to compare with."""
    lines = from_prometheus("http://alertmanager:9093/metrics").splitlines()
    counts = [float(line.rsplit(" ", 1)[1]) for line in lines
              if line.startswith("alertmanager_notifications_failed_total{") and 'integration="email"' in line]
    if not counts:
        raise Broken("Alertmanager does not say how many mails failed")
    now = int(sum(counts))
    try:
        before = int(COUNT.read_text(encoding="ascii"))
    except (OSError, ValueError):
        before = now
    if keep:
        try:    # beside the old one, which has to survive a full disk: without it the next failures would not show
            new = COUNT.with_name(COUNT.name + ".new")
            new.write_text(f"{now}\n", encoding="ascii")
            os.replace(new, COUNT)
        except OSError as error:    # no mail failed because of it
            print(f"the count of the failed mails was not kept: {what(error)}")
    if now > (before if now >= before else 0):
        raise Broken("Alertmanager failed to send a mail")


def mail_relays(stack, keep):
    wrong = []
    for name, check in (("the relay of the crisis mails", lambda: crisis_relay(stack)),
                        ("the relay of the alert mails", lambda: alert_relay(stack)),
                        ("the alert mails", lambda: failed_mails(keep))):
        try:
            check()
        except TooLate:
            raise
        except Exception as error:
            wrong.append(f"{name}: {what(error)}")
    if wrong:
        raise Broken("; ".join(wrong))


class _Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_):
        return None     # then a redirect is an error


def edge(stack):
    settings = stack["services"]["caddy"]["environment"]
    # no proxy: the way of a user, with the name, the certificate and Caddy
    ask = urllib.request.build_opener(urllib.request.ProxyHandler({}), _Stay)
    for name in ("CADDY_API_SITE", "CADDY_AUTH_SITE"):
        with ask.open(f"https://{settings[name]}/live", timeout=ANSWER_SECONDS) as answer:
            if answer.status != 200:
                raise Broken("a site does not answer with 200")


# --- the heartbeat ------------------------------------------------------------------------------------------------


def what(error):
    """The kind of an error. Its text can repeat a name, an address or what a relay said. docs/runbooks/alerting.md explains them."""
    if isinstance(error, Broken):
        return str(error)
    if isinstance(error, urllib.error.URLError) and isinstance(error.reason, Exception):
        error = error.reason
    if isinstance(error, socket.gaierror):
        return "gaierror: the name was not found (DNS)"
    return type(error).__name__


def measure(keep):
    try:
        with at_most(DOCKER_SECONDS):
            stack, unknown = json.loads(compose("config", "--format", "json")), None
    except Exception as error:
        stack, unknown = None, f"the settings of the stack: {what(error)}"
    values = {}
    for name, check in (("AlertPathOk", alert_path), ("MailRelayOk", lambda s: mail_relays(s, keep)), ("EdgeOk", edge)):
        try:
            if unknown:
                raise Broken(unknown)
            with at_most(CHECK_SECONDS):
                check(stack)
            values[name] = 1
            print(f"{name}=1")
        except Exception as error:
            values[name] = 0
            print(f"{name}=0: {what(error)}")
    return values


def send(values):
    data = [{"MetricName": name, "Dimensions": [{"Name": "Stack", "Value": STACK}], "Value": value} for name, value in values.items()]
    command = ["aws", "cloudwatch", "put-metric-data", "--region", REGION, "--namespace", NAMESPACE, "--metric-data", json.dumps(data)]
    try:
        with at_most(SEND_SECONDS):
            code = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,  # noqa: S603
                                  check=False).returncode
    except (OSError, TooLate) as error:
        code = type(error).__name__
    if code != 0:
        print(f"CloudWatch did not take the heartbeat: aws ended with {code}")
    return code == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="show the result only")
    dry = parser.parse_args().dry_run
    values = measure(keep=not dry)
    return 0 if (all(values.values()) if dry else send(values)) else 1


if __name__ == "__main__":
    sys.exit(main())
