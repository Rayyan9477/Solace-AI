"""MVP-043/MVP-044: users can reach Caddy on 80/443 at a stable address; data outlives the instance; the host pages on-call;
backups are written only through their retained key (D-09) and the deployer policy covers the W4 host (D-25). The host also
runs the nightly audit check (CR-13)."""
import json
import os
import re
import shutil
import subprocess
import textwrap

import jmespath
import pytest
import yaml

from tests.deploy.conftest import REPO

AWS_DIR = REPO / "infrastructure/aws-staging"
TEMPLATE = AWS_DIR / "solace-staging.yaml"
DEPLOY = (AWS_DIR / "DEPLOY.md").read_text(encoding="utf-8")
AGENT_NAMESPACE = "SolaceStaging"

def _of_type(t, kind):
    return [r for r in t["Resources"].values() if r["Type"] == kind]

def _acts(stmt):
    a = stmt.get("Action", [])
    return [a] if isinstance(a, str) else list(a)

def _role_statements(t):
    res = t["Resources"]
    stmts = [s for p in res["InstanceRole"]["Properties"].get("Policies", []) for s in p["PolicyDocument"]["Statement"]]
    return stmts + [s for r in res.values() if r["Type"] == "AWS::IAM::RolePolicy"
                    for s in r["Properties"]["PolicyDocument"]["Statement"]]

def _user_data(t):
    """The script as the host gets it: Fn::Sub turns ${!X} into ${X} and fills in the parameters."""
    text = t["Resources"]["Instance"]["Properties"]["UserData"]["Fn::Base64"]["Fn::Sub"]
    params = t["Parameters"]
    return re.sub(r"\$\{(!?)([^}]+)\}",
                  lambda m: "${" + m[2] + "}" if m[1] else str(params[m[2]]["Default"]), text)

def _written_file(t, path):
    """The content of the quoted heredoc that UserData writes to ``path``."""
    (found,) = re.findall(rf"^cat >{re.escape(path)} <<'(\w+)'\n(.*?)^\1$", _user_data(t), re.M | re.S)
    return found[1]

# --- the edge --------------------------------------------------------------------------------------

def test_ingress_allows_only_http_and_https(cfn_template):
    sg = cfn_template["Resources"]["SecurityGroup"]["Properties"]
    ports = sorted((r["IpProtocol"], r["FromPort"], r["ToPort"]) for r in sg["SecurityGroupIngress"])
    assert ports == [("tcp", 80, 80), ("tcp", 443, 443)]      # Caddy serves no HTTP/3, so nothing answers on UDP
    assert all(r["CidrIp"] == {"Ref": "AllowedHttpCidr"} for r in sg["SecurityGroupIngress"])
    # the certificate check of the ACME server comes from anywhere, on port 80
    assert cfn_template["Parameters"]["AllowedHttpCidr"]["Default"] == "0.0.0.0/0"
    assert not _of_type(cfn_template, "AWS::EC2::SecurityGroupIngress")

def test_the_descriptions_do_not_deny_the_open_ports(cfn_template):
    group = cfn_template["Resources"]["SecurityGroup"]["Properties"]["GroupDescription"]
    assert "no inbound" not in (cfn_template["Description"] + group).lower() and "egress-only" not in group

def test_stable_address_and_optional_dns(cfn_template):
    (address,) = _of_type(cfn_template, "AWS::EC2::EIP")
    assert {"Key": "Project", "Value": "solace-staging"} in address["Properties"]["Tags"]   # the deployer may touch no other
    (link,) = _of_type(cfn_template, "AWS::EC2::EIPAssociation")
    assert link["Properties"] == {"AllocationId": {"Fn::GetAtt": "ElasticIp.AllocationId"}, "InstanceId": {"Ref": "Instance"}}
    records = _of_type(cfn_template, "AWS::Route53::RecordSet")
    assert records and all(r.get("Condition") == "HasDns" for r in records)
    names = [json.dumps(r["Properties"]["Name"]) for r in records]
    assert sorted(names) == sorted(json.dumps(n) for n in (
        {"Ref": "DomainName"}, {"Fn::Sub": "api.${DomainName}"}, {"Fn::Sub": "auth.${DomainName}"},
        {"Fn::Sub": "grafana.${DomainName}"}, {"Fn::Sub": "jaeger.${DomainName}"}))
    assert all(r["Properties"]["Type"] == "A" and r["Properties"]["ResourceRecords"] == [{"Ref": "ElasticIp"}] for r in records)
    assert [cfn_template["Parameters"][p]["Default"] for p in ("DomainName", "HostedZoneId")] == ["", ""]

@pytest.mark.parametrize("name,good,bad", [
    ("DomainName", ["", "staging.example.org"], ["Example.org", "https://example.org", "example.org.", "example", "a b.org"]),
    ("HostedZoneId", ["", "Z11111112222222333333"], ["/hostedzone/Z1", "z111", "*"]),
    ("OnCallEmail", ["oncall@example.org"], ["", "oncall", "oncall@example", "a@b.org, c@d.org"]),
    ("AllowedHttpCidr", ["0.0.0.0/0", "192.0.2.0/24"], ["", "192.0.2.1", "192.0.2.0/33", "::/0"]),
    ("PinnedAmiId", ["", "ami-0123456789abcdef0"], ["ami-", "/aws/service/x", "latest"])])
def test_a_wrong_parameter_is_refused_before_anything_is_created(cfn_template, name, good, bad):
    pattern = cfn_template["Parameters"][name]["AllowedPattern"]
    assert [v for v in good if not re.fullmatch(pattern, v)] == [] and [v for v in bad if re.fullmatch(pattern, v)] == []

def test_somebody_has_to_be_named_for_the_alarms(cfn_template):
    assert "Default" not in cfn_template["Parameters"]["OnCallEmail"]

# --- the data volume -------------------------------------------------------------------------------

def test_data_lives_on_a_separate_snapshotted_volume(cfn_template):
    (vol,) = _of_type(cfn_template, "AWS::EC2::Volume")
    assert vol["Properties"]["Encrypted"] is True and vol["DeletionPolicy"] == "Snapshot"
    assert vol["UpdateReplacePolicy"] == "Snapshot" and vol["Properties"]["VolumeType"] == "gp3"
    assert vol["Properties"]["AvailabilityZone"] == {"Fn::GetAtt": "Instance.AvailabilityZone"}
    assert vol["Properties"]["Size"] == {"Ref": "DataVolumeSizeGb"}
    assert cfn_template["Parameters"]["DataVolumeSizeGb"]["Default"] == 100
    assert {"Key": "Project", "Value": "solace-staging"} in vol["Properties"]["Tags"]
    (link,) = _of_type(cfn_template, "AWS::EC2::VolumeAttachment")
    assert link["Properties"] == {"Device": "/dev/sdf", "InstanceId": {"Ref": "Instance"}, "VolumeId": {"Ref": "DataVolume"}}
    assert "/var/lib/docker" in str(cfn_template["Resources"]["Instance"]["Properties"]["UserData"])

def test_the_volume_arrives_after_the_address_and_before_every_download(cfn_template):
    # a new address cuts the connections of the old one, so a download that runs during the change would end the script.
    # The volume comes after the address, and the script waits for the volume first.
    (link,) = _of_type(cfn_template, "AWS::EC2::VolumeAttachment")
    assert link["DependsOn"] == "ElasticIpAssociation"
    script = _user_data(cfn_template)
    mounted = script.index("mountpoint -q /var/lib/docker")
    assert script.index("/dev/sdf") < mounted < min(script.index("dnf "), script.index("curl "))
    assert mounted < script.index("systemctl enable --now docker")

def test_docker_never_starts_beside_its_volume(cfn_template):
    # with nofail a host whose volume is missing still boots, and docker would write the database to the root disk
    unit = _written_file(cfn_template, "/etc/systemd/system/docker.service.d/data-volume.conf")
    assert "RequiresMountsFor=/var/lib/docker\n" in unit and "AssertPathIsMountPoint=/var/lib/docker\n" in unit
    script = _user_data(cfn_template)
    assert script.index("data-volume.conf") < script.index("dnf install") < script.index("systemctl enable --now docker")

def _mount_block(t, tmp_path, *, arrives=True, blkid=2, mkfs=0, mounted=0):
    """Run the part of UserData that mounts the data volume, with the system commands replaced by recorders."""
    script = _user_data(t)
    start, end = "DATA=/dev/sdf\n", "mountpoint -q /var/lib/docker\n"
    block = script[script.index(start):script.index(end) + len(end)]
    (tmp_path / "fstab").touch()
    for real, fake in (("/etc/fstab", "fstab"), ("/var/lib/docker", "docker"), ("/etc/systemd", "systemd")):
        block = block.replace(real, str(tmp_path / fake))
    stubs = f"""
        log() {{ echo "$*" >>"{tmp_path}/calls"; }}
        test() {{ log "test $*"; return {0 if arrives else 1}; }}
        sleep() {{ :; }}
        blkid() {{ log "blkid $*"; case "$*" in *UUID*) echo 0000-synthetic;; *) return {blkid};; esac; }}
        mkfs.xfs() {{ log "mkfs.xfs $*"; return {mkfs}; }}
        mount() {{ log "mount $*"; }}
        mountpoint() {{ return {mounted}; }}
        systemctl() {{ log "systemctl $*"; }}
    """
    run = subprocess.run(["bash", "-c", "set -euo pipefail\n" + stubs + block + "\necho went-on"],  # noqa: S603, S607
                         capture_output=True, text=True, timeout=60, check=False)
    calls = (tmp_path / "calls").read_text().splitlines()
    return run, [c for c in calls if c.startswith("mkfs")], [c for c in calls if c.startswith("mount ")], (tmp_path / "fstab").read_text()

def test_a_blank_volume_is_formatted_and_mounted_at_every_boot(cfn_template, tmp_path):
    run, made, mounts, fstab = _mount_block(cfn_template, tmp_path)
    assert run.returncode == 0 and "went-on" in run.stdout, run.stderr
    assert made == ["mkfs.xfs /dev/sdf"] and len(mounts) == 1   # no -f: mkfs itself refuses a volume that holds data
    (line,) = fstab.splitlines()
    source, _, kind, options, *_ = line.split()
    # by id: the device name can change from one boot to the next
    assert (source, kind) == ("UUID=0000-synthetic", "xfs") and "nofail" in options.split(",")

@pytest.mark.parametrize("answer", [0, 4, 8])
def test_a_volume_that_is_not_blank_is_never_formatted(cfn_template, tmp_path, answer):
    # 0: it holds a file system; 4 and 8: blkid cannot tell. Only 2 means that nothing was found.
    run, made, mounts, _ = _mount_block(cfn_template, tmp_path, blkid=answer)
    assert made == [] and len(mounts) == 1 and run.returncode == 0, run.stderr

@pytest.mark.parametrize("trouble", [{"arrives": False}, {"mkfs": 1}, {"mounted": 1}])
def test_the_host_stops_when_the_volume_cannot_be_used(cfn_template, tmp_path, trouble):
    run, _, _, _ = _mount_block(cfn_template, tmp_path, **trouble)
    assert run.returncode != 0 and "went-on" not in run.stdout

def test_the_image_of_a_running_host_can_be_kept(cfn_template):
    # LatestAmiId is resolved again at each update, also with "use previous value": without a pin, an update that has
    # nothing to do with the host replaces it, and its volume cannot follow while the old host holds it
    assert cfn_template["Parameters"]["PinnedAmiId"]["Default"] == ""
    assert cfn_template["Resources"]["Instance"]["Properties"]["ImageId"] == {
        "Fn::If": ["HasPinnedAmi", {"Ref": "PinnedAmiId"}, {"Ref": "LatestAmiId"}]}
    update = DEPLOY.split("### 2.1", 1)[1].split("\n## ", 1)[0]
    assert "PinnedAmiId" in update and "UsePreviousValue=true" in update and "create-change-set" in update
    assert update.index("describe-change-set") < update.index("execute-change-set")
    assert "aws ec2 detach-volume" in update     # CloudFormation attaches to a new host before it detaches from the old one

# --- the backup bucket -----------------------------------------------------------------------------

def test_backup_bucket_is_locked_versioned_and_private(cfn_template):
    bucket = cfn_template["Resources"]["BackupBucket"]
    b = bucket["Properties"]
    assert b["VersioningConfiguration"]["Status"] == "Enabled" and b["ObjectLockEnabled"] is True
    assert b["ObjectLockConfiguration"] == {"ObjectLockEnabled": "Enabled",
                                            "Rule": {"DefaultRetention": {"Mode": "GOVERNANCE", "Days": 35}}}
    assert len(b["PublicAccessBlockConfiguration"]) == 4 and all(b["PublicAccessBlockConfiguration"].values())
    assert b["BucketEncryption"]["ServerSideEncryptionConfiguration"][0]["ServerSideEncryptionByDefault"] == {
        "SSEAlgorithm": "aws:kms", "KMSMasterKeyID": {"Fn::GetAtt": "BackupKmsKey.Arn"}}
    key = cfn_template["Resources"]["BackupKmsKey"]
    assert key["Properties"]["EnableKeyRotation"] is True
    for kept in (bucket, key, cfn_template["Resources"]["BackupBucketPolicy"]):
        assert kept["DeletionPolicy"] == "Retain" and kept["UpdateReplacePolicy"] == "Retain"
    assert {"Key": "Project", "Value": "solace-staging"} in key["Properties"]["Tags"]   # the deployer may create no other

def test_an_old_backup_leaves_the_bucket(cfn_template):
    # D-24: the agent deletes nothing in the bucket. An expiry of old versions alone never removes a current object
    (rule,) = cfn_template["Resources"]["BackupBucket"]["Properties"]["LifecycleConfiguration"]["Rules"]
    assert rule["Status"] == "Enabled" and not {"Prefix", "Filter", "TagFilters"} & set(rule)
    assert rule["ExpirationInDays"] == 35 and rule["NoncurrentVersionExpiration"] == {"NoncurrentDays": 1}
    assert rule["AbortIncompleteMultipartUpload"]["DaysAfterInitiation"] == 1

def test_the_local_copy_is_pruned_before_the_bucket_expires_it(cfn_template):
    # `aws s3 sync` uploads every file that the bucket does not show. A WAL file that expired there while it is still here
    # would come back as a new object, locked for another 35 days, with the rows of erased accounts in it (D-24)
    block = DEPLOY.split("**Backups to S3.**", 1)[1].split("```\n", 2)[1]
    local = int(dict(line.split("=", 1) for line in block.splitlines())["BACKUP_RETENTION_DAYS"])
    (rule,) = cfn_template["Resources"]["BackupBucket"]["Properties"]["LifecycleConfiguration"]["Rules"]
    compose = (REPO / "docker-compose.backup.yml").read_text(encoding="utf-8")
    between_bases = int(re.search(r"BACKUP_BASE_INTERVAL_SECONDS:-(\d+)", compose)[1])
    # the agent prunes only when it makes a base backup: up to one interval late, plus the time that this backup takes
    assert (local + 1) * 86400 + between_bases <= rule["ExpirationInDays"] * 86400

def test_a_copy_of_the_old_bucket_is_known_to_live_longer():
    teardown = " ".join(DEPLOY.split("## 8.", 1)[1].split("To revoke the deployer grant", 1)[0].split())
    copy = teardown.split("aws s3 sync s3://<OLD_BUCKET>", 1)[1]
    assert "another 35 days" in copy and "D-24" in copy

def test_host_writes_backups_only_through_the_backup_key(cfn_template):
    kms = [s for s in _role_statements(cfn_template) if any(a.startswith("kms:") for a in _acts(s))]
    assert kms and all("BackupKmsKey" in json.dumps(s["Resource"]) and "kms:ViaService" in json.dumps(s.get("Condition", {}))
                       for s in kms)
    assert [(sorted(_acts(s)), s["Resource"], s["Condition"]) for s in kms] == [
        (["kms:Decrypt", "kms:GenerateDataKey"], {"Fn::GetAtt": "BackupKmsKey.Arn"},
         {"StringEquals": {"kms:ViaService": {"Fn::Sub": "s3.${AWS::Region}.amazonaws.com"}}})]

def test_a_stolen_host_role_cannot_remove_a_backup(cfn_template):
    on_backups = {a for s in _role_statements(cfn_template) if "BackupBucket" in json.dumps(s["Resource"]) for a in _acts(s)}
    assert on_backups == {"s3:PutObject", "s3:GetObject", "s3:ListBucket"}
    everything = {a for s in _role_statements(cfn_template) if s["Effect"] == "Allow" for a in _acts(s)}
    assert [a for a in everything if re.search(r"Delete|Bypass|Retention|LegalHold|Lifecycle|\*", a)] == []

def test_deployer_policy_covers_the_w4_host():
    names = ("solace-staging-deployer-policy.json", "solace-staging-deployer-host-policy.json")
    policies = [json.loads((AWS_DIR / n).read_text(encoding="utf-8")) for n in names]
    assert all(len(json.dumps(p, separators=(",", ":"))) <= 6144 for p in policies)  # IAM managed-policy size limit
    acts = {a for p in policies for s in p["Statement"] if s["Effect"] == "Allow" for a in _acts(s)}
    needed = {"ec2:AllocateAddress", "ec2:AssociateAddress", "ec2:CreateVolume", "ec2:AttachVolume",
              "route53:ChangeResourceRecordSets", "s3:PutBucketObjectLockConfiguration", "kms:CreateKey",
              "kms:EnableKeyRotation", "sns:CreateTopic", "cloudwatch:PutMetricAlarm"}
    assert sorted(needed - acts) == []
    assert not [a for a in acts if a.startswith("secretsmanager:")]

# --- the host alarms -------------------------------------------------------------------------------

def _alarms(t):
    return [a["Properties"] for a in _of_type(t, "AWS::CloudWatch::Alarm")]

def _dimensions(alarm):
    return {d["Name"]: d["Value"] for d in alarm["Dimensions"]}

def test_host_alarms_page_on_call_and_auto_recover(cfn_template):
    alarms = {a["MetricName"]: a for a in _alarms(cfn_template)}
    assert {"StatusCheckFailed_System", "StatusCheckFailed_Instance", "CPUUtilization", "mem_used_percent", "disk_used_percent"} <= set(alarms)
    assert "ec2:recover" in str(alarms["StatusCheckFailed_System"]["AlarmActions"])
    assert "ec2:reboot" in str(alarms["StatusCheckFailed_Instance"]["AlarmActions"])
    topic = _of_type(cfn_template, "AWS::SNS::Topic")[0]
    assert topic["Properties"]["Subscription"] == [{"Protocol": "email", "Endpoint": {"Ref": "OnCallEmail"}}]
    assert all({"Ref": "AlarmTopic"} in a["AlarmActions"] for a in _alarms(cfn_template))
    assert all(_dimensions(a)["InstanceId"] == {"Ref": "Instance"} for a in _alarms(cfn_template))
    # recover and reboot must not race: AWS asks for two and three periods of a minute
    assert [(alarms[m]["Period"], alarms[m]["EvaluationPeriods"]) for m in
            ("StatusCheckFailed_System", "StatusCheckFailed_Instance")] == [(60, 2), (60, 3)]

def test_the_thresholds_are_the_planned_ones(cfn_template):
    limits = sorted((a["MetricName"], _dimensions(a).get("path", ""), a["Threshold"], a["ComparisonOperator"])
                    for a in _alarms(cfn_template) if "StatusCheck" not in a["MetricName"])
    assert limits == [("CPUUtilization", "", 90, "GreaterThanThreshold"),
                      ("disk_used_percent", "/", 80, "GreaterThanThreshold"),
                      ("disk_used_percent", "/var/lib/docker", 80, "GreaterThanThreshold"),
                      # an alarm mails once, so a disk that goes on filling needs more than one (WS-03.F11)
                      ("disk_used_percent", "/var/lib/docker", 90, "GreaterThanThreshold"),
                      ("disk_used_percent", "/var/lib/docker", 95, "GreaterThanThreshold"),
                      ("mem_used_percent", "", 90, "GreaterThanThreshold")]
    (cpu,) = (a for a in _alarms(cfn_template) if a["MetricName"] == "CPUUtilization")
    assert cpu["Period"] * cpu["EvaluationPeriods"] == 15 * 60

def test_the_agent_sends_exactly_what_the_alarms_read(cfn_template):
    config = json.loads(_written_file(cfn_template, "/opt/aws/amazon-cloudwatch-agent/etc/solace-host.json"))
    metrics = config["metrics"]
    assert set(config) == {"agent", "metrics"} and metrics["namespace"] == AGENT_NAMESPACE   # no logs leave the host
    assert metrics["append_dimensions"] == {"InstanceId": "${aws:InstanceId}"}
    collected = metrics["metrics_collected"]
    assert set(collected) == {"mem", "disk"} and collected["disk"]["drop_device"] is True
    sent = {("mem_used_percent", ()) for m in collected["mem"]["measurement"] if m == "used_percent"}
    sent |= {("disk_used_percent", ("path", p)) for p in collected["disk"]["resources"]
             for m in collected["disk"]["measurement"] if m == "used_percent"}
    own = [a for a in _alarms(cfn_template) if not a["Namespace"].startswith("AWS/")]
    # an alarm matches its dimensions exactly, so each set of names has to be one that the agent aggregates on
    rollups = [set(names) for names in metrics["aggregation_dimensions"]]
    assert rollups == [{"InstanceId"}, {"InstanceId", "path"}]
    assert own and all(a["Namespace"] == AGENT_NAMESPACE and set(_dimensions(a)) in rollups for a in own)
    read = {(a["MetricName"], ("path", _dimensions(a)["path"]) if "path" in _dimensions(a) else ()) for a in own}
    assert read == sent
    # a dead agent sends nothing, and that must not look healthy
    assert all(a["TreatMissingData"] == "breaching" for a in own)

def test_the_host_installs_and_starts_the_agent(cfn_template):
    script = _user_data(cfn_template)
    installed = {p for line in re.findall(r"dnf install -y (.+)", script) for p in line.split()}
    # xargs, flock and pkill of the release gate and the host scripts: a small image of Amazon Linux lacks them
    assert {"findutils", "util-linux", "procps-ng"} <= installed
    assert "amazon-cloudwatch-agent" in installed
    (start,) = re.findall(r"^/opt/aws/amazon-cloudwatch-agent/bin/amazon-cloudwatch-agent-ctl (.+)$", script, re.M)
    assert start == "-a fetch-config -m ec2 -s -c file:/opt/aws/amazon-cloudwatch-agent/etc/solace-host.json"

def test_the_role_may_send_metrics_and_nothing_else_to_cloudwatch(cfn_template):
    # not CloudWatchAgentServerPolicy: every container reaches this role, and that policy also writes logs and reads parameters
    assert not [m for m in cfn_template["Resources"]["InstanceRole"]["Properties"]["ManagedPolicyArns"] if "CloudWatch" in str(m)]
    (metrics,) = (s for s in _role_statements(cfn_template) if any(a.startswith(("cloudwatch:", "logs:")) for a in _acts(s)))
    assert _acts(metrics) == ["cloudwatch:PutMetricData"]
    assert metrics["Condition"] == {"StringEquals": {"cloudwatch:namespace": AGENT_NAMESPACE}}

def test_the_runbook_waits_until_the_agent_alarms_are_ok(cfn_template):
    # they start in ALARM, and a mail goes out only when a state changes: one that never leaves ALARM is silent for ever
    shell = DEPLOY.split("\n## 4.", 1)[1].split("\n## 5.", 1)[0]
    assert shell.index("/opt/solace-staging-ready") < shell.index("aws cloudwatch describe-alarms")
    (command,) = re.findall(r"^aws cloudwatch describe-alarms (?:.*\\\n)*.*", shell, re.M)
    prefix = re.search(r"--alarm-name-prefix (\S+)", command)[1]
    names = [n for n, r in cfn_template["Resources"].items() if r["Type"] == "AWS::CloudWatch::Alarm"]
    silent = [n for n in names if cfn_template["Resources"][n]["Properties"].get("TreatMissingData") == "breaching"]
    assert len(silent) == 5 and "AlarmName" not in json.dumps(cfn_template["Resources"][silent[0]]["Properties"])
    listed = [{"AlarmName": f"solace-staging-{n}-SYNTHETIC", "StateValue": "OK"} for n in names]     # CloudFormation names them
    assert all(a["AlarmName"].startswith(prefix) for a in listed)
    shown = jmespath.search(re.search(r'--query "([^"]+)"', command)[1], {"MetricAlarms": listed})
    assert shown == [[a["AlarmName"], "OK"] for a in listed]
    after = " ".join(shell.split(command, 1)[1].split())
    for text in (*(f"`{n}`" for n in silent), "`OK`", "15 minutes", "amazon-cloudwatch-agent.log"):
        assert text in after, text
    # a new host is a new instance id, so its agent has to prove itself again
    new_host = DEPLOY.split("**A new host on purpose**", 1)[1].split("\n## ", 1)[0]
    assert "alarm check of section 4" in " ".join(new_host.split())

# --- the nightly audit check (CR-13) -----------------------------------------------------------------

AUDIT = "/usr/local/sbin/solace-audit-verify"
HASH = "ab" * 32

def _audit_night(t, tmp_path, *, code=0, seq=42, tip_hash=HASH, answer=True):
    """Run the host's audit script once with a recorder in place of docker. Returns (process, arguments, stored tip)."""
    tip, script, docker = tmp_path / "tip", tmp_path / "verify", tmp_path / "bin/docker"
    script.write_text(_written_file(t, AUDIT).replace("/var/lib/solace-audit/tip", str(tip)))
    docker.parent.mkdir(exist_ok=True)
    line = json.dumps({"event": "audit_chain_verify_cli", "reason": "ok", "checked": 3, "tip_seq": seq, "tip_hash": tip_hash})
    docker.write_text(f"#!/bin/sh\necho \"$@\" >{tmp_path}/args\necho '{{\"event\": \"pool_closed\"}}' >&2\n"
                      + (f"echo '{line}' >&2\necho 'a warning of compose' >&2\n" if answer else "") + f"exit {code}\n")
    docker.chmod(0o755)
    run = subprocess.run(["python3", str(script)], capture_output=True, text=True, timeout=60, check=False,  # noqa: S603, S607
                         env={"PATH": f"{docker.parent}:{os.environ['PATH']}"})
    return run, (tmp_path / "args").read_text().strip(), tip.read_text().strip() if tip.exists() else None

def test_the_nightly_check_runs_the_verify_command_through_the_entrypoint(cfn_template, tmp_path):
    run, args, tip = _audit_night(cfn_template, tmp_path)
    # a plain exec has no secrets, and WS-04.12 watches exactly this file name
    assert args == ("compose exec -T user-service /app/docker/entrypoint.sh python -m solace_security.audit_runtime verify"
                    " --textfile /textfile/solace_audit.prom")   # no tip is stored yet, so none is expected
    assert run.returncode == 0 and tip == f"42:{HASH}"
    assert (tmp_path / "tip").stat().st_mode & 0o077 == 0
    assert "audit_chain_verify_cli" in run.stderr            # the journal keeps the reason

def test_the_next_night_expects_the_stored_tip(cfn_template, tmp_path):
    _audit_night(cfn_template, tmp_path)
    run, args, tip = _audit_night(cfn_template, tmp_path, seq=50)
    assert args.endswith(f" --expect-tip 42:{HASH}") and run.returncode == 0 and tip == f"50:{HASH}"

@pytest.mark.parametrize("night", [{"code": 1, "seq": 7}, {"code": 2, "answer": False}, {"code": 0, "seq": None, "tip_hash": None},
                                   {"code": 0, "tip_hash": None},
                                   {"code": 0, "answer": False}, {"code": 137, "answer": False}])
def test_only_a_good_run_with_a_tip_replaces_the_stored_one(cfn_template, tmp_path, night):
    # the tip of a trail that was cut would hide the cut from the next night
    _audit_night(cfn_template, tmp_path)
    run, _, tip = _audit_night(cfn_template, tmp_path, **night)
    assert tip == f"42:{HASH}" and run.returncode == night["code"]

def test_the_stored_tip_fits_the_real_command(cfn_template, tmp_path):
    from solace_security.audit_runtime import _tip_argument
    _, _, tip = _audit_night(cfn_template, tmp_path)
    assert _tip_argument(tip) == (42, HASH)

@pytest.mark.parametrize("answer,starts", [("echo abc123", True), ("true", False), ("exit 1", False)])
def test_the_check_starts_only_while_the_stack_runs(cfn_template, tmp_path, answer, starts):
    unit = _written_file(cfn_template, "/etc/systemd/system/solace-audit-verify.service")
    (command,) = re.findall(r"^ExecCondition=/bin/sh -c '([^']+)'$", unit, re.M)
    assert "$" not in command and "%" not in command         # systemd would replace both
    (tmp_path / "docker").write_text(f"#!/bin/sh\n{answer}\n")
    (tmp_path / "docker").chmod(0o755)
    run = subprocess.run(["/bin/sh", "-c", command], capture_output=True, timeout=30, check=False,  # noqa: S603
                         env={"PATH": f"{tmp_path}:{os.environ['PATH']}"})
    # 1 to 254 skips the unit, 255 would count as a failure
    assert run.returncode == 0 if starts else 1 <= run.returncode <= 254

def test_the_check_is_scheduled_every_night_on_the_files_of_the_runbook(cfn_template):
    unit = _written_file(cfn_template, "/etc/systemd/system/solace-audit-verify.service")
    timer = _written_file(cfn_template, "/etc/systemd/system/solace-audit-verify.timer")
    script = _user_data(cfn_template)
    (files,) = re.findall(r"^Environment=COMPOSE_FILE=(\S+)$", unit, re.M)
    assert f"export COMPOSE_FILE={files}\n" in DEPLOY and "Environment=COMPOSE_ENV_FILES=/etc/solace/staging.env\n" in unit
    assert "WorkingDirectory=/opt/solace\n" in unit and f"ExecStart={AUDIT}\n" in unit and "Type=oneshot\n" in unit
    assert "StateDirectory=solace-audit\n" in unit and "StateDirectoryMode=0700\n" in unit
    assert re.search(r"^OnCalendar=\*-\*-\* \d\d:\d\d:00 UTC$", timer, re.M) and "WantedBy=timers.target" in timer
    assert "systemctl enable --now solace-audit-verify.timer" in script and f"chmod 0755 {AUDIT}" in script
    # the alert on the file is silent until it was written once
    assert "systemctl start solace-audit-verify" in DEPLOY and "/textfile/solace_audit.prom" in DEPLOY

def test_user_data_fits(cfn_template):
    assert len(_user_data(cfn_template).encode()) <= 16384 - 512   # EC2 refuses more than 16 KB

# --- the outputs, the runbook, the rules -----------------------------------------------------------

def test_the_outputs_feed_the_runbook(cfn_template):
    values = {n: cfn_template["Outputs"][n]["Value"] for n in ("PublicIp", "BackupBucketName", "BackupKmsKeyArn", "AlarmTopicArn")}
    assert values == {"PublicIp": {"Ref": "ElasticIp"}, "BackupBucketName": {"Ref": "BackupBucket"},
                      "BackupKmsKeyArn": {"Fn::GetAtt": "BackupKmsKey.Arn"}, "AlarmTopicArn": {"Ref": "AlarmTopic"}}
    assert [n for n in values if n not in DEPLOY] == []
    for text in ("BACKUP_S3_URI=s3://", "BACKUP_KMS_KEY_ID=", "OnCallEmail", "HostedZoneId", "AllowedHttpCidr",
                 "local encrypted-volume target", "Confirm subscription"):
        assert text in DEPLOY, text

FILES = ("export COMPOSE_ENV_FILES=/etc/solace/staging.env",
         "export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml")

def _host_blocks():
    """The shell blocks of the runbook that use compose, without their indentation."""
    blocks = re.findall(r"^( *)```bash\n(.*?)^\1```$", DEPLOY, re.M | re.S)
    return [textwrap.dedent(b) for _, b in blocks if re.search(r"^[^#\n]*\bdocker compose\b", b, re.M)]

def test_every_compose_block_names_its_files():
    # each block may be pasted into a new session. Without the exports compose loads only the base file, says nothing, and
    # does not know pg-backup
    blocks = _host_blocks()
    assert len(blocks) == 5   # the build and the start are two: the services stop in order between them (WS-13.F9)
    for block in blocks:
        first = re.search(r"^[^#\n]*\bdocker compose\b", block, re.M).start()
        assert all(0 <= block.find(line + "\n") < first for line in FILES), block

def test_the_teardown_stops_the_backup_agent(tmp_path):
    services = yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    assert "pg-backup" not in services                       # so the base file alone would leave it running
    (block,) = (b for b in _host_blocks() if "docker compose stop" in b)
    stub = f'cd() {{ :; }}\ndocker() {{ echo "$COMPOSE_ENV_FILES $COMPOSE_FILE $*" >>"{tmp_path}/calls"; }}\n'
    subprocess.run(["bash", "-euc", stub + block], capture_output=True, timeout=30, check=True,  # noqa: S603, S607
                   env={"PATH": os.environ["PATH"]})
    calls = [c.split(" ", 2) for c in (tmp_path / "calls").read_text().splitlines()]
    assert calls[0][2] == "compose stop" and any("pg-backup" in c[2] for c in calls)
    assert {(e, f) for e, f, _ in calls} == {tuple(line.split("=", 1)[1] for line in FILES)}
    # and somebody looks at the result before the instance goes
    text = DEPLOY.split("## 8.", 1)[1].split("aws ec2 stop-instances", 1)[0]
    after = " ".join(text.split("docker compose stop", 1)[1].split())
    assert "`pg-backup`" in after and "Exited (0)" in after and "the spool is empty" in after and "`error:`" in after
    assert "the spool is empty" in (REPO / "deploy/backup/solace-backup.sh").read_text(encoding="utf-8")

def test_the_host_replacement_names_the_files_for_the_backup_status():
    new_host = DEPLOY.split("**A new host on purpose**", 1)[1].split("\n## ", 1)[0]
    assert new_host.index("`COMPOSE_FILE`") < new_host.index("docker compose run --rm --quiet-build backup status")

def test_the_teardown_unmounts_first_and_names_what_stays():
    # a mounted volume cannot be detached, and the snapshot holds everything the database held (D-24)
    teardown = DEPLOY.split("## 8.", 1)[1].split("To revoke the deployer grant", 1)[0]
    assert teardown.index("docker compose stop") < teardown.index("aws ec2 stop-instances") < teardown.index("delete-stack")
    for text in ("snapshot", "35 days", "delete-snapshot", "BackupKmsKey", "backup bucket"):
        assert text in teardown, text
    assert "terminates the instance and its EBS volume" not in teardown

def _guard(template):
    rules = AWS_DIR / "guard/solace-staging.guard"
    return subprocess.run(["cfn-guard", "validate", "-d", str(template), "-r", str(rules)],  # noqa: S603, S607
                          capture_output=True, text=True, timeout=120, check=False)

def _needs_guard():
    if shutil.which("cfn-guard") is None:
        pytest.skip("cfn-guard not installed locally; WS-01 runs it in make ci-local")

def test_the_guard_rules_are_there_and_name_every_subject():
    text = (AWS_DIR / "guard/solace-staging.guard").read_text(encoding="utf-8")
    assert text.isascii()
    for kind in ("AWS::EC2::Volume", "AWS::EC2::Instance", "AWS::EC2::SecurityGroup", "AWS::EC2::SecurityGroupIngress",
                 "AWS::S3::Bucket", "AWS::KMS::Key"):
        assert f"'{kind}'" in text, kind
    # with any other protocol EC2 ignores the ports, and a range from 80 to 443 has two allowed ends. Pinned here too,
    # because the cases below skip where cfn-guard is not installed
    for rule in ("only_the_web_ports_are_open", "no_other_ingress_rule_opens_a_port"):
        body = text.split(f"rule {rule} ", 1)[1].split("\nrule ", 1)[0]
        for clause in ("IpProtocol == 'tcp'", "FromPort IN [80, 443]", "FromPort == ToPort"):
            assert clause in body, (rule, clause)

def test_cfn_guard_passes():
    _needs_guard()
    out = _guard(TEMPLATE)
    assert out.returncode == 0, out.stdout + out.stderr

def _break(path, value):
    def change(t):
        *parents, last = path
        for step in parents:
            t = t[step]
        t[last] = value
    return change

@pytest.mark.parametrize("change", [
    _break(("DataVolume", "Properties", "Encrypted"), False),
    _break(("Instance", "Properties", "BlockDeviceMappings", 0, "Ebs", "Encrypted"), False),
    _break(("SecurityGroup", "Properties", "SecurityGroupIngress", 0, "FromPort"), 22),
    _break(("SecurityGroup", "Properties", "SecurityGroupIngress", 0, "ToPort"), 90),
    _break(("SecurityGroup", "Properties", "SecurityGroupIngress", 0), {"IpProtocol": "-1", "CidrIp": "0.0.0.0/0"}),
    _break(("Extra",), {"Type": "AWS::EC2::SecurityGroupIngress",
                        "Properties": {"IpProtocol": "tcp", "FromPort": 22, "ToPort": 22, "CidrIp": "0.0.0.0/0"}}),
    *(_break(("SecurityGroup", "Properties", "SecurityGroupIngress", 0, "IpProtocol"), p) for p in ("-1", -1, "icmp", "50")),
    *(_break(("Extra",), {"Type": "AWS::EC2::SecurityGroupIngress",
                          "Properties": {"IpProtocol": p, "FromPort": a, "ToPort": b, "CidrIp": "0.0.0.0/0"}})
      for p, a, b in (("tcp", 80, 443), ("udp", 80, 443), ("udp", 443, 443), ("-1", 80, 80), ("icmp", 80, 80), ("tcp", 443, 80))),
    _break(("Extra",), {"Type": "AWS::EC2::SecurityGroupIngress", "Properties": {"FromPort": 80, "ToPort": 80, "CidrIp": "0.0.0.0/0"}}),
    _break(("BackupBucket", "Properties", "PublicAccessBlockConfiguration", "BlockPublicPolicy"), False),
    _break(("ArtifactBucket", "Properties", "VersioningConfiguration", "Status"), "Suspended"),
    _break(("BackupBucket", "Properties", "BucketEncryption"), {"ServerSideEncryptionConfiguration": [
        {"ServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]}),
    _break(("Extra",), {"Type": "AWS::S3::Bucket"}),
    _break(("BackupKmsKey", "Properties", "EnableKeyRotation"), False)])
def test_cfn_guard_refuses_each_broken_template(cfn_template, tmp_path, change):
    _needs_guard()
    broken = json.loads(json.dumps(cfn_template))
    good = tmp_path / "good.yaml"
    good.write_text(yaml.safe_dump(broken))
    assert _guard(good).returncode == 0                      # so the change below is the reason
    change(broken["Resources"])
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(broken))
    assert _guard(bad).returncode != 0
