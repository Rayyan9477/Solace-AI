"""WS-03.F7: which timeline a second restore needs (backup-restore.md, "A second restore in the same incident").

For a time that the first restore left behind it is the older one: the newer one would give the same too early database again. For a
time after the first restore was made it is the newer one: the older one ended there. The script says which one holds the time, and
refuses the other (WS-08.F4)."""
import re
import time

import pytest

from tests.deploy.test_mvp_037_backup_restore import (  # noqa: F401 - the fixture
    _change_target,
    _last_line,
    _manifests,
    _now,
    _wait_for_wal,
    backed_up,
)


def _restore(p, *args, code=0):
    p.stop("postgres")
    done = p.run("pg-restore", "--wipe", *args, profiles=["restore"], check=False)
    assert done.returncode == code, done.stderr
    return done


def _the_way(refused, right, wrong):
    """The last line of a refusal names the one timeline that has the asked time, and changed nothing."""
    said = refused.stderr.strip().splitlines()[-1]
    print(said)
    assert f"Only --timeline {right} holds the target time" in said and said.endswith("Nothing was changed"), said
    assert f"timeline {right} holds " in said and f"timeline {wrong} holds " in said
    return said


def _found(p):
    p.up(["postgres"])
    return [row for row, in p.psql("SELECT id FROM backup_drill ORDER BY id")]


@pytest.mark.integration
@pytest.mark.e2e
def test_only_the_timeline_of_the_first_restore_reaches_a_later_time(backed_up):  # noqa: F811
    p, target = backed_up
    p.execute("CREATE TABLE backup_drill(id int primary key)")
    p.execute("INSERT INTO backup_drill VALUES (1)")
    early = _now(p)
    p.execute("INSERT INTO backup_drill VALUES (2)")   # stands for an erasure of 12:00
    wanted = _now(p)
    p.execute("INSERT INTO backup_drill VALUES (3)")
    _wait_for_wal(p, target)
    p.stop("pg-backup")

    first = _restore(p, "--target-time", early)
    printed = re.search(r"restoring \S+, timeline (\d+)$", first.stderr, re.M)[1]   # the number that the runbook asks for
    assert _found(p) == [1]
    p.execute("CREATE TABLE after_the_first_restore(id int)")   # as the ALTER ROLE of the first point of the checklist
    p.stop("postgres")

    refused = _restore(p, "--target-time", wanted, code=1)
    assert "--timeline 2 restores its changes too, --timeline 1 leaves them out" in refused.stderr
    _the_way(refused, right=1, wrong=2)
    wrong = _restore(p, "--target-time", wanted, "--timeline", "2", code=1)     # before WS-08.F4: exit 0 and the early database
    assert "timeline 2 does not hold the target time" in _the_way(wrong, right=1, wrong=2)
    assert _found(p) == [1]
    right = _restore(p, "--target-time", wanted, "--timeline", printed)
    assert early < re.search(r"recovered_to=(\S+Z)$", _last_line(right))[1] <= wanted
    assert _found(p) == [1, 2]


@pytest.mark.integration
@pytest.mark.e2e
def test_a_time_after_the_first_restore_was_made_is_only_on_the_new_timeline(backed_up):  # noqa: F811
    p, target = backed_up
    p.execute("CREATE TABLE backup_drill(id int primary key)")
    p.execute("INSERT INTO backup_drill VALUES (1)")
    early = _now(p)
    p.execute("INSERT INTO backup_drill VALUES (2)")   # the mistake that the first restore takes away
    behind = _now(p)
    p.execute("CREATE TABLE the_last_change_of_the_old_timeline(id int)")
    _wait_for_wal(p, target)
    p.stop("pg-backup")
    first = _restore(p, "--target-time", early)
    printed = re.search(r"restoring \S+, timeline (\d+)$", first.stderr, re.M)[1]

    p.up(["postgres", "pg-backup"])   # the services are open again
    deadline = time.monotonic() + 120
    while not any(m["timeline"] == 2 for m in _manifests(target).values()):
        assert time.monotonic() < deadline, "no base backup of the new timeline"
        time.sleep(2)
    p.execute("INSERT INTO backup_drill VALUES (10)")
    wanted = _now(p)
    p.execute("INSERT INTO backup_drill VALUES (11)")   # the second mistake
    _wait_for_wal(p, target)
    p.stop("pg-backup")

    refused = _restore(p, "--target-time", wanted, "--timeline", printed, code=1)
    assert f"later than the last archived change of timeline {printed}" in refused.stderr and "none for everything" in refused.stderr
    assert ", or none for everything" not in _the_way(refused, right=2, wrong=1)   # it ends before the first restore
    for args in ((), ("--timeline", "2")):             # the target knows the new timeline, so nothing asked for the option
        _the_way(_restore(p, "--target-time", behind, *args, code=1), right=1, wrong=2)
    _restore(p, "--target-time", wanted)               # what the runbook says: without the option
    assert _found(p) == [1, 10]

    wrong = _restore(p, "--timeline", printed)         # "none for everything": no asked time, so nothing to refuse
    assert re.search(r"recovered_to=(\S+Z)$", _last_line(wrong))[1] < wanted   # the only sign
    assert _found(p) == [1, 2]
    # after more than one restore: the number of the newest base backup that was complete before that time
    before = [m for _, m in sorted(_manifests(target).items()) if m["completed_at"] <= wanted]
    _restore(p, "--target-time", wanted, "--timeline", str(before[-1]["timeline"]))
    assert _found(p) == [1, 10]


@pytest.mark.integration
@pytest.mark.e2e
def test_accept_loss_on_the_new_timeline_keeps_every_change_before_the_hole(backed_up):  # noqa: F811
    """WS-08.F4: the advice in that message reads WAL that the recovery needs, and must leave it where it is."""
    p, target = backed_up
    p.execute("CREATE TABLE backup_drill(id int primary key)")
    p.execute("INSERT INTO backup_drill VALUES (1)")
    early = _now(p)
    p.execute("INSERT INTO backup_drill VALUES (2)")
    _wait_for_wal(p, target)
    p.stop("pg-backup")
    _restore(p, "--target-time", early)
    p.up(["postgres", "pg-backup"])
    deadline = time.monotonic() + 120
    while not any(m["timeline"] == 2 for m in _manifests(target).values()):
        assert time.monotonic() < deadline, "no base backup of the new timeline"
        time.sleep(2)
    p.execute("INSERT INTO backup_drill VALUES (10)")
    _wait_for_wal(p, target)
    p.execute("INSERT INTO backup_drill VALUES (11)")
    lost = _wait_for_wal(p, target)
    wanted = _now(p)
    p.execute("CHECKPOINT")                            # WAL after the hole, and no change in it
    _wait_for_wal(p, target)
    p.stop("pg-backup")
    p.stop("postgres")
    p.destroy_volume("postgres", "postgres_data")      # it has the lost file too
    _change_target(p, target, "rm", f"/backup-target/wal/{lost}.gpg")

    refused = _restore(p, "--target-time", wanted, code=1)
    assert f"the WAL file {lost} is missing" in refused.stderr and "--accept-loss does that" in refused.stderr
    _restore(p, "--target-time", wanted, "--accept-loss")
    assert _found(p) == [1, 10]
