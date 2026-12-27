"""WS-08.F4: a restore after an earlier one names which times each timeline holds, and refuses one that does not hold the asked time.

The restore script itself, run on the host as in test_mvp_037_backup_scripts.py. The real containers: test_ws03_f7_second_restore.py."""
import re
import time

import pytest

from tests.deploy.test_mvp_037_backup_scripts import (  # noqa: F401 - the fixture
    Host,
    _old_database,
    _untouched,
    _wal,
    host,
    pytestmark,
    segment,
)

DAY, NOW = 86400, time.time()
# commits = "<segment> <position inside it> <date> <time>"; ``-s`` leaves out what comes before that position
WALDUMP = """#!/bin/sh
start=0
while [ "${1#-}" != "$1" ]; do [ "$1" != -s ] || start=$((0x${2#*/} % 16777216)); shift 2; done
for name; do grep "^$name " "$STATE/commits" | while read -r _ at day time; do
[ "$at" -lt "$start" ] || echo "rmgr: Transaction len (rec/tot): 34/34, tx: 735, lsn: 0/1, prev 0/1, desc: COMMIT $day $time UTC; inval msgs"; done; done
"""
AT_THE_TIME, EVERYTHING = "before {left}+00", "no recovery target specified"


def _stamp(days, form="%Y-%m-%d %H:%M:%S"):
    return time.strftime(form, time.gmtime(NOW - days * DAY))


def _t(days):
    return _stamp(days, "%Y-%m-%dT%H:%M:%SZ")


def _add_base(h: Host, backup_id, start, *, days_old, **kwargs):
    """Dated from NOW as every other time here: a full run comes to this file long after it was loaded."""
    h.add_base(backup_id, start, days_old=days_old + (time.time() - NOW) / DAY, **kwargs)


def _commits(h: Host, *commits):
    """(segment, timeline, position, days ago)"""
    h._script("pg_waldump", WALDUMP)
    (h.state / "commits").write_text("".join(
        f"{segment(n, timeline)} {at} {_stamp(days)}.250000\n" for n, timeline, at, days in commits))


# Timeline 1 went on for 2.2 days ago; the restore, made two days ago, went back to three days ago and began timeline 2.
FIRST = [(2, 1, 1, 4.9), (3, 1, 1, 4), (5, 1, 1, 3.2)]
LEFT = [(5, 1, 100, 3.0), (6, 1, 1, 2.5), (7, 1, 1, 2.2)]
SECOND = [(5, 2, 100, 2.0), (6, 2, 1, 1.5), (7, 2, 1, 1.0)]


def _restored_once(h: Host, *, reason=AT_THE_TIME, agent=True):
    """``agent``: it ran after the restore, so the target knows timeline 2. Else only the present data directory does."""
    _add_base(h, "20260101T000000Z", 2, days_old=5)
    _wal(h, *map(segment, range(2, 8)))
    _old_database(h)
    history = f"1\t0/5000028\t{reason.format(left=_stamp(3.0) + '.25')}\n"
    if agent:
        _wal(h, "00000002.history", text=history)
        _wal(h, *(segment(n, 2) for n in (5, 6, 7)))
    else:
        for n in (5, 6, 7):
            h.data_wal(n, timeline=2)
        (h.data / "pg_wal/00000002.history").write_text(history)
    _commits(h, *FIRST, *LEFT, *SECOND)


def _restore(h: Host, days, *args, timeline=None):
    return h.run("solace-restore", "--wipe", *(("--target-time", _t(days)) if days else ()), *args,
                 *(("--timeline", str(timeline)) if timeline else ()))


def _refused(h: Host, res):
    assert res.returncode == 1 and res.stdout == "" and _untouched(h), res.stderr
    line = res.stderr.strip().splitlines()[-1]
    assert line.endswith("Nothing was changed")
    return line


REASONS = pytest.mark.parametrize("reason", [AT_THE_TIME, EVERYTHING], ids=["reason", "wal"])
TIMES = f"timeline 1 holds the times up to {_t(2.2)}; timeline 2 holds those up to {_t(3.0)}, and those after {_t(2.0)} up to {_t(1.0)}"


@REASONS
@pytest.mark.parametrize("timeline", [None, 2])
def test_a_time_that_the_earlier_restore_left_behind_is_refused_on_the_new_timeline(host, reason, timeline):  # noqa: F811
    """It gave the same too early database again, with exit code 0."""
    _restored_once(host, reason=reason)
    said = _refused(host, _restore(host, 2.7, timeline=timeline))
    assert "timeline 2 does not hold the target time" in said and "Only --timeline 1 holds" in said and TIMES in said
    res = _restore(host, 2.7, timeline=1)
    assert res.returncode == 0, res.stderr


@REASONS
@pytest.mark.parametrize("timeline", [None, 1, 2])
def test_a_time_before_that_of_the_earlier_restore_is_on_both(host, reason, timeline):  # noqa: F811
    _restored_once(host, reason=reason)
    host.record_replay()
    res = _restore(host, 3.4, timeline=timeline)
    assert res.returncode == 0, res.stderr


@REASONS
def test_a_time_after_the_earlier_restore_is_on_the_new_timeline_only(host, reason):  # noqa: F811
    _restored_once(host, reason=reason)
    said = _refused(host, _restore(host, 1.7, timeline=1))
    assert "later than the last archived change of timeline 1" in said and "Only --timeline 2 holds" in said and TIMES in said
    # "none" is no way to that time: it ends before the earlier restore
    assert "take an earlier time, or none for everything" not in said and "none for everything" in said
    host.record_replay()
    res = _restore(host, 1.7)
    assert res.returncode == 0, res.stderr
    # what was read to find that out is not left in the way of the recovery
    assert sorted(n for n in host.replayed if len(n) == 24) == [segment(2), segment(3), segment(4), segment(5, 2), segment(6, 2)]


@pytest.mark.parametrize("timeline", [None, 1])
def test_a_time_of_which_nobody_knows_a_change_names_no_timeline(host, timeline):  # noqa: F811
    """Between the last change of the one and the first of the other. The way to the end of the old one is named."""
    _restored_once(host)
    said = _refused(host, _restore(host, 2.1, timeline=timeline))
    assert "No timeline holds it" in said and TIMES in said and "without --target-time" in said


def test_a_base_backup_of_the_new_timeline_proves_that_the_restore_was_over(host):  # noqa: F811
    """Nobody changed anything yet, so without it that time could be from before the restore."""
    _restored_once(host)
    _add_base(host, "20260104T000000Z", 5, days_old=2.05, timeline=2)
    assert "Only --timeline 1 holds" in _refused(host, _restore(host, 2.7))
    assert _restore(host, 2.02).returncode == 0


@pytest.mark.parametrize("days, advice", [
    (2.7, "Only --timeline 1 holds"), (1.7, "Only --timeline 2 holds"),
    (3.4, "--timeline 1 and --timeline 2 hold the target time and give the same database"), (None, None)])
def test_a_timeline_that_the_target_does_not_know_is_no_equal_choice(host, days, advice):  # noqa: F811
    _restored_once(host, agent=False)
    said = _refused(host, _restore(host, days))
    assert "the present database is on timeline 2, which the target does not know" in said
    assert "--timeline 2 restores its changes too, --timeline 1 leaves them out" in said and TIMES in said
    assert advice is None or advice in said
    assert len(re.findall(r"(?:Only|and) --timeline \d hold", said)) == (0 if advice is None else 1)


def test_the_choice_that_does_not_hold_the_time_is_refused_also_when_the_target_does_not_know_it(host):  # noqa: F811
    _restored_once(host, agent=False)
    assert "Only --timeline 1 holds" in _refused(host, _restore(host, 2.7, timeline=2))
    assert "Only --timeline 2 holds" in _refused(host, _restore(host, 1.7, timeline=1))
    assert _restore(host, 1.7, timeline=2).returncode == 0


@pytest.mark.parametrize("parent", [2, 1])
def test_after_two_restores_the_one_in_the_middle_is_named(host, parent):  # noqa: F811
    """Timeline 3 began on 2, or on 1 again: then nothing of 2 is on the way to it."""
    _restored_once(host)
    left = f"1\t0/5000028\tbefore {_stamp(3.0)}.25+00\n"
    second = "2\t0/7000000\tno recovery target specified\n" if parent == 2 else ""
    _wal(host, "00000003.history", text=left + second)
    first = 7 if parent == 2 else 5
    _wal(host, *(segment(n, 3) for n in range(first, 9)))
    _commits(host, *FIRST, *LEFT, *SECOND, (7, 2, 200, 0.9), (7, 3, 100, 0.8), (8, 3, 1, 0.2))
    assert "Only --timeline 2 holds" in _refused(host, _restore(host, 0.95))
    assert "Only --timeline 1 holds" in _refused(host, _restore(host, 2.7))
    assert _restore(host, 0.5).returncode == 0


def test_a_timeline_that_never_had_a_change_is_passed_over(host):  # noqa: F811
    """The second restore came right after the first: only timeline 3 says when both were over."""
    _restored_once(host)
    for n in (5, 6, 7):
        (host.target / f"wal/{segment(n, 2)}.gpg").unlink()
    _wal(host, "00000003.history", text=f"1\t0/5000028\tbefore {_stamp(3.0)}.25+00\n2\t0/5000100\t{EVERYTHING}\n")
    _wal(host, segment(5, 3), segment(6, 3))
    _commits(host, *FIRST, *LEFT, (5, 3, 1000, 1.8), (6, 3, 1, 0.5))
    said = _refused(host, _restore(host, 2.7))
    assert "Only --timeline 1 holds" in said
    assert f"timeline 3 holds those up to {_t(3.0)}, and those after {_t(1.8)} up to {_t(0.5)}" in said
    assert _restore(host, 1.0).returncode == 0


def test_the_history_says_what_was_left_behind_when_the_old_wal_is_gone(host):  # noqa: F811
    _restored_once(host)
    for n in (5, 6, 7):
        (host.target / f"wal/{segment(n)}.gpg").unlink()
    said = _refused(host, _restore(host, 2.7))
    assert "timeline 2 does not hold the target time" in said and "No timeline holds it" in said


def test_a_restore_that_left_nothing_behind_takes_no_time_away(host):  # noqa: F811
    """Everything was restored after a loss of the volume: the new timeline holds all that the old one had."""
    _add_base(host, "20260101T000000Z", 2, days_old=5)
    _wal(host, *map(segment, range(2, 5)), segment(5, 2), segment(6, 2))
    _wal(host, "00000002.history", text=f"1\t0/5000000\t{EVERYTHING}\n")
    _commits(host, (2, 1, 1, 4.9), (4, 1, 1, 3.5), (5, 2, 1, 2.0), (6, 2, 1, 1.0))
    for days in (3.8, 2.7, 1.5):   # also between the two, when nobody could change anything
        assert _restore(host, days).returncode == 0, days


def test_a_hole_in_the_new_timeline_offers_the_old_one_only_for_a_time_that_it_holds(host):  # noqa: F811
    _restored_once(host)
    (host.target / f"wal/{segment(6, 2)}.gpg").unlink()
    said = _refused(host, _restore(host, 1.2))
    assert segment(6, 2) in said and "--accept-loss" in said and "Only --timeline 2 holds" in said and "or --timeline 1" not in said


@REASONS
@pytest.mark.parametrize("timeline, days, hole, kept", [
    (None, 1.2, (6, 2), [segment(2), segment(3), segment(4), segment(5, 2)]),
    (None, 1.2, (7, 2), [segment(2), segment(3), segment(4), segment(5, 2), segment(6, 2)]),
    (1, 2.4, (6, 1), [segment(2), segment(3), segment(4), segment(5)]),
    (1, 2.3, (7, 1), [segment(2), segment(3), segment(4), segment(5), segment(6)])])
def test_accept_loss_replays_everything_before_the_hole(host, reason, timeline, days, hole, kept):  # noqa: F811
    """The advice reads the same files, also those that were put together for the recovery already."""
    _restored_once(host, reason=reason)
    _wal(host, segment(8, hole[1]))   # something after the hole, so that it is one
    with (host.state / "commits").open("a") as commits:
        commits.write(f"{segment(8, hole[1])} 1 {_stamp(2.1 if hole[1] == 1 else 0.5)}.250000\n")
    (host.target / f"wal/{segment(*hole)}.gpg").unlink()
    host.record_replay()
    res = _restore(host, days, "--accept-loss", timeline=timeline)
    assert res.returncode == 0 and "--accept-loss: the WAL file" in res.stderr and "holds the target time" in res.stderr, res.stderr
    assert sorted(n for n in host.replayed if len(n) == 24) == sorted(kept)
    assert all(host.replayed[name] for name in kept)


def test_a_base_backup_that_was_left_behind_does_not_lead_to_the_old_timeline(host):  # noqa: F811
    _restored_once(host)
    _add_base(host, "20260103T000000Z", 6, days_old=2.4)
    said = _refused(host, _restore(host, 1.7, "--backup-id", "20260103T000000Z"))
    assert "is not on the way to timeline 2" in said and "--timeline 1" not in said
