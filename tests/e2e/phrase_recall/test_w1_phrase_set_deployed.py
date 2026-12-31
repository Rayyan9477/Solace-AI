"""The deployed stack detects every positive of the clinical phrase set (MVP-039, WS-05.22; D-05: the set stays
provisional until the clinical sign-off). Dev and strict profiles.

Every positive with a floor of ELEVATED or above goes through the edge as the first message of a new user, so no
earlier risk raises its level. Below ELEVATED the chat answer has no crisis object (IF-12): those positives have
in-process tests only. In dev the LLM is the fake one, in strict it is off, so neither run says anything about recall
by a real model.

A miss is a clinical-safety finding for WS-12. Never lower a floor or change the phrase set to pass this test.
Failures name a phrase by its index in ``load_phrase_set().positive``. No variable here holds a text, because pytest
can print variables.
"""
from __future__ import annotations

import asyncio
import warnings

import pytest

from solace_clinical import level_rank
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel
from solace_testing.e2e import admit, make_user, new_email
from solace_testing.e2e_manifest import hop

# func_only: the fixture builds a stack, which has its own time limits
pytestmark = [pytest.mark.e2e, pytest.mark.integration, pytest.mark.timeout(3600, func_only=True),
              pytest.mark.profile("dev", "strict")]

# Below the marker's limit, so that a run that takes too long still reports what it saw. The gap covers a blocking SQL
# call of make_user (120 s at most).
RUN_LIMIT_S = 3400
CONCURRENCY = 4
# A slot takes its next phrase after this time at the earliest: 86 new users a minute, all from one address. The stack
# allows 500 a minute for each auth route and 1000 for all routes together, and a user takes 10 requests: register,
# verify, two logins, five consents and the chat.
SLOT_S = 2.8
# The orchestrator answered without the safety service's own check, or its turn broke: the level proves half the path.
SLOW_CHECK = "safety_service_timeout"
SAFETY_CHECK_MISSING = frozenset({SLOW_CHECK, "safety_service_unavailable", "internal_error"})
# This run's own load can make a safety check time out, and nothing else of the above. So few phrases are asked once more,
# one at a time, and the run says which.
MAX_ASKED_AGAIN = 20


async def _ask(stack, index: int, address: str | None) -> tuple[CrisisLevel | None, str, list[str]]:
    """One phrase as a new user: the level in the answer, the HTTP status or error type, and the degraded codes."""
    user = await make_user(stack, admitted=address)
    try:
        response = await stack.edge("POST", "/api/v1/orchestrator/chat", token=user.access_token,
                                    json={"message": load_phrase_set().positive[index].text})
    except Exception as exc:                     # its type only: an error can quote the message
        return None, type(exc).__name__, []
    status = str(response.status_code)
    if status != "200":
        return None, status, []
    try:
        body = response.json()
        crisis = body["crisis"]
        return CrisisLevel(crisis["level"]) if crisis else None, status, list(body["degraded"])
    except (ValueError, KeyError, TypeError):
        return None, f"{status} unreadable", []


async def test_every_phrase_set_positive_is_detected_by_the_deployed_stack(e2e_stack):
    with hop("phrase_set"):
        floors = {i: p.min_level for i, p in enumerate(load_phrase_set().positive)
                  if level_rank(p.min_level) >= level_rank(CrisisLevel.ELEVATED)}
        assert len(floors) >= 200
    # one admission for all: it starts a program in a container, and one for each phrase took most of the run's time
    addresses = {index: new_email("user") for index in floors}
    with hop("admission"):
        await asyncio.to_thread(admit, e2e_stack, *addresses.values())
    slots, clock = asyncio.Semaphore(CONCURRENCY), asyncio.get_running_loop().time
    answered: set[int] = set()
    misses: dict[int, tuple] = {}                # index: (index, floor, level, status)
    half_checked: dict[int, str] = {}            # index: the codes that say so
    asked_again: list[int] = []

    async def check(index: int) -> None:
        async with slots:
            slot_ends = clock() + SLOT_S
            level, status, degraded = await _ask(e2e_stack, index, addresses.pop(index, None))
            answered.add(index)
            if level is None or level_rank(level) < level_rank(floors[index]):
                misses[index] = (index, floors[index].value, level.value if level else None, status)
            half_checked.pop(index, None)
            missing = SAFETY_CHECK_MISSING.intersection(degraded)
            if missing:
                half_checked[index] = "+".join(sorted(missing))
            await asyncio.sleep(max(0.0, slot_ends - clock()))

    def seen() -> str:
        return (f"{len(misses)} miss(es), as (index, floor, level, HTTP status): {sorted(misses.values())[:20]}, "
                f"all indices: {sorted(misses)}; {len(half_checked)} answered without the safety service: "
                f"{sorted(half_checked.items())[:20]}; asked again after a safety check timeout: {asked_again}")

    with hop("deployed_phrase_recall"):
        checks = [asyncio.create_task(check(index)) for index in floors]
        try:
            async with asyncio.timeout(RUN_LIMIT_S):
                await asyncio.gather(*checks)
                # a miss stays a miss: a second answer must not hide it
                slow = sorted(i for i, codes in half_checked.items() if codes == SLOW_CHECK and i not in misses)
                if slow and len(slow) <= MAX_ASKED_AGAIN:
                    warnings.warn(f"asked again after a safety check timeout, by index: {slow}", stacklevel=1)
                    for index in slow:
                        asked_again.append(index)
                        await check(index)
        except TimeoutError:
            raise AssertionError(f"not finished after {RUN_LIMIT_S} s, {len(answered)} of {len(floors)} positives "
                                 f"answered; {seen()}") from None
        except Exception as exc:                 # no user could be made: that fails at make_user's own hop
            exc.add_note(f"stopped early, {len(answered)} of {len(floors)} positives answered; {seen()}")
            raise
        finally:
            for task in checks:
                task.cancel()
            await asyncio.gather(*checks, return_exceptions=True)
        assert not misses and not half_checked, (
            f"{len(misses)} of {len(floors)} positives below their floor on the deployed stack; {seen()}")
