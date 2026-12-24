"""P2-2, MVP-224: refresh-token rotation + reuse detection on /auth/refresh.

Each refresh must use up the CONSUMED refresh token and issue a fresh pair, so a
replayed old refresh token is rejected once the grace for an exact retry is over. Replaying an already-rotated
token additionally revokes its family (the session it belongs to), and only that one.
"""
from __future__ import annotations

from uuid import UUID

from identity_testkit import SECRET, RotationClock, build_identity_app, claims, client_for, login, seed_user

from src.auth import InMemoryRefreshRotationStore, SessionConfig, SessionManager

REFRESH = "/api/v1/auth/refresh"


class _RecordingSessionManager(SessionManager):
    def __init__(self) -> None:
        super().__init__(SessionConfig(secret_key=SECRET))
        self.revoked_sessions: list = []

    async def revoke_session(self, session_id):
        self.revoked_sessions.append(session_id)
        return await super().revoke_session(session_id)


async def test_replayed_refresh_token_rejected_after_one_rotation():
    sessions, clock = _RecordingSessionManager(), RotationClock()
    app, state = build_identity_app(session_manager=sessions, rotation_store=InMemoryRefreshRotationStore(clock=clock))
    uid = (await seed_user(state)).user_id
    async with client_for(app) as c:
        pair, other = await login(c), await login(c)

        # First rotation succeeds and returns a fresh pair.
        resp = await c.post(REFRESH, json={"refresh_token": pair["refresh_token"]})
        assert resp.status_code == 200, resp.text
        assert resp.json()["refresh_token"] and resp.json()["access_token"]
        assert resp.json()["refresh_token"] != pair["refresh_token"]

        # Replaying the ORIGINAL (now consumed) refresh token after the grace is rejected...
        clock.now += 31
        replay = await c.post(REFRESH, json={"refresh_token": pair["refresh_token"]})
        assert replay.status_code == 401
        # ...and the reuse revokes the session of that token, and no other session of the user.
        assert sessions.revoked_sessions == [UUID(claims(pair["refresh_token"])["sid"])]
        (left,) = await sessions.get_user_sessions(uid)
        assert str(left.session_id) == claims(other["refresh_token"])["sid"]
        assert (await c.post(REFRESH, json={"refresh_token": other["refresh_token"]})).status_code == 200


async def test_rotated_refresh_token_still_works_once():
    sessions = _RecordingSessionManager()
    app, state = build_identity_app(session_manager=sessions)
    await seed_user(state)
    async with client_for(app) as c:
        pair = await login(c)
        resp1 = (await c.post(REFRESH, json={"refresh_token": pair["refresh_token"]})).json()
        # The freshly-issued refresh token is itself usable for the next rotation.
        resp2 = (await c.post(REFRESH, json={"refresh_token": resp1["refresh_token"]})).json()
    assert resp2["refresh_token"] and resp2["refresh_token"] != resp1["refresh_token"]
    assert sessions.revoked_sessions == []  # no reuse, no family revoke
