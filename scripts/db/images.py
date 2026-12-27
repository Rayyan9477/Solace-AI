"""Pinned container image references for the data platform (IF-03).

``POSTGRES_IMAGE`` is the one PostgreSQL 16 reference used by every real-Postgres test, the compose
files (WS-03.17) and the backup image. It is pinned by digest, so a moved tag cannot change what runs.
To bump it, pull the new tag and paste the digest printed by
``docker image inspect --format "{{index .RepoDigests 0}}" postgres:16-alpine``.
The digest is repeated in docker-compose.yml, deploy/backup/Dockerfile and the cloud build stand-in
(source-policy.json, backup-base/Dockerfile): tests/deploy/test_mvp_355_image_pins.py is red until all follow.
It is 16.16 (ruling of 2026-12-26, D-16); never go back behind a security release.
"""
from __future__ import annotations

from typing import Final

POSTGRES_IMAGE: Final[str] = (
    "postgres:16-alpine@sha256:e7642ac3e515e24afb33f63eb6a21f3326e4c0ae6110129f5ef206ee48502c93"
)

__all__ = ["POSTGRES_IMAGE"]
