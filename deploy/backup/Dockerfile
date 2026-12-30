# solace/pg-backup: the backup agent, the restore and the backup commands (MVP-037, WS-03.9, WS-03.16).
#
#   docker build -f deploy/backup/Dockerfile -t solace/pg-backup:dev .        (from the repository root)
#
# The base is the image of the postgres service, so that pg_basebackup and the server that replays the WAL are the same
# version. It holds no key and no address: docker-compose.backup.yml gives it both. Runbook: docs/runbooks/backup-restore.md.
# Pinned by digest: the value of POSTGRES_IMAGE in scripts/db/images.py, which docker-compose.yml also runs.
ARG POSTGRES_IMAGE=postgres:16-alpine@sha256:e7642ac3e515e24afb33f63eb6a21f3326e4c0ae6110129f5ef206ee48502c93

# WS-01.F6: gosu (which the base also calls su-exec) is built again, because the one of the base holds a Go with known flaws.
# go.sum has the hash of every module, and the build fails on another one.
FROM golang:1.27.5-alpine@sha256:8a75a689dd0c842764e6df05ff6d8a06fd2c2824f3668352f747bef28e6b39fa AS gosu
COPY deploy/backup/gosu/go.mod deploy/backup/gosu/go.sum /build/
WORKDIR /build
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/ github.com/tianon/gosu && go clean -cache -modcache

FROM ${POSTGRES_IMAGE}
COPY --from=gosu /out/gosu /usr/local/bin/gosu
# The upgrade brings the fixes of Alpine that the base does not have yet. A local test base may already hold both programs.
# Docker keeps this layer until the date changes, also on the host: set it to today with every release and for an urgent fix.
# The gate (scripts/ci/supply_chain.py) refuses one of more than 30 days.
ARG PACKAGES_DATE=2026-12-29
RUN command -v gpg && command -v aws || { apk upgrade --no-cache && apk add --no-cache gnupg aws-cli; }
COPY deploy/backup/solace-backup.sh /usr/local/bin/solace-backup
COPY deploy/backup/solace-restore.sh /usr/local/bin/solace-restore
COPY deploy/backup/solace-backup-cli.sh /usr/local/bin/solace-backup-cli
RUN cd /usr/local/bin && sed -i 's/\r$//' solace-backup solace-restore solace-backup-cli \
 && chmod 0755 solace-backup solace-restore solace-backup-cli && sh -n solace-backup && sh -n solace-restore && sh -n solace-backup-cli
ENTRYPOINT ["solace-backup"]
CMD []
