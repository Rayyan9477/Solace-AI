# syntax=docker/dockerfile:1.7
# solace/pg-backup: the backup agent, the restore and the backup commands (MVP-037, WS-03.9, WS-03.16).
#
#   docker build -f deploy/backup/Dockerfile -t solace/pg-backup:dev .        (from the repository root)
#
# The base is the image of the postgres service, so that pg_basebackup and the server that replays the WAL are the same
# version. It holds no key and no address: docker-compose.backup.yml gives it both. Runbook: docs/runbooks/backup-restore.md.
# Pinned by digest: the value of POSTGRES_IMAGE in scripts/db/images.py, which docker-compose.yml also runs.
ARG POSTGRES_IMAGE=postgres:16-alpine@sha256:e7642ac3e515e24afb33f63eb6a21f3326e4c0ae6110129f5ef206ee48502c93
FROM ${POSTGRES_IMAGE}
# a local test base may already hold both
RUN command -v gpg && command -v aws || apk add --no-cache gnupg aws-cli
COPY deploy/backup/solace-backup.sh /usr/local/bin/solace-backup
COPY deploy/backup/solace-restore.sh /usr/local/bin/solace-restore
COPY deploy/backup/solace-backup-cli.sh /usr/local/bin/solace-backup-cli
RUN cd /usr/local/bin && sed -i 's/\r$//' solace-backup solace-restore solace-backup-cli \
 && chmod 0755 solace-backup solace-restore solace-backup-cli && sh -n solace-backup && sh -n solace-restore && sh -n solace-backup-cli
ENTRYPOINT ["solace-backup"]
CMD []
