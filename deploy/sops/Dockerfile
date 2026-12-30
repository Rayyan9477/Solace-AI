# solace/sops-tools: the pinned sops and age, and the Python packages of deploy/render_secrets.py (D-07, WS-03.8).
#
#   docker build -f deploy/sops/Dockerfile -t solace/sops-tools .        (from the repository root)
#
# It holds no repository code, no SOPS file and no key. Mount the repository read-only at /src, run it with
# --network none, and mount the age key file read-only only for a render. Commands: docs/runbooks/secrets.md.
#
# WS-01.F6: sops and age are built here, because the programs of their releases hold a Go and modules with known flaws.
# go.mod has the versions (sops and age as in tools.json); go.sum has the hash of every module, and the build fails on
# another one. A new version: `go get <module>@<version>` in this directory with the Go below, then `go mod verify`.
FROM golang:1.27.5-alpine@sha256:8a75a689dd0c842764e6df05ff6d8a06fd2c2824f3668352f747bef28e6b39fa AS tools
COPY deploy/sops/go.mod deploy/sops/go.sum /build/
WORKDIR /build
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/ \
      github.com/getsops/sops/v3/cmd/sops filippo.io/age/cmd/age filippo.io/age/cmd/age-keygen \
 && go clean -cache -modcache

FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
COPY --from=tools /out/ /usr/local/bin/
COPY deploy/sops/requirements.txt /opt/sops-tools/
# nothing in here installs a Debian package or opens an SQLite file, so apt and SQLite do not ship with their holes
RUN dpkg --purge --force-remove-protected --force-depends apt libapt-pkg7.0 libseccomp2 sqv libsqlite3-0 liblastlog2-2 \
 && pip install --no-cache-dir --no-deps --require-hashes --only-binary :all: -r /opt/sops-tools/requirements.txt
ENV PYTHONPATH=/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /src
CMD ["sops", "--version"]
