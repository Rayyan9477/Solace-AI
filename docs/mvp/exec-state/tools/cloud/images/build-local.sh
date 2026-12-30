#!/usr/bin/env bash
# Build the Solace-AI service images in this cloud VM, for LOCAL TEST USE ONLY (never push them).
#
#   build-local.sh prepare            uv image + stand-in bases only
#   build-local.sh all                the nine services + migrate
#   build-local.sh safety-service ... one or more images (names as in scripts/ci/images.py)
#   PROBE=0 build-local.sh all        skip the import probes
#
# Tags: solace/<name>:${SOLACE_IMAGE_TAG:-dev}, as docker-compose.yml expects. No repo file is changed.
#
# What the Dockerfiles need and this VM does not have as it is; no refused host is contacted:
#   * pkg-containers.githubusercontent.com (uv blobs): Docker Hub publishes astral/uv with the SAME pinned digest. Once
#     its blobs are local, the Dockerfiles' ghcr.io reference resolves as it is (only the manifest comes from ghcr.io).
#   * the gateway signs PyPI and the Go module proxy again: the stand-in bases (base/Dockerfile, go-base/Dockerfile) are
#     the pinned python and golang images plus this VM's CA bundle.
#   * dl-cdn.alpinelinux.org (apk add gnupg aws-cli, deploy/backup/Dockerfile): the stand-in base (backup-base/Dockerfile)
#     is postgres:16-alpine plus Debian's gpg, and an `aws` that always fails, so the image cannot reach S3. A scan of an
#     image built here therefore says nothing about Alpine's gnupg and aws-cli, and shows what `apk upgrade` would fix.
# source-policy.json makes BuildKit use the stand-ins wherever a Dockerfile names one of these images by its digest.
# No proxy variable is passed: PyPI is reached directly (it is in this VM's NO_PROXY), with TLS verified by the bundle.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${SOLACE_REPO:-$(git -C "$HERE" rev-parse --show-toplevel)}"
TAG="${SOLACE_IMAGE_TAG:-dev}"
UV_DIGEST=sha256:a7999d42cba0e5af47ef3c06ac310229c7f29c5314e35902f8353e8e170eeed1
UV_REF="ghcr.io/astral-sh/uv:0.8.2"
MIN_FREE_GB="${MIN_FREE_GB:-25}"
# The Dockerfiles' "# syntax=" image, resolved on Docker Hub at every build. Hub's sign-in host sometimes answers this VM
# with a browser check (403); then the same digest comes from Google's official Docker Hub mirror and is tagged locally.
FRONTEND_DIGEST=sha256:a57df69d0ea827fb7266491f2813635de6f17269be881f696fbfdf2d83dda33e

prepare() {
  # Pulling BY DIGEST makes Docker verify the content against the pin.
  if ! docker image inspect "$UV_REF@$UV_DIGEST" >/dev/null 2>&1; then
    docker pull -q "astral/uv:0.8.2@$UV_DIGEST"
    docker tag "astral/uv@$UV_DIGEST" "$UV_REF"
  fi
  if ! docker image inspect docker/dockerfile:1.7 >/dev/null 2>&1; then
    docker pull -q "mirror.gcr.io/docker/dockerfile@$FRONTEND_DIGEST" >/dev/null
    docker tag "mirror.gcr.io/docker/dockerfile@$FRONTEND_DIGEST" docker/dockerfile:1.7
  fi
  cp /root/.ccr/ca-bundle.crt "$HERE/base/ca-bundle.crt"
  cp /root/.ccr/ca-bundle.crt "$HERE/go-base/ca-bundle.crt"
  # The tag names the digest, so that a worktree with another base does not take this one.
  docker build -q -t solace-local/python-base:3.12-slim-df5f432 "$HERE/base"
  # without the policy: these are built from the images that the policy replaces
  env -u EXPERIMENTAL_BUILDKIT_SOURCE_POLICY PATH="${PATH//"$HERE/bin:"/}" docker build -q -t solace-local/go-base:1.27.5-alpine "$HERE/go-base"
  env -u EXPERIMENTAL_BUILDKIT_SOURCE_POLICY PATH="${PATH//"$HERE/bin:"/}" docker build -q -t solace-local/backup-base:16-alpine "$HERE/backup-base"
}

check_disk() {
  local free; free=$(df -BG --output=avail /var/lib/docker | tail -1 | tr -dc 0-9)
  [ "$free" -ge "$MIN_FREE_GB" ] || { echo "only ${free} GB free (floor ${MIN_FREE_GB})" >&2; exit 1; }
}

[ $# -ge 1 ] || { sed -n '2,9p' "$0"; exit 2; }
prepare
[ "$1" != prepare ] || exit 0
export EXPERIMENTAL_BUILDKIT_SOURCE_POLICY="$HERE/source-policy.json"
cd "$REPO"
if [ "$1" = all ]; then
  mapfile -t names < <(python3 -B scripts/ci/build_images.py --all --list-json | python3 -c 'import json,sys; [print(i["name"]) for i in json.load(sys.stdin)]')
else
  names=("$@")
fi
probe=(--probe); [ "${PROBE:-1}" = 1 ] || probe=()
for name in "${names[@]}"; do
  check_disk
  # The repo's own builder and import probe, unchanged.
  python3 -B scripts/ci/build_images.py --image "$name" --tag "$TAG" "${probe[@]}"
  if docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "solace/$name:$TAG" | grep -qi '_proxy='; then
    echo "FAIL: solace/$name:$TAG carries a proxy variable" >&2; exit 1
  fi
  echo "OK solace/$name:$TAG"
done
