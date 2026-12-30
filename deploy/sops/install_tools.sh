#!/bin/sh
# Install the pinned sops, age and age-keygen (D-07, WS-03.8). Linux on amd64 only.
#
#   sh deploy/sops/install_tools.sh [TOOLS_JSON [TARGET_DIR]]     # defaults: the tools.json next to this file, /usr/local/bin
#
# The solace/sops-tools image does not use it any more: it builds the same versions from source (WS-01.F6). This installs
# the programs of the upstream releases, for a machine without that image.
#
# tools.json holds the version, the download address and the SHA-256 of each release asset. Both assets are downloaded
# and checked with `sha256sum -c` before anything is unpacked or installed; on any mismatch or failed download nothing
# is installed and the exit code is 1. python3 does the download, because the slim Python image has no curl.
set -eu

tools=${1:-$(dirname -- "$0")/tools.json}
target=${2:-/usr/local/bin}

fail() {
    printf 'install_tools: %s\n' "$1" >&2
    exit 1
}

[ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || fail "the pinned files are for Linux on amd64"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# downloads one asset of tools.json and writes its line for sha256sum
fetch() {
    python3 -I - "$tools" "$1" "$work/$1" <<'PY' >>"$work/sums" || fail "cannot download $1"
import json, shutil, sys, urllib.request

tools, name, path = sys.argv[1:]
with open(tools, encoding="utf-8") as handle:
    pin = json.load(handle)[name]
with urllib.request.urlopen(pin["url"], timeout=120) as response, open(path, "wb") as out:
    shutil.copyfileobj(response, out)
print(f"{pin['linux_amd64_sha256']}  {path}")
PY
}

fetch sops
fetch age
[ "$(wc -l <"$work/sums")" -eq 2 ] || fail "tools.json does not name both tools"
sha256sum -c "$work/sums" >&2 || fail "a checksum does not match; nothing was installed"

mkdir "$work/unpacked"
tar -xzf "$work/age" -C "$work/unpacked" age/age age/age-keygen
install -m 0755 "$work/sops" "$work/unpacked/age/age" "$work/unpacked/age/age-keygen" "$target/"
