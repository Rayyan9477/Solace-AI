# source this file: afterwards the repo's own build and test commands work unchanged in this shell.
# It prepares the stand-in base, then points BuildKit at the source policy, by variable and by
# a docker shim first on PATH (for the e2e harness, which drops the variable).
_w123="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$_w123/build-local.sh" prepare && export EXPERIMENTAL_BUILDKIT_SOURCE_POLICY="$_w123/source-policy.json" PATH="$_w123/bin:$PATH"
unset _w123
