#!/bin/sh
# The empty-secret check of the strict app services (MVP-349), mounted at /run/solace/require-secrets by the config
# strict-require-secrets of docker-compose.prod.yml. It runs behind the image's entry script, in front of its command, and
# refuses a required secret file with nothing in it: without an SMTP login every crisis page fails at the relay, long
# after the deploy. A file that is not named here as optional is required (tests/deploy/test_mvp_349_dev_secrets.py
# compares the list with env-contract.yaml). It prints names only.
set -eu
names=$(env | sed -n 's|^\([A-Z][A-Z0-9_]*_FILE\)=/run/secrets/[A-Z0-9_]*$|\1|p' | sort -u)
if [ -z "$names" ]; then
    echo "require-secrets: no secret file is configured" >&2
    exit 1
fi
for name in $names; do
    eval "path=\${$name-}"
    case "${path##*/}" in
        ENCRYPTION_RETIRED_KEYS_JSON | AUDIT_HMAC_RETIRED_KEYS_JSON | AUTH_RETIRED_PUBLIC_KEYS_JSON) continue ;;
        GOOGLE_OAUTH_CLIENT_SECRET | SMS_AUTH_TOKEN) continue ;;
    esac
    if ! grep -q '[^[:space:]]' "$path"; then
        echo "require-secrets: the file ${path##*/} in SOLACE_SECRETS_DIR holds no value" >&2
        exit 1
    fi
done
unset names name path
exec "$@"
