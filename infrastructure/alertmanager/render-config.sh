#!/bin/sh
# Entrypoint of the alertmanager container (MVP-036, WS-04.7; docker-compose.observability.yml).
#
# Alertmanager reads no environment variables, so this script renders alertmanager.yml.tmpl from the six
# ALERTMANAGER_* variables into /run/alertmanager (a tmpfs) and starts Alertmanager. RENDER_ONLY=1 stops after
# the render.
#
# It exits 64 and names the variable when the mails could never be sent (no recipient, relay or sender, a login
# without a password, a TLS flag that is neither true nor false) or would leave the host in clear text (TLS
# switched off for a relay that is not a local sink, or together with a login).
#
# This script handles the SMTP password: never add `set -x`, never print a value, and keep messages to variable
# names only. POSIX sh (busybox in the image), LF line endings.
set -eu
umask 077

src=/etc/alertmanager-src/alertmanager.yml.tmpl
dir=/run/alertmanager

_fail() {
    printf 'render-config: %s\n' "$1" >&2
    exit 64
}

# Escape a value for a single-quoted YAML string (' becomes ''), then for a sed replacement (\, & and |).
_quoted() {
    printf '%s\n' "$1" | sed -e "s/'/''/g" -e 's/[\\&|]/\\&/g'
}

for _name in ALERTMANAGER_EMAIL_TO ALERTMANAGER_SMTP_SMARTHOST ALERTMANAGER_EMAIL_FROM \
    ALERTMANAGER_SMTP_USERNAME ALERTMANAGER_SMTP_PASSWORD; do
    eval "_value=\${${_name}:-}"
    # a line break would add its own lines to the config
    case "$_value" in
        *[[:cntrl:]]*) _fail "${_name} contains a control character" ;;
    esac
    case "$_name" in
        ALERTMANAGER_SMTP_USERNAME | ALERTMANAGER_SMTP_PASSWORD) continue ;;   # optional
    esac
    case "$_value" in
        *[![:space:]]*) ;;
        *) _fail "${_name} must be set" ;;
    esac
done
unset _name _value

_tls=${ALERTMANAGER_SMTP_REQUIRE_TLS:-true}
case "$_tls" in
    true | false) ;;
    *) _fail "ALERTMANAGER_SMTP_REQUIRE_TLS must be true or false" ;;
esac

_user=${ALERTMANAGER_SMTP_USERNAME:-}
if [ -n "$_user" ] && [ -z "${ALERTMANAGER_SMTP_PASSWORD:-}" ]; then
    _fail "ALERTMANAGER_SMTP_PASSWORD must be set when ALERTMANAGER_SMTP_USERNAME is"
fi

# false means no TLS at all, so it is only for a sink on this compose network: a plain service name such as
# mailpit (a letter first, because a bare number can be an IPv4 address) or localhost, and never with a login
if [ "$_tls" = false ]; then
    [ -z "$_user" ] || _fail "ALERTMANAGER_SMTP_REQUIRE_TLS must be true when ALERTMANAGER_SMTP_USERNAME is set"
    case "${ALERTMANAGER_SMTP_SMARTHOST%:*}" in
        "" | [!A-Za-z]* | *[!A-Za-z0-9_-]*)
            _fail "ALERTMANAGER_SMTP_REQUIRE_TLS=false is only for a local sink; ALERTMANAGER_SMTP_SMARTHOST is not one" ;;
    esac
fi

# Alertmanager's smtp_require_tls means STARTTLS. On port 465 it always speaks TLS from the first byte, and a relay
# offers no STARTTLS inside that, so with true no mail would ever go out.
_starttls=$_tls
case "$ALERTMANAGER_SMTP_SMARTHOST" in
    *:465) _starttls=false ;;
esac

mkdir -p "$dir"
rm -f "$dir/alertmanager.yml" "$dir/smtp_password"
_no_auth=
if [ -n "$_user" ]; then
    printf '%s' "$ALERTMANAGER_SMTP_PASSWORD" >"$dir/smtp_password"
else
    _no_auth='/^ *smtp_auth_/d'
fi

sed -e "$_no_auth" \
    -e "s|__ALERTMANAGER_SMTP_SMARTHOST__|$(_quoted "$ALERTMANAGER_SMTP_SMARTHOST")|" \
    -e "s|__ALERTMANAGER_SMTP_REQUIRE_TLS__|$_starttls|" \
    -e "s|__ALERTMANAGER_SMTP_USERNAME__|$(_quoted "$_user")|" \
    -e "s|__ALERTMANAGER_EMAIL_FROM__|$(_quoted "$ALERTMANAGER_EMAIL_FROM")|" \
    -e "s|__ALERTMANAGER_EMAIL_TO__|$(_quoted "$ALERTMANAGER_EMAIL_TO")|" \
    "$src" >"$dir/alertmanager.yml"

[ "${RENDER_ONLY:-}" = 1 ] && exit 0
exec /bin/alertmanager --config.file="$dir/alertmanager.yml" --storage.path=/alertmanager
