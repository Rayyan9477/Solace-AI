#!/bin/sh
# Entrypoint of the alertmanager container (MVP-036, WS-04.7; docker-compose.observability.yml).
#
# Alertmanager reads no environment variables, so this script renders alertmanager.yml.tmpl from the six
# ALERTMANAGER_* variables into /run/alertmanager (a tmpfs) and starts Alertmanager. RENDER_ONLY=1 stops after
# the render. The password comes from the file ALERTMANAGER_SMTP_PASSWORD_FILE names (IF-22; an empty file: no
# password) or, without that name, from ALERTMANAGER_SMTP_PASSWORD.
#
# It exits 64 and names the variable when the mails could never be sent (no recipient, relay or sender, a login
# without a password, a password file it cannot read, a TLS flag that is neither true nor false, a sender or recipient
# that Alertmanager cannot read as mail addresses or that is not plain ASCII, more than one sender, a relay that is no
# host:port, or port 2465) or would leave the host in clear text (TLS switched off for a relay that is not a local
# sink, or together with a login).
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

# The file's content minus exactly one trailing newline, as docker/entrypoint.sh loads a NAME_FILE.
_nl='
'
if [ -n "${ALERTMANAGER_SMTP_PASSWORD_FILE+set}" ]; then
    [ -z "${ALERTMANAGER_SMTP_PASSWORD+set}" ] ||
        _fail "ALERTMANAGER_SMTP_PASSWORD and ALERTMANAGER_SMTP_PASSWORD_FILE are both set; set only one"
    if [ ! -f "$ALERTMANAGER_SMTP_PASSWORD_FILE" ] || [ ! -r "$ALERTMANAGER_SMTP_PASSWORD_FILE" ]; then
        _fail "ALERTMANAGER_SMTP_PASSWORD_FILE does not name a readable file"
    fi
    _value=$(cat "$ALERTMANAGER_SMTP_PASSWORD_FILE" 2>/dev/null && printf x) ||
        _fail "ALERTMANAGER_SMTP_PASSWORD_FILE could not be read"
    _value=${_value%x}
    ALERTMANAGER_SMTP_PASSWORD=${_value%"$_nl"}
fi

# What Alertmanager can read as mail addresses, as extended regular expressions: x@y or Name <x@y>, each with (notes).
# Stricter than its parser of today, never laxer.
# A name with one of "(),:;<>@[]\=" in it needs double quotes ("=" could start an encoded word in an unknown charset).
# No "{" anywhere: Alertmanager expands templates in both values.
_atom='[A-Za-z0-9!#$%&*+/=?^_`|~'"'"'-]+'
_addr="$_atom(\\.$_atom)*@[A-Za-z0-9_-]+(\\.[A-Za-z0-9_-]+)*"
_word='([^] "(),:;<>@\\{=[]+|"([^"\\{]|\\[^{])*")'
_note='( *\([^"():<>\\{=]*\))*'
_mailbox="($_addr|($_word$_note *)*< *$_addr>)$_note"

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
    # Alertmanager reads the addresses only when it sends, and then drops the mail
    case "$_name" in
        ALERTMANAGER_EMAIL_TO) _form="[ ,]*$_mailbox( *,[ ,]*$_mailbox)*[ ,]*" ;;
        ALERTMANAGER_EMAIL_FROM) _form=" *$_mailbox *" ;;
        *) continue ;;
    esac
    # One character outside ASCII, even in a name or a note, and it encodes the whole From or To header, the address
    # included; a relay that checks headers then finds no address and refuses every mail.
    if printf '%s\n' "$_value" | LC_ALL=C grep -q '[^ -~]'; then
        _fail "${_name} must hold a mail address in plain ASCII, names and notes too"
    fi
    printf '%s\n' "$_value" | LC_ALL=C grep -Eqx -e "$_form" ||
        _fail "${_name} must hold a mail address (name@host or Name <name@host>); only ALERTMANAGER_EMAIL_TO takes several, with a comma between them"
done
unset _name _value _form _atom _addr _word _note _mailbox

# Alertmanager speaks implicit TLS on the port written "465" and on no other, so on Amazon SES's second one, 2465, it
# waits for a clear-text greeting that never comes and no mail ever leaves. A port in any other spelling ("0465",
# a trailing space) misses that rule too. With an empty or malformed host, or a port above 65535, it turns healthy
# as well and fails at every mail.
_no_relay="ALERTMANAGER_SMTP_SMARTHOST must be host:port, the port as a plain number up to 65535 and an IPv6 address in brackets"
case "$ALERTMANAGER_SMTP_SMARTHOST" in
    *:*) _port=${ALERTMANAGER_SMTP_SMARTHOST##*:} ;;
    *) _port= ;;
esac
_host=${ALERTMANAGER_SMTP_SMARTHOST%:*}
case "$_host" in
    \[*\])
        _host=${_host#?}
        case "${_host%?}" in
            "" | *[!A-Za-z0-9:.%_-]*) _fail "$_no_relay" ;;
        esac ;;
    "" | .* | *..* | *[!A-Za-z0-9._-]*) _fail "$_no_relay" ;;
esac
case "$_port" in
    "" | 0* | *[!0-9]* | ??????*) _fail "$_no_relay" ;;
    2465) _fail "ALERTMANAGER_SMTP_SMARTHOST names port 2465, on which Alertmanager cannot speak TLS; use 587, 2587 or 465" ;;
esac
[ "$_port" -le 65535 ] || _fail "$_no_relay"
unset _host _port _no_relay

_tls=${ALERTMANAGER_SMTP_REQUIRE_TLS:-true}
case "$_tls" in
    true | false) ;;
    *) _fail "ALERTMANAGER_SMTP_REQUIRE_TLS must be true or false" ;;
esac

_user=${ALERTMANAGER_SMTP_USERNAME:-}
if [ -n "$_user" ] && [ -z "${ALERTMANAGER_SMTP_PASSWORD:-}" ]; then
    # strict ignores a password in the env file, which is where an operator would look first
    [ -z "${ALERTMANAGER_SMTP_PASSWORD_FILE+set}" ] ||
        _fail "ALERTMANAGER_SMTP_PASSWORD must be set when ALERTMANAGER_SMTP_USERNAME is; strict reads it only from the file ALERTMANAGER_SMTP_PASSWORD in SOLACE_SECRETS_DIR"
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
