#!/bin/sh
# solace-backup: continuous encrypted backup of Postgres (MVP-037, D-09). Runs as root in solace/pg-backup.
#
#   solace-backup             the agent of the service pg-backup: ships the WAL and takes the base backups
#   solace-backup base-now    one base backup; prints its id once it is on the target (and, with S3, uploaded)
#   solace-backup latest      the id of the newest complete base backup; exit 1 when there is none
#
# Target:  base/<id>/{base.tar.gz.gpg,pg_wal.tar.gz.gpg,manifest.json} and wal/<WAL file>.gpg, gpg AES256 with the key
#          file BACKUP_ENCRYPTION_KEY. manifest.json comes last: a directory without it is a backup that was cut off.
#          It names the keys that the data needs by their ids (/run/solace/key-ids.json, deploy/key_ids.py), never the keys.
# Archive: Postgres copies finished WAL into /wal-spool only while /wal-spool/.enabled exists. A clean stop removes it,
#          so the spool cannot fill the disk while nobody empties it; before that it ships the WAL that is still open.
#          It leaves .tail instead, which holds a number: until the spool has so many files, Postgres still puts its WAL
#          there, because the other services write on while the stack stops. That is 16 files more than waited already. The
#          next agent, or a restore, takes them from there. When .tail cannot be written, .enabled stays, as after a crash.
#          While .enabled is missing there may be a gap in the WAL, which only a new base backup closes. /wal-spool/.gap
#          remembers the gap until that backup is complete (and, with S3, uploaded), also when the agent is killed in
#          between. After a crash of the agent .enabled is still there, and nothing is lost.
#          The agent also ships /wal-restore/kept: WAL that a restore took out of the data directory it replaced, because
#          the target had no copy that can be read.
# Metric:  /textfile/solace_backup.prom, solace_backup_last_success_timestamp_seconds. postgres_base: the end of the
#          newest base backup. postgres_wal: at this moment Postgres answered, archived without an error, and nothing was
#          waiting in the spool, so an idle database is fresh too. With S3 both count only after the upload.
#          /textfile/solace_certificates.prom, solace_certificate_expiry_timestamp_seconds: when the certificate that
#          Postgres uses and the CA that every client trusts end; 0 when that cannot be read. Written every hour.
#
# Exit codes: 0 done; 1 refused or failed; 64 bad command. No key, password or row is ever printed.
set -u
umask 022
export LC_ALL=C

TARGET=/backup-target
SPOOL=/wal-spool
GAP=$SPOOL/.gap
TAIL_FILES=16 # 256 MB
KEPT=/wal-restore/kept
WORK=/work
TEXTFILE=/textfile
RUN=/run/solace-backup
KEY_FILE=/run/secrets/BACKUP_ENCRYPTION_KEY
PASSWORD_FILE=/run/secrets/POSTGRES_SUPERUSER_PASSWORD
CA_FILE=/run/secrets/postgres-ca.crt
KEY_IDS=/run/solace/key-ids.json

LOCK=$TARGET/.base.lock
LOCK_MAX_AGE=21600
METRIC=solace_backup_last_success_timestamp_seconds
CERT_METRIC=solace_certificate_expiry_timestamp_seconds
CERT_SECONDS=3600
S3=${BACKUP_S3_URI:-}
S3=${S3%/}

RUN_DIR=
HELD=
CHILD=
BACKUP_ID=
SERVER_SYSID=
SERVER_TIMELINE=
SERVER_ARCHIVES=
SERVER_VERSION=

log() { printf '%s solace-backup: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" >&2; }
die() { log "error: $1"; exit 1; }
usage() { echo "usage: solace-backup [base-now | latest]" >&2; exit 64; }
now() { date +%s; }

# --- settings and working files ---------------------------------------------------------------------------------

positive() { # <name> <value>
    case $2 in '' | *[!0-9]* | 0*) die "$1 must be a whole number above 0" ;; esac
}

check_settings() {
    head -n 1 "$KEY_FILE" 2>/dev/null | grep -q '[^[:space:]]' || die "the secret BACKUP_ENCRYPTION_KEY is missing or empty"
    [ -s "$PASSWORD_FILE" ] || die "the secret POSTGRES_SUPERUSER_PASSWORD is missing or empty"
    check_key_ids
    positive BACKUP_RETENTION_DAYS "${BACKUP_RETENTION_DAYS:-}"
    [ -n "$S3" ] || return 0
    case $S3 in s3://?*) ;; *) die "BACKUP_S3_URI must start with s3://" ;; esac
    [ -n "${BACKUP_KMS_KEY_ID:-}" ] || die "BACKUP_S3_URI needs BACKUP_KMS_KEY_ID"
}

# A backup that does not say which keys it needs could come back unreadable. The file goes into the manifest as it is, so
# it has to be whole, and the key id must not be a key that somebody put in its place.
check_key_ids() {
    local whole='  "[A-Z][A-Z0-9_]*([.][a-z0-9-]+)?": "([0-9a-f]{16})?",|  "retired": \[(\])?|    "[A-Z_]+(/[A-Za-z0-9_-]+)+",?|  \]|[{}]'
    [ "$(head -n 1 "$KEY_IDS" 2>/dev/null)" = "{" ] && [ "$(tail -n 1 "$KEY_IDS")" = "}" ] && ! grep -qvxE "$whole" "$KEY_IDS" &&
        grep -qE '^  "ENCRYPTION_MASTER_KEY": "[0-9a-f]' "$KEY_IDS" && grep -qE '^  "BACKUP_ENCRYPTION_KEY": "[0-9a-f]' "$KEY_IDS" ||
        die "key-ids.json of SOLACE_SECRETS_DIR is missing or not whole, so nobody could tell which keys a backup needs. Render the secrets again"
    printf '%s\n' "${ENCRYPTION_KEY_ID:-}" | grep -qxE '[A-Za-z0-9_-]{1,32}' || die "ENCRYPTION_KEY_ID is not a key id (1 to 32 letters, digits, - or _)"
}

# A private directory on the tmpfs: the gpg home, and what the postgres user needs to log in.
make_run_dir() {
    RUN_DIR=$(mktemp -d "$RUN/XXXXXX") && chmod 0711 "$RUN_DIR" && mkdir -m 0700 "$RUN_DIR/gnupg" || die "cannot write to $RUN"
    (
        umask 077
        # pgpass escapes : and \
        printf 'postgres:5432:*:postgres:%s\n' "$(head -n 1 "$PASSWORD_FILE" | sed 's/[\\:]/\\&/g')" >"$RUN_DIR/pgpass"
    ) && cp "$CA_FILE" "$RUN_DIR/ca.crt" && chown postgres:postgres "$RUN_DIR/pgpass" "$RUN_DIR/ca.crt" ||
        die "cannot prepare the login: postgres-ca.crt or POSTGRES_SUPERUSER_PASSWORD cannot be read"
    export PGPASSFILE="$RUN_DIR/pgpass" PGSSLROOTCERT="$RUN_DIR/ca.crt" PGCONNECT_TIMEOUT=10
    # D-15: verified TLS unless this is exactly dev or test; a blank or unknown environment is strict
    case ${ENVIRONMENT:-} in development | test) PGSSLMODE=prefer ;; *) PGSSLMODE=verify-full ;; esac
    export PGSSLMODE
}

drop_run_dir() {
    [ -n "$RUN_DIR" ] || return 0
    rm -rf "${RUN_DIR:?}"
    RUN_DIR=
}

# --- encryption -------------------------------------------------------------------------------------------------

# --no-autostart: no gpg-agent, which could keep the key and outlives the command. --s2k-count: without it gpg asks the
# agent. The key is random (urlsafe48), so more rounds would add no safety, only time to a restore of many WAL files.
crypt() {
    gpg --homedir "$RUN_DIR/gnupg" --batch --quiet --no-autostart --no-symkey-cache --pinentry-mode loopback \
        --s2k-count 1048576 --passphrase-file "$KEY_FILE" "$@"
}

# Run a command so that a trap can end it: the shell runs a trap only between commands, or during a wait. A trap that
# does not end the shell (the agent's own) interrupts the wait, not the command.
child() {
    "$@" &
    CHILD=$!
    while :; do
        wait "$CHILD"
        set -- $?
        [ "$1" -gt 128 ] && kill -0 "$CHILD" 2>/dev/null || break
    done
    CHILD=
    return "$1"
}

encrypt() { # <plain file> <file on the target> [gpg option ...]
    local plain=$1 final=$2
    shift 2
    rm -f "${final:?}.part"
    child crypt --symmetric --cipher-algo AES256 "$@" --output "$final.part" "$plain" &&
        sync "$final.part" && mv "$final.part" "$final" && sync "${final%/*}"
}

decrypt() { crypt --decrypt "$1" 2>/dev/null; }

readable() { [ -e "$1" ] && decrypt "$1" >/dev/null; } # <file on the target>

# Can the present key open this archive? (it starts as every gzip file does)
key_opens() { [ "$(decrypt "$1" | head -c 2 | od -A n -t x1 | tr -d ' \n')" = 1f8b ]; }

# --- Postgres ---------------------------------------------------------------------------------------------------

QUERY_SECONDS=60

query() {
    su-exec postgres timeout "$QUERY_SECONDS" psql -X -A -t -w -v ON_ERROR_STOP=1 -h postgres -p 5432 -U postgres -d postgres -c "$1"
}

ARCHIVES="current_setting('archive_mode') = 'on' AND current_setting('archive_command') LIKE '%/wal-spool/%'"
ARCHIVES="$ARCHIVES AND (SELECT last_failed_time IS NULL OR last_archived_time > last_failed_time FROM pg_stat_archiver)"
PROBE="SELECT (SELECT system_identifier FROM pg_control_system())"
PROBE="$PROBE, ('x' || substr(pg_walfile_name(pg_current_wal_lsn()), 1, 8))::bit(32)::int"
PROBE="$PROBE, coalesce($ARCHIVES, false), current_setting('server_version')"

# Who answers, on which timeline, and does it archive? The last identity stays known while Postgres is down.
probe_server() {
    local answer sysid timeline
    SERVER_ARCHIVES=
    answer=$(query "$PROBE" 2>"$RUN_DIR/psql.err") || return 1
    IFS='|' read -r sysid timeline SERVER_ARCHIVES SERVER_VERSION <<END
$answer
END
    case $sysid in '' | *[!0-9]*) return 1 ;; esac
    case $timeline in '' | *[!0-9]*) return 1 ;; esac
    SERVER_SYSID=$sysid SERVER_TIMELINE=$timeline
}

# --- what is on the target --------------------------------------------------------------------------------------

field() { sed -n "s/^ *\"$2\": *\"\{0,1\}\([^\",]*\)\"\{0,1\},\{0,1\}\$/\1/p" "$1" | head -n 1; } # <manifest> <name>
manifest() { field "$TARGET/base/$1/manifest.json" "$2"; }                                       # <backup id> <name>

is_complete() { # <backup id>
    [ -f "$TARGET/base/$1/manifest.json" ] && [ -f "$TARGET/base/$1/base.tar.gz.gpg" ] &&
        [ -f "$TARGET/base/$1/pg_wal.tar.gz.gpg" ] && [ "$(manifest "$1" backup_id)" = "$1" ]
}

base_ids() { # complete | incomplete, oldest first (an id is its UTC time)
    local dir id
    for dir in "$TARGET"/base/*/; do
        [ -d "$dir" ] || continue
        id=${dir%/}
        id=${id##*/}
        if is_complete "$id"; then [ "$1" != complete ] || echo "$id"; else [ "$1" = complete ] || echo "$id"; fi
    done
}

newest_base() { base_ids complete | tail -n 1; }

# WAL names repeat after a new initdb, so another cluster would replace this one's WAL.
is_our_target() {
    local newest
    newest=$(newest_base)
    [ -z "$newest" ] || [ "$(manifest "$newest" system_identifier)" = "$SERVER_SYSID" ]
}
FOREIGN="the target holds the backups of another database cluster; give this one a new, empty BACKUP_TARGET_DIR (nothing was written)"

# What the manifest says about the keys, as key-ids.json and ENCRYPTION_KEY_ID say it now?
has_present_keys() { # <backup id>
    [ "$(manifest "$1" encryption_key_id)" = "$ENCRYPTION_KEY_ID" ] && [ "$(key_lines "$TARGET/base/$1/manifest.json")" = "$(key_lines "$KEY_IDS")" ]
}
key_lines() { sed -nE 's/^ *("[A-Z][A-Z0-9_]*[^ ]*"(: "[0-9a-f]*")?),?$/\1/p' "$1"; }

# --- S3 and the metric ------------------------------------------------------------------------------------------

upload() { # base | wal; never deletes: the retention of the bucket does that
    [ -n "$S3" ] || return 0
    local limit=600
    [ "$1" = wal ] || limit=$LOCK_MAX_AGE
    set -- "$1" "$limit" --sse aws:kms --sse-kms-key-id "$BACKUP_KMS_KEY_ID" --only-show-errors --exclude '*.part'
    if [ "$1" = base ]; then
        s3_sync "$@" --exclude '*/manifest.json' || return 1 # a manifest never arrives before its backup
    fi
    s3_sync "$@"
}

s3_sync() { # <directory> <seconds> <option ...>
    local dir=$1 limit=$2
    shift 2
    [ -d "$TARGET/$dir" ] || return 0
    child timeout "$limit" aws s3 sync "$TARGET/$dir" "$S3/$dir" "$@" >&2 || { log "error: the upload of $dir to S3 failed; it is repeated"; return 1; }
}

stamp_of() { sed -n "s/^$METRIC{store=\"$1\"} \([0-9]*\)\$/\1/p" "$TEXTFILE/solace_backup.prom" 2>/dev/null; }

stamp() ( # <store> <epoch>; several containers write this file, and each writer of /textfile only its own
    umask 022
    exec 9>"$TEXTFILE/.solace_backup.lock" && flock 9 || exit 1
    {
        grep "^$METRIC{" "$TEXTFILE/solace_backup.prom" 2>/dev/null | grep -v "{store=\"$1\"}"
        printf '%s{store="%s"} %s\n' "$METRIC" "$1" "$2"
    } | sort >"$TEXTFILE/solace_backup.prom.tmp" &&
        chmod 0644 "$TEXTFILE/solace_backup.prom.tmp" && mv "$TEXTFILE/solace_backup.prom.tmp" "$TEXTFILE/solace_backup.prom"
)

publish_base() { # upload what the target holds, then count its newest base backup
    local newest
    newest=$(newest_base)
    [ -n "$newest" ] && upload base && stamp postgres_base "$(manifest "$newest" completed_epoch)"
}

# When the first certificate of a PEM text ends, in seconds since 1970. The image has no openssl, so this reads the two times
# of the validity: 17 0d is a time with two digits for the year, 18 0f one with four (from 2050 on). Exit 1: no such text.
certificate_end() {
    local utc=170d'(..){13}' long=180f'(..){15}' end
    end=$(sed -n '/^-----BEGIN CERTIFICATE-----/,/^-----END CERTIFICATE-----/{/^-----END/q;/^-----/!p;}' | base64 -d 2>/dev/null |
        od -A n -v -t x1 | tr -d ' \n' | sed -nE "s/^.*30(1e$utc|20$utc|22$long)(17|18)0[df]((3[0-9])+)5a.*\$/\6/p" | sed 's/3\(.\)/\1/g')
    case ${#end} in
        12) case $end in [5-9]*) end=19$end ;; *) end=20$end ;; esac ;;
        14) ;;
        *) return 1 ;;
    esac
    date -u -d "$(echo "$end" | sed -E 's/^(....)(..)(..)(..)(..)(..)$/\1-\2-\3 \4:\5:\6/')" +%s
}

certificate_line() { # <name>; stdin: the certificate
    local end
    end=$(certificate_end) || { log "error: a certificate cannot be read: $1"; end=0; }
    printf '%s{file="%s"} %s\n' "$CERT_METRIC" "$1" "$end"
}

# Nothing works without them (D-15): PostgresCertificateExpires fires 30 days before. The server is asked for its own: a file
# that was renewed reaches it only with its next start. Without TLS (dev) it has none.
stamp_certificates() (
    umask 022
    file=$TEXTFILE/solace_certificates.prom
    answered=0
    used=$(query "SELECT pg_read_file(current_setting('ssl_cert_file'), true)" 2>/dev/null) || answered=1 used=unknown
    {
        certificate_line postgres-ca.crt <"$RUN_DIR/ca.crt"
        [ -z "$used" ] || printf '%s\n' "$used" | certificate_line server.crt
    } >"$file.tmp" && chmod 0644 "$file.tmp" && mv "$file.tmp" "$file" && exit $answered # 1: asked again at the next look
)

# --- base backups -----------------------------------------------------------------------------------------------

empty_work() { find "${WORK:?}" -mindepth 1 -delete; }

lock_base() {
    local made said=
    mkdir -p "$TARGET/base" || return 1
    while ! mkdir "$LOCK" 2>/dev/null; do
        [ -d "$LOCK" ] || { log "error: cannot write to the target"; return 1; }
        made=$(stat -c %Y "$LOCK" 2>/dev/null) || continue
        if [ $(($(now) - made)) -gt "$LOCK_MAX_AGE" ]; then
            log "breaking a base backup lock older than $LOCK_MAX_AGE s"
            break_lock
            continue
        fi
        [ -n "$said" ] || log "waiting for another base backup"
        said=1
        sleep 2
    done
    HELD=1
    hostname >"$LOCK/owner"
}

break_lock() { mv "$LOCK" "$LOCK.$$" 2>/dev/null && rm -rf "${LOCK:?}.$$"; }

# Also after a failure: no plaintext, no half backup and no lock stays behind.
release_base() {
    [ -n "$HELD" ] || return 0
    empty_work
    [ -z "$BACKUP_ID" ] || is_complete "$BACKUP_ID" || rm -rf "${TARGET:?}/base/${BACKUP_ID:?}"
    rm -rf "${LOCK:?}"
    HELD=
}

abort_base() {
    if [ -n "$CHILD" ]; then
        # without CAP_KILL root cannot signal the postgres user's pg_basebackup
        kill "$CHILD" 2>/dev/null || su-exec postgres kill "$CHILD" 2>/dev/null
        wait "$CHILD"
    fi
    exit 1
}

fail_base() { log "error: base backup failed: $1"; return 1; }

take_base() { # needs the lock
    local plain out label end started file
    empty_work # only the holder of the lock uses it, so this is what a killed run left
    probe_server || { fail_base "Postgres does not answer"; return 1; }
    is_our_target || { fail_base "$FOREIGN"; return 1; }
    prune # a target full of expired backups would leave no room for this one
    started=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    BACKUP_ID=$(date -u +%Y%m%dT%H%M%SZ)
    while [ -e "$TARGET/base/$BACKUP_ID" ]; do
        sleep 1
        BACKUP_ID=$(date -u +%Y%m%dT%H%M%SZ)
    done
    plain=$WORK/$BACKUP_ID out=$TARGET/base/$BACKUP_ID
    mkdir -m 0700 "$plain" && chown postgres:postgres "$plain" && mkdir "$out" || { fail_base "cannot write"; return 1; }
    child su-exec postgres pg_basebackup -h postgres -p 5432 -U postgres -w -D "$plain" -Ft -z -X stream -c fast --no-manifest --verbose >"$RUN_DIR/pg_basebackup.log" 2>&1 ||
        { cat "$RUN_DIR/pg_basebackup.log" >&2; fail_base "pg_basebackup"; return 1; }
    end=$(sed -n 's/^.*write-ahead log end point: \([0-9A-F]*\/[0-9A-F]*\)$/\1/p' "$RUN_DIR/pg_basebackup.log")
    for file in "$plain"/*; do
        case ${file##*/} in base.tar.gz | pg_wal.tar.gz) ;; *) fail_base "unexpected ${file##*/} (tablespaces are not supported)"; return 1 ;; esac
    done
    label=$(tar -xzOf "$plain/base.tar.gz" backup_label) || { fail_base "it has no backup_label"; return 1; }
    encrypt "$plain/base.tar.gz" "$out/base.tar.gz.gpg" --compress-algo none &&
        encrypt "$plain/pg_wal.tar.gz" "$out/pg_wal.tar.gz.gpg" --compress-algo none || { fail_base "encryption"; return 1; }
    printf '%s\n' "$label" | write_manifest "$out/manifest.json" "$started" "$end" || { fail_base "the manifest"; return 1; }
    log "base backup $BACKUP_ID is complete"
}

write_manifest() { # <file> <started> <end position>; stdin: the backup_label
    local label lsn segment timeline
    label=$(cat)
    lsn=$(printf '%s\n' "$label" | sed -n 's/^START WAL LOCATION: \([0-9A-F/]*\) (file .*/\1/p')
    segment=$(printf '%s\n' "$label" | sed -n 's/^START WAL LOCATION: .* (file \([0-9A-F]\{24\}\)).*/\1/p')
    timeline=$(printf '%s\n' "$label" | sed -n 's/^START TIMELINE: \([0-9]*\)$/\1/p')
    [ -n "$lsn" ] && [ -n "$segment" ] && [ -n "$timeline" ] && [ -n "$3" ] || return 1
    cat >"$1.part" <<END && sync "$1.part" && mv "$1.part" "$1" && sync "${1%/*}"
{
  "backup_id": "$BACKUP_ID",
  "started_at": "$2",
  "completed_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "completed_epoch": $(now),
  "server_version": "$SERVER_VERSION",
  "system_identifier": "$SERVER_SYSID",
  "timeline": $timeline,
  "start_lsn": "$lsn",
  "start_wal_segment": "$segment",
  "end_lsn": "$3",
  "encryption_key_id": "$ENCRYPTION_KEY_ID",
  "key_ids": $(sed '1!s/^/  /' "$KEY_IDS")
}
END
}

remove_base() { rm -f "${TARGET:?}/base/${1:?}/manifest.json" && rm -rf "${TARGET:?}/base/${1:?}"; } # incomplete first, then gone

prune() { # needs the lock; never the newest base, never a history file
    local newest id epoch cutoff floor segment name
    newest=$(newest_base)
    [ -n "$newest" ] || return 0
    cutoff=$(($(now) - BACKUP_RETENTION_DAYS * 86400))
    for id in $(base_ids complete); do
        epoch=$(manifest "$id" completed_epoch)
        case $epoch in '' | *[!0-9]*) continue ;; esac
        [ "$id" = "$newest" ] || [ "$epoch" -ge "$cutoff" ] || { log "removing the expired base backup $id"; remove_base "$id"; }
    done
    for id in $(base_ids incomplete); do
        log "removing $id, a base backup that was cut off"
        remove_base "$id"
    done
    # the position in the WAL, without the timeline (the first 8 digits)
    floor=$(for id in $(base_ids complete); do
        segment=$(manifest "$id" start_wal_segment)
        echo "${segment#????????}"
    done | sort | head -n 1)
    [ "${#floor}" = 16 ] || return 0
    ls "$TARGET/wal" 2>/dev/null | awk -v floor="$floor" \
        '/^[0-9A-F]+[.]/ && !/^[0-9A-F]+[.]history[.]/ && length($0) >= 28 && substr($0, 9, 16) < floor "" { print }' |
        while read -r name; do rm -f "${TARGET:?}/wal/${name:?}"; done
}

base_run() { # the whole run; the caller's EXIT trap is release_base
    local status
    lock_base && take_base || return 1
    publish_base
    status=$?
    prune # also when the upload failed: only the local directory is pruned, and an erased account must leave it (D-24)
    return "$status"
}

# --- WAL --------------------------------------------------------------------------------------------------------

WAL_NAME='[0-9A-F]{24}([.]partial|[.][0-9A-F]{8}[.]backup)?|[0-9A-F]{8}[.]history'

wal_cluster() { od -A n -t u8 -j 24 -N 8 "$1" | tr -d ' \n'; } # xlp_sysid in the first page header of a segment

ship_wal() { # <file of the spool> <name> <system identifier of the target>
    local cluster archived='' final=$TARGET/wal/$2.gpg
    [ ! -e "$final" ] || archived=1
    case $2 in *.history | *.backup) cluster=$SERVER_SYSID ;; *) cluster=$(wal_cluster "$1") ;; esac
    [ "$cluster" = "$3" ] || { log "error: $2 is not shipped: it does not belong to the cluster of the target"; return 1; }
    case $2 in *.history) readable "$final" || archived='' ;; esac # as in push_history
    if [ -n "$archived" ]; then # Postgres archives a file again when it crashed before it noted the first time
        decrypt "$final" | cmp -s - "$1" || { log "error: $2 is not shipped: the archived $2 differs, or needs another key"; return 1; }
    else
        encrypt "$1" "$final" || { log "error: $2 is not shipped: encryption or the target failed"; return 1; }
        WAL_TO_UPLOAD=1
    fi
    rm -f "${1:?}"
}

push_wal() { # true when nothing is left; WAL without a base backup restores nothing, so it waits for one
    local newest file name owner left=0
    newest=$(newest_base)
    [ -n "$newest" ] && mkdir -p "$TARGET/wal" || return 1
    owner=$(manifest "$newest" system_identifier)
    for file in "$SPOOL"/*; do
        [ -f "$file" ] || continue
        name=${file##*/}
        case $name in *.part) continue ;; esac # Postgres is still copying it
        printf '%s\n' "$name" | grep -qxE "$WAL_NAME" || { log "an unknown file is in the spool: $name"; left=1; continue; }
        ship_wal "$file" "$name" "$owner" || left=1
    done
    return "$left"
}

# A restore starts a timeline while the archiving is off, so nobody archived its history file. Without it a restore
# from an older base would not find this timeline, and would use its number again.
push_history() {
    local name final
    [ "$SERVER_TIMELINE" -gt 1 ] && [ "$HISTORY_DONE" != "$SERVER_TIMELINE" ] || return 0
    name=$(printf '%08X.history' "$SERVER_TIMELINE")
    final=$TARGET/wal/$name.gpg
    if ! readable "$final"; then # absent, damaged, or under a key of before a rotation
        mkdir -p "$TARGET/wal" && query "SELECT rtrim(pg_read_file('pg_wal/$name'), E'\n')" >"$RUN_DIR/history" 2>/dev/null &&
            encrypt "$RUN_DIR/history" "$final" || { log "error: the history file $name is not on the target yet"; return 1; }
        WAL_TO_UPLOAD=1
    fi
    HISTORY_DONE=$SERVER_TIMELINE
}

# What a restore took out of the old data directory. Only while Postgres runs, because until then a restore may be reading
# it, and only from timelines that are over: a file of the present one may still grow under its own name.
ship_kept() {
    local file name
    [ -d "$KEPT" ] && mkdir -p "$TARGET/wal" || return 0
    for file in "$KEPT"/*; do
        name=${file##*/}
        printf '%s\n' "$name" | grep -qxE "$WAL_NAME" || continue
        [ $((0x${name%"${name#????????}"})) -ge "$SERVER_TIMELINE" ] || ship_wal "$file" "$name" "$SERVER_SYSID"
    done
    rmdir "$KEPT" 2>/dev/null
}

# --- the agent --------------------------------------------------------------------------------------------------

STOP=
JOB=         # the pid of a running base backup or upload; the WAL is shipped meanwhile
JOB_KIND=
JOB_STARTED=0
JOB_VOID=    # the archiving stopped during the job, so its base backup does not close that gap
JOB_AFTER=0  # not before this time, after a failure
BROKEN=      # why the newest base backup cannot take the WAL of now: nothing but a new one helps
UNPUBLISHED= # the base backup that repaired it is not on S3 yet, so the bucket still has the gap
HISTORY_DONE=
WAL_TO_UPLOAD=1
CERTS_AT=0   # when the ends of the certificates were written last
SAID=

# What is left of a gap in the WAL: `base`, it needs a new base backup; `upload`, that one is not on S3 yet.
set_gap() { echo "$1" >"$GAP.part" && sync "$GAP.part" && mv "$GAP.part" "$GAP" && sync "$SPOOL"; }

# How many files the spool may hold until the next start. A file without its number would be no limit, so it comes whole.
set_tail() {
    echo $(($(ls "$SPOOL" | wc -l) + TAIL_FILES)) >"$SPOOL/.tail.part" && sync "$SPOOL/.tail.part" &&
        mv "$SPOOL/.tail.part" "$SPOOL/.tail" && sync "$SPOOL"
}

say_once() { [ "$SAID" = "$1" ] || log "$1"; SAID=$1; }

start_job() { # base | publish
    (
        trap release_base EXIT
        trap abort_base TERM INT
        [ "$1" = publish ] && { publish_base; exit; }
        base_run
    ) &
    JOB=$! JOB_KIND=$1
}

reap_job() {
    [ -n "$JOB" ] && ! kill -0 "$JOB" 2>/dev/null || return 0
    wait "$JOB" || JOB_AFTER=$(($(now) + BACKUP_WAL_PUSH_SECONDS * 5))
    # after a failure too: the backup itself can be fine, and only its upload have failed; then the upload is repeated
    if [ "$JOB_KIND" = base ] && [ -z "$JOB_VOID" ] && [ -n "$BROKEN" ] && [ -n "$(newest_since "$JOB_STARTED")" ]; then
        set_gap upload && BROKEN='' UNPUBLISHED=1
    fi
    JOB='' JOB_VOID=''
}

newest_since() { # <epoch>: the newest base backup when it was started since then; one that only ended later has the gap in it
    local newest
    newest=$(newest_base)
    [ -z "$newest" ] || [ "$(manifest "$newest" started_at | tr -dc 0-9)" -lt "$(date -u -d "@$1" +%Y%m%d%H%M%S)" ] || echo "$newest"
}

cycle() {
    local began newest answers= shipped=
    began=$(now)
    reap_job
    if ! probe_server; then
        say_once "waiting: Postgres does not answer ($(tail -n 1 "$RUN_DIR/psql.err"))"
    elif ! is_our_target; then
        rm -f "${SPOOL:?}/.enabled" "${SPOOL:?}/.tail" # what would be archived now can never be restored
        BROKEN="the archiving was off"
        say_once "error: $FOREIGN"
    else
        answers=1
        SAID=
        if [ ! -e "$SPOOL/.enabled" ]; then
            BROKEN="the archiving was off" JOB_VOID=$JOB
            # in this order: a gap that nobody knows of would never be closed
            set_gap base && : >"$SPOOL/.enabled" && rm -f "${SPOOL:?}/.tail"
        fi
        newest=$(newest_base)
        # the history first: a later restore must not take a timeline that was left behind for the newest one
        push_history && [ -n "$newest" ] && ship_kept
        if [ -z "$newest" ]; then
            BROKEN="there is no base backup"
        elif [ "$(manifest "$newest" timeline)" != "$SERVER_TIMELINE" ]; then
            BROKEN="the database is on a new timeline"
        fi
        if [ -z "$JOB" ] && [ "$began" -ge "$JOB_AFTER" ]; then
            if [ -n "$BROKEN" ] || [ $((began - $(manifest "$newest" completed_epoch))) -ge "$BACKUP_BASE_INTERVAL_SECONDS" ]; then
                log "base backup: ${BROKEN:-the interval has passed}"
                JOB_STARTED=$began
                start_job base
            elif [ "$(stamp_of postgres_base)" != "$(manifest "$newest" completed_epoch)" ]; then
                start_job publish
            else
                rm -f "${GAP:?}" && UNPUBLISHED=
            fi
        fi
    fi
    if [ -n "$answers" ] && [ $((began - CERTS_AT)) -ge "$CERT_SECONDS" ]; then
        stamp_certificates && CERTS_AT=$began
    fi
    push_wal && shipped=1
    if [ -n "$S3" ] && [ -n "$WAL_TO_UPLOAD" ]; then
        if upload wal; then WAL_TO_UPLOAD=; else shipped=; fi
    fi
    if [ -n "$answers" ] && [ -n "$shipped" ] && [ -z "$BROKEN$UNPUBLISHED" ] && [ "$SERVER_ARCHIVES" = t ] && [ -e "$SPOOL/.enabled" ]; then
        stamp postgres_wal "$began"
    fi
}

# The segment that Postgres still writes: end it and wait until it is archived, so that a stop leaves nothing behind.
# At most 40 s; docker kills the agent after 60 (stop_grace_period).
close_wal() {
    local segment deadline
    [ -e "$SPOOL/.enabled" ] || return 0
    QUERY_SECONDS=10
    segment=$(query "SELECT pg_walfile_name(pg_switch_wal())" 2>/dev/null) && [ ${#segment} = 24 ] ||
        { log "error: Postgres does not answer, so the changes since its last archived WAL are only on its own volume"; return 1; }
    deadline=$(($(now) + 20))
    until [ -e "$SPOOL/$segment" ] || [ -e "$TARGET/wal/$segment.gpg" ]; do
        [ "$(now)" -lt "$deadline" ] ||
            { log "error: Postgres has not archived $segment, so its changes are only on its own volume"; return 1; }
        sleep 1
    done
}

agent() {
    local newest
    positive BACKUP_BASE_INTERVAL_SECONDS "${BACKUP_BASE_INTERVAL_SECONDS:-}"
    positive BACKUP_WAL_PUSH_SECONDS "${BACKUP_WAL_PUSH_SECONDS:-}"
    trap drop_run_dir EXIT
    trap 'STOP=1' TERM INT
    make_run_dir
    chown 70:70 "$SPOOL" && chown 70:70 "$WORK" && chmod 0700 "$WORK" && chmod 1777 "$TEXTFILE" || die "cannot prepare the volumes"
    # this container's name never changes, so a lock with it is from an earlier life of this agent
    if [ -d "$LOCK" ] && [ "$(cat "$LOCK/owner" 2>/dev/null)" = "$(hostname)" ]; then
        log "removing the lock of a base backup that was killed"
        break_lock
    fi
    [ -d "$LOCK" ] || empty_work
    newest=$(newest_base)
    # after a rotation the keys of now are all that a restore should need
    if [ -n "$newest" ] && ! { has_present_keys "$newest" && key_opens "$TARGET/base/$newest/pg_wal.tar.gz.gpg"; }; then
        BROKEN="the newest base backup needs other keys than the present ones"
    fi
    if [ -e "$GAP" ]; then # an earlier life of this agent did not close it
        if [ "$(cat "$GAP")" = upload ]; then UNPUBLISHED=1; else BROKEN="the archiving was off"; fi
    fi
    log "started"
    while [ -z "$STOP" ]; do
        cycle
        [ -z "$STOP" ] || break
        sleep "$BACKUP_WAL_PUSH_SECONDS" &
        wait $!
    done
    close_wal
    if [ ! -e "$SPOOL/.enabled" ] || set_tail; then # .tail first, so that no file falls between the two
        rm -f "${SPOOL:?}/.enabled"
        log "stopping: the archiving ends here"
    else
        rm -f "${SPOOL:?}/.tail.part"
        log "error: cannot write to the volume pg_wal_spool, probably because its disk is full. So the archiving goes on: Postgres copies its WAL there, and keeps what it cannot copy. Free some space and start pg-backup again"
    fi
    if [ -n "$JOB" ]; then
        kill "$JOB" 2>/dev/null
        wait "$JOB"
    fi
    if push_wal; then log "the spool is empty"; else log "error: WAL is left in the spool; the next start ships it"; fi
    [ -z "$S3" ] || [ -z "$WAL_TO_UPLOAD" ] || upload wal
    exit 0
}

# --- commands ---------------------------------------------------------------------------------------------------

[ $# -le 1 ] || usage
case ${1:-agent} in
    agent)
        check_settings
        agent
        ;;
    base-now)
        check_settings
        trap 'release_base; drop_run_dir' EXIT
        trap abort_base TERM INT
        make_run_dir
        base_run || exit 1
        echo "$BACKUP_ID"
        ;;
    latest)
        for id in $(base_ids incomplete); do log "$id was cut off (it has no manifest); skipped"; done
        id=$(newest_base)
        [ -n "$id" ] || die "the target holds no complete base backup"
        echo "$id"
        ;;
    *) usage ;;
esac
