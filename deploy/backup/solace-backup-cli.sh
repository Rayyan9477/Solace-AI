#!/bin/sh
# solace-backup-cli: the backup commands for operators and drills (WS-03.16), as `docker compose run --rm backup <cmd>`.
#
#   backup-now             waits up to 60 s for postgres, takes a base backup; prints backup_id=<id> completed_at=<time>
#   restore-latest         restores the newest complete base backup and all archived WAL; prints the line of solace-restore.
#                          Exit 1 failed, no backup, or a hole in the WAL; 2 postgres is running; 3 the keys of
#                          this host do not fit the backup
#   status                 prints the two stamps, the newest backup and where the target is (local or s3); exit 0 when the
#                          base backup is at most 93600 s old and the WAL at most 1200 s (the limits of the two alerts),
#                          and the newest base backup fits the database: not from before a restore or a gap in the WAL
#   age-metric <seconds>   drill only: makes the two stamps at least that old, never newer; prints them. Stop pg-backup
#                          first, because the running agent stamps again within 30 s
#
# Every time is ISO 8601 in UTC. An unknown command or argument exits 64. Nothing prints a secret, a key id or a row.
set -u
export LC_ALL=C

TARGET=/backup-target
SPOOL=/wal-spool
PGDATA=/var/lib/postgresql/data
TEXTFILE=/textfile
PROM=$TEXTFILE/solace_backup.prom
METRIC=solace_backup_last_success_timestamp_seconds
BASE_MAX_AGE=93600
WAL_MAX_AGE=1200

usage() { echo "usage: backup-now | restore-latest | status | age-metric <seconds>" >&2; exit 64; }
fail() { echo "solace-backup-cli: error: $1" >&2; exit 1; }

stamp_of() { sed -n "s/^$METRIC{store=\"$1\"} \([0-9]*\)\$/\1/p" "$PROM" 2>/dev/null; }
field() { sed -n "s/^ *\"$2\": *\"\{0,1\}\([^\",]*\)\"\{0,1\},\{0,1\}\$/\1/p" "$1" | head -n 1; } # <manifest> <name>
line_of() { printf '%s\n' "$1" | sed -n "s/^$2: *//p"; }                                      # <pg_controldata> <name>
iso() { if [ -n "$1" ]; then date -u -d "@$1" +%Y-%m-%dT%H:%M:%SZ; else echo none; fi; }

backup_now() {
    local waited=0 id completed
    until pg_isready -q -h postgres -p 5432 -U postgres -t 3; do
        [ "$waited" -lt 60 ] || fail "postgres does not answer"
        sleep 2
        waited=$((waited + 2))
    done
    id=$(solace-backup base-now) || exit 1
    completed=$(sed -n 's/^ *"completed_at": *"\([^"]*\)".*/\1/p' "$TARGET/base/$id/manifest.json")
    [ -n "$completed" ] || fail "the manifest of $id cannot be read"
    echo "backup_id=$id completed_at=$completed"
}

red() { echo "solace-backup-cli: not backed up: $1" >&2; code=1; }

# The stamps say when a backup last worked. They stay fresh for a while after a restore or a restart of the agent, when
# the newest base backup no longer serves, so the state itself is asked too.
status() {
    local now base wal latest code=0 manifest control
    now=$(date +%s) base=$(stamp_of postgres_base) wal=$(stamp_of postgres_wal)
    latest=$(solace-backup latest) || latest=none
    echo "postgres_base_last_success=$(iso "$base")"
    echo "postgres_wal_last_success=$(iso "$wal")"
    echo "latest_backup_id=$latest"
    echo "backup_target=$([ -n "${BACKUP_S3_URI:-}" ] && echo s3 || echo local)"
    [ -n "$base" ] && [ $((now - base)) -le "$BASE_MAX_AGE" ] || red "the last base backup is too old, or there was none"
    [ -n "$wal" ] && [ $((now - wal)) -le "$WAL_MAX_AGE" ] || red "the last WAL is too old, or there was none"
    [ -e "$SPOOL/.enabled" ] && [ ! -e "$SPOOL/.gap" ] || red "the archiving is off, or was off and waits for a new base backup"
    if [ "$latest" = none ]; then
        red "the target holds no complete base backup"
    elif [ -e "$PGDATA/global/pg_control" ]; then # also while postgres runs
        manifest=$TARGET/base/$latest/manifest.json
        control=$(pg_controldata "$PGDATA" 2>/dev/null)
        [ "$(field "$manifest" system_identifier) $(field "$manifest" timeline)" = \
            "$(line_of "$control" "Database system identifier") $(line_of "$control" "Latest checkpoint's TimeLineID")" ] ||
            red "the newest base backup is not from the present timeline of this database; the agent takes a new one"
    fi
    return "$code"
}

age_metric() ( # <seconds>
    umask 022
    [ -n "$(stamp_of postgres_base)$(stamp_of postgres_wal)" ] || fail "there is no metric yet, and this never makes one"
    exec 9>"$TEXTFILE/.solace_backup.lock" && flock 9 || fail "cannot lock the metric"
    oldest=$(expr "$(date +%s)" - "$1")
    for store in postgres_base postgres_wal; do
        stamp=$(stamp_of "$store")
        [ -n "$stamp" ] || continue
        [ "$stamp" -le "$oldest" ] || stamp=$oldest
        printf '%s{store="%s"} %s\n' "$METRIC" "$store" "$stamp"
    done >"$PROM.tmp" && chmod 0644 "$PROM.tmp" && mv "$PROM.tmp" "$PROM" || fail "cannot write the metric"
    echo "postgres_base_last_success=$(iso "$(stamp_of postgres_base)") postgres_wal_last_success=$(iso "$(stamp_of postgres_wal)")"
)

[ $# -ge 1 ] || usage
command=$1
shift
case $command in
    backup-now | restore-latest | status) [ $# = 0 ] || usage ;;
    age-metric)
        [ $# = 1 ] || usage
        # at most nine digits: the result stays a time after 1970
        case $1 in '' | *[!0-9]* | ??????????*) usage ;; esac
        ;;
    *) usage ;;
esac
case $command in
    backup-now) backup_now ;;
    restore-latest)
        # never --wipe, --accept-loss or --accept-key-mismatch: it refuses a data directory that is not empty, WAL with a
        # hole, and a backup whose keys this host does not have
        exec solace-restore
        ;;
    status) status ;;
    age-metric) age_metric "$1" ;;
esac
