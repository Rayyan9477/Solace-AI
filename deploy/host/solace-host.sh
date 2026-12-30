#!/bin/bash
# solace-host: what the owner does on the AWS host, as root (WS-05.F5; infrastructure/aws-staging/DEPLOY.md section 6).
#
#   bash /opt/solace/deploy/host/solace-host.sh unlock        paste the age key; renders the secrets and destroys the key (6.2, 6.3)
#   bash /opt/solace/deploy/host/solace-host.sh first-start   starts a stack that does not run: the first time, and after a reboot
#                                                             (6.4 to 6.6). --events-decided: also when old crisis events wait
#   bash /opt/solace/deploy/host/solace-host.sh check         does everything work? It changes nothing
#   bash /opt/solace/deploy/host/solace-host.sh drill         restores the backup from the bucket beside the running stack
#                                                             (docs/runbooks/backup-restore.md) and prints a report as JSON
#
# The documents are the source: tests/deploy/test_host_scripts.py holds this file to them.
# Exit codes: 0 done; 1 it failed, or something is broken; 2 drill only: refused before it made anything; 64 a wrong command.
# It prints no secret, no row and no id of a person.
set -u -o pipefail
export LC_ALL=C
umask 022
# whoever reads the output can go away (`| tee log` and Ctrl-C). A line is then lost, and not the clean-up after it
trap '' PIPE

ROOT=/opt/solace
PROJECT=solace
REGION=us-east-1
# in the order in which they are stopped (docs/runbooks/deploy.md)
APPS="orchestrator-service therapy-service diagnosis-service safety-service memory-service personality-service analytics-service notification-service user-service"
NAME= # staging or production
BLIND= # what is wrong with the heartbeat, when first-start could not install it

say() { printf 'solace-host: %s\n' "$1" >&2 || true; }
die() { say "STOP: $1"; [ -z "$BLIND" ] || say "$BLIND"; exit "${2:-1}"; }
usage() { echo "usage: solace-host.sh unlock|first-start|check|drill   (first-start may have --events-decided)" >&2; exit 64; }

# --- every command ------------------------------------------------------------------------------------------------

prepare() {
    local name found=
    [ "$(id -u)" = 0 ] || die "run this as root (sudo -i)"
    [ -f /opt/solace-staging-ready ] || die "/opt/solace-staging-ready is missing: the host was not set up to the end (DEPLOY.md section 4)"
    mountpoint -q /var/lib/docker || die "/var/lib/docker is not the data volume. Find out why the volume is missing (DEPLOY.md section 4)"
    for name in staging production; do
        [ ! -e "/etc/solace/$name.env" ] || found="$found $name"
    done
    case $found in " staging" | " production") NAME=${found# } ;; *) die "/etc/solace must hold exactly one settings file, staging.env or production.env (DEPLOY.md 6.1)" ;; esac
    grep -q "COMPOSE_ENV_FILES=/etc/solace/$NAME.env$" /etc/systemd/system/solace-audit-verify.service ||
        die "this host was made for another environment than $NAME, and its nightly audit check would read another settings file. A pilot needs a new host (DEPLOY.md 2.1)"
    cd "$ROOT" || die "$ROOT is missing (DEPLOY.md section 5)"
    unset COMPOSE_PROFILES
    export COMPOSE_PROJECT_NAME=$PROJECT COMPOSE_ENV_FILES=/etc/solace/$NAME.env
    export COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml:docker-compose.observability.yml:docker-compose.backup.yml
}

setting() { docker compose config --environment | sed -n "s/^$1=//p"; } # as compose reads it

# --- unlock: DEPLOY.md 6.2 and 6.3 ---------------------------------------------------------------------------------

destroy_key() {
    [ -e /run/solace-age ] || return 0
    (
        trap '' INT TERM HUP QUIT # a second Ctrl-C does not save the key
        # >>> DEPLOY.md 6.3, the end
        shred -u /run/solace-age/key.txt; rm -rf /run/solace-age
        # <<<
    ) 2>/dev/null # there may be a directory without a key
    [ ! -e /run/solace-age ] || say "THE KEY IS STILL IN /run/solace-age. Remove it by hand"
}

ask_for_key() {
    # >>> DEPLOY.md 6.2
    unset HISTFILE     # from here on this shell saves no history
    (
      umask 077
      trap 'stty echo' EXIT
      stty -echo || exit 1
      echo 'Paste the key, then press Enter and Ctrl-D:'
      key=$(cat)       # read it first: when the file cannot be written, the paste does not land at the prompt
      [ -n "$key" ] && rm -rf /run/solace-age && install -d -m 0700 /run/solace-age \
        && printf '%s\n' "$key" > /run/solace-age/key.txt && chmod 0400 /run/solace-age/key.txt \
        && echo 'The key is in place.' || echo 'The key was NOT stored. Find out why before you paste it again.'
    )
    # <<<
}

render_secrets() {
    # >>> DEPLOY.md 6.3
    cd /opt/solace && mountpoint /run/secrets && docker run --rm --network none --user 0 \
      -v /opt/solace:/src:ro --mount type=bind,src=/run/secrets,dst=/run/secrets \
      --mount type=bind,src=/run/solace-age/key.txt,dst=/run/age/key.txt,readonly -e SOPS_AGE_KEY_FILE=/run/age/key.txt \
      solace/sops-tools sh -euc '
        python -m deploy.render_secrets --env '"$NAME"' --sops-file deploy/secrets/'"$NAME"'.sops.yaml --out /run/secrets/'"$NAME"'
        [ -e /run/secrets/'"$NAME"'/server.key ] || python -m scripts.db.gen_certs --out /run/secrets/'"$NAME"' --san postgres
        chmod 0400 /run/secrets/'"$NAME"'/server.key
      '
    # <<<
}

unlock() {
    prepare
    mountpoint -q /run/secrets || die "/run/secrets is not in memory (DEPLOY.md section 4): no secret may be written there"
    [ -f "deploy/secrets/$NAME.sops.yaml" ] || die "deploy/secrets/$NAME.sops.yaml is not in this release (DEPLOY.md section 5)"
    docker build -f deploy/sops/Dockerfile -t solace/sops-tools . || die "the image of the tools was not built"
    docker run --rm --network none -v /opt/solace:/src:ro -v /etc/solace:/etc/solace:ro solace/sops-tools \
        python -m deploy.env.scan_env_file "/etc/solace/$NAME.env" || die "the settings file is not ready (DEPLOY.md 6.1)"
    trap destroy_key EXIT
    trap 'exit 1' INT TERM HUP QUIT
    destroy_key # one that was left would be taken for the new one
    say "nobody may record this session: \`deploy.aws session\` has looked, or do it now (DEPLOY.md 6.2)"
    ask_for_key
    [ -s /run/solace-age/key.txt ] || die "there is no key, so nothing was rendered"
    render_secrets || die "the secrets were not rendered, and those of the last render are unchanged. The message above names the problem"
    destroy_key
    say "the secrets are in /run/secrets/$NAME, and the key is destroyed"
    say "next: first-start. When the stack runs, first switch the mails of the watcher off (DEPLOY.md 3.1), stop the services in order"
    say "and start them again (docs/runbooks/deploy.md)"
}

# --- first-start: DEPLOY.md 6.4 to 6.6 -----------------------------------------------------------------------------

old_events() { # <what the operator said>
    local table rows
    table=$(docker compose exec -T postgres psql -X -A -t -U postgres -d solace -c "SELECT to_regclass('event_outbox')") ||
        die "the database does not answer, so nobody knows whether crisis events wait"
    [ -n "$table" ] || return 0 # an empty database
    rows=$(docker compose exec -T postgres psql -X -A -t -U postgres -d solace -c "SELECT source_service, event_type, status, count(*), min(created_at), max(created_at) FROM event_outbox WHERE topic = 'solace.safety' AND status IN ('PENDING', 'PUBLISHING') GROUP BY 1, 2, 3") ||
        die "the database does not answer, so nobody knows whether crisis events wait"
    [ -n "$rows" ] || return 0
    say "crisis events wait to be sent (service, event, state, count, from, to):"
    printf '%s\n' "$rows" >&2
    [ "$1" = --events-decided ] || die "a start sends them, and they can page clinicians for crises of the past. Only Postgres runs now.
The owner and the clinical lead decide about them NOW, and somebody checks whether the people behind them were helped (DEPLOY.md 6.4).
When they may be sent, repeat this command with --events-decided"
}

not_ready() { # prints every service that does not work, and nothing when all do
    # not from the list of `docker compose ps`: after a full disk it calls a service healthy that has ended
    local want have ids service states state
    # shellcheck disable=SC2086 # one word for each container
    want=$(docker compose config --services) && ids=$(docker compose ps -a -q) &&
        have=$([ -z "$ids" ] || docker inspect --format '{{index .Config.Labels "com.docker.compose.service"}}|{{.State.Status}}|{{if .State.Health}}{{.State.Health.Status}}{{end}}|{{.State.ExitCode}}' $ids) ||
        { echo "docker does not answer"; return; }
    for service in $want; do
        states=$(printf '%s\n' "$have" | sed -n "s/^$service|//p")
        [ -n "$states" ] || states="no container"
        printf '%s\n' "$states" | while read -r state; do
            case $service:$state in
                migrate:exited\|*\|0) ;; # it applies the migrations and ends
                migrate:*) echo "$service: $state" ;;
                *:running\|healthy\|* | *:running\|\|*) ;; # without a health check it only has to run
                *) echo "$service: $state" ;;
            esac
        done
    done
}

wait_until_ready() {
    local left tries=0
    while left=$(not_ready) && [ -n "$left" ]; do
        [ "$tries" -lt 90 ] || return 1 # 15 minutes
        tries=$((tries + 1))
        sleep 10
    done
}

audit_age() { # how old the result of the last audit check is, in seconds
    local at
    at=$(docker compose exec -T user-service stat -c %Y /textfile/solace_audit.prom) || return 1
    case $at in '' | *[!0-9]*) return 1 ;; esac
    echo $(($(date +%s) - at))
}

watch_from_outside() { # it says 0 until the stack works, which is the truth
    if install -m 0644 deploy/host/solace-heartbeat.service deploy/host/solace-heartbeat.timer /etc/systemd/system/ &&
        systemctl daemon-reload && systemctl enable --now solace-heartbeat.timer; then
        BLIND=
    else # every end of first-start from here on says it: the stack may run then
        BLIND="AND the heartbeat does not run, because it could not be installed: nobody outside hears when the alerts die.
Find the reason in the messages above. When the services work, repeat this command: it then installs only the heartbeat"
    fi
}

make_reserve() { # room to act on a full disk: docs/runbooks/alerting.md, "After a full disk", deletes it first
    [ ! -s /var/lib/docker/solace-reserve ] && [ "$(free_kb /var/lib/docker)" -gt 10485760 ] || return 0
    fallocate -l 2G /var/lib/docker/solace-reserve ||
        { rm -f /var/lib/docker/solace-reserve; say "the reserve of the data volume could not be made (docs/runbooks/alerting.md, HostDiskUsage)"; }
}

refuse_a_running_stack() {
    local running heartbeat="Its heartbeat is installed. "
    # not the others: after a reboot some of them run already
    # shellcheck disable=SC2086
    running=$(docker compose ps -a -q --status running --status restarting --status paused $APPS caddy) ||
        die "docker does not answer, so nobody knows whether the stack runs"
    [ -n "$running" ] || return 0
    # somebody may have started it by hand, and nobody has to stop it for a timer
    watch_from_outside
    [ -z "$BLIND" ] || heartbeat=
    die "the stack runs. This start would stop its database before the services, and a crisis of that moment would be lost.
${heartbeat}When you want nothing new, run check: if all is ok, there is nothing to start.
When something is not ok, and for a new release, secret or setting, switch the mails of the watcher off (DEPLOY.md 3.1),
do \"Stop the services in order\" of docs/runbooks/deploy.md, and read what they say. Then repeat this command"
}

refuse_what_a_gate_left() { # its containers come back after a reboot, when nobody holds its lock
    local left
    # what runs, and which of it a gate has made: the same words as CLEAN_UP of scripts/test/release_gate.py
    left=$(docker ps --format '{{.ID}}|{{.Label "com.docker.compose.project"}}|{{.Image}}|{{.Names}}' | awk -F'|' '$2 != "solace" && $2 != "solace-drill" && ($2 ~ /^solace-/ || $3 ~ /^solace\/[^:]*:gate-/ || $4 ~ /^solace-e2e-/) {print $4}') ||
        die "docker does not answer, so nobody knows whether an earlier release gate left something that runs"
    [ -z "$left" ] || die "an earlier release gate left containers that still run, and they and the product do not fit into the memory together:
$left
Remove them (docs/runbooks/deploy.md, \"When a gate was cut off\", the last block), then repeat this command"
}

NOW= # what runs, and what to do next, when first-start is broken off
broken_off() {
    trap '' INT TERM HUP QUIT
    say "broken off. $NOW"
    [ -z "$BLIND" ] || say "$BLIND"
    exit 1
}

first_start() { # [--events-decided]
    local target began age failed=
    prepare
    # a second one would recreate the stack that the first has started; what a killed one is still doing holds it too
    exec 8>/run/solace-first-start.lock && flock -n 8 || die "another first-start is running, perhaps in a session that was cut off. Wait until it ends, then run check"
    # the host has memory for one stack. A gate looks for the product only when it begins, so it is kept out until the product runs
    exec 7>/run/solace-release-gate.lock && flock -n 7 || die "a release gate runs on this host, also when the window that started it says GATE FAILED, and
its stack and the product do not fit into the memory together. Wait until it ends, or end it (docs/runbooks/deploy.md, \"When a gate was cut off\")"
    NOW="This command started nothing. Repeat it"
    trap broken_off INT TERM HUP QUIT
    [ -s "/run/secrets/$NAME/key-ids.json" ] && [ -s "/run/secrets/$NAME/server.key" ] || die "the secrets are not rendered: run unlock first"
    [ "$(setting ENVIRONMENT)" = "$NAME" ] || die "ENVIRONMENT in /etc/solace/$NAME.env is not $NAME"
    refuse_a_running_stack
    refuse_what_a_gate_left
    make_reserve
    target=$(setting BACKUP_TARGET_DIR)
    if [ "$target" = /mnt/solace-backup/postgres ]; then
        install -d -m 0700 /mnt/solace-backup/postgres || die "the directory of the backups cannot be made"
    else
        [ -d "$target" ] || die "BACKUP_TARGET_DIR does not exist. Is its volume mounted?"
    fi
    say "the images have the tag ${SOLACE_IMAGE_TAG:-dev}; after an upgrade SOLACE_IMAGE_TAG must name the present one"
    NOW="This command started at most Postgres. Repeat it"
    docker compose up -d --wait postgres || die "Postgres does not start: docker compose logs postgres"
    old_events "${1:-}"
    docker compose build || die "the images were not built. Only Postgres runs.
When a registry does not answer, and this release ran here before with the tag ${SOLACE_IMAGE_TAG:-dev}, its images are still here.
Start them by hand (DEPLOY.md 6.5, without the build), and when every service works, repeat this command: it then installs the heartbeat"
    # before the start: when that is broken off, the stack goes on, and somebody outside has to watch it
    watch_from_outside
    refuse_a_running_stack # the build took many minutes, and somebody else can have started it
    NOW="Docker may have started some services or all of them, and they go on without this script. In a few minutes run check.
When every service works, the audit check is still missing: systemctl start solace-audit-verify
When one does not, stop the services in order (docs/runbooks/deploy.md), and repeat this command"
    say "starting, and waiting until every service works, 15 minutes at most"
    docker compose up -d --force-recreate --no-build && wait_until_ready || {
        not_ready >&2
        die "these services do not work: read \`docker compose logs <service>\`. Others run, so stop the services in order before you start again (docs/runbooks/deploy.md)"
    }
    say "every service works. Now the audit check, which also runs every night"
    began=$(date +%s)
    systemctl start solace-audit-verify && age=$(audit_age) && [ "$age" -le $(($(date +%s) - began + 1)) ] || failed=1
    [ -z "$failed" ] || die "the stack runs, but the audit check failed or wrote no result: journalctl -u solace-audit-verify -n 5, and docs/runbooks/alerting.md (AuditChainVerifyFailed)"
    [ -z "$BLIND" ] || die "the stack runs, and the audit check passed"
    say "the stack and its heartbeat run. In a few minutes run check. When the three alarms of solace-staging-watch say OK,"
    say "make sure that their mails are switched on (DEPLOY.md 3.1), and send the test alert (docs/runbooks/alerting.md)"
}

# --- check --------------------------------------------------------------------------------------------------------

BAD=
point() { # <what works> <command ...>
    local text=$1 out
    shift
    if out=$("$@" 2>&1); then
        echo "ok      $text"
    else
        BAD=1
        echo "NOT OK  $text"
        [ -z "$out" ] || printf '%s\n' "$out" | tail -n 20 | sed 's/^/        /'
    fi
}

services_work() { local left; left=$(not_ready); [ -z "$left" ] || { printf '%s\n' "$left"; return 1; }; }
backups_work() {
    local out code
    out=$(docker compose run --rm --quiet-build backup status 2>&1)
    code=$?
    printf '%s\n' "$out"
    [ "$code" = 0 ] || return 1
    case $out in *backup_target=s3*) ;; *) return 1 ;; esac
}
audit_is_fresh() { local age; age=$(audit_age) && [ "$age" -le 93600 ] || { echo "no result of the last 26 hours: docs/runbooks/alerting.md (AuditVerifyTextfileStale)"; return 1; }; }

check() {
    prepare
    point "every service of the stack works" services_work
    point "the backups are fresh, and also in the bucket" backups_work
    point "the audit check of last night wrote its result" audit_is_fresh
    point "the timer of the audit check runs" systemctl is-active --quiet solace-audit-verify.timer
    point "the timer of the heartbeat runs (first-start installs it, also when the stack runs)" systemctl is-active --quiet solace-heartbeat.timer
    point "the alerts, the mail relays and the edge work" python3 deploy/host/heartbeat.py --dry-run
    point "the reserve for a full disk is there (docs/runbooks/alerting.md, After a full disk)" test -s /var/lib/docker/solace-reserve
    point "no age key is on this host (/run/solace-age)" test ! -e /run/solace-age
    echo "It cannot see the alarms: those of solace-staging-watch must say OK, with their mails switched on (DEPLOY.md 3.1 and 4)."
    [ -z "$BAD" ]
}

# --- drill -------------------------------------------------------------------------------------------------------

# It reads the running stack (two SELECTs, the size of the data) and the bucket (list and get), and writes only into things of
# its own: the project solace-drill with its volumes and its network, an image tag, and one directory. They hold a copy of the
# real data, so they go at the end, also when the drill is broken off.
DRILL=solace-drill
SPARE_KB=2097152 # 2 GB of disk that stay free, and as much memory: the running database is on the same disk
RPO_LIMIT=900    # D-09
RTO_LIMIT=14400
# what is counted, with the time of a row
TABLES="
users:created_at
consent_records:granted_at
memory_records:created_at
crisis_alerts:opened_at
audit_events:occurred_at
"
COPY=
STEP=
# the report
CHANGED=
RECOVERED=
RPO=
RTO=
RESTORE_SECONDS=
BACKUP_ID=
TIP_MATCHES=false
COUNTED=
COUNTS=
PASSED=

ours() { # everything with the name of the drill, one per line
    local label="label=com.docker.compose.project=$DRILL" dir
    docker ps -a --filter "$label" --format '{{.Names}}' | sed 's/^/container /' &&
        docker volume ls --filter "$label" --format '{{.Name}}' | sed 's/^/volume /' &&
        docker network ls --filter "$label" --format '{{.Name}}' | sed 's/^/network /' &&
        docker image ls --format '{{.Repository}}:{{.Tag}}' "solace/pg-backup:$DRILL" | sed 's/^/image /' ||
        echo "unknown: docker does not answer"
    for dir in /var/tmp/solace-drill.*; do [ ! -e "$dir" ] || echo "directory $dir"; done
}

how_to_remove() {
    sed -n -e 's/^container /docker rm -f /p' -e 's/^volume /docker volume rm /p' -e 's/^network /docker network rm /p' \
        -e 's/^image /docker rmi /p' -e 's/^directory /rm -rf /p'
}

remove_ours() {
    local kind name
    ours | while read -r kind name; do
        case $kind in
            container) docker rm -f -v "$name" ;;
            volume) docker volume rm "$name" ;;
            network) docker network rm "$name" ;;
            image) docker rmi "$name" ;;
        esac
    done >/dev/null
    rm -rf "${COPY:?}"
}

live() { docker compose exec -T -e PGOPTIONS='-c default_transaction_read_only=on' postgres psql -X -A -t -F ' ' -v ON_ERROR_STOP=1 -U postgres -d solace -c "$1"; }
# with `env`, so that a signal reaches docker and not a shell around it
restored() { env "BACKUP_TARGET_DIR=$COPY" "SOLACE_IMAGE_TAG=$DRILL" docker compose -p "$DRILL" exec -T postgres psql -X -A -t -F ' ' -v ON_ERROR_STOP=1 -U postgres -d solace -c "$1"; }
free_kb() { df -Pk "$1" | awk 'NR == 2 { print $4 }'; }
iso() { date -u -d "@$1" +%Y-%m-%dT%H:%M:%SZ; }
fail() { say "the drill failed: $1"; exit 1; }
is_number() { case $1 in '' | *[!0-9]*) return 1 ;; esac; }

long() { # a command that a signal can end at once
    "$@" &
    wait $!
}

finish_drill() {
    local left child
    trap '' INT TERM HUP QUIT
    for child in $(jobs -p); do # the step that was broken off
        kill "$child" 2>/dev/null
        wait "$child"
    done
    say "removing the copy of the data"
    for _ in 1 2 3; do # Ctrl-C on a terminal also ends the docker client that removes something
        remove_ours
        left=$(ours)
        [ -n "$left" ] || break
    done
    if [ -n "$left" ]; then
        PASSED=
        say "THESE ARE LEFT, and they hold a copy of the real data. Remove them:"
        printf '%s\n' "$left" | how_to_remove >&2
    fi
    drill_report "$left" >&3 && [ -n "$PASSED" ] || exit 1 # without its report it is no evidence
    exit 0
}

text() { if [ -n "$1" ]; then printf '"%s"' "$1"; else printf null; fi; }

drill_report() { # <what is left>
    local left
    left=$([ -z "$1" ] || printf '%s\n' "$1" | sed 's/.*/"&"/' | paste -s -d , -)
    cat <<END
{
  "passed": $([ -n "$PASSED" ] && echo true || echo false),
  "failed_step": $(text "$STEP"),
  "target": "s3",
  "backup_id": $(text "$BACKUP_ID"),
  "last_change": $(text "$CHANGED"),
  "recovered_to": $(text "$RECOVERED"),
  "rpo_seconds": ${RPO:-null},
  "rpo_limit_seconds": $RPO_LIMIT,
  "rto_seconds": ${RTO:-null},
  "rto_limit_seconds": $RTO_LIMIT,
  "restore_seconds": ${RESTORE_SECONDS:-null},
  "audit_tip_matches": $TIP_MATCHES,
  "counted_until": $(text "$COUNTED"),
  "counts": {${COUNTS}},
  "left_behind": [$left]
}
END
}

drill() {
    local uri left bytes changed data_kb began line newest from files epoch until sql now back tip lost=
    prepare
    # a second drill, and what a killed one is still doing, hold it
    exec 9>/run/solace-drill.lock && flock -n 9 || die "another drill is running, and nothing was touched" 2
    uri=$(setting BACKUP_S3_URI)
    uri=${uri%/}
    case $uri in s3://?*) ;; *) die "BACKUP_S3_URI is not set: the only backup is on this host, and there is nothing to prove (DEPLOY.md 6.1)" 2 ;; esac
    left=$(ours)
    [ -z "$left" ] || die "an earlier drill, or one by hand, left this, with a copy of the real data. Look at it, and remove it when nobody needs it:
$(printf '%s\n' "$left" | how_to_remove)
$(printf '%s\n' "$left" | grep '^unknown')" 2
    sql=
    for line in $TABLES; do sql="$sql${sql:+, }(SELECT max(${line#*:}) FROM ${line%:*})"; done
    changed=$(live "SELECT floor(extract(epoch FROM greatest($sql)))::bigint") && is_number "$changed" ||
        die "the running database does not answer or is empty, and there is nothing to compare with" 2
    data_kb=$(docker compose exec -T postgres du -sk /var/lib/postgresql/data | awk '{ print $1 }') && is_number "$data_kb" ||
        die "the size of the running database is not known" 2
    bytes=$(aws s3 ls "$uri/" --recursive --summarize --region $REGION | awk '/Total Size:/ { print $3 }') && is_number "$bytes" ||
        die "the bucket of the backups cannot be listed, or is empty" 2
    [ "$(free_kb /var/tmp)" -gt $((bytes / 1024 + SPARE_KB)) ] && [ "$(free_kb /var/lib/docker)" -gt $((data_kb + SPARE_KB)) ] ||
        die "there is not enough room on the disks for a copy" 2
    [ "$(awk '/^MemAvailable:/ { print $2 }' /proc/meminfo)" -gt $SPARE_KB ] || die "there is not enough free memory for a second Postgres" 2

    exec 3>&1 # a signal can come while the output of a step goes to a file
    trap 'exit 1' INT TERM HUP QUIT
    COPY=$(mktemp -d /var/tmp/solace-drill.XXXXXXXX) || die "no directory for the copy" 2
    trap finish_drill EXIT
    CHANGED=$(iso "$changed")
    began=$(date +%s)

    STEP=copy
    say "copying the backups from the bucket"
    long aws s3 sync "$uri" "$COPY" --only-show-errors --region $REGION || fail "the copy from the bucket"

    STEP=room # the restore unpacks all WAL since the newest base backup, 16 MB a file
    newest=$(ls -d "$COPY"/base/*/manifest.json 2>/dev/null | tail -n 1)
    [ -n "$newest" ] || fail "the bucket holds no complete base backup"
    from=$(sed -n 's/^ *"start_wal_segment": *"[0-9A-F]\{8\}\([0-9A-F]\{16\}\)".*/\1/p' "$newest")
    files=$(ls "$COPY/wal" 2>/dev/null | awk -v from="$from" 'length($0) == 28 && substr($0, 9, 16) >= from "" { n++ } END { print n + 0 }')
    [ "$(free_kb /var/lib/docker)" -gt $((data_kb + files * 16384 + SPARE_KB)) ] || fail "there is not enough room for $files WAL files beside the running database"

    STEP=restore
    say "restoring as the project $DRILL"
    long env "BACKUP_TARGET_DIR=$COPY" "SOLACE_IMAGE_TAG=$DRILL" docker compose -p "$DRILL" run --rm --quiet-build -T pg-restore >"$COPY/result" ||
        fail "the restore; its message is above, and docs/runbooks/backup-restore.md explains it"
    line=$(tail -n 1 "$COPY/result")
    [[ $line =~ ^restore_seconds=([0-9]+)\ backup_id=([0-9TZ]+)\ recovered_to=([0-9-]+T[0-9:]+Z)$ ]] || fail "the restore printed no result"
    RESTORE_SECONDS=${BASH_REMATCH[1]} BACKUP_ID=${BASH_REMATCH[2]} RECOVERED=${BASH_REMATCH[3]}
    epoch=$(date -u -d "$RECOVERED" +%s) || fail "the restore printed no time"
    RPO=$((changed > epoch ? changed - epoch : 0))

    STEP=start
    long env "BACKUP_TARGET_DIR=$COPY" "SOLACE_IMAGE_TAG=$DRILL" docker compose -p "$DRILL" up -d --wait postgres >&2 || fail "the restored database does not start"

    STEP=compare
    tip=$(restored "SELECT chain_seq, event_hash FROM audit_events ORDER BY chain_seq DESC LIMIT 1") || fail "the restored database does not answer"
    RTO=$(($(date +%s) - began))
    [[ $tip =~ ^([0-9]+)\ ([0-9a-f]{64})$ ]] || fail "the restored database has no audit row"
    [ "$(live "SELECT count(*) FROM audit_events WHERE chain_seq = ${BASH_REMATCH[1]} AND event_hash = '${BASH_REMATCH[2]}'")" = 1 ] && TIP_MATCHES=true ||
        say "the newest audit row of the backup is not in the running database"
    # Rows from before the last minute of the backup. The running database can have fewer, never more: what is erased stays in a backup
    COUNTED=$(iso $((epoch - 60)))
    until="'$COUNTED'::timestamptz" sql=
    for line in $TABLES; do
        sql="$sql${sql:+ UNION ALL }SELECT '${line%:*}', count(*) FROM ${line%:*} WHERE ${line#*:} <= $until"
    done
    now=$(live "$sql") && back=$(restored "$sql") || fail "the rows cannot be counted"
    for line in $TABLES; do
        line=${line%:*}
        set -- "$(printf '%s\n' "$now" | sed -n "s/^$line //p")" "$(printf '%s\n' "$back" | sed -n "s/^$line //p")"
        is_number "$1" && is_number "$2" || fail "the rows cannot be counted"
        COUNTS="$COUNTS${COUNTS:+, }\"$line\": {\"live\": $1, \"restored\": $2}"
        [ "$2" -ge "$1" ] || { lost=1; say "$line: rows are missing in the backup"; }
    done
    [ "$RPO" -le "$RPO_LIMIT" ] || { lost=1; say "the backup is older than 15 minutes"; }
    [ "$RTO" -le "$RTO_LIMIT" ] || { lost=1; say "it took longer than 4 hours"; }
    [ -z "$lost" ] && [ $TIP_MATCHES = true ] || exit 1
    STEP=
    PASSED=1
    exit 0 # finish_drill cleans up and prints the report
}

command=${1:-}
[ $# -le 1 ] || [ "$*" = "first-start --events-decided" ] || usage
case $command in
    unlock) unlock ;;
    first-start) first_start "${2:-}" ;;
    check) check ;;
    drill) drill ;;
    *) usage ;;
esac
