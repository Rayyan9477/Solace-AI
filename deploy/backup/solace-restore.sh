#!/bin/sh
# solace-restore: rebuild the Postgres data directory from the encrypted backup (MVP-037, D-09). Runs as root in
# solace/pg-backup, with postgres stopped.
#
#   solace-restore [--backup-id ID] [--target-time YYYY-MM-DDTHH:MM:SSZ] [--timeline N] [--wipe] [--accept-loss]
#                  [--accept-key-mismatch]
#
# --backup-id    the base backup to start from; default: the newest complete one (with --target-time: the newest one
#                that was finished by then)
# --target-time  stop at this time (UTC); default: go on to the last change
# --timeline     every restore starts a new timeline; default: the newest one. An older one leaves out what came after
#                the restore that ended it. With --target-time, a timeline that does not hold that time is refused: the
#                newer one lacks what the restore that began it left behind, and the older one ended there
# --wipe         empty a data directory that is not empty; without it the restore refuses one
# --accept-loss  when WAL is missing or cannot be read, restore what comes before it; without it the restore refuses
# --accept-key-mismatch  restore although keys are missing that the data needs, for example to examine what can still be
#                read. Without it the restore refuses: those rows would come back unreadable
#
# Every manifest names the keys of its data by their ids, never the keys (deploy/key_ids.py). This host's ids are in
# /run/solace/key-ids.json. A key that was replaced since then counts while it is among the retired ones. A manifest from before
# WS-12.13 also names three keys that protected nothing and that no render writes any more; they are only reported.
#
# The WAL comes from the target, then from /wal-spool (finished, but not shipped yet), then from the data directory that
# --wipe replaces (after a crash its last changes are nowhere else). It is put together and checked before anything is
# changed: every segment up to the last known one, or up to the first change after the target time. What the old data
# directory has, and the target has not or only as a file that cannot be read, goes to /wal-restore/kept, and stays there
# until the agent has shipped it. So a failed restore can be repeated, and any restore can be followed by one to another time.
#
# Then a private server without a TCP port replays the WAL and promotes the database to a new timeline. Its recovery
# settings are on its command line only: a restore that dies half-way leaves a recovery.signal without a restore_command,
# and Postgres refuses to start on that instead of serving half a database.
#
# Prints one line: restore_seconds=<n> backup_id=<id> recovered_to=<time of the last recovered transaction>
# Exit codes: 0 done; 1 refused or failed; 2 postgres is running; 3 the keys of this host do not fit the backup, or that
# cannot be told; 64 bad arguments.
set -u
umask 077
export LC_ALL=C

TARGET=/backup-target
SPOOL=/wal-spool
PGDATA=/var/lib/postgresql/data
REPLAY=/wal-restore
KEPT=$REPLAY/kept
RUN=/run/solace-backup
KEY_FILE=/run/secrets/BACKUP_ENCRYPTION_KEY
KEY_IDS=/run/solace/key-ids.json
RECOVERY_TIMEOUT=14400
SEGMENT_BYTES=16777216
NEWLINE='
'

RUN_DIR=
STARTED=

log() { printf '%s solace-restore: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" >&2; }
die() { log "error: $1"; exit 1; }
usage() {
    echo "usage: solace-restore [--backup-id ID] [--target-time YYYY-MM-DDTHH:MM:SSZ] [--timeline N] [--wipe] [--accept-loss] [--accept-key-mismatch]" >&2
    exit 64
}

clear_replay() { # plaintext WAL; all but what is nowhere else
    local file
    for file in "${REPLAY:?}"/*; do [ "$file" = "$KEPT" ] || rm -rf "$file"; done
}

cleanup() {
    [ -z "$STARTED" ] || su-exec postgres pg_ctl -D "$PGDATA" -m immediate stop >/dev/null 2>&1
    [ -z "$RUN_DIR" ] || rm -rf "${RUN_DIR:?}"
    clear_replay
}

decrypt() { # <file>
    gpg --homedir "$RUN_DIR/gnupg" --batch --quiet --no-autostart --no-symkey-cache --pinentry-mode loopback \
        --passphrase-file "$KEY_FILE" --decrypt "$1"
}

# Writes what a command prints to a file in $REPLAY; false when the command fails. When the file cannot be written, the
# restore ends: a full disk that passed for a damaged file would lead to --accept-loss, and cost all that follows.
place() { # <name> <command ...>
    local name=$1
    shift
    rm -f "${RUN_DIR:?}/whole"
    { "$@" 2>/dev/null && : >"$RUN_DIR/whole"; } | cat >"$REPLAY/$name" ||
        die "cannot write $name to the volume pg_wal_restore, probably because its disk is full ($(df -Pm "$REPLAY" | awk 'END { print $4 }') MB free). Free some space and repeat the restore; --accept-loss does not help. Nothing was changed"
    [ -e "$RUN_DIR/whole" ]
}

# A damaged file on the target, or one under another key, is no reason to delete a copy that is good.
on_target() { # <WAL file>
    [ -e "$TARGET/wal/$1.gpg" ] || return 1
    grep -qx "$1" "$RUN_DIR/readable" && return 0
    decrypt "$TARGET/wal/$1.gpg" >/dev/null 2>&1 && echo "$1" >>"$RUN_DIR/readable"
}

# --- base backups -----------------------------------------------------------------------------------------------

field() { sed -n "s/^ *\"$2\": *\"\{0,1\}\([^\",]*\)\"\{0,1\},\{0,1\}\$/\1/p" "$1" | head -n 1; } # <manifest> <name>
manifest() { field "$TARGET/base/$1/manifest.json" "$2"; }                                       # <backup id> <name>

is_complete() { # <backup id>
    [ -f "$TARGET/base/$1/manifest.json" ] && [ -f "$TARGET/base/$1/base.tar.gz.gpg" ] &&
        [ -f "$TARGET/base/$1/pg_wal.tar.gz.gpg" ] && [ "$(manifest "$1" backup_id)" = "$1" ]
}

list_bases() { # the complete ones, oldest first
    local dir id
    for dir in "$TARGET"/base/*/; do
        [ -d "$dir" ] || continue
        id=${dir%/}
        id=${id##*/}
        if ! is_complete "$id"; then
            log "$id was cut off (it has no manifest); skipped"
        elif ! printf '%s %s %s %s\n' "$(manifest "$id" timeline)" "$(manifest "$id" start_lsn)" "$(manifest "$id" end_lsn)" \
            "$(manifest "$id" start_wal_segment)" | grep -qxE '[0-9]+ [0-9A-F]+/[0-9A-F]+ [0-9A-F]+/[0-9A-F]+ [0-9A-F]{24}'; then
            log "the manifest of $id is damaged; skipped"
        else
            echo "$id"
        fi
    done
}

choose_base() { # [epoch]: the newest one on the followed line, finished by then
    local id found=
    for id in $BASES; do
        if ! on_line "$id"; then
            log "$id is not on the way to timeline $FOLLOW; skipped"
        elif [ -z "$1" ] || [ "$(manifest "$id" completed_epoch)" -le "$1" ]; then
            found=$id
        fi
    done
    echo "$found"
}

# --- keys -------------------------------------------------------------------------------------------------------

ids_of() { sed -nE 's/^ *"([A-Z][A-Z0-9_]*([.][a-z0-9-]+)?)": "([0-9a-f]+)",?$/\1 \3/p' "$1"; } # <file>: "<name> <id>"
retired_of() { sed -nE 's|^ *"([A-Z_]+(/[A-Za-z0-9_-]+)+)",?$|\1|p' "$1"; }                    # <file>: "<name>/[<key id>/]<id>"

# Sets HELD, what this host can open: "<name> <id>", and for the two kinds with retired keys "<name>/[<key id>/]<id>".
read_held() {
    HELD=$({
        ids_of "$KEY_IDS" | sed -E "s|^(ENCRYPTION_MASTER_KEY) |\1/${ENCRYPTION_KEY_ID:-}/|; s|^(AUDIT_HMAC_KEY) |\1/|"
        retired_of "$KEY_IDS"
    } 2>/dev/null)
}

held() { printf '%s\n' "$HELD" | grep -qxE "$1"; }

# The names of the keys that the data of this backup needs and that this host does not have, one per line.
missing_keys() { # <backup id>
    local name id file=$TARGET/base/$1/manifest.json
    ids_of "$file" | while read -r name id; do
        case $name in
            AUTH_PRIVATE_KEY_PEM | SERVICE_TOKEN_PRIVATE_KEY_PEM.*) ;; # signing keys: no stored data needs them
            FERNET_TOKEN_KEY | FERNET_FIELD_KEY | USER_SERVICE_FIELD_ENCRYPTION_KEY) ;; # deleted unused: nothing was stored under them
            *_RETIRED_KEYS_JSON) ;;                                    # its keys are compared one by one below
            # the data key is made of the master key and its id
            ENCRYPTION_MASTER_KEY) held "$name/$(manifest "$1" encryption_key_id)/$id" || { held "$name/[^/]*/$id" && echo ENCRYPTION_KEY_ID; } || echo "$name" ;;
            AUDIT_HMAC_KEY) held "$name/$id" || echo "$name" ;;
            *) held "$name $id" || echo "$name" ;;
        esac
    done
    retired_of "$file" | while read -r name; do
        held "$name" || case $name in ENCRYPTION_*) echo ENCRYPTION_RETIRED_KEYS_JSON ;; *) echo AUDIT_HMAC_RETIRED_KEYS_JSON ;; esac
    done
}

refuse_keys() { # <reason>
    [ -z "$accept_keys" ] || { log "--accept-key-mismatch: $1"; return 0; }
    log "error: $1. Nothing was changed"
    exit 3
}

one_line() { sort -u | tr '\n' ',' | sed 's/,$//; s/,/, /g'; }

check_keys() { # <backup id>
    local names
    [ -n "$(ids_of "$TARGET/base/$1/manifest.json")" ] || { refuse_keys "the manifest of $1 does not say which keys its data needs"; return; }
    names=$(missing_keys "$1" | one_line)
    [ -z "$names" ] || refuse_keys "key material does not match backup manifest: $names. Data of $1 would come back unreadable: render the secrets of the time of the backup, or put the missing keys among the retired ones"
}

# --- positions in the WAL ---------------------------------------------------------------------------------------
# A segment is counted from the start of the WAL, whatever its timeline; the name is <timeline><position>, all in hex.

lsn_number() { echo $((0x${1%/*} * 4294967296 + 0x${1#*/})); }
segment_name() { printf '%08X%08X%08X\n' "$1" $(($2 / 256)) $(($2 % 256)); } # <timeline> <segment number>
segment_number() { # <name>
    set -- "${1#????????}"
    echo $((0x${1%????????} * 256 + 0x${1#????????}))
}

# --- the timelines ----------------------------------------------------------------------------------------------

newer() { [ "$1" -le "$NEWEST" ] || NEWEST=$1; } # <timeline>

find_histories() { # sets NEWEST. An empty history file stands for one that cannot be read: its number is taken
    local file name id
    NEWEST=1
    for file in "$TARGET"/wal/*.history.gpg; do
        [ -f "$file" ] || continue
        name=${file##*/}
        name=${name%.gpg}
        place "$name" decrypt "$file" || : >"$REPLAY/$name"
        newer $((0x${name%.history}))
    done
    for id in $BASES; do newer "$(manifest "$id" timeline)"; done
    # WAL without the history file of its timeline: nobody can say where it belongs, and it must not be passed over
    name=$(ls "$TARGET/wal" 2>/dev/null | grep -xE '[0-9A-F]{24}[.]gpg' | sort | tail -n 1)
    [ -z "$name" ] || newer $((0x${name%????????????????????}))
}

# The way to a timeline: one row for each, `<timeline> <first segment> <position where it ended, or ->`.
follow() { # <timeline>; sets LINE and FORK, the position where the last one began
    local history timeline position rest from=0
    LINE='' FORK=0 history=$REPLAY/$(printf '%08X.history' "$1")
    if [ -f "$history" ]; then
        while read -r timeline position rest; do
            printf '%s\n' "$timeline $position" | grep -qxE '[0-9]+ [0-9A-F]+/[0-9A-F]+' || continue
            FORK=$(lsn_number "$position")
            LINE="$LINE$timeline $from $FORK$NEWLINE"
            from=$((FORK / SEGMENT_BYTES))
        done <"$history"
    fi
    LINE="$LINE$1 $from -"
}

on_line() { # <backup id>; one that was still running where its timeline ended is not: it lacks the WAL that completes it
    local timeline from end mine finished
    mine=$(manifest "$1" timeline) finished=$(lsn_number "$(manifest "$1" end_lsn)")
    while read -r timeline from end; do
        [ "$timeline" = "$mine" ] || continue
        [ "$end" = - ] || [ "$finished" -le "$end" ]
        return
    done <<END
$LINE
END
    return 1
}

timeline_at() { # <segment number>; sets AT, the timeline whose file Postgres takes there
    local timeline from end
    while read -r timeline from end; do
        [ "$from" -gt "$1" ] || AT=$timeline
    done <<END
$LINE
END
}

# --- WAL that is not on the target ------------------------------------------------------------------------------

page_header() { od -A n -t u8 -j 8 -N 24 "$1" | tr -s ' \n' ' '; } # position, -, system identifier

# Adds "<name> <path>" to $RUN_DIR/local, and the history files to $RUN_DIR/histories. Postgres renames old segments for
# later use, so a file of the data directory counts only when its first page is the one its name promises.
find_local() { # <directory> [data directory]
    local file name header number foreign=
    : >"$RUN_DIR/found"
    for file in "$1"/*; do
        name=${file##*/}
        [ ${#name} = 24 ] && [ -f "$file" ] || continue
        case $name in *[!0-9A-F]*) continue ;; esac
        header=$(page_header "$file")
        header=${header# }
        header=${header% }
        [ "${header##* }" = "$SYSID" ] ||
            { foreign=1; [ $# = 2 ] || log "$name in $1 is not used: it is of another database cluster"; continue; }
        [ $# = 1 ] || [ "${header%% *}" = $(($(segment_number "$name") * SEGMENT_BYTES)) ] || continue
        echo "$name $file" >>"$RUN_DIR/found"
        [ $# = 2 ] || newer $((0x${name%????????????????}))
    done
    # only the segments say whose history files these are; but it can be that nothing else had to be kept
    [ -s "$RUN_DIR/found" ] || { [ "$1" = "$KEPT" ] && [ -z "$foreign" ]; } || return 0
    for file in "$1"/*.history; do
        name=${file##*/}
        [ ${#name} = 16 ] && [ -s "$file" ] || continue
        number=$((0x${name%.history}))
        if [ ! -s "$REPLAY/$name" ]; then
            place "$name" cat "$file" || return 1
            newer "$number"
        elif [ "$(cat "$REPLAY/$name")" != "$(cat "$file")" ]; then
            [ -n "$accept_loss" ] ||
                die "$1 holds another timeline $number than the target, so its last changes cannot be restored; --accept-loss drops them. Nothing was changed"
            log "$1 is not used: it holds another timeline $number than the target"
            return 0
        fi
    done
    cat "$RUN_DIR/found" >>"$RUN_DIR/local"
    for file in "$1"/*.history; do
        [ ! -s "$file" ] || echo "${file##*/} $file" >>"$RUN_DIR/histories"
    done
}

# What only the old data directory has, as a file that can be read, must survive its end.
keep_local() {
    local name path
    rm -rf "${REPLAY:?}/new" && mkdir -p "$REPLAY/new" "$KEPT" || return 1
    while read -r name path; do
        case $path in "$PGDATA"/*) ;; *) continue ;; esac
        [ -e "$KEPT/$name" ] || on_target "$name" || cp "$path" "$REPLAY/new/$name" || return 1
    done <<END
$(cat "$RUN_DIR/local" "$RUN_DIR/histories")
END
    sync
    for path in "$REPLAY"/new/*; do
        [ ! -f "$path" ] || mv "$path" "$KEPT/" || return 1
    done
    sync
}

# After a restore: what the target has is no longer needed. The rest stays for the agent, also when it was replayed: it is
# the only way to an earlier moment, to what this restore left out, and through a second loss before the next base backup.
drop_kept() {
    local file left=
    for file in "$KEPT"/*; do
        [ -f "$file" ] || continue
        if on_target "${file##*/}"; then rm -f "$file"; else left=1; fi
    done
    rmdir "$KEPT" 2>/dev/null
    [ -z "$left" ] ||
        log "WAL of the old database that the target does not have, or not as a file that can be read: its files are kept in the volume pg_wal_restore until pg-backup has shipped them. To reach changes that this restore left out, restore again with their --timeline and a later --target-time"
}

# --- putting the WAL together -----------------------------------------------------------------------------------

fetch() { # <name>: puts the segment into $REPLAY; 1 when it is nowhere, 2 when it cannot be read
    local path file=$TARGET/wal/$1.gpg
    [ -e "$file" ] && place "$1" decrypt "$file" && { echo "$1" >>"$RUN_DIR/readable"; return 0; }
    path=$(sed -n "s/^$1 //p" "$RUN_DIR/local" | head -n 1)
    [ -n "$path" ] && place "$1" cat "$path" && return 0
    # an agent that still runs may have shipped it in this moment
    [ -e "$file" ] && place "$1" decrypt "$file" && return 0
    rm -f "${REPLAY:?}/$1"
    [ ! -e "$file" ] || return 2
    return 1
}

# The base backup brings the WAL of its own time along; its last file may stop half-way, so that one does not count.
in_base() { # <name>
    [ -n "$IN_BASE" ] ||
        IN_BASE=" $(decrypt "$base/pg_wal.tar.gz.gpg" 2>/dev/null | tar -tzf - | sed 's|.*/||' | grep -xE '[0-9A-F]{24}' | sort | sed '$d' | tr '\n' ' ') "
    case $IN_BASE in *" $1 "*) return 0 ;; esac
    return 1
}

ends_of() { # <segment> [the one before it] [position to start from]: when the transactions that ended in it did so, `YYYY-MM-DD HH:MM:SS.ffffff`
    TZ=UTC pg_waldump -p "$REPLAY" -r Transaction ${3:+-s "$3"} ${2:+"$2"} "$1" 2>/dev/null |
        sed -nE 's/.* desc: (COMMIT|ABORT)(_PREPARED [0-9]+:)? ([0-9-]{10} [0-9:.]+) .*/\3/p'
}

last_change() { # the last one in the segments that were put together
    local number=$1 found
    while [ "$number" -ge "$FIRST" ]; do
        timeline_at "$number"
        found=$(segment_name "$AT" "$number")
        [ ! -f "$REPLAY/$found" ] || found=$(ends_of "$found" | tail -n 1)
        case $found in *:*) echo "$found UTC"; return ;; esac
        number=$((number - 1))
    done
    echo "the end of the base backup, $(manifest "$backup_id" completed_at)"
}

# --- the times that a timeline holds ----------------------------------------------------------------------------
# A restore to an earlier time leaves behind what came after it. The timeline that it begins holds the times up to there, and
# those from its own first change on. The times between the two are only on the older timeline, but a recovery of the newer
# one to such a time ends without an error, with the database that the earlier restore made.

not_after() { [ "$(printf '%s\n' "$1" "$2" | sort | head -n 1)" = "$1" ]; } # <time> <time>
shown() { echo "$1" | sed -E 's/^([0-9-]{10}) ([0-9:]{8}).*/\1T\2Z/'; }      # as --target-time takes it, in whole seconds

known_wal() { # <timeline> [segment number]: its segments, from that one on
    local name
    { ls "$TARGET/wal" 2>/dev/null | sed -nE 's/^([0-9A-F]{24})[.]gpg$/\1/p'; cut -d ' ' -f 1 "$RUN_DIR/local"; } |
        grep "^$(printf '%08X' "$1")" | sort -u | while read -r name; do
        [ "$(segment_number "$name")" -lt "${2:-0}" ] || echo "$name"
    done
}

# Sets FOUND, the end of the first (or the last) transaction in these segments, or nothing. One that is missing or cannot be
# read is passed over. $REPLAY is afterwards as before: Postgres replays all that is there, also what was put there already.
look_for() { # first|last <position to start from, in the first segment, or nothing> <segment ...>
    local which=$1 from=$2 name first=${3:-} there
    shift 2
    FOUND=
    for name; do
        there=
        if [ -e "$REPLAY/$name" ]; then there=1; else fetch "$name" || continue; fi
        [ "$name" = "$first" ] || from=
        FOUND=$(ends_of "$name" '' "$from" | if [ "$which" = first ]; then head -n 1; else tail -n 1; fi)
        [ -n "$there" ] || rm -f "${REPLAY:?}/$name"
        [ -z "$FOUND" ] || return 0
    done
}

own_change() { # <timeline> <position where it began, or where the next one left it>; sets FOUND, the first one from there on
    local names number=$(($(lsn_number "$2") / SEGMENT_BYTES)) from=$2
    names=$(known_wal "$1" "$number")
    [ "${names%%"$NEWLINE"*}" = "$(segment_name "$1" "$number")" ] || from=
    look_for first "$from" $names
}

base_starts() { # <timeline>: when its base backups were started; Postgres ran on it by then
    local id
    for id in $BASES; do
        [ "$(manifest "$id" timeline)" != "$1" ] || manifest "$id" started_at | tr 'TZ' '  ' | sed 's/ *$//'
    done
}

# Sets HOLDS, empty when a restore on the way to this timeline left the target time behind, and TIMES, what it holds, in words.
look_at() { # <timeline>
    local older='' position reason timeline at why left='' back
    HOLDS=1 TIMES=
    while read -r timeline at why; do
        if [ -n "$older" ]; then
            if [ -z "$left" ]; then # else the timeline between the two never had a change of its own
                left=$(echo "$reason" | sed -nE 's/^before ([0-9-]{10} [0-9:.]+)[+]00$/\1/p')
                [ -n "$left" ] || { own_change "$older" "$position"; left=$FOUND; }
            fi
            if [ -n "$left" ]; then
                back=$(base_starts "$timeline" | sort | head -n 1)
                if [ -z "$back" ] || [ -z "$target" ] || ! not_after "$back" "$target.000000"; then
                    own_change "$timeline" "$position"
                    [ -z "$FOUND" ] || { [ -n "$back" ] && not_after "$back" "$FOUND"; } || back=$FOUND
                fi
                if [ -n "$back" ]; then
                    [ -z "$target" ] || ! not_after "$left" "$target.000000" || not_after "$back" "$target.000000" || HOLDS=
                    TIMES="$TIMES up to $(shown "$left"), and those after $(shown "$back")"
                    left=
                fi
            fi
        fi
        older=$timeline position=$at reason=$why
    done <<END
$(grep -E '^[0-9]+[[:space:]]+[0-9A-F]+/[0-9A-F]+' "$REPLAY/$(printf '%08X.history' "$1")" 2>/dev/null)
$1 - -
END
    [ -n "$left" ] || return 0
    [ -z "$target" ] || ! not_after "$left" "$target.000000" || HOLDS=
    TIMES="$TIMES up to $(shown "$left")"
}

# Sets ADVICE: what each timeline holds, and which one has the target time. For the messages that end a restore.
advise() {
    local number=1 last fits='' count=0
    ADVICE=
    while [ "$number" -le "$NEWEST" ]; do
        if [ "$number" != 1 ] && [ ! -s "$REPLAY/$(printf '%08X.history' "$number")" ]; then
            ADVICE="$ADVICE; the times of timeline $number are not known, because its history file cannot be read"
        else
            look_at "$number"
            look_for last '' $(known_wal "$number" | sort -r)
            last=$({ [ -z "$FOUND" ] || echo "$FOUND"; base_starts "$number"; } | sort | tail -n 1)
            ADVICE="$ADVICE; timeline $number holds ${TIMES:+those}${TIMES:-the times}${last:+ up to $(shown "$last")}"
            if [ -n "$target" ] && [ -n "$HOLDS" ] && [ -n "$last" ] && ! not_after "$last" "$target.000000"; then
                fits="$fits${fits:+ and }--timeline $number" count=$((count + 1))
            fi
        fi
        number=$((number + 1))
    done
    ADVICE=${ADVICE#; }
    [ -n "$target" ] || return 0
    case $count in
        0) ADVICE="No timeline holds it: $ADVICE. For everything that an older timeline held when it ended, take that --timeline without --target-time" ;;
        1) ADVICE="Only $fits holds the target time: $ADVICE" ;;
        *) ADVICE="$fits hold the target time and give the same database, so either will do: $ADVICE" ;;
    esac
}

# The newest segment that must be there: the last file of the line, whoever holds it; the start of its newest timeline;
# the segment in which a later timeline left the followed one, because that restore replayed it so far; and the segment
# before a later base backup.
find_last() {
    local id max number position
    printf '%s\n' "$LINE" | while read -r AT number max; do segment_name "$AT" "$number"; done >"$RUN_DIR/line"
    max=$({
        ls "$TARGET/wal" 2>/dev/null | sed -nE 's/^([0-9A-F]{24})[.]gpg$/\1/p'
        cut -d ' ' -f 1 "$RUN_DIR/local"
    } | awk 'NR == FNR { timeline[NR] = substr($1, 1, 8); from[NR] = substr($1, 9); rows = NR; next }
        { at = substr($1, 9); for (i = rows; i > 0; i--) if (from[i] "" <= at "") break
          if (i && timeline[i] "" == substr($1, 1, 8) "" && at "" > max "") max = at }
        END { print max }' "$RUN_DIR/line" -)
    LAST=0
    [ -z "$max" ] || LAST=$(segment_number "00000000$max")
    number=$(((FORK + SEGMENT_BYTES - 1) / SEGMENT_BYTES - 1))
    [ "$number" -le "$LAST" ] || LAST=$number
    for position in $(sed -nE "s|^$FOLLOW[[:space:]]+([0-9A-F]+/[0-9A-F]+)([[:space:]].*)?\$|\1|p" "$REPLAY"/*.history 2>/dev/null); do
        number=$((($(lsn_number "$position") + SEGMENT_BYTES - 1) / SEGMENT_BYTES - 1))
        [ "$number" -le "$LAST" ] || LAST=$number
    done
    for id in $BASES; do
        on_line "$id" || continue
        number=$(($(segment_number "$(manifest "$id" start_wal_segment)") - 1))
        [ "$number" -le "$LAST" ] || LAST=$number
        # everything up to the target time is in the segments before a base backup that was started later
        [ -n "$target" ] && [ "$(manifest "$id" started_at | tr -dc 0-9)" -gt "$(echo "$target" | tr -dc 0-9)" ] || continue
        [ -n "$BOUND" ] && [ "$BOUND" -le "$number" ] || BOUND=$((number + 1))
    done
}

# Stops with STOP=target (it holds a change after the target time), bound, end, missing or unreadable.
collect_wal() {
    local number=$FIRST name before='' count=0 why
    REACHED=$((FIRST - 1))
    STOP=end
    while [ "$number" -le "$LAST" ]; do
        if [ -n "$BOUND" ] && [ "$number" -ge "$BOUND" ]; then
            STOP=bound
            break
        fi
        timeline_at "$number"
        name=$(segment_name "$AT" "$number")
        fetch "$name"
        why=$?
        if [ "$why" = 0 ]; then
            count=$((count + 1)) REACHED=$number # also the segment in which the replay stops
            [ "${before%????????????????}" = "${name%????????????????}" ] || before=
            if [ -n "$target" ] && ends_of "$name" "$before" | awk -v target="$target.000000" '$0 "" > target "" { found = 1 } END { exit !found }'; then
                STOP=target
                break
            fi
            before=$name
        elif in_base "$name"; then
            before=
        else
            STOP=missing
            [ "$why" = 1 ] || STOP=unreadable
            break
        fi
        number=$((number + 1))
    done
    log "put $count WAL files together"
    [ "$STOP" != bound ] || log "no transaction ended between the target time and the base backup that follows it"
    case $STOP in
        missing | unreadable)
            [ "$STOP" = missing ] && why="the WAL file $name is missing, and the database is known to have gone further" || why="the WAL file $name cannot be decrypted"
            why="$why. Without it only the changes up to $(last_change $((number - 1))) can be restored"
            if [ -n "$target" ] && [ "$NEWEST" != 1 ]; then
                advise
                why="$why. $ADVICE"
            fi
            [ "$AT" -le "$timeline" ] || [ -n "$target" ] || why="$why (or --timeline $timeline: what timeline $timeline holds, without the later ones)"
            [ -n "$accept_loss" ] || die "$why; --accept-loss does that. Nothing was changed"
            log "--accept-loss: $why"
            ;;
        end)
            [ -z "$target" ] || [ "$FOLLOW" = "$NEWEST" ] || {
                why=$(last_change "$LAST")
                advise
                die "the target time is later than the last archived change of timeline $FOLLOW ($why). $ADVICE. Neither an earlier time nor none for everything gives a change that was made after timeline $FOLLOW ended. Nothing was changed"
            }
            [ -z "$target" ] ||
                die "the target time is later than the last archived change of timeline $FOLLOW ($(last_change "$LAST")); take an earlier time, or none for everything. Nothing was changed"
            ;;
    esac
}

unpack() { # <encrypted tar.gz> <directory>
    rm -f "${RUN_DIR:?}/whole"
    { decrypt "$1" && : >"$RUN_DIR/whole"; } | {
        tar -xzf - -C "$2"
        set -- $?
        cat >/dev/null # tar may stop reading at the end mark, and gpg must reach its own to check the whole file
        exit "$1"
    } && [ -e "$RUN_DIR/whole" ]
}

recovery_failed() {
    local id older=
    [ ! -f "$RUN_DIR/log/server" ] || tail -n 15 "$RUN_DIR/log/server" >&2
    [ -z "$(ls -A "$KEPT" 2>/dev/null)" ] || log "the WAL that only the old database had is kept in the volume pg_wal_restore, and the next restore uses it"
    for id in $BASES; do
        [ "$id" != "$backup_id" ] || break
        ! on_line "$id" || older=$id
    done
    die "the recovery failed. The data directory is incomplete and Postgres does not start on it; run this again with --wipe${older:+, and if it fails again, also with --backup-id $older, the base backup before this one}"
}

# --- arguments --------------------------------------------------------------------------------------------------

backup_id='' target='' target_epoch='' asked='' wipe='' accept_loss='' accept_keys=''
while [ $# -gt 0 ]; do
    case $1 in
        --wipe) wipe=1 ;;
        --accept-loss) accept_loss=1 ;;
        --accept-key-mismatch) accept_keys=1 ;;
        --backup-id)
            [ $# -ge 2 ] || usage
            shift
            case $1 in [0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]T[0-9][0-9][0-9][0-9][0-9][0-9]Z) backup_id=$1 ;; *) usage ;; esac
            ;;
        --timeline)
            [ $# -ge 2 ] || usage
            shift
            case $1 in '' | 0* | *[!0-9]* | ??????????*) usage ;; *) asked=$1 ;; esac
            ;;
        --target-time)
            [ $# -ge 2 ] || usage
            shift
            case $1 in
                [0-9][0-9][0-9][0-9]-[01][0-9]-[0-3][0-9]T[0-2][0-9]:[0-5][0-9]:[0-5][0-9]Z) ;;
                *) usage ;;
            esac
            target="${1%T*} ${1#*T}"
            target=${target%Z}
            target_epoch=$(date -u -d "$target" +%s 2>/dev/null) || usage
            ;;
        *) usage ;;
    esac
    shift
done

# --- checks, with nothing changed -------------------------------------------------------------------------------

began=$(date +%s)
head -n 1 "$KEY_FILE" 2>/dev/null | grep -q '[^[:space:]]' || die "the secret BACKUP_ENCRYPTION_KEY is missing or empty"
pg_isready -q -h postgres -p 5432 -U postgres -t 5
case $? in
    0 | 1) # 1: it is starting, or shutting down
        log "postgres is running: stop postgres first (and pg-backup), then restore"
        exit 2
        ;;
    2) ;;
    *) die "cannot tell whether postgres is running" ;;
esac
if [ -n "$(ls -A "$PGDATA")" ] && [ -z "$wipe" ]; then
    die "the data directory is not empty. Make sure that postgres is stopped, then use --wipe to replace what it holds"
fi
BASES=$(list_bases)
[ -n "$BASES" ] || die "the target holds no complete base backup"
[ -z "$backup_id" ] || printf '%s\n' "$BASES" | grep -qx "$backup_id" || die "the target holds no complete base backup $backup_id"
[ -z "$target_epoch" ] || [ -z "$backup_id" ] || [ "$(manifest "$backup_id" completed_epoch)" -le "$target_epoch" ] ||
    die "the base backup $backup_id was finished after the target time; leave --backup-id out, or take an older one"
read_held
[ -n "$HELD" ] || refuse_keys "key-ids.json of this host is missing or empty, so its keys cannot be compared with those of the backup"
# With another backup key nothing can be read, not even which base to take. So this comes first, when no base fits at all.
if [ -n "$HELD" ]; then
    fits=
    for id in ${backup_id:-$BASES}; do [ -n "$(missing_keys "$id")" ] || fits=1; done
    [ -n "$fits" ] || check_keys "$id"
fi
SYSID=$(manifest "$(printf '%s\n' "$BASES" | tail -n 1)" system_identifier)

trap cleanup EXIT
trap 'exit 1' TERM INT
RUN_DIR=$(mktemp -d "$RUN/XXXXXX") && chmod 0711 "$RUN_DIR" && mkdir "$RUN_DIR/gnupg" "$RUN_DIR/log" "$RUN_DIR/socket" &&
    chown postgres:postgres "$RUN_DIR/log" "$RUN_DIR/socket" && touch "$RUN_DIR/local" "$RUN_DIR/histories" "$RUN_DIR/readable" &&
    clear_replay || die "cannot prepare the working files"

find_histories
known=$NEWEST
find_local "$KEPT" kept && find_local "$SPOOL" && find_local "$PGDATA/pg_wal" present || die "cannot read the WAL on this host"
[ -n "$asked" ] || [ "$NEWEST" = "$known" ] || {
    advise
    die "the present database is on timeline $NEWEST, which the target does not know. --timeline $NEWEST restores its changes too, --timeline $known leaves them out. $ADVICE. Nothing was changed"
}
FOLLOW=${asked:-$NEWEST}
history=$(printf '%08X.history' "$FOLLOW")
if [ "$FOLLOW" != 1 ] && [ ! -s "$REPLAY/$history" ]; then
    for id in $BASES none; do [ "$(manifest "$id" timeline 2>/dev/null)" != "$FOLLOW" ] || break; done
    [ "$id" != none ] || die "the history file $history is missing or cannot be decrypted. An older --timeline does without it. Nothing was changed"
    log "$history cannot be read, so only the base backups of timeline $FOLLOW itself can be used"
fi
# Postgres takes the first number that has no history file for its new timeline, so no number may be left out
number=2
while [ "$number" -le "$NEWEST" ]; do
    name=$REPLAY/$(printf '%08X.history' "$number")
    [ -e "$name" ] || : >"$name"
    number=$((number + 1))
done
follow "$FOLLOW"
if [ -n "$target" ]; then
    look_at "$FOLLOW"
    [ -n "$HOLDS" ] || {
        advise
        die "timeline $FOLLOW does not hold the target time: an earlier restore left that time behind, and timeline $FOLLOW would give the database of that restore again. $ADVICE. Nothing was changed"
    }
fi

if [ -z "$backup_id" ]; then
    backup_id=$(choose_base "$target_epoch")
    [ -n "$backup_id" ] ||
        die "the target holds no complete base backup${target:+ that was finished by $target UTC} on the way to timeline $FOLLOW. Nothing was changed"
fi
on_line "$backup_id" || {
    other=", or --timeline $(manifest "$backup_id" timeline)"
    [ -z "$target" ] || other= # timeline $FOLLOW holds that time
    die "the base backup $backup_id is not on the way to timeline $FOLLOW: a later restore left its changes behind. Take another one$other. Nothing was changed"
}
[ -z "$HELD" ] || check_keys "$backup_id"
segment=$(manifest "$backup_id" start_wal_segment) timeline=$(manifest "$backup_id" timeline)

base=$TARGET/base/$backup_id
FIRST=$(segment_number "$segment") BOUND='' IN_BASE=''
log "restoring $backup_id, timeline $FOLLOW"
if [ -n "$wipe" ] && [ -n "$(ls -A "$PGDATA")" ]; then
    log "--wipe: postgres must be stopped. When the backup has been read, the present data directory is deleted"
    decrypt "$base/base.tar.gz.gpg" >/dev/null && decrypt "$base/pg_wal.tar.gz.gpg" >/dev/null ||
        die "the base backup $backup_id cannot be decrypted (another key, or a damaged file); nothing was changed"
fi
find_last
collect_wal
# A later base backup that the replay reaches may be from after a rotation: then the rows that follow need its keys. Its
# backup key does not count, because all of that WAL has just been read. The rotation was before that base backup, but nobody
# recorded when, so a replay that ends before it only says so.
later=
for id in $BASES; do
    if [ -n "$later" ] && [ -n "$HELD" ] && on_line "$id"; then
        names=$(missing_keys "$id" | grep -vx BACKUP_ENCRYPTION_KEY | one_line)
        if [ -n "$names" ] && [ "$(segment_number "$(manifest "$id" start_wal_segment)")" -gt "$REACHED" ]; then
            log "the later base backup $id has other keys: $names. If they were replaced before the end of this restore, its last changes need them"
            break
        elif [ -n "$names" ]; then
            refuse_keys "key material does not match backup manifest: $names. The changes from $id on need these keys; restore with them, or give a --target-time before that"
        fi
    fi
    [ "$id" != "$backup_id" ] || later=1
done
signing=$(ids_of "$TARGET/base/$backup_id/manifest.json" | while read -r name id; do
    case $name in AUTH_PRIVATE_KEY_PEM | SERVICE_TOKEN_PRIVATE_KEY_PEM.*) held "$name $id" || echo "$name" ;; esac
done | one_line)
[ -z "$signing" ] || [ -z "$HELD" ] || log "other signing keys than at the time of the backup: $signing. No stored data needs the old ones"
deleted=$(ids_of "$TARGET/base/$backup_id/manifest.json" | while read -r name id; do
    case $name in FERNET_TOKEN_KEY | FERNET_FIELD_KEY | USER_SERVICE_FIELD_ENCRYPTION_KEY) echo "$name" ;; esac
done | one_line)
[ -z "$deleted" ] || log "the backup names keys that this release no longer has: $deleted. No stored data needs them"
if [ -n "$wipe" ] && [ -n "$(ls -A "$PGDATA")" ]; then
    keep_local || die "cannot copy the last WAL of the present database to the volume pg_wal_restore (is its disk full?); nothing was changed"
fi
chown -R postgres:postgres "$REPLAY" || die "cannot prepare the WAL"

# --- restore ----------------------------------------------------------------------------------------------------

[ -z "$wipe" ] || find "${PGDATA:?}" -mindepth 1 -delete || die "cannot empty the data directory"
: >"$PGDATA/recovery.signal" && # first: from here on Postgres does not start on this directory by itself
    unpack "$base/base.tar.gz.gpg" "$PGDATA" && mkdir -p "$PGDATA/pg_wal" && unpack "$base/pg_wal.tar.gz.gpg" "$PGDATA/pg_wal" &&
    chown -R postgres:postgres "$PGDATA" && chmod 0700 "$PGDATA" ||
    die "the base backup $backup_id cannot be unpacked. The data directory is incomplete; run this again with --wipe"

echo 'local all postgres trust' >"$RUN_DIR/log/hba" && chown postgres:postgres "$RUN_DIR/log/hba"
goal=$FOLLOW
[ "$FOLLOW" != "$timeline" ] || goal=current # needs no history file
[ "$FOLLOW" != "$NEWEST" ] || goal=latest
options="-c listen_addresses='' -c unix_socket_directories=$RUN_DIR/socket -c hba_file=$RUN_DIR/log/hba"
# hot_standby=off: with it, a recovery stops for good when the old server ran with a higher max_connections
options="$options -c archive_mode=off -c hot_standby=off -c recovery_target_timeline=$goal -c recovery_target_action=promote"
options="$options -c \"restore_command=cp $REPLAY/%f %p\""
# without a change after the target time the replay just ends; Postgres would call a target that it never met an error
[ "$STOP" != target ] || options="$options -c recovery_target_time='$target+00'"

STARTED=1
su-exec postgres pg_ctl -D "$PGDATA" -l "$RUN_DIR/log/server" -w -t "$RECOVERY_TIMEOUT" -o "$options" start >&2 || recovery_failed
recovered="to_char(pg_last_xact_replay_timestamp() AT TIME ZONE 'UTC', 'YYYY-MM-DD\"T\"HH24:MI:SS\"Z\"')"
deadline=$(($(date +%s) + RECOVERY_TIMEOUT))
while :; do
    state=$(su-exec postgres psql -X -A -t -w -h "$RUN_DIR/socket" -U postgres -d postgres \
        -c "SELECT pg_is_in_recovery(), $recovered" 2>/dev/null)
    case $state in f\|*) break ;; esac
    su-exec postgres pg_ctl -D "$PGDATA" status >/dev/null 2>&1 || recovery_failed
    [ "$(date +%s)" -lt "$deadline" ] || recovery_failed
    sleep 1
done
su-exec postgres pg_ctl -D "$PGDATA" -m fast -w -t "$RECOVERY_TIMEOUT" stop >&2 || recovery_failed
STARTED=
[ ! -e "$PGDATA/recovery.signal" ] || recovery_failed
drop_kept

recovered=${state#f|}
# no transaction after the base backup: it holds everything up to its own start, at least
[ -n "$recovered" ] || recovered=$(manifest "$backup_id" started_at)
echo "restore_seconds=$(($(date +%s) - began)) backup_id=$backup_id recovered_to=$recovered"
