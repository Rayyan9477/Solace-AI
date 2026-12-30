#!/bin/sh
# Restarts the containers of its own compose project that have the label <AUTOHEAL_CONTAINER_LABEL>=true and that Docker
# calls unhealthy (MVP-119, WS-04.13; docker-compose.observability.yml, service autoheal, which sets every variable).
#
# In place of the loop of the image willfarrell/autoheal:1.2.0 (sh, curl and jq come from there). That one restarts on a
# list that can be minutes old, waits for each restart before the next one, and starts again what somebody stops:
#   - Docker is asked again right before each restart, so a container that has recovered or was stopped is left alone.
#   - A container that somebody is stopping still counts as running and unhealthy until its grace is over. Only the events
#     tell: the signal of the stop is one. Docker keeps just the last 256 events of the whole host, which can be seconds on
#     a busy one. So `follow` gets each signal at the moment it is sent, and `signals` remembers it for longer than a stop
#     takes. Each round also asks for the last ones, for the time in which nobody followed (the proxy was restarted).
#   - The restarts run side by side. `heal` writes its own ones down too, so none is asked for twice. One that fails is
#     crossed out and asked for again in the next round, unless Docker had already sent the signal of the stop.
#   - Docker does not take back a restart that has begun. So when this script is stopped it ends only after the last one,
#     and at once when none is running: after `docker compose stop autoheal` nothing comes back.
# It fails closed: without an answer from Docker it restarts nothing, says so in the log and asks again.
# tests/bootstrap/test_mvp_119_autoheal.py
set -u
set -o pipefail

# how long a signal counts as "is being stopped": the grace of the container, then the kill, and some time for Docker.
# So long a signal is kept: for the container with the longest grace.
STOPPED_BY=30
HOLD=$((AUTOHEAL_LONGEST_STOP_TIMEOUT + STOPPED_BY))
OURS="\"label\":[\"${AUTOHEAL_CONTAINER_LABEL}=true\",\"com.docker.compose.project=${AUTOHEAL_PROJECT}\"]"
signals=""      # lines "<time> <container id>"
FOLLOWED=/run/autoheal/signals      # the same lines, from `follow`, which is a process of its own
ASKED=/run/autoheal/asked           # a file for each container that we restart, with the time; gone when the restart failed
ASKED_HOLD=$((CURL_TIMEOUT + 10))   # longer than a restart can run, so there is never a second one beside it
restarts=""     # the process ids of our restarts
stopping=""
nap=""
follower=""

say() { echo "$(date '+%d-%m-%Y %H:%M:%S') $*"; }

# ask <path> [curl options]: a GET
ask() {
  path="$1"; shift
  curl -fsS -N -G --max-time 10 --unix-socket "$DOCKER_SOCK" "$@" "http://localhost$path"
}

unhealthy() {
  ask /containers/json --data-urlencode "filters={\"health\":[\"unhealthy\"],$OURS}" | jq -r '.[] | "\(.Id) \(.Names[0])"'
}

# The signals that end a process (INT, QUIT, KILL, TERM), sent by `docker stop`, `kill` or `restart`. Not HUP or STOP.
# events [curl options]: those since HOLD, and then each new one as it comes, until `until` or --max-time
events() {
  ask /events --data-urlencode "since=$(($(date +%s) - HOLD))" "$@" \
      --data-urlencode "filters={\"type\":[\"container\"],\"event\":[\"kill\"],$OURS}" |
    jq --unbuffered -r 'select(.Actor.Attributes.signal | IN("2", "3", "9", "15")) | "\(.time) \(.Actor.ID)"'
}

recent_signals() { events --data-urlencode "until=$(jq -n now)"; }

# It starts again every 10 minutes, so that the file stays small. The main loop reports a Docker that does not answer.
follow() {
  while :; do
    recent <"$FOLLOWED" >"$FOLLOWED.new" && mv "$FOLLOWED.new" "$FOLLOWED"
    events --max-time 600 >>"$FOLLOWED" 2>/dev/null
    find "$ASKED" -type f -mmin "+$((ASKED_HOLD / 60 + 1))" -exec rm -f {} +
    sleep 1
  done
}

recent() { awk -v from="$(($(date +%s) - HOLD))" '$1 >= from'; }

# remember <lines>: adds them and what `follow` has seen to `signals`, and drops the old ones
remember() {
  lines=$(printf '%s\n%s\n' "$signals" "$1" | cat - "$FOLLOWED" | recent | sort -u) && signals="$lines"
}

heal() {
  id="$1"; who="Container $2 ($(echo "$id" | cut -c 1-12))"
  # before the look at its state: a restart that ends in between has changed the state already
  if asked=$(cat "$ASKED/$id" 2>/dev/null) && [ $(($(date +%s) - ${asked:-0})) -lt "$ASKED_HOLD" ]; then
    say "$who: we asked for its restart already - leaving it alone"; return
  fi
  fresh=$(recent_signals) && found=$(ask "/containers/$id/json" | jq -r '"\(.Config.StopTimeout // "") \(.State.Status) and \(.State.Health.Status)"') &&
    remember "$fresh" || { say "$who: Docker did not answer - leaving it alone"; return; }
  # its stop_grace_period, which the timeout of the restart would replace: a longer one holds up a service that hangs
  grace="${found%% *}"; grace="${grace:-$AUTOHEAL_DEFAULT_STOP_TIMEOUT}"; state="${found#* }"
  if printf '%s\n' "$signals" | awk -v id="$id" -v from="$(($(date +%s) - grace - STOPPED_BY))" '$2 == id && $1 >= from { f = 1 } END { exit !f }'; then
    say "$who is being stopped or restarted already - leaving it alone"; return
  fi
  [ "$state" = "running and unhealthy" ] || { say "$who is $state now - leaving it alone"; return; }
  [ -z "$stopping" ] || return
  say "$who found to be unhealthy - Restarting container now with ${grace}s timeout"
  date +%s >"$ASKED/$id" || { say "$who: cannot write to $ASKED - leaving it alone"; return; }
  curl -fsS -X POST --max-time "$CURL_TIMEOUT" --unix-socket "$DOCKER_SOCK" \
      "http://localhost/containers/$id/restart?t=$grace" || { say "$who: the restart failed"; rm -f "$ASKED/$id"; } &
  restarts="$restarts $!"
}

# sh runs a trap only after the command that it waits for, so the nap is a job of its own
trap 'stopping=1; [ -z "$nap" ] || kill "$nap" 2>/dev/null' TERM INT

begin=$(($(date +%s) + AUTOHEAL_START_PERIOD))
: >"$FOLLOWED" && mkdir -p "$ASKED" || exit 1
while [ -z "$stopping" ]; do
  [ -n "$follower" ] && kill -0 "$follower" 2>/dev/null || { follow & follower=$!; }
  if new=$(recent_signals) && list=$(unhealthy); then
    remember "$new"
    if [ "$(date +%s)" -ge "$begin" ]; then
      # not a pipe: the restarts must be jobs of this shell, or it could not wait for them
      while read -r id name; do
        [ -z "$id" ] || heal "$id" "$name"
      done <<EOF
$list
EOF
    fi
  else
    say "Docker did not answer - restarting nothing"
  fi
  [ -z "$stopping" ] || break
  sleep "$AUTOHEAL_INTERVAL" & nap=$!
  wait "$nap"
done

trap '' TERM INT        # a second signal would end a `wait` before the restart is over
say "Stopping, after the restarts that have begun"
kill "$follower" 2>/dev/null
# Not a bare `wait`: the curl and jq of `follow` outlive it, become children of this shell (process 1), and run for minutes.
for job in $restarts; do wait "$job"; done
exit 0
