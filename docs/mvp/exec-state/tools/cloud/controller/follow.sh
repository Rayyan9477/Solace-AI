#!/bin/bash
# follow.sh <dir>: keep the logs of every container of an e2e stack (synthetic data only) while a live run is going, with its exits.
D=$1; mkdir -p $D; docker events --filter event=die --filter event=oom --filter event=kill --format '{{.Time}} {{.Action}} {{.Actor.Attributes.name}} {{.Actor.Attributes.exitCode}}' > $D/events.txt & trap 'kill $(jobs -p) 2>/dev/null' EXIT
declare -A seen; while true; do for c in $(docker ps --format '{{.ID}}:{{.Names}}' | grep solace-e2e-); do i=${c%%:*}; [ -n "${seen[$i]}" ] || { seen[$i]=1; docker logs -t -f $i > $D/${c#*:}-$i.log 2>&1 & }; done; sleep 2; done
