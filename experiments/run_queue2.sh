#!/bin/bash
# Worker of a job queue: run_queue.sh <jobfile> <name> [gpu device]
# Workers of the same jobfile pull its lines in order (counter <jobfile>.next under flock), so that
# any number of workers can share a queue. With a device, the token DEV of a job is replaced by it and
# training (and baseline selection) is placed on it.
JOBS=$1; NAME=$2; DEV=$3
cd "$(dirname "$0")/.."
source ../.venv/bin/activate
LOGD=../logs/rev; mkdir -p $LOGD
[ -f "$JOBS.next" ] || echo 1 > "$JOBS.next"
while true; do
  i=$(flock "$JOBS.lk" bash -c "n=\$(cat '$JOBS.next'); echo \$((n+1)) > '$JOBS.next'; echo \$n")
  line=$(sed -n "${i}p" "$JOBS")
  [ -z "$line" ] && break
  if [ -n "$DEV" ]; then
    line=${line//DEV/$DEV}
    case "$line" in
      *experiments/sweep.py*) line="$line --device $DEV" ;;
      *experiments/baselines.py*) line="$line --device $DEV --select_device $DEV" ;;
    esac
  fi
  echo "[$(date +%H:%M)] $NAME job $i: $line" >> $LOGD/queue_$NAME.log
  eval "$line" >> $LOGD/job_$(basename $JOBS .jobs)_$i.log 2>&1
  echo "[$(date +%H:%M)] $NAME job $i exit $?" >> $LOGD/queue_$NAME.log
done
