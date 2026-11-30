#!/bin/bash
# Run a command once SLURM jobs have left the queue, on the login node, independent of any
# laptop session:  nohup scripts/ada/after.sh 12345,12346 scripts/some_batch.sh > logs/x.log 2>&1 &
set -u
jobs="$1"; shift
# squeue fails with "Invalid job id" once SLURM has forgotten a finished job; any other failure
# (a busy controller) is retried rather than taken as "done". Each job is asked about on its own,
# so one forgotten job does not hide another that is still queued or running.
while true; do
  alive=0
  for j in ${jobs//,/ }; do
    if out=$(squeue -h -j "$j" -o %i 2>&1); then
      [ -n "$out" ] && alive=1
    else
      case "$out" in *"Invalid job id"*) ;; *) alive=1 ;; esac
    fi
  done
  [ "$alive" -eq 0 ] && break
  sleep 60
done
echo "[after] $(date +%F' '%H:%M) jobs $jobs done; running: $*"
exec "$@"
