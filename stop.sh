#!/usr/bin/env bash
# stop.sh: stop and remove the Ling container on THIS node. Weights, image and compile cache stay on disk.
# Run it on all four nodes before a relaunch: a fresh rank that meets a dying one hangs at rendezvous.
NAME="${NAME:-vllm_ling32flash}"
docker stop -t 30 "$NAME" >/dev/null 2>&1 || true
docker rm -f "$NAME" >/dev/null 2>&1 || true
echo "stopped $NAME"
