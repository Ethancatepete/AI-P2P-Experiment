#!/usr/bin/env bash
# Drive the tara-pilot pod: an SSH wrapper (the RunPod proxy needs a PTY, so the
# command travels on stdin) and a token-authenticated file channel on port 8002.
#
#   pod.sh sh 'nvidia-smi'                  run a command on the pod
#   pod.sh push                             tar the repo and upload it to /workspace
#   pod.sh get REMOTE LOCAL                 download a file
#   pod.sh put LOCAL REMOTE                 upload a file
#   pod.sh ls REMOTE_DIR                    list a directory
#
# The token lives outside the repository, at $TOKEN_FILE.
set -euo pipefail

POD=${POD:?set POD to your instance id}
POD_USER=${POD_USER:?set POD_USER to the ssh user, usually <pod id>-<account id>}
TOKEN_FILE=${TOKEN_FILE:-$HOME/.config/tara/pod.token}
BASE=${BASE:-https://$POD-8002.proxy.runpod.net}
ROOT=${ROOT:-/workspace}

auth() { printf 'X-Token: %s' "$(cat "$TOKEN_FILE")"; }

case "${1:-}" in
    sh)
        shift
        if [ $# -gt 0 ]; then
            printf '%s\nexit\n' "$*"
        else
            printf 'cd %s\nexit\n' "$ROOT"
        fi | ssh -tt -i "$HOME/.ssh/RunPod" -o StrictHostKeyChecking=no \
                -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
                "$POD_USER@ssh.runpod.io"
        ;;
    push)
        tar czf /tmp/tara-code.tar.gz --exclude='__pycache__' --exclude='*.pyc' \
            --exclude='.git' --exclude='logs' training control_coevolution
        curl -fsS -X PUT -H "$(auth)" --data-binary @/tmp/tara-code.tar.gz \
            "$BASE/code.tar.gz"
        printf '\nlocal %s\n' "$(sha256sum /tmp/tara-code.tar.gz | cut -d' ' -f1)"
        ;;
    put)
        curl -fsS -X PUT -H "$(auth)" --data-binary "@$2" "$BASE/${3#/}"
        ;;
    get)
        mkdir -p "$(dirname "$3")"
        curl -fsS -H "$(auth)" "$BASE/${2#/}" -o "$3"
        printf '%s  %s\n' "$(sha256sum "$3" | cut -d' ' -f1)" "$3"
        ;;
    ls)
        curl -fsS -H "$(auth)" "$BASE/ls?path=${2#/}"
        ;;
    *)
        sed -n '2,12p' "$0"
        exit 1
        ;;
esac
