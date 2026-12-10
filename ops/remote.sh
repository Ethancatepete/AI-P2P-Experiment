#!/usr/bin/env bash
# One command to hand the experiment to the pod, then close every session.
#
#   ops/remote.sh push      upload code (training/, control_coevolution/, ops/)
#   ops/remote.sh start     push, then launch the runner detached on the pod
#   ops/remote.sh status    markers, DONE, tail of the run log
#   ops/remote.sh logs PH   tail one phase log, e.g. `logs corpus`
#   ops/remote.sh stop      kill the runner and any vLLM server
#
# The file channel is token-authenticated on port 8002; SSH is used only for
# short commands because the RunPod proxy needs a PTY.
set -euo pipefail

POD=${POD:?set POD to your instance id}
POD_USER=${POD_USER:?set POD_USER to the ssh user, usually <pod id>-<account id>}
TOKEN_FILE=${TOKEN_FILE:-$HOME/.config/tara/pod.token}
BASE=${BASE:-https://$POD-8002.proxy.runpod.net}
REPO=${REPO:-/workspace/coevo}
TARBALL=/tmp/tara-ops.tar.gz
SRC=$(cd "$(dirname "$0")/.." && pwd)

auth() { printf 'X-Token: %s' "$(cat "$TOKEN_FILE")"; }

# The RunPod proxy needs a PTY, and a PTY echoes and line-wraps multi-command
# strings badly ("2>>/dev/null"). Shipping base64 keeps the wire payload
# alphanumeric, so the command arrives byte-exact.
sh_pod() {
    local b64
    b64=$(printf '%s' "$*" | base64 -w0)
    printf 'echo %s | base64 -d | bash\nexit\n' "$b64" | ssh -tt \
        -i "$HOME/.ssh/RunPod" -o StrictHostKeyChecking=no \
        -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
        "$POD_USER@ssh.runpod.io" 2>&1 | tr -d '\r' \
        | sed -e 's/\x1b\[[0-9;?]*[a-zA-Z]//g' \
              -e '/base64 -d/d' -e '/^echo ZW/d' -e '/vllm-workspace#/d' \
              -e '/^exit *$/d' -e '/RUNPOD/d' -e '/Enjoy your Pod/d' -e '/groups: cannot/d'
}

push_code() {
    tar czf "$TARBALL" -C "$SRC" \
        --exclude='__pycache__' --exclude='*.pyc' --exclude='.pytest_cache' \
        training control_coevolution ops
    curl -fsS -X PUT -H "$(auth)" --data-binary "@$TARBALL" "$BASE/code.tar.gz" >/dev/null
    local local_sha remote_sha
    local_sha=$(sha256sum "$TARBALL" | cut -d' ' -f1)
    remote_sha=$(sh_pod "sha256sum /workspace/code.tar.gz" | grep -oE '[0-9a-f]{64}' | head -1 || true)
    if [ "$local_sha" != "$remote_sha" ]; then
        echo "upload mismatch: local $local_sha remote ${remote_sha:-none}" >&2
        return 1
    fi
    echo "pushed $local_sha"
}

case "${1:-}" in
    push)
        push_code
        ;;
    start)
        push_code
        # The volume rejects chown, so tar must not try: without --no-same-owner it
        # exits 2 on every file and a `&&` chain would silently skip the launch.
        out=$(sh_pod "cd $REPO && tar xzf /workspace/code.tar.gz --no-same-owner 2>&1 \
            | tail -n 3; echo __rc=\${PIPESTATUS[0]}")
        printf '%s\n' "$out"
        rc=$(printf '%s\n' "$out" | grep -o '__rc=[0-9]*' | tail -1 | cut -d= -f2)
        [ "${rc:-1}" = 0 ] || { echo "extract failed (rc=${rc:-?}) — not launching" >&2; exit 1; }
        sh_pod "mkdir -p /workspace/state /workspace/logs; \
            setsid nohup bash $REPO/ops/run_all.sh >> /workspace/logs/run.log 2>&1 < /dev/null & \
            sleep 5; pgrep -af run_all.sh | head -2 || echo RUNNER_NOT_VISIBLE"
        echo
        echo "Runner launched. Verify with:  ops/remote.sh status"
        ;;
    sh)
        shift; sh_pod "$*"
        ;;
    status)
        sh_pod "echo '--- markers ---'; ls /workspace/state 2>/dev/null; \
            echo '--- DONE ---'; cat /workspace/state/DONE 2>/dev/null; \
            echo '--- run.log ---'; tail -n 20 /workspace/logs/run.log 2>/dev/null; \
            echo '--- gpu ---'; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null"
        ;;
    logs)
        [ -n "${2:-}" ] || { echo "usage: $0 logs PHASE" >&2; exit 1; }
        sh_pod "tail -n 40 /workspace/logs/$2.log"
        ;;
    stop)
        sh_pod "pkill -f run_all.sh; pkill -f make_corpus.py; pkill -f 'vllm.entrypoints|vllm serve'; sleep 2; pgrep -af 'run_all|make_corpus|vllm' || echo stopped"
        ;;
    *)
        sed -n '2,12p' "$0"
        exit 1
        ;;
esac
