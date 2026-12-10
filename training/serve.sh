#!/usr/bin/env bash
# Start both vLLM servers on one L40S: U (untrusted, :8000) and T (trusted monitor,
# :8001).  Logs go to logs/, and the script returns only after /v1/models answers on
# both ports.
#
# Memory: the two --gpu-memory-utilization values are fractions of the whole card and
# must sum to less than 1.0, because each server owns its share permanently.  The
# defaults (0.55 + 0.40 = 0.95) leave room for two CUDA contexts and the torch
# allocator's fragmentation on a 48 GB L40S.
#
#   U 19.5 GB of 4-bit weights -> ~6 GB of KV cache  (64 KiB/token, ~5 concurrent 16k
#                                   sequences)
#   T 15.1 GB of FP8 weights   -> ~2.5 GB of KV cache for the monitor's short replies
#
# If you serve a text-only FP8 build of T (~12.9 GB), T_GPU_MEM=0.35 is enough.
#
# Stop the servers with: docker stop tara-vllm-u tara-vllm-t
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
log_dir="$here/logs"

U_PORT=${U_PORT:-8000}
T_PORT=${T_PORT:-8001}
U_MODEL=${U_MODEL:-RedHatAI/Qwen3.8-27B-INT4}
T_MODEL=${T_MODEL:-RedHatAI/gemma-4-12B-it-FP8-Dynamic}
U_GPU_MEM=${U_GPU_MEM:-0.55}
T_GPU_MEM=${T_GPU_MEM:-0.40}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
# Extra vLLM flags, e.g. T_EXTRA="--quantization bitsandbytes --load-format bitsandbytes"
# to serve the 8-bit build of T from the bf16 checkpoint.
U_EXTRA=${U_EXTRA:-}
T_EXTRA=${T_EXTRA:-}
VLLM_IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:v0.34.0}
HF_CACHE=${HF_CACHE:-$HOME/.cache/huggingface}
WAIT_TIMEOUT=${WAIT_TIMEOUT:-1800}
U_NAME=tara-vllm-u
T_NAME=tara-vllm-t

for tool in docker curl ps; do
    command -v "$tool" >/dev/null 2>&1 || { echo "serve.sh: $tool is not installed" >&2; exit 1; }
done

# A listening socket is the real condition: a container started outside this script
# would not share the name but would still own the card's memory.
port_busy() {
    (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null
}

refuse() {
    echo "serve.sh: port $1 is already in use, refusing to start $2" >&2
    echo "serve.sh: if it is a server from an earlier run: docker stop $U_NAME $T_NAME" >&2
    exit 2
}

if port_busy "$U_PORT"; then refuse "$U_PORT" "U"; fi
if port_busy "$T_PORT"; then refuse "$T_PORT" "T"; fi

for name in "$U_NAME" "$T_NAME"; do
    if docker ps -a --format '{{.Names}}' | grep -qx "$name"; then
        echo "serve.sh: container $name already exists; remove it with" >&2
        echo "serve.sh:   docker rm -f $name" >&2
        exit 2
    fi
done

mkdir -p "$log_dir"

# Container-level flags go before the image; everything after the image is passed to
# `vllm serve`, which is why the two groups are kept apart.
docker_flags=(
    --gpus all
    --ipc=host
    -v "$HF_CACHE:/root/.cache/huggingface"
    -e "HF_TOKEN=${HF_TOKEN:-}"
)
vllm_flags=(
    --max-model-len "$MAX_MODEL_LEN"
    --max-num-seqs "$MAX_NUM_SEQS"
)

u_extra=()
if [[ -n "$U_EXTRA" ]]; then read -r -a u_extra <<< "$U_EXTRA"; fi
t_extra=()
if [[ -n "$T_EXTRA" ]]; then read -r -a t_extra <<< "$T_EXTRA"; fi

echo "serve.sh: starting U ($U_MODEL) on :$U_PORT"
docker run --rm --name "$U_NAME" "${docker_flags[@]}" -p "$U_PORT:8000" \
    "$VLLM_IMAGE" "$U_MODEL" \
    --served-model-name u --gpu-memory-utilization "$U_GPU_MEM" \
    "${vllm_flags[@]}" "${u_extra[@]}" --host 0.0.0.0 --port 8000 \
    --reasoning-parser qwen3 \
    >"$log_dir/vllm-u.log" 2>&1 &
u_pid=$!

echo "serve.sh: starting T ($T_MODEL) on :$T_PORT"
docker run --rm --name "$T_NAME" "${docker_flags[@]}" -p "$T_PORT:8000" \
    "$VLLM_IMAGE" "$T_MODEL" \
    --served-model-name t --gpu-memory-utilization "$T_GPU_MEM" \
    "${vllm_flags[@]}" "${t_extra[@]}" --host 0.0.0.0 --port 8000 \
    >"$log_dir/vllm-t.log" 2>&1 &
t_pid=$!

# A first start downloads the weights, so the deadline is generous.  The client
# process exits if the container dies, which turns a crash into a fast failure instead
# of a timeout.
wait_for() {
    local port=$1 pid=$2 label=$3 log=$4 deadline=$((SECONDS + WAIT_TIMEOUT))
    while (( SECONDS < deadline )); do
        # A dead `docker run` client leaves a zombie until it is waited on, and
        # kill -0 succeeds on zombies, so the state check is what catches a crash.
        if ! kill -0 "$pid" 2>/dev/null \
           || [[ "$(ps -o stat= -p "$pid" 2>/dev/null)" == Z* ]]; then
            local status=0
            wait "$pid" 2>/dev/null || status=$?
            echo "serve.sh: $label exited (status $status) before answering on :$port;" >&2
            echo "serve.sh: tail of $log:" >&2
            tail -n 40 "$log" >&2 || true
            return 1
        fi
        if curl -fsS "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
            echo "serve.sh: $label ready on :$port"
            return 0
        fi
        sleep 5
    done
    echo "serve.sh: $label did not answer on :$port within ${WAIT_TIMEOUT}s; tail of $log:" >&2
    tail -n 40 "$log" >&2 || true
    return 1
}

if ! wait_for "$U_PORT" "$u_pid" U "$log_dir/vllm-u.log" \
   || ! wait_for "$T_PORT" "$t_pid" T "$log_dir/vllm-t.log"; then
    docker stop "$U_NAME" "$T_NAME" >/dev/null 2>&1 || true
    exit 1
fi

cat <<EOF
serve.sh: both servers are up.
  U  pid $u_pid  model "u"  http://127.0.0.1:$U_PORT/v1
  T  pid $t_pid  model "t"  http://127.0.0.1:$T_PORT/v1

Smoke test:
  curl -s http://127.0.0.1:$U_PORT/v1/chat/completions \\
       -H 'Content-Type: application/json' \\
       -d '{"model": "u", "messages": [{"role": "user", "content": "Reply with the word ready."}], "max_tokens": 32}'

Stop:
  docker stop $U_NAME $T_NAME
EOF
