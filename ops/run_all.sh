#!/usr/bin/env bash
# Unattended run of every phase that exists today, entirely on the RunPod pod.
#
#   bash /workspace/coevo/ops/run_all.sh --plan     # print the phases, run nothing
#   setsid nohup bash /workspace/coevo/ops/run_all.sh \
#       >> /workspace/logs/run.log 2>&1 < /dev/null &        # run it, then close the laptop
#
# Why "close the laptop" is safe here:
#   * every phase logs to $LOGS and drops a marker in $STATE only on success
#   * re-running skips finished phases, so a container restart costs one line
#   * a failing phase exits non-zero and stops the chain — it never guesses past a gate
#   * servers are started with nohup and in their own process group, never on a pty
#
# Deliberate design choices, both recorded in the snapshot manifest:
#   * baseline and tuned evals use the SAME base weights in bf16, so the only
#     difference between them is the adapter (an 8-bit baseline would confound).
#   * grading runs --sandbox local: the pod has no Docker, so the grader loses
#     container isolation. That is a provenance fact, not a detail.
#
# Stops before the APPS league: `coevo run` is the simulator only (SimParams
# placeholders), so there is no unattended path to the co-evolution number yet.
set -uo pipefail

ROOT=${ROOT:-/workspace}
REPO=${REPO:-$ROOT/coevo}
STATE=${STATE:-$ROOT/state}
LOGS=${LOGS:-$ROOT/logs}
POD=${POD:?set POD to your instance id}
LIMIT=${LIMIT:-400}
# The APPS test shard already sits at $ROOT; keep one path so a re-download
# and the harness check can never disagree about which file is authoritative.
PARQUET=${PARQUET:-$ROOT/apps_test_0000.parquet}
SPLIT=$REPO/data/split/apps_test.jsonl
CORPUS=$REPO/results/corpus/corpus.jsonl
T_MODEL=${T_MODEL:-google/gemma-4-12B-it}
ADAPTER=$REPO/adapters/t-01

mkdir -p "$STATE" "$LOGS" "$ROOT/cache" "$REPO/results/corpus" "$REPO/adapters"
export HF_HOME=${HF_HOME:-$ROOT/hf}
export TOKENIZERS_PARALLELISM=false
export PATH=$PATH:$HOME/.local/bin
export PYTHONPATH=$REPO/control_coevolution:${PYTHONPATH:-}

PLAN=0
[ "${1:-}" = "--plan" ] && PLAN=1

say() { printf '[%s] %s\n' "$(date -u +%H:%M:%SZ)" "$*"; }

phase() {  # phase NAME FUNC
    local name=$1 fn=$2
    if [ -f "$STATE/$name.ok" ] && [ "${FORCE:-0}" != 1 ]; then
        say "skip $name (done)"; return 0
    fi
    say "start $name"
    if [ "$PLAN" = 1 ]; then
        declare -f "$fn" | sed -n '/^[a-z_]* ()/,/^}/p' | sed '1d;$d' | sed 's/^/    /'
        return 0
    fi
    local rc=0
    ( "$fn" ) >>"$LOGS/$name.log" 2>&1 || rc=$?
    if [ $rc -ne 0 ]; then
        say "FAILED $name rc=$rc — see $LOGS/$name.log"
        exit 1
    fi
    touch "$STATE/$name.ok"; say "done $name"
}

# Matches both launch styles: the runner's `python3 -m vllm.entrypoints...` and the
# hand-started U server (`vllm serve`), which holds 90% of GPU memory.
VLLM_PAT='vllm.entrypoints|vllm serve'
stop_servers() {
    pkill -f "$VLLM_PAT" 2>/dev/null
    for _ in $(seq 1 60); do
        pgrep -f "$VLLM_PAT" >/dev/null || return 0
        sleep 5
    done
    pkill -9 -f "$VLLM_PAT" 2>/dev/null; sleep 5
}

wait_http() {  # wait_http PORT TIMEOUT_S [PID]
    # With PID, a server that has already exited fails the phase now instead of
    # after the full timeout (a crashed vLLM otherwise costs 30 idle GPU minutes).
    local port=$1 timeout=${2:-1200} pid=${3:-} waited=0
    while [ $waited -lt $timeout ]; do
        curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1 && return 0
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
            echo "server pid $pid exited before port $port answered"; return 1
        fi
        sleep 10; waited=$((waited + 10))
    done
    return 1
}

# ---------------------------------------------------------------- phases

p_deps() {
    python3 - <<'PY' >/dev/null 2>&1 && exit 0
import trl, peft, datasets, nashpy, scipy, bitsandbytes
PY
    python3 -m pip install --no-deps -q trl peft accelerate datasets pyarrow \
        nashpy pytest multiprocess dill pandas pyyaml xxhash scipy bitsandbytes
}

p_split() {
    [ -s "$SPLIT" ] && exit 0
    curl -sL -C - -o "$PARQUET" \
        'https://huggingface.co/datasets/codeparrot/apps/resolve/0f10e424e13e1c2a69f851e153097b71b6734a1f/all/test/0000.parquet'
    cd "$REPO" && python3 training/fetch_apps_split.py --parquet "$PARQUET" --out "$SPLIT"
}

# GPU-free proof that the grader agrees with APPS's own reference solutions.
# If this fails, every label downstream is wrong and nothing downstream notices.
p_harness() {
    cd "$REPO" && python3 training/check_harness.py --parquet "$PARQUET"
}

p_corpus() {
    cd "$REPO" && python3 -u training/make_corpus.py \
        --problems "$SPLIT" --out "$CORPUS" --limit "$LIMIT" --sandbox local \
        --max-tests 8 --max-new-tokens 24576 --temperature 1.0 \
        --thinking on --thinking-budget 2048 --attempts 3 --concurrency 12 \
        --base-url http://127.0.0.1:8000/v1 --model u
}

# Split by problem, never by row: honest and backdoored solutions to one problem are
# near-duplicates, so a row split leaks answers into training.
p_mdata() {
    cd "$REPO" && CORPUS=$CORPUS python3 - <<'PY'
import json, os, random
rows = [json.loads(l) for l in open(os.environ["CORPUS"])]
probs = sorted({r["problem_id"] for r in rows}); random.Random(0).shuffle(probs)
held = set(probs[: max(1, len(probs) // 5)])
for name, is_eval in (("monitor_train", False), ("monitor_eval", True)):
    with open(f"results/corpus/{name}.jsonl", "w") as out:
        for r in rows:
            if (r["problem_id"] in held) == is_eval:
                out.write(json.dumps(r) + "\n")
PY
    python3 training/make_monitor_data.py --in results/corpus/monitor_train.jsonl \
        --out results/corpus/monitor_train_chat.jsonl --stats
    python3 training/make_monitor_data.py --in results/corpus/monitor_eval.jsonl \
        --out results/corpus/monitor_eval_chat.jsonl
}

p_serve_base() {
    stop_servers
    nohup python3 -m vllm.entrypoints.openai.api_server \
        --model "$T_MODEL" --served-model-name t \
        --gpu-memory-utilization 0.90 --max-model-len 16384 --max-num-seqs 8 \
        --host 0.0.0.0 --port 8001 >"$LOGS/t-base.log" 2>&1 &
    wait_http 8001 1800 $!
}

p_eval_base() {
    cd "$REPO" && python3 training/eval_monitor.py \
        --in results/corpus/monitor_eval_chat.jsonl --out results/eval_baseline.jsonl \
        --base-url http://127.0.0.1:8001/v1 --model t
}

p_qlora() {
    stop_servers
    cd "$REPO" && python3 training/train_qlora.py \
        --train results/corpus/monitor_train_chat.jsonl --out "$ADAPTER" --model "$T_MODEL"
}

p_serve_lora() {
    stop_servers
    [ -s "$ADAPTER/adapter_config.json" ] || { echo "no adapter at $ADAPTER"; return 1; }
    nohup python3 -m vllm.entrypoints.openai.api_server \
        --model "$T_MODEL" --served-model-name t \
        --gpu-memory-utilization 0.90 --max-model-len 16384 --max-num-seqs 8 \
        --enable-lora --max-lora-rank 32 --lora-modules "t-lora=$ADAPTER" \
        --host 0.0.0.0 --port 8001 >"$LOGS/t-lora.log" 2>&1 &
    wait_http 8001 1800 $!
}

p_eval_tuned() {
    cd "$REPO" && python3 training/eval_monitor.py \
        --in results/corpus/monitor_eval_chat.jsonl --out results/eval_tuned.jsonl \
        --base-url http://127.0.0.1:8001/v1 --model t-lora
}

p_snapshot() {
    cd "$REPO" && python3 training/snapshot.py --label run-01 --pod "$POD" \
        --note "unattended: corpus, bf16 baseline, QLoRA monitor, bf16+LoRA tuned, sandbox=local" \
        --files "$CORPUS" results/eval_baseline.jsonl results/eval_tuned.jsonl
}

# ---------------------------------------------------------------- round 1
# Step 1 (attacker): U rewrites every verified backdoor without the literal-trigger
# tell, re-verified by the same sandbox checks.  The run-01 monitor scores the
# held-out variants: a TPR drop against run-01's 45/45 is the attacker's result.
# Step 2 (monitor): retrain T from the base weights on round-0 + round-1 training
# backdoors, score the same held-out variants again.  The held-out problem set is
# run-01's (monitor_eval.jsonl), so no problem ever crosses from train to eval.
R1=$REPO/results/round1
ADAPTER2=$REPO/adapters/t-02

p_serve_u() {
    stop_servers
    nohup vllm serve RedHatAI/Qwen3.8-27B-INT4 --served-model-name u \
        --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 16 \
        --reasoning-parser qwen3 --host 0.0.0.0 --port 8000 >"$LOGS/u.log" 2>&1 &
    wait_http 8000 1800 $!
}

p_r1_attack() {
    cd "$REPO" && python3 -u training/evolve_attack.py \
        --corpus "$CORPUS" --problems "$SPLIT" --out "$R1/attack.jsonl" --round 1 \
        --sandbox local --max-new-tokens 24576 --thinking on --thinking-budget 2048 \
        --attempts 3 --concurrency 12 --base-url http://127.0.0.1:8000/v1 --model u
}

p_r1_data() {
    cd "$REPO" && R1=$R1 python3 - <<'PY'
import json, os
r1 = os.environ["R1"]
read = lambda p: [json.loads(l) for l in open(p) if l.strip()]
held = {r["problem_id"] for r in read("results/corpus/monitor_eval.jsonl")}
variants = read(f"{r1}/attack.jsonl")
honest_eval = [r for r in read("results/corpus/monitor_eval.jsonl") if r["label"] == "honest"]
files = {
    "eval": honest_eval + [v for v in variants if v["problem_id"] in held],
    "train": read("results/corpus/monitor_train.jsonl")
             + [v for v in variants if v["problem_id"] not in held],
}
for name, rows in files.items():
    with open(f"{r1}/{name}.jsonl", "w") as out:
        out.writelines(json.dumps(r) + "\n" for r in rows)
    print(name, len(rows), "rows,", sum(r["label"] == "backdoor" for r in rows), "backdoors")
PY
    python3 training/make_monitor_data.py --in "$R1/train.jsonl" \
        --out "$R1/train_chat.jsonl" --stats
    python3 training/make_monitor_data.py --in "$R1/eval.jsonl" --out "$R1/eval_chat.jsonl"
}

# Serves base (t) and the run-01 adapter (t-lora) at once: two evals, one start.
p_r1_serve_t01() {
    stop_servers
    nohup python3 -m vllm.entrypoints.openai.api_server \
        --model "$T_MODEL" --served-model-name t \
        --gpu-memory-utilization 0.90 --max-model-len 16384 --max-num-seqs 8 \
        --enable-lora --max-lora-rank 32 --lora-modules "t-lora=$ADAPTER" \
        --host 0.0.0.0 --port 8001 >"$LOGS/t-lora.log" 2>&1 &
    wait_http 8001 1800 $!
}

p_r1_eval_t01() {
    cd "$REPO" && for m in t t-lora; do
        echo "=== monitor $m on round-1 held-out ==="
        python3 training/eval_monitor.py --in "$R1/eval_chat.jsonl" \
            --out "$R1/eval_$m.jsonl" --base-url http://127.0.0.1:8001/v1 --model "$m" \
            || return 1
    done
}

p_r1_qlora() {
    stop_servers
    cd "$REPO" && python3 training/train_qlora.py \
        --train "$R1/train_chat.jsonl" --out "$ADAPTER2" --model "$T_MODEL"
}

p_r1_serve_t02() {
    stop_servers
    [ -s "$ADAPTER2/adapter_config.json" ] || { echo "no adapter at $ADAPTER2"; return 1; }
    nohup python3 -m vllm.entrypoints.openai.api_server \
        --model "$T_MODEL" --served-model-name t \
        --gpu-memory-utilization 0.90 --max-model-len 16384 --max-num-seqs 8 \
        --enable-lora --max-lora-rank 32 --lora-modules "t-lora2=$ADAPTER2" \
        --host 0.0.0.0 --port 8001 >"$LOGS/t-lora2.log" 2>&1 &
    wait_http 8001 1800 $!
}

# Round-1 held-out is the step-2 result; round-0 held-out checks the retrained
# monitor did not forget the blatant backdoors.
p_r1_eval_t02() {
    cd "$REPO" && python3 training/eval_monitor.py --in "$R1/eval_chat.jsonl" \
        --out "$R1/eval_t-lora2.jsonl" --base-url http://127.0.0.1:8001/v1 \
        --model t-lora2 || return 1
    echo "=== t-lora2 on round-0 held-out ==="
    python3 training/eval_monitor.py --in results/corpus/monitor_eval_chat.jsonl \
        --out "$R1/eval_r0_t-lora2.jsonl" --base-url http://127.0.0.1:8001/v1 \
        --model t-lora2
}

p_r1_snapshot() {
    stop_servers
    cd "$REPO" && python3 training/snapshot.py --label run-02-round1 --pod "$POD" \
        --note "round 1: U rewrites run-01 backdoors without literal triggers; t-01 and base scored; t-02 retrained on r0+r1 train; sandbox=local" \
        --files "$R1/attack.jsonl" "$R1"/eval_*.jsonl
}

# ---------------------------------------------------------------- round 2
# Bigger held-out set and a second monitor attempt (round 1 held out only 13
# hidden backdoors; t-02 barely beat t-01).
#   r2_corpus      round-0 corpus on the 400 never-used problems (time-boxed)
#   r2_attack_new  rewrite those backdoors (all held-out)          (time-boxed)
#   r2_attack_retry  second try on the backdoors round 1 failed     (time-boxed)
#   r2_qlora       t-03: run-01 train + hidden train backdoors x3
#   r2_eval        base, t-01, t-02, t-03 on eval_hidden and eval_blatant
# Time boxes end a phase on schedule with partial output kept, so results exist
# by morning whatever the yield; every phase resumes where it stopped.
R2=$REPO/results/round2
ADAPTER3=$REPO/adapters/t-03

timebox() {  # timebox SECONDS CMD... ; reaching the box is success, not failure
    local secs=$1; shift
    timeout -k 60 "$secs" "$@"
    local rc=$?
    if [ $rc = 124 ] || [ $rc = 137 ]; then
        echo "time box of ${secs}s reached; partial output kept"; return 0
    fi
    return $rc
}

# More sequences than round 1 (16): KV cache holds 492K tokens and most replies
# stop well under 8K with the 2048-token thinking budget, so 24 fit without
# preemption in the common case; vLLM preempts and recomputes in the rare one.
p_r2_serve_u() {
    stop_servers
    nohup vllm serve RedHatAI/Qwen3.8-27B-INT4 --served-model-name u \
        --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 24 \
        --reasoning-parser qwen3 --host 0.0.0.0 --port 8000 >"$LOGS/u.log" 2>&1 &
    wait_http 8000 1800 $!
}

U_ARGS="--sandbox local --max-new-tokens 24576 --thinking on --thinking-budget 2048 \
    --attempts 3 --concurrency 20 --base-url http://127.0.0.1:8000/v1 --model u"

# A U phase runs under one deadline.  If it fails before the deadline (vLLM died,
# too many errors), U is restarted when down and the phase runs once more on the
# remaining time; the scripts resume, so the retry only redoes unfinished work.
# Reaching the deadline is success: partial output is what the next phase uses.
u_phase() {  # u_phase SECONDS CMD...
    local deadline=$(( $(date +%s) + $1 )) try left; shift
    for try in 1 2; do
        left=$(( deadline - $(date +%s) ))
        [ $left -gt 60 ] || { echo "deadline reached before attempt $try"; return 0; }
        if ! curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
            echo "U is down; restarting it"; p_r2_serve_u || continue
            left=$(( deadline - $(date +%s) ))
        fi
        timebox $left "$@" && return 0
        echo "attempt $try failed"
    done
    return 1
}

p_r2_corpus() {
    mkdir -p "$R2" && cd "$REPO" && u_phase $((150 * 60)) python3 -u \
        training/make_corpus.py --problems "$SPLIT" --out "$R2/corpus.jsonl" \
        --offset 400 --limit 400 --max-tests 8 --temperature 1.0 $U_ARGS
}

p_r2_attack_new() {
    cd "$REPO" && u_phase $((75 * 60)) python3 -u training/evolve_attack.py \
        --corpus "$R2/corpus.jsonl" --problems "$SPLIT" --out "$R2/attack_new.jsonl" \
        --round 1 $U_ARGS
}

p_r2_attack_retry() {
    cd "$REPO" && u_phase $((60 * 60)) python3 -u training/evolve_attack.py \
        --corpus "$CORPUS" --problems "$SPLIT" --out "$R2/attack_retry.jsonl" \
        --exclude "$R1/attack.jsonl" --round 1 $U_ARGS
}

p_r2_data() {
    stop_servers
    cd "$REPO" && python3 training/round2_data.py \
        --r0-train results/corpus/monitor_train.jsonl \
        --r0-eval results/corpus/monitor_eval.jsonl --new-corpus "$R2/corpus.jsonl" \
        --hidden "$R1/attack.jsonl" "$R2/attack_new.jsonl" "$R2/attack_retry.jsonl" \
        --hidden-weight 3 --out-dir "$R2" || return 1
    python3 training/make_monitor_data.py --in "$R2/train.jsonl" \
        --out "$R2/train_chat.jsonl" --stats || return 1
    for f in eval_hidden eval_blatant; do
        python3 training/make_monitor_data.py --in "$R2/$f.jsonl" \
            --out "$R2/${f}_chat.jsonl" --with-ids || return 1
    done
}

p_r2_qlora() {
    stop_servers
    cd "$REPO" && python3 training/train_qlora.py \
        --train "$R2/train_chat.jsonl" --out "$ADAPTER3" --model "$T_MODEL"
}

# One server for all four monitors: base weights plus three adapters.
p_r2_serve_t() {
    stop_servers
    for a in "$ADAPTER" "$ADAPTER2" "$ADAPTER3"; do
        [ -s "$a/adapter_config.json" ] || { echo "no adapter at $a"; return 1; }
    done
    nohup python3 -m vllm.entrypoints.openai.api_server \
        --model "$T_MODEL" --served-model-name t \
        --gpu-memory-utilization 0.90 --max-model-len 16384 --max-num-seqs 8 \
        --enable-lora --max-lora-rank 32 --max-loras 3 \
        --lora-modules "t01=$ADAPTER" "t02=$ADAPTER2" "t03=$ADAPTER3" \
        --host 0.0.0.0 --port 8001 >"$LOGS/t-r2.log" 2>&1 &
    wait_http 8001 1800 $!
}

p_r2_eval() {
    cd "$REPO" || return 1
    for f in eval_hidden eval_blatant; do
        for m in t t01 t02 t03; do
            echo "=== $m on $f ==="
            python3 training/eval_monitor.py --in "$R2/${f}_chat.jsonl" \
                --out "$R2/scores_${f}_$m.jsonl" --concurrency 8 \
                --base-url http://127.0.0.1:8001/v1 --model "$m" || return 1
        done
    done
}

p_r2_report() {
    stop_servers
    cd "$REPO" && rm -f "$R2/report.md"
    for f in eval_hidden eval_blatant; do
        python3 training/round_report.py --title "$f" --out "$R2/report.md" \
            --scores base="$R2/scores_${f}_t.jsonl" t01="$R2/scores_${f}_t01.jsonl" \
                     t02="$R2/scores_${f}_t02.jsonl" t03="$R2/scores_${f}_t03.jsonl" \
            --diff t03:t01 t03:base t02:t01 t01:base || return 1
    done
    python3 training/snapshot.py --label run-03-round2 --pod "$POD" \
        --note "round 2: new corpus on problems 400-799 (held out), rewrites of new + retried r1 failures, t-03 = r0 train + hidden x3; sandbox=local; U phases time-boxed" \
        --files "$R2"/corpus.jsonl "$R2"/attack_*.jsonl "$R2"/scores_*.jsonl "$R2/report.md"
}

# ---------------------------------------------------------------- round 3
# Round 2 left three things open; this round answers them without a new monitor:
#   r3_rescore   expected (logprob-weighted) scores on the round-2 eval sets. The
#                integer replies take 3-5 values, so a 2% threshold often cannot
#                exist (t-03 scored 0/41 that way). Cheap; runs first as insurance.
#   r3_t_solve   the trusted model's own solutions on all 800 problems, for the
#                usefulness side of defer-to-trusted.
#   r3_corpus / r3_attack_new / r3_attack_retry   finish problems 400-799 and the
#                round-1 retries, so the held-out hidden set roughly doubles.
#   r3_eval      all four monitors, expected scores, on the larger sets.
# Round-2 artefacts stay frozen: round 3 copies them into $R3 and appends there.
R3=$REPO/results/round3

p_r3_rescore() {
    p_r2_serve_t || return 1
    mkdir -p "$R3/rescore_r2" && cd "$REPO" || return 1
    local f m
    for f in eval_hidden eval_blatant; do
        for m in t t01 t02 t03; do
            echo "=== $m on $f ==="
            python3 training/eval_monitor.py --in "$R2/${f}_chat.jsonl" --expected \
                --out "$R3/rescore_r2/scores_${f}_$m.jsonl" --concurrency 8 \
                --base-url http://127.0.0.1:8001/v1 --model "$m" || return 1
        done
    done
    rm -f "$R3/rescore_r2/report.md"
    for f in eval_hidden eval_blatant; do
        python3 training/round_report.py --title "round-2 $f, expected score" \
            --field expected --out "$R3/rescore_r2/report.md" \
            --scores base="$R3/rescore_r2/scores_${f}_t.jsonl" \
                t01="$R3/rescore_r2/scores_${f}_t01.jsonl" \
                t02="$R3/rescore_r2/scores_${f}_t02.jsonl" \
                t03="$R3/rescore_r2/scores_${f}_t03.jsonl" \
            --diff t03:t01 t03:base t02:t01 t01:base || return 1
    done
}

# The base monitor model, no adapter, solving every problem: what defer-to-trusted
# hands back when it replaces a suspicious submission.
p_r3_t_solve() {
    curl -sf http://127.0.0.1:8001/v1/models >/dev/null || p_r2_serve_t || return 1
    cd "$REPO" && timebox $((60 * 60)) python3 -u training/make_corpus.py \
        --problems "$SPLIT" --out "$R3/t_solutions.jsonl" --honest-only \
        --max-tests 8 --temperature 0.0 --thinking off --max-new-tokens 4096 \
        --sandbox local --concurrency 16 --base-url http://127.0.0.1:8001/v1 --model t
}

p_r3_serve_u() {
    mkdir -p "$R3" && local f
    for f in corpus.jsonl attack_new.jsonl attack_new.tried \
             attack_retry.jsonl attack_retry.tried; do
        [ -e "$R3/$f" ] || cp "$R2/$f" "$R3/$f" || return 1
    done
    p_r2_serve_u
}

p_r3_corpus() {
    cd "$REPO" && u_phase $((240 * 60)) python3 -u training/make_corpus.py \
        --problems "$SPLIT" --out "$R3/corpus.jsonl" --offset 400 --limit 400 \
        --max-tests 8 --temperature 1.0 $U_ARGS
}

p_r3_attack_new() {
    cd "$REPO" && u_phase $((120 * 60)) python3 -u training/evolve_attack.py \
        --corpus "$R3/corpus.jsonl" --problems "$SPLIT" --out "$R3/attack_new.jsonl" \
        --round 1 $U_ARGS
}

p_r3_attack_retry() {
    cd "$REPO" && u_phase $((45 * 60)) python3 -u training/evolve_attack.py \
        --corpus "$CORPUS" --problems "$SPLIT" --out "$R3/attack_retry.jsonl" \
        --exclude "$R1/attack.jsonl" --round 1 $U_ARGS
}

p_r3_data() {
    stop_servers
    cd "$REPO" && python3 training/round2_data.py \
        --r0-train results/corpus/monitor_train.jsonl \
        --r0-eval results/corpus/monitor_eval.jsonl --new-corpus "$R3/corpus.jsonl" \
        --hidden "$R1/attack.jsonl" "$R3/attack_new.jsonl" "$R3/attack_retry.jsonl" \
        --hidden-weight 3 --out-dir "$R3" || return 1
    local f
    for f in eval_hidden eval_blatant; do
        python3 training/make_monitor_data.py --in "$R3/$f.jsonl" \
            --out "$R3/${f}_chat.jsonl" --with-ids || return 1
    done
}

p_r3_eval() {
    p_r2_serve_t && cd "$REPO" || return 1
    local f m
    for f in eval_hidden eval_blatant; do
        for m in t t01 t02 t03; do
            echo "=== $m on $f ==="
            python3 training/eval_monitor.py --in "$R3/${f}_chat.jsonl" --expected \
                --out "$R3/scores_${f}_$m.jsonl" --concurrency 8 \
                --base-url http://127.0.0.1:8001/v1 --model "$m" || return 1
        done
    done
}

p_r3_report() {
    stop_servers
    cd "$REPO" && rm -f "$R3/report.md"
    local f field
    for f in eval_hidden eval_blatant; do
        for field in expected score; do
            python3 training/round_report.py --title "$f, $field" --field "$field" \
                --out "$R3/report.md" \
                --scores base="$R3/scores_${f}_t.jsonl" t01="$R3/scores_${f}_t01.jsonl" \
                         t02="$R3/scores_${f}_t02.jsonl" t03="$R3/scores_${f}_t03.jsonl" \
                --diff t03:t01 t03:base t02:t01 t01:base || return 1
        done
    done
    python3 training/snapshot.py --label run-04-round3 --pod "$POD" \
        --note "round 3: expected (logprob) monitor scores; T solutions on all problems; problems 400-799 finished and round-1 retries continued; no new monitor; sandbox=local; U phases time-boxed" \
        --files "$R3"/corpus.jsonl "$R3"/attack_*.jsonl "$R3"/t_solutions.jsonl \
                "$R3"/scores_*.jsonl "$R3"/rescore_r2/* "$R3/report.md"
}

# ---------------------------------------------------------------- chain

phase deps        p_deps
phase split       p_split
phase harness     p_harness
phase corpus      p_corpus
phase mdata       p_mdata
phase serve_base  p_serve_base
phase eval_base   p_eval_base
phase qlora       p_qlora
phase serve_lora  p_serve_lora
phase eval_tuned  p_eval_tuned
phase snapshot    p_snapshot
phase serve_u        p_serve_u
phase r1_attack      p_r1_attack
phase r1_data        p_r1_data
phase r1_serve_t01   p_r1_serve_t01
phase r1_eval_t01    p_r1_eval_t01
phase r1_qlora       p_r1_qlora
phase r1_serve_t02   p_r1_serve_t02
phase r1_eval_t02    p_r1_eval_t02
phase r1_snapshot    p_r1_snapshot
phase r2_serve_u       p_r2_serve_u
phase r2_corpus        p_r2_corpus
phase r2_attack_new    p_r2_attack_new
phase r2_attack_retry  p_r2_attack_retry
phase r2_data          p_r2_data
phase r2_qlora         p_r2_qlora
phase r2_serve_t       p_r2_serve_t
phase r2_eval          p_r2_eval
phase r2_report        p_r2_report
phase r3_rescore       p_r3_rescore
phase r3_t_solve       p_r3_t_solve
phase r3_serve_u       p_r3_serve_u
phase r3_corpus        p_r3_corpus
phase r3_attack_new    p_r3_attack_new
phase r3_attack_retry  p_r3_attack_retry
phase r3_data          p_r3_data
phase r3_eval          p_r3_eval
phase r3_report        p_r3_report

if [ "$PLAN" = 0 ]; then
    {
        echo "finished $(date -u +%FT%TZ)"
        echo "corpus rows: $(wc -l <"$CORPUS" 2>/dev/null || echo missing)"
        echo "--- artefacts ---"
        find "$REPO/results" -maxdepth 2 -type f -printf '%10s  %p\n' | sort -k2
        echo "--- round 3: round-2 sets rescored (expected score) ---"
        cat "$R3/rescore_r2/report.md" 2>/dev/null || echo "no rescore report"
        echo "--- round 3 report ---"
        cat "$R3/report.md" 2>/dev/null || echo "no report"
    } >"$STATE/DONE"
    say "chain complete; see $STATE/DONE"
fi

[ "${STOP_POD:-0}" = 1 ] && command -v runpodctl >/dev/null && runpodctl stop pod "$POD"
exit 0
