# Shared by slurm/extension_v2_dual_vllm.sbatch (generation) and slurm/extension_v2_dual_vllm_smoke.sbatch (technical smoke).
# Sourced, never executed. Helpers follow the conventions of slurm/full_chunk_granite_v2.sbatch (kept untouched):
# RUN_ID=<job>-r<attempt>, private scratch with inode-checked cleanup, per-server random API key that is never printed,
# setsid process groups killed in cleanup, a bounded readiness loop with redacted diagnostics.
# The two servers are independent: generator on the first GPU Slurm allocated, validator on the second.

edv_fail() { echo "PREFLIGHT FAILED: $*" >&2; exit 10; }

edv_redact() {   # stdin -> stdout: both API keys and any bearer token removed, lines cut to 300 characters
    awk 'BEGIN { a = ENVIRON["GEN_KEY"]; b = ENVIRON["VAL_KEY"] }
         { if (a != "") { while ((i = index($0, a)) > 0) $0 = substr($0, 1, i - 1) "[REDACTED]" substr($0, i + length(a)) }
           if (b != "") { while ((i = index($0, b)) > 0) $0 = substr($0, 1, i - 1) "[REDACTED]" substr($0, i + length(b)) }
           gsub(/[Bb]earer [A-Za-z0-9._~+\/=-]+/, "Bearer [REDACTED]"); print substr($0, 1, 300) }'
}
edv_proc_state() { local s; [ -r "/proc/$1/stat" ] || { echo gone; return; }; s=$(sed 's/^.*) //' "/proc/$1/stat" 2>/dev/null | cut -c1); echo "${s:-gone}"; }
edv_alive() { case "$(edv_proc_state "$1")" in gone|Z|X) return 1 ;; esac; kill -0 "$1" 2>/dev/null; }

edv_cgroup() { echo "/sys/fs/cgroup$(sed -n 's/^0:://p' /proc/self/cgroup 2>/dev/null | head -n 1)"; }
edv_mem_limit() {   # effective host-RAM limit: memory.max of this cgroup, or of the nearest ancestor that sets one ("max" = unlimited at that level)
    local d; d=$(edv_cgroup)
    for _ in 1 2 3 4 5; do
        if [ -r "$d/memory.max" ]; then
            local v; v=$(head -c 30 "$d/memory.max")
            if [[ "$v" =~ ^[0-9]+$ ]]; then echo "$((v / 1048576)) MiB (set at ${d#/sys/fs/cgroup})"; return 0; fi
        fi
        d=$(dirname "$d"); [ "$d" != /sys/fs ] && [ "$d" != /sys ] && [ "$d" != / ] || break
    done
    echo "none found in this cgroup or its ancestors (memory.max = max)"
}
edv_mem_stat() {   # anonymous (process) vs file-backed (page cache, reclaimable) memory of this cgroup, in MiB
    local cg; cg=$(edv_cgroup)
    [ -r "$cg/memory.stat" ] || return 0
    awk '$1 == "anon" {a = $2} $1 == "file" {f = $2} $1 == "shmem" {s = $2} $1 == "file_mapped" {m = $2}
         END { printf "anon=%d file=%d shmem=%d file_mapped=%d\n", a / 1048576, f / 1048576, s / 1048576, m / 1048576 }' "$cg/memory.stat"
}
edv_mem_report() {   # host RAM of this job's cgroup (the quantity --mem limits): current, peak, limit, OOM events
    local cg f v; cg=$(edv_cgroup)
    for f in memory.current memory.peak; do
        [ -r "$cg/$f" ] || continue
        v=$(head -c 30 "$cg/$f")
        if [[ "$v" =~ ^[0-9]+$ ]]; then echo "cgroup $f: $((v / 1048576)) MiB"; else echo "cgroup $f: unreadable ($v)"; fi
    done
    [ -r "$cg/memory.max" ] && echo "cgroup memory.max here: $(head -c 30 "$cg/memory.max"); effective limit: $(edv_mem_limit)" || true
    [ -r "$cg/memory.stat" ] && echo "cgroup memory.stat (MiB): $(edv_mem_stat)" || true
    [ -r "$cg/memory.events" ] && echo "cgroup memory.events: $(tr '\n' ' ' < "$cg/memory.events")" || true
}
edv_mem_sampler() {   # one line every 30 s: epoch, memory.current MiB, anon MiB, file MiB, scratch state (1 = intact, 0 = gone/changed); column 2 stays the sizing figure
    local cg out="$1"; cg=$(edv_cgroup)
    [ -r "$cg/memory.current" ] || return 0
    ( while :; do
        st=0; [ "$(edv_scratch_state)" = ok ] && st=1
        echo "$(date +%s) $(( $(cat "$cg/memory.current") / 1048576 )) $(awk '$1=="anon"{a=$2} $1=="file"{f=$2} END{printf "%d %d", a/1048576, f/1048576}' "$cg/memory.stat" 2>/dev/null || echo "0 0") $st" >> "$out"; sleep 30
      done ) &
    MEM_PID=$!
}

# ---- scratch lifecycle: state, diagnostics, TERM gate
edv_scratch_state() {   # prints unset | missing | mismatch | ok. Never creates, repairs or removes anything.
    [ -n "${JOB_SCRATCH:-}" ] || { echo unset; return; }
    if [ ! -e "$JOB_SCRATCH" ] && [ ! -L "$JOB_SCRATCH" ]; then echo missing; return; fi
    if [[ -d "$JOB_SCRATCH" && -O "$JOB_SCRATCH" && ! -L "$JOB_SCRATCH" && -n "${SCRATCH_INODE:-}" &&
          "$(ls -di -- "$JOB_SCRATCH" 2>/dev/null | awk '{print $1}')" == "$SCRATCH_INODE" ]]; then echo ok; else echo mismatch; fi
}
edv_scratch_diag() {   # $1 = label. One compact block: state, path/length, inode now vs expected, owner, filesystem, free space, subdirectories
    local st now owner fsline sub present=""
    st=$(edv_scratch_state)
    now=$(ls -di -- "$JOB_SCRATCH" 2>/dev/null | awk '{print $1}')
    owner=$(ls -ldn -- "$JOB_SCRATCH" 2>/dev/null | awk '{print $3}')
    echo "scratch[$1]: state=$st path=$JOB_SCRATCH (${#JOB_SCRATCH} chars) inode=${now:-none} expected=${SCRATCH_INODE:-none} owner_uid=${owner:-none} my_uid=$(id -u)"
    fsline=$(df -Pk "${JOB_SCRATCH:-/}" 2>/dev/null | awk 'NR==2 {printf "fs=%s avail_MiB=%d mount=%s", $1, $4 / 1024, $6}')
    [ -n "$fsline" ] || fsline=$(df -Pk "${SCRATCH_PARENT:-/}" 2>/dev/null | awk 'NR==2 {printf "parent_fs=%s avail_MiB=%d mount=%s", $1, $4 / 1024, $6}')
    echo "scratch[$1]: $fsline parent=$([ -d "${SCRATCH_PARENT:-}" ] && echo present || echo MISSING)"
    for sub in tmp tmp_gen tmp_val vllm_gen vllm_val; do [ -d "$JOB_SCRATCH/$sub" ] && present="$present $sub"; done
    echo "scratch[$1]: subdirs present:${present:- none}"
    [ "$st" != missing ] || echo "scratch[$1]: SCRATCH DIRECTORY IS GONE. It was not recreated; the servers' temp, IPC and cache paths lived in it." >&2
}
edv_abort_if_termed() {   # $1 = what was in progress. TERM (preemption / scancel / time limit) already requested: start nothing new
    [ "${TERMED:-0}" -eq 0 ] || { echo "TERM was requested during $1: not continuing; cleanup stops everything and the job can be requeued"; exit 143; }
}

edv_gpu_report() {   # $1 = label; memory per GPU and host RAM, for the log and for sizing decisions
    edv_mem_report
    echo "--- GPU memory ($1) ---"
    timeout 20 nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1 | head -n 8
}

edv_diag() {   # $1 = server name (GEN|VAL), $2 = what happened
    local name="$1" pid log
    if [ "$name" = GEN ]; then pid="$GEN_PID"; log="$GEN_LOG"; else pid="$VAL_PID"; log="$VAL_LOG"; fi
    echo "--- vLLM diagnostics [$name]: $2 ---"
    echo "waited=$((SECONDS - READY_START))s pid=${pid} state=$(edv_proc_state "$pid") gpu=$([ "$name" = GEN ] && echo "$GEN_GPU" || echo "$VAL_GPU")"
    ps -o pid=,ppid=,stat=,etimes=,rss=,nlwp=,comm= -p "$pid" 2>/dev/null | head -n 3
    grep -E '^(State|VmRSS|VmSwap|Threads):' "/proc/$pid/status" 2>/dev/null | head -n 4
    edv_gpu_report "$name"
    if [ -f "$log" ]; then echo "log: $(wc -c < "$log") bytes, last 40 lines:"; tail -c 16384 "$log" | tail -n 40 | edv_redact; else echo "log missing: $log"; fi
    echo "--- end of diagnostics [$name] ---"
}

edv_pick_gpus() {   # Slurm decides which GPUs this job may see; they are used in the order given, never guessed
    [ -n "${CUDA_VISIBLE_DEVICES:-}" ] || edv_fail "CUDA_VISIBLE_DEVICES is empty: Slurm did not expose GPUs to this job"
    IFS=',' read -r -a EDV_GPUS <<< "$CUDA_VISIBLE_DEVICES"
    [ "${#EDV_GPUS[@]}" -ge 2 ] || edv_fail "need 2 GPUs, Slurm exposed ${#EDV_GPUS[@]} (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
    GEN_GPU="${EDV_GPUS[0]}"; VAL_GPU="${EDV_GPUS[1]}"
    [ "$GEN_GPU" != "$VAL_GPU" ] || edv_fail "both servers would share one GPU"
}

edv_start_server() {   # $1 name GEN|VAL  $2 gpu  $3 port  $4 model path  $5 served name  $6 key  $7 max-model-len  $8 gpu-mem-util  $9 log  $10 extra args (word-split on purpose)
    local name="$1" gpu="$2" port="$3" path="$4" served="$5" key="$6" mlen="$7" util="$8" log="$9" extra="${10:-}"
    # The key is passed through the environment of this one process (vLLM reads VLLM_API_KEY); it is not on any command line.
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="$gpu" VLLM_API_KEY="$key" VLLM_ENGINE_READY_TIMEOUT_S="$ENGINE_READY_TIMEOUT_SEC" PYTHONUNBUFFERED=1 setsid "$VLLM_BIN" serve "$path" \
        --served-model-name "$served" --host 127.0.0.1 --port "$port" \
        --tensor-parallel-size 1 --max-model-len "$mlen" --gpu-memory-utilization "$util" --max-num-seqs "${MAX_NUM_SEQS:-16}" \
        $extra > "$log" 2>&1 &
    if [ "$name" = GEN ]; then GEN_PID=$!; else VAL_PID=$!; fi
}

edv_wait_ready() {   # both servers, one deadline; exits 11 with diagnostics for the one that failed
    local deadline="$READY_TIMEOUT_SEC" next=$((SECONDS + 60)) gen_ok=0 val_ok=0
    READY_START=$SECONDS
    while :; do
        edv_abort_if_termed "server startup"
        if [ "$(edv_scratch_state)" != ok ]; then edv_scratch_diag "readiness"; echo "aborting: private scratch is gone or changed during startup (exit 11)" >&2; exit 11; fi
        if [ "$gen_ok" -eq 0 ]; then
            printf 'header = "Authorization: Bearer %s"\n' "$GEN_KEY" | curl -qsf --noproxy 127.0.0.1 --connect-timeout 3 --max-time 10 -K - "http://127.0.0.1:${GEN_PORT}/v1/models" >/dev/null && { gen_ok=1; echo "generator server ready after $((SECONDS - READY_START))s"; }
        fi
        if [ "$val_ok" -eq 0 ]; then
            printf 'header = "Authorization: Bearer %s"\n' "$VAL_KEY" | curl -qsf --noproxy 127.0.0.1 --connect-timeout 3 --max-time 10 -K - "http://127.0.0.1:${VAL_PORT}/v1/models" >/dev/null && { val_ok=1; echo "validator server ready after $((SECONDS - READY_START))s"; }
        fi
        [ "$gen_ok" -eq 1 ] && [ "$val_ok" -eq 1 ] && return 0
        if [ "$gen_ok" -eq 0 ] && ! edv_alive "$GEN_PID"; then edv_diag GEN "generator server process exited"; exit 11; fi
        if [ "$val_ok" -eq 0 ] && ! edv_alive "$VAL_PID"; then edv_diag VAL "validator server process exited"; exit 11; fi
        if [ $((SECONDS - READY_START)) -ge "$deadline" ]; then
            [ "$gen_ok" -eq 1 ] || edv_diag GEN "not ready within ${deadline}s"
            [ "$val_ok" -eq 1 ] || edv_diag VAL "not ready within ${deadline}s"
            exit 11
        fi
        if [ "$SECONDS" -ge "$next" ]; then
            echo "waiting: $((SECONDS - READY_START))s/${deadline}s generator_ready=$gen_ok validator_ready=$val_ok scratch=$(edv_scratch_state)"; next=$((SECONDS + 60))
        fi
        sleep 10
    done
}

edv_wait_worker() {   # waits for WORK_PID; a trapped TERM interrupts `wait`, so loop until the worker is really gone
    local rc
    while :; do
        wait "$WORK_PID"; rc=$?
        if kill -0 "$WORK_PID" 2>/dev/null; then continue; fi
        return "$rc"
    done
}

edv_on_term() {   # Slurm --signal (before the time limit) or scancel: ask the runner to drain, then force after DRAIN_SEC
    [ "${TERMED:-0}" -eq 0 ] || return 0
    TERMED=1
    echo "TERM received: draining in-flight candidates (at most ${DRAIN_SEC}s), then stopping"
    [ -z "$WORK_PID" ] || kill -TERM -- "-$WORK_PID" 2>/dev/null || kill -TERM "$WORK_PID" 2>/dev/null || true
    ( sleep "$DRAIN_SEC"; [ -z "$WORK_PID" ] || kill -KILL -- "-$WORK_PID" 2>/dev/null ) &
    WATCHDOG_PID=$!
}

edv_cleanup() {   # kills BOTH server process groups and the worker; removes only the verified private scratch
    local rc=$? pid
    trap '' HUP INT TERM
    [ -z "${WATCHDOG_PID:-}" ] || kill "$WATCHDOG_PID" 2>/dev/null || true
    [ -z "${MEM_PID:-}" ] || kill "$MEM_PID" 2>/dev/null || true
    edv_mem_report
    for pid in "$WORK_PID" "$GEN_PID" "$VAL_PID"; do
        [ -n "$pid" ] || continue
        kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    done
    for pid in "$WORK_PID" "$GEN_PID" "$VAL_PID"; do
        [ -n "$pid" ] || continue
        local waited=0
        while kill -0 -- "-$pid" 2>/dev/null && [ "$waited" -lt 30 ]; do sleep 1; waited=$((waited + 1)); done
        kill -0 -- "-$pid" 2>/dev/null && kill -KILL -- "-$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    if [ -n "$JOB_SCRATCH" ]; then
        case "$(edv_scratch_state)" in
            ok)   # the path pattern is part of the safety check: only this run's own directory is ever removed
                if [[ "$JOB_SCRATCH" == "$SCRATCH_PARENT"/benchson-extv2-"$RUN_ID".* ]]; then
                    rm -rf -- "$JOB_SCRATCH" || { echo "Scratch cleanup failed: $JOB_SCRATCH" >&2; [ "$rc" -ne 0 ] || rc=3; }
                else echo "Scratch identity check failed (unexpected path): $JOB_SCRATCH" >&2; [ "$rc" -ne 0 ] || rc=3; fi ;;
            missing) echo "Scratch already missing, nothing to remove: $JOB_SCRATCH" >&2 ;;   # not a cleanup failure: it vanished earlier, see the readiness diagnostics
            *) echo "Scratch identity check failed (exists, but is not the directory this job created; NOT removed): $JOB_SCRATCH" >&2; [ "$rc" -ne 0 ] || rc=3 ;;
        esac
    fi
    exit "$rc"
}

edv_require_tools() {   # nvidia-smi is a GPU-execution requirement only: the CPU-only cluster preflight runs on a login node without GPUs
    local tools="setsid curl timeout" tool
    [ "$MODE" = job ] && tools="$tools nvidia-smi"
    for tool in $tools; do command -v "$tool" >/dev/null || [ "$MODE" = local ] || edv_fail "$tool is not on PATH"; done
}

edv_gen_extra_args() {   # generator-only flags: FlashInfer (auto-selected on SM120) is not usable in the BGU env, so the backend is pinned. Prints the flags.
    local backend="${GEN_ATTENTION_BACKEND:-TRITON_ATTN}" extra="${GEN_VLLM_EXTRA_ARGS:-}"
    [[ "$backend" =~ ^[A-Z0-9_]+$ ]] || edv_fail "invalid GEN_ATTENTION_BACKEND: $backend"
    case " $extra " in *" --attention-backend"*|*" --attention-config"*|*" -ac"*) edv_fail "GEN_VLLM_EXTRA_ARGS must not set the attention backend; use GEN_ATTENTION_BACKEND (the two flags are mutually exclusive in vLLM)";; esac
    echo "--attention-backend $backend $extra"
}

edv_timeouts() {   # validated readiness timeouts; the effective values are logged
    # vLLM's own engine-core startup wait (default 600 s was too short for the generator) and this script's outer readiness loop
    ENGINE_READY_TIMEOUT_SEC="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"; READY_TIMEOUT_SEC="${READY_TIMEOUT_SEC:-3600}"
    [[ "$ENGINE_READY_TIMEOUT_SEC" =~ ^[1-9][0-9]*$ && "$READY_TIMEOUT_SEC" =~ ^[1-9][0-9]*$ ]] || edv_fail "VLLM_ENGINE_READY_TIMEOUT_S and READY_TIMEOUT_SEC must be positive integers"
    [ "$ENGINE_READY_TIMEOUT_SEC" -ge 600 ] || edv_fail "VLLM_ENGINE_READY_TIMEOUT_S must be at least 600 (vLLM's default)"
    [ "$READY_TIMEOUT_SEC" -ge $((ENGINE_READY_TIMEOUT_SEC + 600)) ] || edv_fail "READY_TIMEOUT_SEC ($READY_TIMEOUT_SEC) must exceed VLLM_ENGINE_READY_TIMEOUT_S ($ENGINE_READY_TIMEOUT_SEC) by at least 600 s"
    echo "effective timeouts: VLLM_ENGINE_READY_TIMEOUT_S=$ENGINE_READY_TIMEOUT_SEC READY_TIMEOUT_SEC=$READY_TIMEOUT_SEC"
}

edv_prepare() {   # common preflight + scratch + keys + model paths. Needs: MODE (job|cluster|local), JOB, RUN_ID, CONFIG
    VLLM_ENV="${VLLM_ENV:-/storage/cluster/vLLM2}"
    if [ "$MODE" = local ]; then BENCHSON_PYTHON="${BENCHSON_PYTHON:-.venv/bin/python}"; else BENCHSON_PYTHON="${BENCHSON_PYTHON:-$HOME/.conda/envs/benchson/bin/python}"; fi
    VLLM_PYTHON="${VLLM_ENV}/bin/python"; VLLM_BIN="${VLLM_ENV}/bin/vllm"
    export PATH="${VLLM_ENV}/bin:$PATH"
    MODEL_CACHE_DIR="${MODEL_CACHE_DIR:-}"
    GEN_UTIL="${GEN_GPU_MEMORY_UTILIZATION:-0.85}"; VAL_UTIL="${VAL_GPU_MEMORY_UTILIZATION:-0.60}"
    [ -f "$CONFIG" ] || edv_fail "config not found: $CONFIG"
    BRANCH=$(git branch --show-current) || edv_fail "cannot identify branch"
    [ "$BRANCH" = improve-data-generation ] || edv_fail "expected improve-data-generation; found $BRANCH"
    [ -x "$BENCHSON_PYTHON" ] || edv_fail "benchson python not found: $BENCHSON_PYTHON"
    [ -x "$VLLM_PYTHON" ] && [ -x "$VLLM_BIN" ] || edv_fail "vLLM environment not found: $VLLM_ENV"
    edv_require_tools
    GEN_EXTRA_ARGS=$(edv_gen_extra_args) || exit 10   # fails preflight on a conflicting flag, before any GPU time is spent
    "$BENCHSON_PYTHON" -c 'import openai, jsonschema, deepdiff' || edv_fail "benchson python lacks openai/jsonschema/deepdiff"
    "$VLLM_PYTHON" -c 'import huggingface_hub, vllm' || edv_fail "vLLM python lacks huggingface_hub/vllm"
    [ -n "$MODEL_CACHE_DIR" ] || edv_fail "MODEL_CACHE_DIR is required (the job never downloads models)"
    "$VLLM_PYTHON" src/bgu_models.py resolve --cache-dir "$MODEL_CACHE_DIR" --role generator >/dev/null || edv_fail "generator model is not complete in $MODEL_CACHE_DIR"
    "$VLLM_PYTHON" src/bgu_models.py resolve --cache-dir "$MODEL_CACHE_DIR" --role validator >/dev/null || edv_fail "validator model is not complete in $MODEL_CACHE_DIR"
    # The windows live in ONE place (the config); the servers are started with exactly those values.
    read -r GEN_MAX_MODEL_LEN VAL_MAX_MODEL_LEN < <("$BENCHSON_PYTHON" -c '
import json, sys
c = json.load(open(sys.argv[1]))["context"]
print(c["generator"]["max_model_len"], c["validator"]["max_model_len"])' "$CONFIG") || edv_fail "cannot read context windows from $CONFIG"
    [[ "$GEN_MAX_MODEL_LEN" =~ ^[1-9][0-9]*$ && "$VAL_MAX_MODEL_LEN" =~ ^[1-9][0-9]*$ ]] || edv_fail "invalid context windows in $CONFIG"
    edv_timeouts
}

edv_start_everything() {   # scratch, keys, GPUs, model paths, both servers, readiness. Sets GEN_/VAL_ vars and EXT_* exports.
    edv_pick_gpus
    if [ -z "${SCRATCH_DIR:-}" ]; then SCRATCH_DIR="/scratch/${USER}"; mkdir -p "$SCRATCH_DIR" || edv_fail "cannot create scratch parent"; fi
    SCRATCH_PARENT=$(cd -- "$SCRATCH_DIR" && pwd -P) || edv_fail "invalid scratch parent"
    [[ "$SCRATCH_PARENT" != / && -O "$SCRATCH_PARENT" && -w "$SCRATCH_PARENT" ]] || edv_fail "scratch parent must be owned and writable"
    FREE_KB=$(df -Pk "$SCRATCH_PARENT" | awk 'NR==2 {print $4}') || edv_fail "cannot check scratch space"
    [[ "$FREE_KB" =~ ^[0-9]+$ ]] && [ "$FREE_KB" -ge 20971520 ] || edv_fail "scratch requires 20 GiB free (vLLM/compile caches; the weights stay in MODEL_CACHE_DIR)"
    JOB_SCRATCH=$(mktemp -d "$SCRATCH_PARENT/benchson-extv2-$RUN_ID.XXXXXXXX") || edv_fail "cannot create private scratch"
    SCRATCH_INODE=$(ls -di -- "$JOB_SCRATCH" | awk '{print $1}')
    [[ "$SCRATCH_INODE" =~ ^[0-9]+$ ]] || edv_fail "cannot identify private scratch"
    export HF_HOME="$JOB_SCRATCH/huggingface" XDG_CACHE_HOME="$JOB_SCRATCH/cache" TMPDIR="$JOB_SCRATCH/tmp"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # the servers must never reach for the network
    mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$JOB_SCRATCH/vllm_gen" "$JOB_SCRATCH/vllm_val" "$JOB_SCRATCH/tmp_gen" "$JOB_SCRATCH/tmp_val" "$JOB_SCRATCH/cache_gen" "$JOB_SCRATCH/cache_val" || edv_fail "cannot create cache directories"
    edv_scratch_diag "startup"
    GEN_PORT=$((20000 + (JOB + ATTEMPT * 1009) % 20000)); VAL_PORT=$((GEN_PORT + 1))
    [ "$VAL_PORT" -le 65535 ] || VAL_PORT=$((GEN_PORT - 1))
    GEN_KEY=$("$BENCHSON_PYTHON" -c 'import secrets; print(secrets.token_urlsafe(32))') || edv_fail "could not create API key"
    VAL_KEY=$("$BENCHSON_PYTHON" -c 'import secrets; print(secrets.token_urlsafe(32))') || edv_fail "could not create API key"
    [ -n "$GEN_KEY" ] && [ -n "$VAL_KEY" ] || edv_fail "empty API key"
    export GEN_KEY VAL_KEY   # only for edv_redact in this shell; the servers get their own copy through their environment
    GEN_MODEL_PATH=$("$VLLM_PYTHON" src/bgu_models.py resolve --cache-dir "$MODEL_CACHE_DIR" --role generator) || exit 11
    VAL_MODEL_PATH=$("$VLLM_PYTHON" src/bgu_models.py resolve --cache-dir "$MODEL_CACHE_DIR" --role validator) || exit 11
    GEN_ID="openai/gpt-oss-120b"; VAL_ID="Qwen/Qwen3.5-35B-A3B-FP8"
    echo "=== GPUs visible to the job: generator=$GEN_GPU validator=$VAL_GPU (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES) ==="
    edv_gpu_report "before start"
    GEN_LOG="logs/extv2-${RUN_ID}-generator-vllm.log"; VAL_LOG="logs/extv2-${RUN_ID}-validator-vllm.log"
    for path in "$GEN_LOG" "$VAL_LOG"; do [[ ! -e "$path" && ! -L "$path" ]] || edv_fail "job path already exists: $path"; done
    echo "per-server TMPDIR/XDG_CACHE_HOME/VLLM_CACHE_ROOT under $JOB_SCRATCH (tmp_gen|tmp_val, cache_gen|cache_val, vllm_gen|vllm_val); engine ready timeout ${ENGINE_READY_TIMEOUT_SEC}s, outer ${READY_TIMEOUT_SEC}s"
    echo "generator extra vllm args: $GEN_EXTRA_ARGS | validator extra vllm args: ${VAL_VLLM_EXTRA_ARGS:-<none>}"
    echo "=== Starting generator ($GEN_ID, window $GEN_MAX_MODEL_LEN, util $GEN_UTIL) on 127.0.0.1:$GEN_PORT and validator ($VAL_ID, window $VAL_MAX_MODEL_LEN, util $VAL_UTIL) on 127.0.0.1:$VAL_PORT ==="
    VLLM_CACHE_ROOT="$JOB_SCRATCH/vllm_gen" TMPDIR="$JOB_SCRATCH/tmp_gen" XDG_CACHE_HOME="$JOB_SCRATCH/cache_gen" edv_start_server GEN "$GEN_GPU" "$GEN_PORT" "$GEN_MODEL_PATH" "$GEN_ID" "$GEN_KEY" "$GEN_MAX_MODEL_LEN" "$GEN_UTIL" "$GEN_LOG" "$GEN_EXTRA_ARGS"
    VLLM_CACHE_ROOT="$JOB_SCRATCH/vllm_val" TMPDIR="$JOB_SCRATCH/tmp_val" XDG_CACHE_HOME="$JOB_SCRATCH/cache_val" edv_start_server VAL "$VAL_GPU" "$VAL_PORT" "$VAL_MODEL_PATH" "$VAL_ID" "$VAL_KEY" "$VAL_MAX_MODEL_LEN" "$VAL_UTIL" "$VAL_LOG" "${VAL_VLLM_EXTRA_ARGS:-}"
    edv_mem_sampler "logs/extv2-${RUN_ID}-memory.log"
    edv_wait_ready
    edv_gpu_report "both servers ready"
    edv_scratch_diag "both servers ready"
    export EXT_GENERATOR_BASE_URL="http://127.0.0.1:${GEN_PORT}/v1" EXT_GENERATOR_MODEL_ID="$GEN_ID" EXT_GENERATOR_API_KEY="$GEN_KEY"
    export EXT_VALIDATOR_BASE_URL="http://127.0.0.1:${VAL_PORT}/v1" EXT_VALIDATOR_MODEL_ID="$VAL_ID" EXT_VALIDATOR_API_KEY="$VAL_KEY"
}
