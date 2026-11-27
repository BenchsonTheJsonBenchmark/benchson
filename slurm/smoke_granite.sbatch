#!/bin/bash
#SBATCH --job-name=benchson-smoke
#SBATCH --partition=main
#SBATCH --account=4th-year-proj
#SBATCH --qos=normal
#SBATCH --gpus=rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --tmp=100G
#SBATCH --time=03:00:00
#SBATCH --output=logs/benchson-smoke-%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

export GRANITE_MODEL_ID="ibm-granite/granite-4.0-h-small"
export GRANITE_REVISION="b8c0982bab7fde4eb48110f5a069527c008fab39"
export PUBLISHED_SHA12="7962b0947f7d"
export RUN_NAME="smoke1"
export VLLM_BASE_URL="http://localhost:8000/v1"
export SCRATCH_DIR="/scratch/${USER}/${SLURM_JOB_ID}"
export HF_HOME="${SCRATCH_DIR}/huggingface"
export VLLM_API_KEY="EMPTY"
export PATH="/storage/cluster/vLLM2/bin:$PATH"


VLLM_PYTHON="/storage/cluster/vLLM2/bin/python"
VLLM_BIN="/storage/cluster/vLLM2/bin/vllm"
BENCHSON_PYTHON="$HOME/.conda/envs/benchson/bin/python"

echo "=== GPU ==="
nvidia-smi

echo "=== Downloading pinned Granite model ==="

MODEL_PATH=$("$VLLM_PYTHON" - <<'PY'
from huggingface_hub import snapshot_download
import os

path = snapshot_download(
    repo_id=os.environ["GRANITE_MODEL_ID"],
    revision=os.environ["GRANITE_REVISION"],
    cache_dir=os.environ["HF_HOME"] + "/hub",
)
print(path)
PY
)

echo "Model downloaded to: $MODEL_PATH"

echo "=== Starting vLLM ==="

"$VLLM_BIN" serve "$MODEL_PATH" \
    --served-model-name "$GRANITE_MODEL_ID" \
    --port 8000 \
    --tensor-parallel-size 1 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.90 \
    > "logs/vllm-${SLURM_JOB_ID}.log" 2>&1 &

VLLM_PID=$!
trap 'kill "$VLLM_PID" 2>/dev/null || true' EXIT

echo "=== Waiting for vLLM ==="

READY=0

for i in $(seq 1 180); do
    if curl -sf -H "Authorization: Bearer $VLLM_API_KEY" "$VLLM_BASE_URL/models" >/dev/null; then
        READY=1
        break
    fi


    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "vLLM process exited."
        exit 1
    fi

    sleep 10
done

if [ "$READY" -ne 1 ]; then
    echo "vLLM did not become ready."
    exit 1
fi

echo "=== Running Benchson Smoke Test ==="

"$BENCHSON_PYTHON" src/build_benchmark.py \
    --config configs/scale_only_vllm_granite.json \
    --smoke-total 6 \
    --out-dir data_scale_only/smoke1 \
    --max-llm-calls 30 \
    --record-calls data_scale_only/smoke1_calls.jsonl

echo "=== Smoke Test Finished ==="
