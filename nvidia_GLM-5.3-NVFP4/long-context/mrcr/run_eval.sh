#!/usr/bin/env bash
# MRCR on nvidia/GLM-5.3-NVFP4 against an already-running vLLM server.
# Sampling: this checkpoint's generation_config.json sets no sampling params; the model card
# gives temperature=1.0, top_p=0.95, reasoning_effort=max (same as zai-org/GLM-5.3). No top_k.
# Thinking always on; highest effort is max (--reasoning-effort max).
# -M client_timeout raises Inspect's HTTP timeout (default 600s).
set -euo pipefail

MODEL="${MODEL:-nvidia/GLM-5.3-NVFP4}"
PORT="${PORT:-8000}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

# KV pool 1,176,000 tokens at max_model_len=262144 (~4.49x, serve.log); 5 keeps
# concurrency*max_model_len ~= 1.3M <= ~1.2x pool.
inspect eval inspect_evals/mrcr \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" \
  --temperature 1.0 --top-p 0.95 \
  --reasoning-effort max \
  -T max_model_len=262144 \
  -T 'gen_kwargs={"temperature": 1.0, "top_p": 0.95}' \
  --max-connections "${MAX_CONNECTIONS:-5}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
