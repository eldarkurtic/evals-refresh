#!/usr/bin/env bash
# Local glue, specific to one server: server and client environments, GPUs, serve in background, eval, tear down.
# Treat this as a template and adapt paths/GPUs to your own environment.
# All 8 H200s are held for these evals (chg reserve; check `chg status` before running). The engine is
# one TP=8 x DP=1 replica (see serve.sh for why multi-turn serving wants a single prefix cache), so no
# router is needed: the eval talks to the engine's API server on :8000 directly. Ergo support is not in
# a vLLM release yet, so the engine runs from the dedicated vllm/vllm-openai:amazon-fmr-ergo image
# (which carries --draft-kv-pool), pinned by manifest digest, through tools/vllm_server.sh's podman
# mode; the DSpark draft checkpoint is mounted read-only explicitly.
# The target and DSpark draft checkpoints are pre-downloaded to local dirs
# (hf download Amazon-FMR/Ergo --local-dir ...; likewise Ergo-dspark) and mounted read-only.
# HF_HUB_OFFLINE=1 is scoped to the server start so the engine never calls the Hub, while the Inspect
# client stays online (it fetches the task dataset through the token in ~/.cache/huggingface/token).
# VLLM_ENGINE_READY_TIMEOUT_S=3600: mapping 584 GiB of safetensors plus the first compile of a new
# engine config take long.
# Rootless Docker daemon for the per-instance sandboxes (DOCKER_HOST below; the sweb.eval.x86_64.*
# images are pre-pulled into its store).
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MODEL="${MODEL:-Amazon-FMR/Ergo}"
export MODEL_PATH="${MODEL_PATH:-/home/kylesayrs/models/Ergo}"
export DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-/home/kylesayrs/models/Ergo-dspark}"
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
export DOCKER_HOST="${DOCKER_HOST:-unix:///run/user/$UID/docker.sock}"
export PORT="${PORT:-8000}"
DEFAULT_VLLM_IMAGE="docker.io/vllm/vllm-openai:amazon-fmr-ergo@sha256:ce9a16ef7397842efaaaed5eaf41ac81a8c7eda3514bee23ebd9f8ffbe36b40b"
INSPECT_VENV="${INSPECT_VENV:-/home/kylesayrs/venvs/inspect-glm}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../tools/vllm_server.sh"
mkdir -p logs

VLLM_PODMAN_ARGS=(
  -v "$DRAFT_MODEL_PATH:$DRAFT_MODEL_PATH:ro"   # DSpark draft checkpoint
)

HF_HUB_OFFLINE=1 vllm_start "$PORT" "$CUDA_VISIBLE_DEVICES" logs/serve.log ./serve.sh \
  MODEL MODEL_PATH DRAFT_MODEL_PATH PORT TP DP MAX_MODEL_LEN
vllm_wait

source "$INSPECT_VENV/bin/activate"
export VLLM_BASE_URL="http://127.0.0.1:${PORT}/v1"
./run_eval.sh "$@"
