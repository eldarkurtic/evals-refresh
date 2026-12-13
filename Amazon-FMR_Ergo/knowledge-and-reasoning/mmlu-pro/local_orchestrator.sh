#!/usr/bin/env bash
# Local glue, specific to one server: server and client environments, GPUs, serve in background, eval, tear down.
# Treat this as a template and adapt paths/GPUs to your own environment.
# All 8 H200s are held for these evals (chg reserve; check `chg status` before running). The
# recipe's h200 preset (https://recipes.vllm.ai/Amazon-FMR/Ergo?...preset=h200_dep2_tp4) serves
# this 626 GB checkpoint as one DP2 x TP4 + EP8 engine across the 8 GPUs with one API server per
# DP rank (--data-parallel-multi-port-external-lb, :8100/:8101). Ergo support is not in a vLLM
# release yet, so the engine runs from the dedicated vllm/vllm-openai:amazon-fmr-ergo image
# (which carries --draft-kv-pool), pinned by manifest digest, through tools/vllm_server.sh's
# podman mode; the rank-1 port is published via VLLM_PODMAN_ARGS, which is also why the draft
# checkpoint is mounted explicitly.
# vllm-router (>= 0.1.17, from ROUTER_VENV) fronts both ranks on :8000 with the recipe runbook's
# sticky_least_loaded policy — NOT the recipe's rendered router tab, which routes :8100 only and
# would idle the second rank. The router runs on the host (no GPU needed); the eval talks to it.
# The target and DSpark draft checkpoints are pre-downloaded to local dirs
# (hf download Amazon-FMR/Ergo --local-dir ...; likewise Ergo-dspark) and mounted read-only.
# HF_HUB_OFFLINE=1 is scoped to the server start so the engines never call the Hub, while the
# Inspect client stays online (it fetches the gated GPQA dataset through the token in
# ~/.cache/huggingface/token). VLLM_ENGINE_READY_TIMEOUT_S=3600: mapping 584 GiB of safetensors
# plus the first compile of a new engine config take long.
# Rootless Docker daemon for sandboxed tasks (harmless for the text-only tasks).
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MODEL="${MODEL:-Amazon-FMR/Ergo}"
export MODEL_PATH="${MODEL_PATH:-/home/kylesayrs/models/Ergo}"
export DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-/home/kylesayrs/models/Ergo-dspark}"
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
export DOCKER_HOST="${DOCKER_HOST:-unix:///run/user/$UID/docker.sock}"
ENGINE_PORT="${ENGINE_PORT:-8100}"   # rank 0's API server; rank 1 takes the next port
ROUTER_PORT="${ROUTER_PORT:-8000}"   # what the eval talks to
DEFAULT_VLLM_IMAGE="docker.io/vllm/vllm-openai:amazon-fmr-ergo@sha256:ce9a16ef7397842efaaaed5eaf41ac81a8c7eda3514bee23ebd9f8ffbe36b40b"
INSPECT_VENV="${INSPECT_VENV:-/home/kylesayrs/venvs/inspect-glm}"
ROUTER_VENV="${ROUTER_VENV:-/home/kylesayrs/venvs/vllm-router}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../tools/vllm_server.sh"
mkdir -p logs

VLLM_PODMAN_ARGS=(
  -p "127.0.0.1:$((ENGINE_PORT+1)):$((ENGINE_PORT+1))"   # publish rank 1's API server as well
  -v "$DRAFT_MODEL_PATH:$DRAFT_MODEL_PATH:ro"            # DSpark draft checkpoint
)

stop_router() { [ -n "${ROUTER_PID:-}" ] && kill "$ROUTER_PID" 2>/dev/null || true; }

PORT="$ENGINE_PORT" HF_HUB_OFFLINE=1 vllm_start "$ENGINE_PORT" "$CUDA_VISIBLE_DEVICES" logs/serve.log ./serve.sh \
  MODEL MODEL_PATH DRAFT_MODEL_PATH PORT TP DP MAX_MODEL_LEN
vllm_wait

# with the external LB each DP rank is its own API server: wait for rank 1 as well
until curl -sf "http://127.0.0.1:$((ENGINE_PORT+1))/health" >/dev/null; do sleep 10; done
echo "both engine ranks healthy"

# recipe runbook router: sticky_least_loaded over both ranks, no retries, 4 h request timeout
( source "$ROUTER_VENV/bin/activate" && exec vllm-router \
    --worker-urls "http://localhost:$ENGINE_PORT" "http://localhost:$((ENGINE_PORT+1))" \
    --host 0.0.0.0 --port "$ROUTER_PORT" \
    --policy sticky_least_loaded \
    --request-timeout-secs 14400 --disable-retries \
    --worker-startup-timeout-secs 1800 ) > logs/router.log 2>&1 &
ROUTER_PID=$!
trap 'stop_router; vllm_stop' EXIT
until curl -sf "http://127.0.0.1:$ROUTER_PORT/health" >/dev/null; do
  kill -0 "$ROUTER_PID" 2>/dev/null || { echo "router exited, see logs/router.log" >&2; exit 1; }
  sleep 5
done
echo "router healthy on :$ROUTER_PORT"

source "$INSPECT_VENV/bin/activate"
export VLLM_BASE_URL="http://127.0.0.1:${ROUTER_PORT}/v1"
./run_eval.sh "$@"
