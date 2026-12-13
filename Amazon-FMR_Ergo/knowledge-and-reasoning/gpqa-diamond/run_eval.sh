#!/usr/bin/env bash
# GPQA-Diamond on Amazon-FMR/Ergo against an already-running vLLM server (through the recipe's
# vllm-router front end; see local_orchestrator.sh).
# Sampling params come from the checkpoint's generation_config.json (temperature 1.0, top_p 0.99;
# it sets no top_k, min_p or penalties, so vLLM's defaults apply) — the same values are the
# server's defaults for this checkpoint. Ergo always reasons at a fixed effort (no levels, no
# thinking kwargs), so no reasoning flags are sent; the server's ergo reasoning parser puts the
# thinking into the reasoning field and inspect-ai counts it separately.
# max_tokens 65536 follows this repo's single-turn convention for always-reasoning models; Ergo's
# maximum output is 131072 and the served window is 1048576. The FP8-BLOCK sibling ran the same
# 65536 cap, so the two runs are comparable.
# -M client_timeout raises Inspect's HTTP timeout (default 600 s): long reasoning traces take
# longer than 10 min to generate and would otherwise be cut off and retried from scratch forever.
set -euo pipefail

MODEL="${MODEL:-Amazon-FMR/Ergo}"
PORT="${PORT:-8000}"   # vllm-router's port; the engine ranks listen on 8100/8101 behind it
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

# -M lazy_init=false works around inspect-ai 0.3.295's vllm provider: its lazy init defers the API
# constructor, so the retry machinery touches _client_requests before it exists (see Patches).
inspect eval inspect_evals/gpqa_diamond \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 0.99 \
  --max-tokens "${MAX_TOKENS:-65536}" \
  --max-connections "${MAX_CONNECTIONS:-64}" \
  -M client_timeout=7200 \
  -M lazy_init=false \
  --log-dir "$LOG_DIR" \
  "$@"
