#!/usr/bin/env bash
# Serve Amazon-FMR/Ergo (the MXFP4 default checkpoint) with vLLM for SWE-bench Verified, following the
# official recipe (https://recipes.vllm.ai/Amazon-FMR/Ergo?hardware=h200&strategy=single_node_dep&preset=h200_dep2_tp4).
# This is a multi-turn agent task, so the topology differs from the recipe's chat preset (h200_dep2_tp4:
# DP2 x TP4 with one API server per rank behind an external-LB router): vLLM's prefix cache is per DP
# replica, and neither the router nor the external LB pins a conversation's successive turns to one
# replica, so every agent turn would re-prefill its whole history. As in this repo's other swe-bench
# dirs, one TP=8 x DP=1 replica keeps each sample's history on a single prefix cache (AGENTS.md s.10);
# it is also the recipe's b300_tp8 preset topology (TP8, EP8, single replica) on Hopper hardware.
# Every other engine choice is the h200 preset verbatim: the routed experts EP8 on Marlin (the MXFP4
# expert weights) with all-gather/reduce-scatter dispatch, FlashInfer (XQA) attention, BF16 KV, a
# 1M-token window, prefix caching, async scheduling, and DSpark speculative decoding (8 tokens,
# probabilistic draft sampling, block rejection) whose draft shares the target KV pool (--draft-kv-pool,
# a flag only the dedicated vllm/vllm-openai:amazon-fmr-ergo image carries). The preset is qualified
# "Chat / agentic", so DSpark stays on; the draft TP-shards across the same 8 GPUs.
# Sampling defaults come from the checkpoint's generation_config.json (temperature 1.0, top_p 0.99; no
# top_k, min_p or penalties), which vLLM applies as server defaults. Ergo always reasons at a fixed
# effort (no levels, no thinking kwargs); the `ergo` reasoning parser splits the thinking into the OpenAI
# reasoning field and the `ergo` tool parser serves the ReAct loop's tool calls (--enable-auto-tool-choice,
# --tool-strict-level function). The Rust frontend (VLLM_USE_RUST_FRONTEND=1) is the recipe's choice.
set -euo pipefail

MODEL="${MODEL:-Amazon-FMR/Ergo}"
MODEL_PATH="${MODEL_PATH:-$MODEL}"   # HF id, or a local copy of the checkpoint
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-Amazon-FMR/Ergo-dspark}"   # the DSpark draft, same convention
PORT="${PORT:-8000}"
TP="${TP:-8}"   # one replica across all 8 GPUs: multi-turn histories stay on one prefix cache
DP="${DP:-1}"

# Recipe env: NCCL cuMEM allocations and no symmetric-memory allreduce keep per-GPU communication
# overhead low on this weight-heavy layout; the Rust frontend is the recipe default.
export NCCL_CUMEM_ENABLE=1
export VLLM_ALLREDUCE_USE_SYMM_MEM=0
export VLLM_USE_RUST_FRONTEND=1

exec vllm serve "$MODEL_PATH" \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --enable-expert-parallel \
  --max-model-len "${MAX_MODEL_LEN:-1048576}" \
  --override-generation-config '{"max_new_tokens": 131072}' \
  --enable-prefix-caching \
  --async-scheduling \
  --moe-backend marlin \
  --all2all-backend allgather_reducescatter \
  --attention-backend FLASHINFER \
  --max-num-seqs 32 \
  --speculative-config "{\"method\":\"dspark\",\"model\":\"$DRAFT_MODEL_PATH\",\"num_speculative_tokens\":8,\"attention_backend\":\"FLASH_ATTN\",\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\"}" \
  --draft-kv-pool \
  --reasoning-parser ergo \
  --tool-call-parser ergo \
  --tool-strict-level function \
  --enable-auto-tool-choice \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
