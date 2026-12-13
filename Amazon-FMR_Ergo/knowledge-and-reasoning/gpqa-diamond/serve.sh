#!/usr/bin/env bash
# Serve Amazon-FMR/Ergo (the MXFP4 default checkpoint) with vLLM, following the official recipe's
# h200 preset verbatim
# (https://recipes.vllm.ai/Amazon-FMR/Ergo?hardware=h200&strategy=single_node_dep&preset=h200_dep2_tp4):
# one engine on all 8 GPUs, attention TP4 + DP2, routed experts EP8 on Marlin (the MXFP4 expert
# weights) with all-gather/reduce-scatter expert dispatch, BF16 KV with FlashInfer (XQA) decode, a
# 1M-token window, and DSpark speculative decoding (8 tokens, probabilistic draft sampling, block
# rejection) whose draft shares the target KV pool (--draft-kv-pool, a flag only the dedicated
# vllm/vllm-openai:amazon-fmr-ergo image carries; Ergo support is not in a vLLM release yet).
# --data-parallel-multi-port-external-lb starts one API server per DP rank (:8100 and :8101);
# local_orchestrator.sh fronts both with vllm-router (sticky_least_loaded) on :8000 per the
# recipe's runbook, which warns that the recipe's rendered router tab routes :8100 only and would
# leave the second rank idle.
# Sampling defaults come from the checkpoint's generation_config.json (temperature 1.0, top_p
# 0.99; no top_k, min_p or penalties), which vLLM applies as server defaults. Ergo always reasons
# (fixed effort, no levels) and has no thinking-related chat-template kwargs; the `ergo` reasoning
# parser splits the thinking into the OpenAI reasoning field and the `ergo` tool parser handles
# tool calls. The Rust frontend (VLLM_USE_RUST_FRONTEND=1) is the recipe's choice.
set -euo pipefail

MODEL="${MODEL:-Amazon-FMR/Ergo}"
MODEL_PATH="${MODEL_PATH:-$MODEL}"   # HF id, or a local copy of the checkpoint
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-Amazon-FMR/Ergo-dspark}"   # the DSpark draft, same convention
PORT="${PORT:-8100}"   # rank 0's API server; the external LB puts rank 1 on the next port
TP="${TP:-4}"          # recipe preset: DP2 x TP4 with the routed experts EP8 over all 8 GPUs
DP="${DP:-2}"

# Recipe env: NCCL cuMEM allocations and no symmetric-memory allreduce keep per-GPU communication
# overhead low on this weight-heavy layout; the Rust frontend is the recipe default.
export NCCL_CUMEM_ENABLE=1
export VLLM_ALLREDUCE_USE_SYMM_MEM=0
export VLLM_USE_RUST_FRONTEND=1

exec vllm serve "$MODEL_PATH" \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --data-parallel-size-local "$DP" \
  --data-parallel-multi-port-external-lb \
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
