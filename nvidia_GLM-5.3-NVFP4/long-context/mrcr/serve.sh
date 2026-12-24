#!/usr/bin/env bash
# Serve nvidia/GLM-5.3-NVFP4 with vLLM.
# No page at recipes.vllm.ai for this HF id; flags follow the model card:
#   https://huggingface.co/nvidia/GLM-5.3-NVFP4   (SGLang-only usage; generation settings
#   temperature=1.0, top_p=0.95, reasoning_effort=max; NVFP4 MoE experts + FP8 dense head
#   layers, modelopt MIXED_PRECISION)
# Closest base recipe: https://recipes.vllm.ai/zai-org/GLM-5.3 (NVFP4 variant = Inferact/GLM-5.3-NVFP4)
# Flags match the RedHatAI/GLM-5.3-NVFP4 dir, which served this architecture (GlmMoeDsaForCausalLM)
# with vLLM 0.34.0 on this host. Speculative decoding (MTP / DSpark) is left off for quality measurement.
# Thinking is always on for GLM-5.3; pin the highest effort (max) server-side.
# Cap max_model_len at 262144: the checkpoint's native 1M window OOMs the DSA sparse-indexer
# JIT warm-up (AGENTS.md §9).
set -euo pipefail

MODEL="${MODEL:-nvidia/GLM-5.3-NVFP4}"
MODEL_PATH="${MODEL_PATH:-$MODEL}"
PORT="${PORT:-8000}"
TP="${TP:-4}"   # user request: TP=4 on GPUs 0-3
DP="${DP:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"

# SymmMem / FlashInfer-MNNVL disabled (carried over from the TP=2×DP=2 run):
# disable custom all-reduce, ShardQ DirectCP, and fused allreduce+RMS (which
# lazily builds an MNNVL FlashInfer workspace even when
# VLLM_ALLREDUCE_USE_FLASHINFER=0). Companion envs in local_orchestrator.sh.
exec vllm serve "$MODEL_PATH" \
  --trust-remote-code \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --max-model-len "$MAX_MODEL_LEN" \
  --kv-cache-dtype fp8_e4m3 \
  --disable-custom-all-reduce \
  --attention-config.sparse_mla_shard_q=false \
  --compilation-config.pass_config.fuse_allreduce_rms=false \
  --reasoning-parser glm45 \
  --chat-template-content-format string \
  --default-chat-template-kwargs '{"reasoning_effort": "max"}' \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
