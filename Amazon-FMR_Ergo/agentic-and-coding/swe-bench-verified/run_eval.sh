#!/usr/bin/env bash
# SWE-bench Verified on Amazon-FMR/Ergo against an already-running vLLM server.
#
# What this measures: the 500 instances of SWE-bench Verified (HF princeton-nlp/SWE-bench_Verified,
# revision pinned by the installed inspect_evals), solved agentically with inspect_evals's default
# ReAct agent (python, bash_session, text_editor, submit; 210 s tool timeout), no internet. The
# official swebench harness grades FAIL_TO_PASS and PASS_TO_PASS tests. The Amazon Ergo model card
# does not report SWE-bench Verified (it reports DeepSWE 74.2 and FrontierSWE v2 31.5 with
# unspecified protocols), so this number is not card-comparable.
#
# -T image_name_template selects the official SWE-bench images (Docker Hub, built with the current
# swebench harness, which removes the remote, deletes tags newer than the base commit and prunes
# unreachable objects). inspect_evals' default Epoch AI images (ghcr.io) keep every release tag of
# the project, so the reference fix of an instance can be read offline (see README, Patches).
#
# Sampling params come from the checkpoint's generation_config.json (temperature 1.0, top_p 0.99),
# which are also the server's defaults. Ergo always reasons at a fixed effort (no levels, no thinking
# kwargs); the server's ergo reasoning parser splits thinking into the reasoning field, and its ergo
# tool parser serves the ReAct loop's tool calls (serve.sh, per the recipe).
# --max-tokens is per turn; 32768 leaves room for many turns of history inside the 1M served window
# (Ergo's per-turn output is a few thousand tokens; the sibling knowledge-and-reasoning dirs use
# 32768/65536 caps on single-turn traces).
# --message-limit 200 (about 100 agent turns; the package default of 30 cuts samples off after about
# 13 turns), as in the repo's other SWE-bench Verified dirs; --time-limit 14400 caps wall time per
# sample as a runaway guard.
# --max-sandboxes equals --max-connections: Inspect holds one container per in-flight sample.
# Concurrency 32: the TP8 replica's KV pool is 5,773,729 tokens (logs/serve.log, "GPU KV cache
# size"), ~29 late-stage agent histories (~200k tokens each) and far more typical (~40-60k) ones
# fit, and 32 equals the engine's --max-num-seqs; the same task ran 32 on GLM-5.3-Flash's 8.3M
# pool (AGENTS.md s.9: size agentic concurrency to the KV pool). 32 containers stay well under
# the rootless-Docker inotify instance budget (~120).
# -M client_timeout raises Inspect's HTTP timeout (default 600 s) for long reasoning turns.
# --fail-on-error 0.1 aborts only if >10% of samples hit infrastructure errors.
set -euo pipefail

MODEL="${MODEL:-Amazon-FMR/Ergo}"
PORT="${PORT:-8000}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

# -M lazy_init=false works around inspect-ai 0.3.295's vllm provider: its lazy init defers the API
# constructor, so the retry machinery touches _client_requests before it exists (see Patches).
inspect eval inspect_evals/swe_bench \
  -T image_name_template='swebench/sweb.eval.{arch}.{org}_1776_{repo}-{issue}:latest' \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 0.99 \
  --max-tokens "${MAX_TOKENS:-32768}" \
  --message-limit "${MESSAGE_LIMIT:-200}" \
  --max-connections "${MAX_CONNECTIONS:-32}" \
  --max-sandboxes "${MAX_SANDBOXES:-32}" \
  --time-limit "${TIME_LIMIT:-14400}" \
  --fail-on-error 0.1 \
  -M client_timeout=7200 \
  -M lazy_init=false \
  --log-dir "$LOG_DIR" \
  "$@"
