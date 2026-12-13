# Amazon-FMR/Ergo — GPQA-Diamond

| | |
|---|---|
| Task | `inspect_evals/gpqa_diamond` (198 questions, diamond subset) |
| Category | knowledge-and-reasoning (subclass: science-reasoning) |
| Exec tier | `none` — no sandbox, single-turn multiple choice |
| vLLM recipe | https://recipes.vllm.ai/Amazon-FMR/Ergo?hardware=h200&strategy=single_node_dep&preset=h200_dep2_tp4 |

**Protocol note.** The Amazon Ergo model card does not report GPQA (the release is coding/agentic-focused; the
card warns to "expect lower relative scores on general knowledge and scientific reasoning benchmarks" for the
family), so this number has no card comparison and is comparable only to other runs of this harness. This dir
serves the MXFP4 default checkpoint (626 GB) exactly per the recipe's `h200_dep2_tp4` preset — the only variant
the recipe qualifies on H200 — in the recipe's dedicated image: one DP2 × TP4 engine with the routed experts
EP8 on Marlin, all-gather/reduce-scatter dispatch, FlashInfer (XQA) attention, BF16 KV, a 1M-token window and
DSpark speculative decoding (8 tokens, probabilistic draft sampling, block rejection) whose draft shares the
target KV pool (`--draft-kv-pool`). `--data-parallel-multi-port-external-lb` starts one API server per DP rank
(:8100/:8101); vllm-router 0.1.17 (`sticky_least_loaded`) fronts both on :8000 per the recipe runbook. Sampling
comes from the checkpoint's `generation_config.json` (temperature 1.0, top_p 0.99; it sets no top_k, so vLLM's
default applies). Ergo always reasons at a fixed effort (no levels, no thinking kwargs), so no reasoning flags
are sent. The eval uses the same 65,536-token `max_tokens` cap and sampling as the FP8-BLOCK
sibling, so that dir's single-epoch pass@1 (0.909) is comparable to each per-epoch pass below. At the
user's request the headline is **avg@3**: the original epoch-1 run plus a 2-epoch rerun at the same
config, combined per the repo's add-epochs convention (AGENTS.md s.5).

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here: the recipe's h200 preset
  verbatim (DP2 × TP4 + EP8, Marlin MoE for the MXFP4 experts, FlashInfer attention, BF16 KV, 1M window,
  DSpark draft, ergo reasoning/tool parsers, Rust frontend, prefix caching, async scheduling).
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here (task, epochs,
  sampling params, max tokens, concurrency, client timeout).
- `server_requirements.txt` / `client_requirements.txt` — `pip freeze` of the vLLM image (plus the host-side
  vllm-router pin) and the Inspect venv that produced the results below, with the host (GPUs, driver, CUDA,
  Python) in the header.
- `local_orchestrator.sh` — runs everything in your local dev environment: sets GPUs (all 8), the local
  checkpoint paths (target + DSpark draft), the pinned dedicated image, publishes both DP-rank ports, starts
  `serve.sh` through `tools/vllm_server.sh`'s podman mode, waits for both ranks, starts vllm-router on :8000
  from its own venv, runs `run_eval.sh` against the router, tears down engine and router. **This is the only
  file you should modify** to match the environment you run in.

## Run

### Setup (once per host)

```bash
# checkpoints (public), 626 GB + 6.5 GB:
hf download Amazon-FMR/Ergo --local-dir <model-path>
hf download Amazon-FMR/Ergo-dspark --local-dir <draft-path>

# server: the recipe's dedicated image via podman with NVIDIA CDI GPUs
# (local_orchestrator.sh pins it by digest: vllm/vllm-openai:amazon-fmr-ergo@sha256:ce9a16ef...)

# router (host venv, no GPU; >= 0.1.17 needed for sticky_least_loaded):
uv venv <router-venv> --python 3.12
uv pip install --python <router-venv>/bin/python vllm-router

# client: Inspect + inspect_evals (neuralmagic fork) + openai
python3.12 -m venv <inspect-venv> && source <inspect-venv>/bin/activate
uv pip install -r client_requirements.txt   # or: uv pip install git+https://github.com/neuralmagic/inspect_evals.git openai
```

The GPQA dataset (`Idavidrein/gpqa`, diamond subset) is gated on accepting its terms; the run used the host's
cached copy and `HF_TOKEN`. Rootless Docker is not needed for this task.

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 5      # smoke test; read the samples first
./local_orchestrator.sh                          # full run
inspect view --log-dir ./logs
```

## Results

With model generation config:

`temperature=1.0, top_p=0.99, max_tokens=65536, max_connections=64, client_timeout=7200, avg@3 — 3 single-pass epochs (the original 2026-12-07 run plus a 2026-12-12 2-epoch rerun), 64 samples in flight`

(DP2 × TP4 + EP8, Marlin MoE (MXFP4 experts), all-gather/reduce-scatter dispatch, FlashInfer attention, BF16
KV, 1,048,576-token window, 2,023,539-token KV pool per rank, max_num_seqs=32 per rank, DSpark speculative
decoding with 8 tokens (mean acceptance length 3.92 over epoch 1), vllm-router sticky_least_loaded on :8000)

the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy (avg@3, all 594 samples across 3 epochs count; errors and unscored are 0) | 0.906 (538 of 594) |
| per-epoch accuracy (pass@1; epoch 1 = original run, 2–3 = rerun) | 0.904 / 0.904 / 0.909 (179 / 179 / 180 of 198) |
| stderr of the 3-pass mean (clustered per question: each question's 3-pass mean correctness, then the sample stderr over the 198 questions — the same questions are not counted as independent across passes) | 0.019 |
| samples | 594 (198 × 3 epochs) |
| truncated (stop_reason=max_tokens, counted as failures above) | 11 (4 / 4 / 3 per epoch) |
| unparsed answers | 11 (the truncated samples; counted as failures above) |
| sample errors | 0 |

| tokens / sample (pooled over the 3 epochs) | input | output | reasoning |
|---|---|---|---|
| mean | 302 | 8,180 | 7,966 |
| median | 274 | 3,031 | 2,822 |
| p99 | 862 | 65,536 | 65,536 |
| max | 2,360 | 65,536 | 65,536 |

Reasoning tokens are a subset of output tokens. Reasoning is 97% of the output; the distribution is
heavy-tailed (median 3.0k vs mean 8.2k output tokens; the output p99 sits at the 65,536 cap, i.e. the
top ~2% of traces run to the limit and fail to parse — truncated, not natural output length). Per-pass
runtime: epoch 1 13.7 min, epochs 2–3 43 min for both, at 64 concurrent samples, ~1,500 tokens/s
aggregate decode — the same speed the FP8-BLOCK sibling reports for its pass, at the same accuracy
(0.906 avg@3 here vs 0.909 pass@1 there, within stderr).

## Patches for upstream

- **The recipe's rendered "vLLM Router" tab is wrong for this preset**: it routes `consistent_hash` to :8100
  only, so the :8101 DP rank gets no traffic. The preset's own runbook (further down the same page) gives the
  correct router (`sticky_least_loaded` over both worker URLs); this dir uses the runbook command. Upstream,
  the rendered tab should match the runbook.
- The dedicated image logs `CUDA_ERROR_NOT_PERMITTED` on its extensible-KV shareable-handle exports under
  podman/CDI (the same failure that leaves zero KV bytes in the nightly), but here vLLM falls back to a
  working allocation (50.8 GiB/GPU of KV); no flags are needed. Informational — if a future image build stops
  degrading gracefully, `--no-enable-extensible-kv-cache` plus an explicit `--gpu-memory-utilization` is the
  fix (see the FP8-BLOCK sibling).
- inspect-ai 0.3.295's `vllm` provider lazy-init bug is worked around with `-M lazy_init=false` (as in the
  GLM-5.3-Flash dirs; upstream fix pending).
