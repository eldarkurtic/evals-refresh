# Amazon-FMR/Ergo — MMLU-Pro

| | |
|---|---|
| Task | `inspect_evals/mmlu_pro` (12,032 questions, full test split, 0-shot CoT, `choice()` scorer) |
| Category | knowledge-and-reasoning (subclass: knowledge) |
| Exec tier | `none` — no sandbox, single-turn multiple choice |
| vLLM recipe | https://recipes.vllm.ai/Amazon-FMR/Ergo?hardware=h200&strategy=single_node_dep&preset=h200_dep2_tp4 |

**Protocol note.** The Amazon Ergo model card does not report MMLU-Pro, so this number has no card
comparison; it is comparable to the other full-suite mmlu-pro runs of this repo's harness (12,032
questions, 0-shot CoT, `choice()` scorer). Serving is the recipe's `h200_dep2_tp4` preset verbatim
(same as the gpqa-diamond sibling: dedicated image, DP2 × TP4 + EP8 on Marlin, BF16 KV, 1M window,
DSpark speculative decoding, vllm-router `sticky_least_loaded` over the two DP ranks). Sampling comes
from the checkpoint's `generation_config.json` (temperature 1.0, top_p 0.99; no top_k). A
`max_tokens` cap of 32768 matches this repo's mmlu-pro convention and the RedHatAI/Ergo-FP8-BLOCK
sibling's run, so the two are comparable; the cap binds only in the far tail (see Results).
`assets/mmlu_pro_subset_ids.txt` keeps the 2,664-sample head-to-head subset the FP8-BLOCK partial
run defined (a time-ordered prefix of the package's fixed shuffle, identical for every model); its
accuracy is reported from this run as well, replacing the earlier subset-only run.

## Files

- `serve.sh` — deploys the model with a vLLM server; identical to the gpqa-diamond sibling (the
  recipe's h200 preset verbatim).
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here (task,
  epochs, sampling, `max_tokens` 32768, 64 concurrent, client timeout).
- `assets/mmlu_pro_subset_ids.txt` — the 2,664 sample ids of the Ergo-family head-to-head subset
  (the FP8-BLOCK partial's completed samples); pass with
  `--sample-id "$(paste -sd, assets/mmlu_pro_subset_ids.txt)"` to score that subset alone.
- `server_requirements.txt` / `client_requirements.txt` — `pip freeze` of the vLLM image (plus the
  host-side vllm-router pin) and the Inspect venv that produced the results below, with the host in
  the header.
- `local_orchestrator.sh` — runs everything in your local dev environment (engine, router, eval,
  teardown); identical to the gpqa-diamond sibling. **This is the only file you should modify** to
  match the environment you run in.

## Run

### Setup (once per host)

As in the gpqa-diamond sibling (both checkpoint downloads, the pinned dedicated image, the router
venv, the Inspect venv from `client_requirements.txt`). MMLU-Pro (`TIGER-Lab/MMLU-Pro`) is public;
no HF token is needed for the dataset.

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 5      # smoke test; read the samples first
./local_orchestrator.sh                          # full 12,032-question run
inspect view --log-dir ./logs
```

## Results

With model generation config:

`temperature=1.0, top_p=0.99, max_tokens=32768, max_connections=64, client_timeout=7200, epochs=1`

(DP2 × TP4 + EP8, Marlin MoE (MXFP4 experts), all-gather/reduce-scatter dispatch, FlashInfer
attention, BF16 KV, 1,048,576-token window, DSpark speculative decoding with 8 tokens, vllm-router
sticky_least_loaded on :8000)

the following scores and token stats are obtained over the full 12,032-question suite:

| metric | value |
|---|---|
| accuracy (pass@1, 1 epoch) | **0.873 (10,501 of 12,032)** |
| stderr | 0.003 |
| same-run accuracy on the 2,664-sample head-to-head subset (`assets/`) | 0.873 (2,326 of 2,664) — vs RedHatAI/Ergo-FP8-BLOCK 0.870 (2,318 of 2,664) on the same ids |
| samples | 12,032 (1 epoch) |
| truncated (stop_reason=max_tokens, counted as failures above) | 133 |
| unparsed answers | 130 (the truncated samples; counted as failures above) |
| sample errors | 0 |

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 308 | 2,407 | 2,268 |
| median | 276 | 697 | 555 |
| p99 | 750 | 32,768 | 32,768 |
| max | 1,770 | 32,768 | 32,768 |

Reasoning tokens are a subset of output tokens and are 94% of them; the distribution is heavy-tailed
(median 697 vs mean 2,407 output tokens; the output p99 sits at the 32,768 cap, i.e. the top ~1% of
traces run to the limit and fail to parse — truncated, not natural output length). Total run time
5 h 13 min at 64 concurrent samples. The subset re-scored from this run (0.873, 2,326 of 2,664)
reproduces the earlier subset-only run (0.873, 2,325 of 2,664) to within one question; that earlier
run is superseded (its log moved to `logs/superseded-subset/`).

## Patches for upstream

As in the gpqa-diamond sibling (the recipe's rendered router tab vs its runbook, the graceful
extensible-KV degradation note, and inspect-ai's `lazy_init` workaround).
