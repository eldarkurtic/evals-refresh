# RedHatAI/GLM-5.3-NVFP4 — MRCR

| | |
|---|---|
| Task | `inspect_evals/mrcr` (openai/mrcr @ `f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d`, 2/4/8-needle combined; filtered to served `max_model_len=262144`) |
| Category | long-context (subclass: long-context) |
| Exec tier | `none` — no Docker, no sandbox, no tools |
| vLLM recipe | no page at recipes.vllm.ai for this HF id; model card https://huggingface.co/RedHatAI/GLM-5.3-NVFP4. Closest base recipe: https://recipes.vllm.ai/zai-org/GLM-5.3 |

Native checkpoint window is 1M; this dir serves `max_model_len=262144` (DSA indexer warm-up OOM at 1M; AGENTS.md §9), so samples longer than that are dropped and the number is not comparable to a full-1M figure. Thinking is always on at `reasoning_effort=max`. Sampling: temperature 1.0, top_p 0.95 (both the base `zai-org/GLM-5.3` and the RedHatAI `generation_config.json` set these). Speculative decoding left off. Topology: TP=4 on four B200s (user request; the card example uses TP=4), `CUDA_VISIBLE_DEVICES=0,1,2,3`. SymmMem / FlashInfer-MNNVL all-reduce paths are disabled (carried over from the earlier TP=2×DP=2 run; see `serve.sh` / `local_orchestrator.sh`). The HF cache's `refs/main` points at an incomplete snapshot of this checkpoint (config/tokenizer only), so the server was started with `MODEL_PATH=<full snapshot 809b7c43...>`; serving the Hub id under `HF_HUB_OFFLINE=1` fails with "Cannot find any model weights".

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here
  (parallelism, context length, reasoning parser, KV dtype), taken from the model card.
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here
  (task, epochs, sampling, reasoning effort, concurrency, `max_model_len`).
- `server_requirements.txt` / `client_requirements.txt` — `pip freeze` of the vLLM and Inspect
  venvs that produced the results below, with the host (GPUs, driver, CUDA, Python) in the header.
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the
  venvs, sets GPUs, starts `serve.sh` in the background, runs `run_eval.sh`, tears down.
  **This is the only file you should modify** to match the environment you run in.

## Run

### Setup (once per host)

Create a server and a client environment as below. The commands use the paths that `local_orchestrator.sh` activates;
if you keep the environments elsewhere, change the paths there. `server_requirements.txt` and
`client_requirements.txt` are the exact `pip freeze` of the environments that produced the results below:

```bash
# server: vLLM 0.34.0 (CUDA 13 wheels; add the matching https://download.pytorch.org/whl/<cuXXX> index if pip cannot resolve torch)
python3.12 -m venv ~/.venvs/vllm && source ~/.venvs/vllm/bin/activate
pip install -r server_requirements.txt          # or: pip install vllm==0.34.0 "transformers>=5.15.0"
# client: Inspect + neuralmagic/inspect_evals (MRCR lives on this fork, not on PyPI)
python3.12 -m venv ~/.venvs/inspect && source ~/.venvs/inspect/bin/activate
pip install -r client_requirements.txt          # or:
# pip install "git+https://github.com/neuralmagic/inspect_evals.git@e64c20fd6c49b4848461090630699d398ead7ba0" openai "transformers>=5.15.0"
```

Pre-download the weights into `HF_HUB_CACHE` and export `HF_HUB_OFFLINE=1` for the server only so DP
workers do not hit Hub rate limits. Export `HF_TOKEN` in your shell if needed (never in the repo).
If the cache's `refs/main` for the checkpoint points at an incomplete snapshot (config/tokenizer only), serve the
full snapshot directly: `MODEL_PATH=<hub>/models--RedHatAI--GLM-5.3-NVFP4/snapshots/809b7c4392db9868f799434498378edccb688f93 ./local_orchestrator.sh`.

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 5   # smoke test; inspect the samples first
./local_orchestrator.sh
inspect view --log-dir ./logs
```

## Results
With model generation config:
`temperature=1.0, top_p=0.95, reasoning_effort=max, gen_kwargs={temperature:1.0, top_p:0.95}, max_model_len=262144, max_connections=5, client_timeout=7200, epochs=1` (serving: TP=4 DP=1, `--kv-cache-dtype fp8_e4m3`, `--reasoning-parser glm45`, `--chat-template-content-format string`, `--disable-custom-all-reduce`, `--attention-config.sparse_mla_shard_q=false`, `--compilation-config.pass_config.fuse_allreduce_rms=false`; env `VLLM_ALLREDUCE_USE_SYMM_MEM=0`, `VLLM_ALLREDUCE_USE_FLASHINFER=0`, `VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm`)

the following scores and token stats are obtained:

| metric | value |
|---|---|
| mrcr_2needle (pass@1) | 0.989 (600 of 600) |
| mrcr_2needle stderr | 0.00339 |
| mrcr_2needle auc | 98.58 |
| mrcr_4needle (pass@1) | 0.972 (599 of 599) |
| mrcr_4needle stderr | 0.00623 |
| mrcr_4needle auc | 96.03 |
| mrcr_8needle (pass@1) | 0.859 (599 of 599) |
| mrcr_8needle stderr | 0.0134 |
| mrcr_8needle auc | 80.74 |
| samples | 1798 (600 / 599 / 599 after filtering 200 / 201 / 201 of 800 per needle count that exceeded `max_model_len=262144`) |
| truncated (stop_reason=max_tokens) | 11 |
| sample errors | 0 |

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 64,089 | 1,713 | 1,332 |
| median | 32,656 | 1,001 | 626 |
| max | 261,468 | 131,072 | 131,072 |
| p99 | — | 16,384 | — |

Reasoning is parsed into a separate content part for every sample (1798/1798). KV pool was ~1,267,008 tokens (~4.83× at full window). 11 truncated samples hit the output cap (max 131,072 output tokens); p99 output (16,384) is far below it.

MRCR writes a plain-text metrics summary beside the `.eval` log. Full `.txt` contents:

```
mrcr_2needle 0.9890399407963634
mrcr_2needle_auc 98.57739361394367
mrcr_2needle_overall 0.9890399407963634
mrcr_2needle_mean 0.9890399407963634
mrcr_2needle_stderr 0.0033941103538586547
mrcr_2needle_count_gt_64k_le_128k 99.0
mrcr_2needle_gt_64k_le_128k 0.983640609194134
mrcr_2needle_stderr_gt_64k_le_128k 0.011559418445207999
mrcr_2needle_count_gt_32k_le_64k 98.0
mrcr_2needle_gt_32k_le_64k 0.9804053100090205
mrcr_2needle_stderr_gt_32k_le_64k 0.011409076351854683
mrcr_2needle_count_gt_16k_le_32k 101.0
mrcr_2needle_gt_16k_le_32k 0.9952875980340278
mrcr_2needle_stderr_gt_16k_le_32k 0.0032021230973028046
mrcr_2needle_count_gt_0_le_8k 103.0
mrcr_2needle_gt_0_le_8k 0.9892996833394628
mrcr_2needle_stderr_gt_0_le_8k 0.006537462919963956
mrcr_2needle_count_gt_8k_le_16k 98.0
mrcr_2needle_gt_8k_le_16k 0.9987460717464667
mrcr_2needle_stderr_gt_8k_le_16k 0.0005810639871912143
mrcr_2needle_count_gt_128k_le_256k 101.0
mrcr_2needle_gt_128k_le_256k 0.9867801383184108
mrcr_2needle_stderr_gt_128k_le_256k 0.010083125893015781
mrcr_4needle 0.9716194359906863
mrcr_4needle_auc 96.02846970551643
mrcr_4needle_overall 0.9716194359906863
mrcr_4needle_mean 0.9716194359906863
mrcr_4needle_stderr 0.00622605284163557
mrcr_4needle_count_gt_32k_le_64k 101.0
mrcr_4needle_gt_32k_le_64k 0.9700330327135941
mrcr_4needle_stderr_gt_32k_le_64k 0.01673850102192355
mrcr_4needle_count_gt_0_le_8k 105.0
mrcr_4needle_gt_0_le_8k 0.9842184197514426
mrcr_4needle_stderr_gt_0_le_8k 0.0103365076804307
mrcr_4needle_count_gt_128k_le_256k 99.0
mrcr_4needle_gt_128k_le_256k 0.9316480066749286
mrcr_4needle_stderr_gt_128k_le_256k 0.023710410280279072
mrcr_4needle_count_gt_64k_le_128k 100.0
mrcr_4needle_gt_64k_le_128k 0.9625541721930665
mrcr_4needle_stderr_gt_64k_le_128k 0.018162898536624485
mrcr_4needle_count_gt_8k_le_16k 98.0
mrcr_4needle_gt_8k_le_16k 0.994186224991034
mrcr_4needle_stderr_gt_8k_le_16k 0.0033339398256652126
mrcr_4needle_count_gt_16k_le_32k 96.0
mrcr_4needle_gt_16k_le_32k 0.9871349151166742
mrcr_4needle_stderr_gt_16k_le_32k 0.009403885210265972
mrcr_8needle 0.8592585425171717
mrcr_8needle_auc 80.73745683444687
mrcr_8needle_overall 0.8592585425171717
mrcr_8needle_mean 0.8592585425171717
mrcr_8needle_stderr 0.013367378280857009
mrcr_8needle_count_gt_128k_le_256k 99.0
mrcr_8needle_gt_128k_le_256k 0.6943591275306293
mrcr_8needle_stderr_gt_128k_le_256k 0.04385003964588825
mrcr_8needle_count_gt_16k_le_32k 98.0
mrcr_8needle_gt_16k_le_32k 0.8994607493166404
mrcr_8needle_stderr_gt_16k_le_32k 0.028590838389854337
mrcr_8needle_count_gt_0_le_8k 107.0
mrcr_8needle_gt_0_le_8k 0.9581613960280486
mrcr_8needle_stderr_gt_0_le_8k 0.017422770809075654
mrcr_8needle_count_gt_8k_le_16k 95.0
mrcr_8needle_gt_8k_le_16k 0.9180482635092478
mrcr_8needle_stderr_gt_8k_le_16k 0.025741280791239683
mrcr_8needle_count_gt_32k_le_64k 99.0
mrcr_8needle_gt_32k_le_64k 0.8762751495401058
mrcr_8needle_stderr_gt_32k_le_64k 0.030576532240287432
mrcr_8needle_count_gt_64k_le_128k 101.0
mrcr_8needle_gt_64k_le_128k 0.8051293633304206
mrcr_8needle_stderr_gt_64k_le_128k 0.03801970357042378
```

Serving was `TP=4 DP=1` on four B200s (~1.267M KV tokens; `--max-connections 5`). Wall time about 3h of eval after server start + exact-tokenizer filtering.

## Patches for upstream

Client pinned to `neuralmagic/inspect_evals@e64c20fd` (`update_mrcr`): per-needle metric blocks and the `.txt` metrics summary beside the `.eval` log. Once that lands on `main`, point the pin at the upstream commit instead.
