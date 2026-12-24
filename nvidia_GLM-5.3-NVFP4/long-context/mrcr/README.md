# nvidia/GLM-5.3-NVFP4 — MRCR

| | |
|---|---|
| Task | `inspect_evals/mrcr` (openai/mrcr @ `f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d`, 2/4/8-needle combined; filtered to served `max_model_len=262144`) |
| Category | long-context (subclass: long-context) |
| Exec tier | `none` — no Docker, no sandbox, no tools |
| vLLM recipe | no page at recipes.vllm.ai for this HF id; model card https://huggingface.co/nvidia/GLM-5.3-NVFP4. Closest base recipe: https://recipes.vllm.ai/zai-org/GLM-5.3 (NVFP4 variant = Inferact/GLM-5.3-NVFP4) |

Native checkpoint window is 1M; this dir serves `max_model_len=262144` (DSA indexer warm-up OOM at 1M; AGENTS.md §9), so samples longer than that are dropped and the number is not comparable to a full-1M figure. The nvidia card reports AA-LCR, not MRCR, so even the filtered number has no card counterpart. Thinking is always on at `reasoning_effort=max`. The checkpoint's `generation_config.json` sets **no sampling params**; the model card specifies `temperature=1.0`, `top_p=0.95`, `reasoning_effort=max` (the same values the base `zai-org/GLM-5.3` card reports), and those are used. Speculative decoding left off. Topology: TP=4 on four B200s (user request), `CUDA_VISIBLE_DEVICES=0,1,2,3`. SymmMem / FlashInfer-MNNVL all-reduce paths are disabled (carried over from the RedHatAI/GLM-5.3-NVFP4 run; see `serve.sh` / `local_orchestrator.sh`). The checkpoint is modelopt `MIXED_PRECISION`: MoE expert linears NVFP4 (group_size 16), the dense MLP of layers 0–2 FP8, layer 78 excluded, KV cache FP8 (`hf_quant_config.json`). Sampling follows the card, not the checkpoint file, because the file carries none.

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

Pre-download the weights and export `HF_HUB_OFFLINE=1` for the server only so DP workers do not hit Hub rate limits.
This dir serves the checkpoint through `HF_HUB_CACHE`/`HF_HOME` (exported for the server subprocess in `local_orchestrator.sh`) because the default HF cache filesystem must hold a ~464 GB checkpoint; point them at any filesystem with that much free space and keep the two files in sync. The client keeps the default HF cache so `openai/mrcr` resolves. Export `HF_TOKEN` in your shell if needed (never in the repo).

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 5   # smoke test; inspect the samples first
./local_orchestrator.sh
inspect view --log-dir ./logs
```

## Results
With model generation config:
`temperature=1.0, top_p=0.95, reasoning_effort=max, gen_kwargs={temperature:1.0, top_p:0.95}, max_model_len=262144, max_connections=5, client_timeout=7200, epochs=1` (serving: TP=4 DP=1, `--kv-cache-dtype fp8_e4m3`, `--reasoning-parser glm45`, `--chat-template-content-format string`, `--disable-custom-all-reduce`, `--attention-config.sparse_mla_shard_q=false`, `--compilation-config.pass_config.fuse_allreduce_rms=false`; env `VLLM_ALLREDUCE_USE_SYMM_MEM=0`, `VLLM_ALLREDUCE_USE_FLASHINFER=0`, `VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm`; the checkpoint's `generation_config.json` sets no sampling params — values from the model card)

the following scores and token stats are obtained:

| metric | value |
|---|---|
| mrcr_2needle (pass@1) | 0.985 (stderr 0.0040) |
| mrcr_2needle auc | 98.18 |
| mrcr_4needle (pass@1) | 0.968 (stderr 0.0067) |
| mrcr_4needle auc | 96.21 |
| mrcr_8needle (pass@1) | 0.884 (stderr 0.0124) |
| mrcr_8needle auc | 84.80 |
| samples | 1798 (600 / 599 / 599 after filtering 200 / 201 / 201 of 800 per needle count that exceeded `max_model_len=262144`) |
| truncated (stop_reason=max_tokens) | 12 |
| sample errors | 0 |

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 64,089 | 1,591 | 1,210 |
| median | 32,656 | 1,022 | 650 |
| max | 261,468 | 74,987 | 74,729 |
| p99 | — | 12,435 | — |

Reasoning is parsed into a separate content part for every sample (1798/1798). KV pool was 1,176,000 tokens (~4.49× at full window). 12 truncated samples hit the per-sample output cap; p99 output (12,435) is far below the largest observed output (74,987). Scorer is fractional (partial credit per recalled needle), so per-needle values are means, not counts of fully-solved samples.

MRCR writes a plain-text metrics summary beside the `.eval` log. Full `.txt` contents:

```
mrcr_2needle 0.9851091637805598
mrcr_2needle_auc 98.17588454742517
mrcr_2needle_overall 0.9851091637805598
mrcr_2needle_mean 0.9851091637805598
mrcr_2needle_stderr 0.004013680117627288
mrcr_2needle_count_gt_64k_le_128k 99.0
mrcr_2needle_gt_64k_le_128k 0.9816431390904979
mrcr_2needle_stderr_gt_64k_le_128k 0.011703331740069815
mrcr_2needle_count_gt_32k_le_64k 98.0
mrcr_2needle_gt_32k_le_64k 0.97012028688384
mrcr_2needle_stderr_gt_32k_le_64k 0.015089521421447216
mrcr_2needle_count_gt_16k_le_32k 101.0
mrcr_2needle_gt_16k_le_32k 0.9912620254989161
mrcr_2needle_stderr_gt_16k_le_32k 0.006151213754727944
mrcr_2needle_count_gt_0_le_8k 103.0
mrcr_2needle_gt_0_le_8k 0.9845002130354372
mrcr_2needle_stderr_gt_0_le_8k 0.00871011761392077
mrcr_2needle_count_gt_8k_le_16k 98.0
mrcr_2needle_gt_8k_le_16k 0.999442704600201
mrcr_2needle_stderr_gt_8k_le_16k 0.0001932877440747039
mrcr_2needle_count_gt_128k_le_256k 101.0
mrcr_2needle_gt_128k_le_256k 0.983610572424752
mrcr_2needle_stderr_gt_128k_le_256k 0.010290285633476757
mrcr_4needle 0.9675270668565578
mrcr_4needle_auc 96.20567959857158
mrcr_4needle_overall 0.9675270668565578
mrcr_4needle_mean 0.9675270668565578
mrcr_4needle_stderr 0.006678601891064071
mrcr_4needle_count_gt_32k_le_64k 101.0
mrcr_4needle_gt_32k_le_64k 0.9435034618674428
mrcr_4needle_stderr_gt_32k_le_64k 0.022345283309926987
mrcr_4needle_count_gt_0_le_8k 105.0
mrcr_4needle_gt_0_le_8k 0.990427903310724
mrcr_4needle_stderr_gt_0_le_8k 0.005108646206595971
mrcr_4needle_count_gt_128k_le_256k 99.0
mrcr_4needle_gt_128k_le_256k 0.9222814811997324
mrcr_4needle_stderr_gt_128k_le_256k 0.026161440273032556
mrcr_4needle_count_gt_64k_le_128k 100.0
mrcr_4needle_gt_64k_le_128k 0.9900212203657568
mrcr_4needle_stderr_gt_64k_le_128k 0.009142178078548134
mrcr_4needle_count_gt_8k_le_16k 98.0
mrcr_4needle_gt_8k_le_16k 0.9772664439352773
mrcr_4needle_stderr_gt_8k_le_16k 0.012207934479063551
mrcr_4needle_count_gt_16k_le_32k 96.0
mrcr_4needle_gt_16k_le_32k 0.9810399309357712
mrcr_4needle_stderr_gt_16k_le_32k 0.012261982938264776
mrcr_8needle 0.8836641838403313
mrcr_8needle_auc 84.80459745645804
mrcr_8needle_overall 0.8836641838403313
mrcr_8needle_mean 0.8836641838403313
mrcr_8needle_stderr 0.012399777140603217
mrcr_8needle_count_gt_128k_le_256k 99.0
mrcr_8needle_gt_128k_le_256k 0.7332515960586222
mrcr_8needle_stderr_gt_128k_le_256k 0.04222840935954226
mrcr_8needle_count_gt_16k_le_32k 98.0
mrcr_8needle_gt_16k_le_32k 0.907259205943977
mrcr_8needle_stderr_gt_16k_le_32k 0.027748100703044013
mrcr_8needle_count_gt_0_le_8k 107.0
mrcr_8needle_gt_0_le_8k 0.9584733003176001
mrcr_8needle_stderr_gt_0_le_8k 0.01739415803492279
mrcr_8needle_count_gt_8k_le_16k 95.0
mrcr_8needle_gt_8k_le_16k 0.9303823406766943
mrcr_8needle_stderr_gt_8k_le_16k 0.024727903670500467
mrcr_8needle_count_gt_32k_le_64k 99.0
mrcr_8needle_gt_32k_le_64k 0.9001951101212369
mrcr_8needle_stderr_gt_32k_le_64k 0.028196887765466132
mrcr_8needle_count_gt_64k_le_128k 101.0
mrcr_8needle_gt_64k_le_128k 0.868804500274985
mrcr_8needle_stderr_gt_64k_le_128k 0.032547583767091
```

Serving was `TP=4 DP=1` on four B200s (~1.176M KV tokens; `--max-connections 5`). Wall time about 3h of eval after ~26 min of server start (including modelopt fp8_gemm / trtllm_fp4_block_scale_moe autotune).

## Patches for upstream

Client pinned to `neuralmagic/inspect_evals@e64c20fd` (`update_mrcr`): per-needle metric blocks and the `.txt` metrics summary beside the `.eval` log. Once that lands on `main`, point the pin at the upstream commit instead.
