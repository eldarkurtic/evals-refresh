# Amazon-FMR/Ergo — SWE-bench Verified

| | |
|---|---|
| Task | `inspect_evals/swe_bench` (500 instances, `princeton-nlp/SWE-bench_Verified` test split, revision `c104f840cc`) |
| Category | agentic-and-coding (subclass: swe-agent) |
| Exec tier | `agent` — one prebuilt Docker image per instance (official SWE-bench images, Docker Hub), no internet, test-based grading |
| vLLM recipe | https://recipes.vllm.ai/Amazon-FMR/Ergo?hardware=h200&strategy=single_node_dep&preset=h200_dep2_tp4 (engine settings; topology adapted for multi-turn serving, below) |
| Task source | neuralmagic fork of `inspect_evals` (dev build `b4b5db39`), `src/inspect_evals/swe_bench` |

**Protocol note.** `inspect_evals` solves each instance with its default ReAct agent (`python`,
`bash_session`, `text_editor`, `submit`; 210 s tool timeout), `--message-limit 200`, a 14400 s sample
cap, no internet (the task's default; enforced — every network attempt in the trajectories failed at
DNS/connect), graded by the official `swebench` harness (FAIL_TO_PASS and PASS_TO_PASS must all pass).
One epoch (pass@1). The sandbox images are the official SWE-bench images
(`-T image_name_template=swebench/sweb.eval.{arch}.{org}_1776_{repo}-{issue}:latest`) instead of
`inspect_evals`' default Epoch AI images, which keep every release tag of the project and so expose
the reference fix offline (see Patches). The Amazon Ergo model card does **not** report SWE-bench
Verified (it reports DeepSWE 74.2 and FrontierSWE v2 31.5 with unspecified protocols), so the number
is not card-comparable; the GLM-5.3-Flash dir in this repo ran the identical protocol and images, so
harness-to-harness comparison is valid.

Serving follows the recipe's h200 engine settings (Marlin MoE for the MXFP4 experts with
all-gather/reduce-scatter dispatch, EP8, FlashInfer (XQA) attention, BF16 KV, 1M window, DSpark
speculative decoding whose draft shares the target KV pool) but as **one TP=8 × DP=1 replica**
instead of the chat preset's DP2 × TP4 with one API server per rank: vLLM's prefix cache is per DP
replica, and multi-turn agent histories must stay on one replica or every turn re-prefills them
(AGENTS.md s.9/s.10); TP8 + EP8 single-replica is also the recipe's `b300_tp8` preset topology. The
5,773,729-token KV pool of that replica sized the run: `--max-connections 32 == --max-num-seqs ==
--max-sandboxes`. Sampling comes from the checkpoint's `generation_config.json` (temperature 1.0,
top_p 0.99; no top_k), which are also the server's defaults. Ergo always reasons at a fixed effort
(no thinking kwargs); per-turn `max_tokens` is 32768.

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here: the h200
  preset's engine flags at TP=8 × DP=1 (see the header for why multi-turn serving wants a single
  replica), DSpark draft with `--draft-kv-pool` (a flag only the dedicated
  `vllm/vllm-openai:amazon-fmr-ergo` image carries), ergo reasoning/tool parsers, recipe env.
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here (task and
  image template, epochs, sampling, per-turn max tokens, message/time limits, concurrency, sandboxes,
  fail-on-error, client timeout).
- `server_requirements.txt` / `client_requirements.txt` — `pip freeze` of the vLLM image (plus the
  host-side vllm-router pin) and the Inspect venv that produced the results below, with the host
  (GPUs, driver, CUDA, Python) in the header; generated 2026-12-13 from the same pinned image digest
  and venv as the gpqa-diamond sibling.
- `local_orchestrator.sh` — runs everything in your local dev environment: sets GPUs (all 8), the
  local checkpoint paths (target + DSpark draft), the pinned dedicated image, starts `serve.sh`
  through `tools/vllm_server.sh`'s podman mode, runs `run_eval.sh` against it, tears down. **This is
  the only file you should modify** to match the environment you run in.

## Run

### Setup (once per host)

```bash
# checkpoints (public), 626 GB + 6.5 GB:
hf download Amazon-FMR/Ergo --local-dir <model-path>
hf download Amazon-FMR/Ergo-dspark --local-dir <draft-path>

# server: the recipe's dedicated image via podman with NVIDIA CDI GPUs
# (local_orchestrator.sh pins it by digest: vllm/vllm-openai:amazon-fmr-ergo@sha256:ce9a16ef...)

# client: Inspect + inspect_evals (neuralmagic fork) + openai + swebench 4.1.0
python3.12 -m venv <inspect-venv> && source <inspect-venv>/bin/activate
uv pip install -r client_requirements.txt   # or: uv pip install git+https://github.com/neuralmagic/inspect_evals.git openai "swebench==4.1.0"
```

Docker with the compose plugin (v2.x or later) is required. These results were produced with a
rootless Docker daemon (containerd image store on a large local disk); the 500 official instance
images (`swebench/sweb.eval.x86_64.*`, about 5 GB each before layer sharing) are pulled from Docker
Hub ahead of the run (anonymous pulls are rate-limited; `mirror.gcr.io` serves the same manifests).
Under rootless Docker, 32 matplotlib-family images contain files owned by UIDs above the default
subordinate range and fail to extract until rewritten (see `local_env_notes.md`). The dataset is
fetched on first use (nothing gated).

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 2      # smoke test; read the samples first
./local_orchestrator.sh                          # full run
inspect view --log-dir ./logs
```

## Results

With model generation config:

`temperature=1.0, top_p=0.99, max_tokens=32768 (per turn), message_limit=200, max_connections=32, max_sandboxes=32, time_limit=14400s, client_timeout=7200, TP=8 DP=1 with DSpark (num_speculative_tokens=8, mean acceptance length ~4.4 over the run), kv_cache_dtype=bfloat16, epochs=1`

(concurrency 32 is sized to the TP=8 replica's KV pool, 5,773,729 tokens ≈ 32 × ~180k-token
late-stage histories, and equals the engine's `--max-num-seqs`)

the following scores and token stats are obtained:

| metric | value |
|---|---|
| resolved rate (pass@1, 1 epoch) | **0.782 (391 of 500)** |
| stderr | 0.019 |
| samples | 500 (500 instances × 1 epoch) |
| sample errors | 0 |
| message-limit hits (200 messages ≈ 100 turns) | 84 (of which 53 still passed on the state they had reached) |
| time-limit hits (14400 s) | 0 |
| turns truncated at per-turn max_tokens | 2 |
| samples with network access / that read the reference fix from git history | 0 (audited) |

| tokens / sample (cumulative over agent turns) | input | output | reasoning |
|---|---|---|---|
| mean | 2,878,947 | 34,034 | 27,251 |
| median | 2,095,990 | 26,994 | 21,100 |
| p99 | 9,061,933 | 97,765 | 83,752 |
| max | 12,307,594 | 118,327 | 106,353 |

Input tokens are cumulative over agent turns (history is resent each turn); assistant turns per
sample: median 51, mean 56, max 99. Reasoning tokens are a subset of output tokens and are 80% of
them. For reference, the GLM-5.3-Flash MXFP4xFP8 dir scored 0.748 (374 of 500) under the identical
protocol, images and limits (its card-consistent 76.2 anchors that protocol; a paired-difference
significance cannot be computed here because that run's per-sample log is not kept on this host).
Total run time 4 h 28 min at 32 concurrent samples on 8x H200. Audit: all 839 network-reaching tool
calls failed calls failed (DNS refused at the sandbox; pytest
banners read `Internet access disabled`); the agents' `git log --all` probes returned only pre-base
history — the official images' reachable tip is the image's own setup commit on top of the base —
verified per-image for the noisiest instances and by the GLM audit of the same image set (no leak).

## Patches for upstream

- **Solution leak in the default images:** `inspect_evals`' default Epoch AI images
  (`ghcr.io/epoch-research/swe-bench.eval.x86_64.<id>`) keep every release tag of the project, so the
  reference fix of an instance can be read offline (`git show <later tag>:<file>`), and `git log
  --all` can surface the fix commit. The official SWE-bench images, built with the current harness
  (remote removed, tags newer than the base commit deleted, unreachable objects pruned), are clean;
  this dir selects them with `-T image_name_template=...`. Reported upstream as
  [UKGovernmentBEIS/inspect_evals#2632](https://github.com/UKGovernmentBEIS/inspect_evals/issues/2632).
- `inspect_evals` declares `swebench>=3.0.15` but its scorer needs swebench < 5
  ([UKGovernmentBEIS/inspect_evals#2545](https://github.com/UKGovernmentBEIS/inspect_evals/issues/2545));
  the client venv pins `swebench==4.1.0`.
- inspect-ai 0.3.295's `vllm` provider fails with
  `AttributeError: 'VLLMAPI' object has no attribute '_client_requests'` (its lazy init defers the API
  constructor, but the retry machinery touches that attribute before the first generate). `run_eval.sh`
  works around it with `-M lazy_init=false`.
