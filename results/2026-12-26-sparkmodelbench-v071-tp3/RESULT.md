<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# SparkModelBench Protocol 5 on three Sparks: SparkSeek `0.7.1` at engine pin `d6ba9ec74` (2026-12-26)

Full 7-lane non-portable [SparkModelBench](https://github.com/Enntity/sparkmodelbench)
Protocol-5 receipt (plus full 6/6 `DeepSeek-V4.1-Flash` capability probes) for
SparkSeek `0.7.1` serving DeepSeek's published
`deepseek-ai/DeepSeek-V4.1-Flash-1214` checkpoint lossless as published on
**three** NVIDIA DGX Sparks (GB10, 128 GB unified memory each, 384 GB total,
governed by [Enntity/sparkgov](https://github.com/Enntity/sparkgov) dynamic GPU
boost, `2,042 MiB` `DISPLAY_FRM` display carveout reclaimed per node) over a
switchless 3-node dual-rail 200 Gb/s ConnectX-7 RoCE v2 open chain (zero
physical recabling from a 4-Spark ring).

- **Suite & protocol**: SparkModelBench Protocol 5 (`varied-v1` decode
  generator, suite commit `37fb27adbbcf`, comparison `sparkmodelbench-v1`,
  `native = true`, `exact` KV, `0` lossy flags, `0` harness errors,
  `portable = false`, `--effort low`, zero competing traffic)
- **Engine pin**: `Enntity/atlas` commit
  `d6ba9ec74bcaf2c903414f665ec82dcc491d0184`, tree
  `22cbc64e1769ac2b058a9ef25e9a09caad24a57a`, branch
  `upstream/deepseek-v41-flash-1214` (Rust + SM121 CUDA 13.5)
- **Image**: `ghcr.io/enntity/atlas-sparkseek:0.7.1` (`52fa2f4bcd71`, manifest
  digest `sha256:964a1fee8984c07f39a8587974be40c700ca917ba0f291a91d4de682908abecc`,
  local image ID `sha256:bf31d8329bf5598637ea095f7183f66f55ec1e3c89a6d0e439cbbf2943e4d782`)
- **Launch**: pure built-in `v0.7.1` defaults (`--world-size 3 --ep-size 3`,
  `ATLAS_RDMA_TOPOLOGY=chain`, `--max-prefill-tokens 32768`,
  `--max-seq-len 1048576`, `--max-num-seqs 16`, `--max-batch-size 16`,
  `--gpu-memory-utilization 0.97`, `--speculative --num-drafts 15`, zero env
  overrides; `0.28 GB` upfront fixed-state reservation, `210,985` agreed KV
  blocks = `3.38M` live KV tokens).

## What changed in `v0.7.1`

- **Forced DSML tool calling**: honors OpenAI `tool_choice: "required"` and
  named function choices (`{"type":"function","function":{"name":...}}`) via
  xgrammar DSML grammar constraints (with UTF-8, whitespace, and tag-cache
  fixes, returning HTTP 400 when a parser lacks grammar support).
- **Exact-leaf Marconi cached-token usage**: `/v1/chat/completions` and
  `/v1/completions` now report exact `usage.prompt_tokens_details.cached_tokens`
  for exact-hit direct Marconi prefix-cache resumes (`8192/8192` through
  `262144/262144` across all five warm prefill replay depths).
- **Up to 64 concurrent sequence slots (`--slots 16|32|64`, default `16`) and
  `--busy-chunk 4096|8192|16384` (default `16384`)**: lazy compressed-KV slab
  allocation (`SeqState::alloc_lazy`), upfront fixed-state KV budget
  reservation, widened `layer_multi_graph` / `mtp_accept_debug` bounds to 64,
  and routing `>16`-seq `decode_batch` through `forward_multi_seq_rows` so
  wide simultaneous bursts (`17..64` sequences) stay bit-exact.

## `v0.7.1` TP=3 (Protocol 5) vs `v0.7.0` TP=3 (Protocol 4)

Protocol 5 switches the decode lane to the `varied-v1` prompt generator and
adds the 6-check capability probe suite (`capabilities.json`); prefill,
concurrency, staggered C4, 2-hop needles, prompt NLL, and RigMark Quality use
the same workloads.

| Metric | 3× `v0.7.0` (`d6f367672`, Protocol 4) | 3× `v0.7.1` (`d6ba9ec74`, Protocol 5) |
|---|---:|---:|
| **RigMark Quality** | 11 / 12 | **12 / 12 (perfect)** |
| **Capabilities (`DeepSeek-V4.1-Flash`)** | — | **6 / 6 (`text`, `chat`, `tools`, `reasoning`, `context` 1M, `vision`)** |
| **Decode · Code** (5/5 gates) | 93.09 tok/s (P4) | **91.96 tok/s** (P5 `varied-v1`, peak 95.1) |
| **Decode · Prose** (5/5 gates) | 60.49 tok/s (P4) | **65.30 tok/s** (P5 `varied-v1`, peak 79.4) |
| **Decode · Structured** (5/5 gates) | 126.56 tok/s (P4) | **124.16 tok/s** (P5 `varied-v1`, peak 125.2) |
| **Cold Prefill · 8K / 32K / 64K / 131K / 262K** | 10.3K / 12.5K / 12.4K / 12.6K / 12.6K | **10.0K / 12.3K / 12.4K / 12.5K / 12.6K** |
| **Warm Marconi Replay · 8K–262K** | 0.007–0.229 s | **0.033–0.311 s** (`246K–1.16M tok/s`, **100% exact `cached_tokens`**) |
| **Concurrency · C1 / C2 / C4 / C8** (agg tok/s) | 69.4 / 101.9 / 143.0 / 199.0 | **72.2 / 104.0 / 145.5 / 204.7** |
| **Staggered C4** (median wall / max gap) | 19.39 s (`1.45–1.46 s` gap) | **19.74 s (`1.46–1.48 s` gap)**, 100% full streams |
| **2-Hop Needles** (16K–131K) | 24 / 24 (`83.66 s`) | **24 / 24 (`83.61 s`)** |
| **Prompt NLL** (short / 32K / overall) | 1.29486 / 0.55390 / 0.87111 (0 NaN) | **1.29782 / 0.55395 / 0.87240** (0 NaN) |

## Additional `v0.7.1` verification on 3× DGX Spark

- **64-slot opt-in verification (`--slots 64 --drafts 15`, TP=3)**: booted
  cleanly with `1.12 GB` upfront fixed-state reservation and `180,909` KV
  blocks (`2.89M` live KV tokens, zero OOM). Simultaneous unique-prompt bursts
  returned **16/16** (`272.5 tok/s`), **17/17** (`322.5 tok/s`), **24/24**
  (`378.7 tok/s`), **32/32** (`412.9 tok/s`), and **64/64** exact in `4.29 s`
  (`447.8 tok/s` aggregate); simultaneous 64-way arithmetic burst returned
  **64/64** exact; simultaneous 32-way forced `tool_choice: "required"` burst
  (prompts explicitly instructing the model not to call tools) returned
  **32/32** valid structured DSML tool calls.
- **Unscored Protocol 5 preview diagnostics (default `--slots 16`, TP=3)**:
  - **API & full-feature compliance (`compliance`)**: **11/11 (100%)** passed
    (`text`, `chat`, `tools`, `streaming_tools`, `reasoning`,
    `thinking_toggle`, `vision`, `context` 1M, `structured`, `completions`,
    `cached_tokens`).
  - **Repeatability (`determinism`)**: `4/4` repeat-identical (`100%`),
    `prefix_cache_verified: true`, `0/6` batch-invariant, `0/4`
    prefix-invariant.
  - **Non-greedy sampling (`temperature=1.0, top_p=1.0`)**: `55.36 tok/s`,
    `gap_p99 = 59.76 ms` (under 60 ms SLO), `temp0_repeats: true`,
    `sampled_diverse: true`, C4 fairness `0.994`.
  - **Pacing (`0.25 / 0.75 / 1.5` req/s)**: `2/2`, `19/19`, `32/32` completed;
    `54.85 ms` `gap_p99` (`0%` long pauses) at `0.25` req/s; `827 / 866 ms`
    `gap_p99` at `0.75 / 1.5` req/s under 4K prefills.
  - **Prefill-stall (`4 / 8 / 16` decode streams + 16K cold prefill)**:
    `1.51–1.54 s` decode `p99` stall at 4 and 8 streams (`2.65 s` probe `p50`
    vs `0.53–0.55 s` control); slot saturation at 16 streams (`14.85 s`
    control / `16.53 s` stall).
  - **DeepSeek-V4.1 BOS sink (`bos_sink`, unscored)**: `31/80` broken
    short-greeting replies (`7/16` greedy, `23/48` thinking off, `8/32`
    thinking on, `0` errors) — expected behavior of unmodified
    DeepSeek-V4.1-Flash-1214 weights under exact reference math.

## Attribution

Independent clean-room implementation in `Enntity/atlas` (AGPL-3.0-only),
informed by DeepSeek's reference implementation (MIT), D-Cut
(`arXiv:2607.14647`), `knapcio/ds41-fast`, `christopherowen/spark-ds41f` and
Christopher Owen's 64-sequence draft suggestion (`Enntity/atlas#63`),
`NVIDIA/hyperflare-inference`, `ALDRISE Engine DSV41`, `Bonelli Systems Pico`,
Alex Ellis / OpenFaaS Ltd (`RigMark` & `RigMark Quality`), and
`Enntity/sparkgov`.

## Files

- `raw/`: unedited SparkModelBench Protocol 5 receipts (`CARD.md`,
  `result.json`, `capabilities.json`, `rigmark.json`, `prefill-*.json`,
  `c4-*.json`, `concurrency.json`, `fidelity.json`, `needles.json`,
  `quality/*.json`, `SHA256SUMS`).
- `SHA256SUMS`: SHA-256 checksums covering every file in `raw/`.
