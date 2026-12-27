<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# SparkModelBench Protocol 5 on three Sparks: SparkSeek `0.7.2` at engine pin `72c474029` (2026-12-27)

Full 7-lane non-portable [SparkModelBench](https://github.com/Enntity/sparkmodelbench)
Protocol-5 receipt (plus full 6/6 `DeepSeek-V4.1-Flash` capability probes and
unscored Protocol 5 preview diagnostics) for SparkSeek `0.7.2` serving
DeepSeek's published `deepseek-ai/DeepSeek-V4.1-Flash-1214` checkpoint lossless
as published on **three** NVIDIA DGX Sparks (GB10, 128 GB unified memory each,
384 GB total, governed by [Enntity/sparkgov](https://github.com/Enntity/sparkgov)
dynamic GPU boost, `2,042 MiB` `DISPLAY_FRM` display carveout reclaimed per
node) over a switchless 3-node dual-rail 200 Gb/s ConnectX-7 RoCE v2 open chain
(zero physical recabling from a 4-Spark ring).

- **Suite & protocol**: SparkModelBench Protocol 5 (`varied-v1` decode
  generator, suite commit `31583d714a5d`, comparison `sparkmodelbench-v1`,
  `native = true`, `exact` KV, `0` lossy flags, `0` harness errors,
  `portable = false`, `--effort low`, zero competing traffic)
- **Engine pin**: `Enntity/atlas` commit
  `72c47402979863d5d8ca9cc0f151752f5ac8d09c`, tree
  `3fd4993975c657dad503bdfc3b0aaf8dc912dc98`, branch
  `upstream/deepseek-v41-flash-1214` (Rust + SM121 CUDA 13.5)
- **Image**: `ghcr.io/enntity/atlas-sparkseek:0.7.2` (`b9d25f27a0fb`, manifest
  digest `sha256:60e4b73b82a0ffa2b1b7ff73dce9f394b97fa3c78f96fec30313831e64c2e811`,
  local image ID `sha256:0133cb309e897d935bfddec47b002f6f5113c0a61fe12746ce48c12328fb40be`)
- **Launch**: pure built-in `v0.7.2` defaults (`--world-size 3 --ep-size 3`,
  `ATLAS_RDMA_TOPOLOGY=chain`, `--max-prefill-tokens 32768`,
  `--max-seq-len 1048576`, `--max-num-seqs 16`, `--max-batch-size 16`,
  `--gpu-memory-utilization 0.97`, `--speculative --num-drafts 15`, zero env
  overrides; `213,029` agreed KV blocks = `3.41M` live KV tokens).

## What changed in `v0.7.2`

- **Batched on-GPU BF16 sampling (`sample_bf16_batch`)**: replaces per-row CPU
  logit download + sort on the verify path with a fused 1-CTA-per-row SM121
  CUDA kernel (`32.8–39.5 µs` across `R=1..32` at `V=129,280`, `14.4 µs` with
  an XGrammar bitmask), supporting temperature, `top_p`, `top_k`, and XGrammar
  bitmask constraints directly on device BF16 logits.
- **Overlapped speculative XGrammar bitmasks**: computes `K` speculative
  grammar bitmasks concurrently on the host in parallel with target forward
  verification (and passes drafts into single-sequence verify steps), then
  applies them on GPU with zero CPU logit round-trips.
- **Single-gather TP `head_shares` unpack (`head_shares_unpack_bf16`)**:
  replaces per-row TP logit scatter/copies with a single fused GPU gather
  kernel (`13.5 µs`, bit-exact) directly into contiguous BF16 verify logits.
- **Zero-alloc CPU fallback & `HeadPick` hold-off**: eliminates per-step
  `Vec<f32>` heap churn (`minflt/s` reduced from `63k–75k/s` to `~0/s`) with a
  thread-local fast nucleus sampler, prefix-stop verification, default-on
  parallel Phase 1, and per-step `HeadPick` row accumulation.

## `v0.7.2` TP=3 vs `v0.7.1` TP=3 (Protocol 5)

| Metric | 3× `v0.7.1` (`d6ba9ec74`, Protocol 5) | 3× `v0.7.2` (`72c474029`, Protocol 5) |
|---|---:|---:|
| **Stock Sampling (`t=1.0, p=1.0`, preview)** | 55.36 tok/s (`59.76 ms` gap p99) | **79.56 tok/s (`+43.7%`, `56.69 ms` gap p99)** |
| **Sampled Concurrency (`t=1.0, p=1.0`, preview)** | — | **C1: 64.75 / C16: 198.38 (`1.00` fairness) / C32: 192.74 (`0.99`)** |
| **Capabilities (`DeepSeek-V4.1-Flash`)** | **6 / 6** | **6 / 6 (`text`, `chat`, `tools`, `reasoning`, `context` 1M, `vision`)** |
| **API Compliance (preview)** | **11 / 11 (100%)** | **11 / 11 (100%)** |
| **RigMark Quality** | **12 / 12** (`statement-redact` 294.9 s) | **11 / 12** (`statement-redact` hit 300 s cap; 12/12 on 4× in 142.3 s) |
| **Decode · Code** (5/5 gates, `varied-v1`) | 91.96 tok/s | **92.73 tok/s** |
| **Decode · Prose** (5/5 gates, `varied-v1`) | **65.30 tok/s** | 61.86 tok/s |
| **Decode · Structured** (5/5 gates, `varied-v1`) | 124.16 tok/s | **125.35 tok/s** |
| **Cold Prefill · 8K / 32K / 64K / 131K / 262K** | 10.0K / 12.3K / 12.4K / 12.5K / 12.6K | **10.35K / 12.49K / 12.52K / 12.55K / 12.51K** |
| **Warm Marconi Replay · 8K–262K** | 0.033–0.311 s (`246K–1.16M tok/s`) | **0.009–0.420 s (`624K–3.87M tok/s`, 100% exact `cached_tokens`)** |
| **Concurrency · C1 / C2 / C4 / C8** (agg tok/s) | 72.2 / 104.0 / 145.5 / **204.7** | **73.8 / 110.0 (+5.8%) / 148.2 / 200.2** |
| **Staggered C4** (median wall / max gap) | 19.74 s (`1.46–1.48 s` gap) | **19.56 s (`1.46–1.47 s` gap)**, 100% full streams |
| **2-Hop Needles** (16K–131K) | 24 / 24 (`83.61 s`) | **24 / 24 (`82.43 s`)** |
| **Prompt NLL** (short / 32K / overall) | 1.29782 / 0.55395 / 0.87240 (0 NaN) | **1.29734 / 0.55465 / 0.87259** (0 NaN) |

## Non-greedy & `json_object` grammar scaling on 3× DGX Spark

Measured on the same uninterrupted `v0.7.2` TP=3 process (`max_tokens=128`,
thinking off, pure built-in defaults):

| Mode | C=1 (agg tok/s) | C=2 (agg tok/s) | C=4 (agg tok/s) | C=8 (agg tok/s) | `minflt/s` |
|---|---:|---:|---:|---:|---:|
| Greedy (`t=0`) | 57.0 | 85.3 | 132.0 | 195.6 | 0.0 |
| Sampled tools (`t=0.7, p=1.0`) | 49.6 | 92.5 | 128.4 | 173.2 | 0.0 |
| Sampled chat (`t=0.7, p=0.95`) | 56.6 | 86.7 | 119.5 | 176.0 | 0.0 |
| `json_object` grammar (`t=0.2, p=0.95`, 100% valid JSON) | **58.7** | **119.4** | **150.8** | **204.3** | 0.0 |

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
