<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# SparkModelBench Protocol 5 on four Sparks: SparkSeek `0.7.2` at engine pin `72c474029` (2026-12-27)

Full 7-lane non-portable [SparkModelBench](https://github.com/Enntity/sparkmodelbench)
Protocol-5 receipt (plus full 6/6 `DeepSeek-V4.1-Flash` capability probes and
unscored Protocol 5 preview diagnostics) for SparkSeek `0.7.2` serving
DeepSeek's published `deepseek-ai/DeepSeek-V4.1-Flash-1214` checkpoint lossless
as published on **four** NVIDIA DGX Sparks (GB10, 128 GB unified memory each,
512 GB total, governed by [Enntity/sparkgov](https://github.com/Enntity/sparkgov)
dynamic GPU boost, `2,042 MiB` `DISPLAY_FRM` display carveout reclaimed per
node) over a switchless 4-node dual-rail 200 Gb/s ConnectX-7 RoCE v2 closed
ring.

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
- **Launch**: pure built-in `v0.7.2` defaults (`--world-size 4 --ep-size 4`,
  `ATLAS_RDMA_TOPOLOGY=ring`, `--max-prefill-tokens 32768`,
  `--max-seq-len 1048576`, `--max-num-seqs 16`, `--max-batch-size 16`,
  `--speculative --num-drafts 15`, zero env overrides; `905,144` KV blocks =
  `14.48M` max KV tokens).

## `v0.7.2` TP=4 (Protocol 5) vs `v0.7.0` TP=4 (Protocol 4)

Protocol 5 switches the decode lane to the `varied-v1` prompt generator and
adds the 6-check capability probe suite (`capabilities.json`); prefill,
concurrency, staggered C4, 2-hop needles, prompt NLL, and RigMark Quality use
the same workloads.

| Metric | 4× `v0.7.0` (`d6f367672`, Protocol 4) | 4× `v0.7.2` (`72c474029`, Protocol 5) |
|---|---:|---:|
| **RigMark Quality** | **12 / 12 (perfect)** | **12 / 12 (perfect)** (`statement-redact` in `142.3 s`) |
| **Capabilities (`DeepSeek-V4.1-Flash`)** | — | **6 / 6 (`text`, `chat`, `tools`, `reasoning`, `context` 1M, `vision`)** |
| **API Compliance (preview)** | — | **11 / 11 (100%)** |
| **Stock Sampling (`t=1.0, p=1.0`, preview)** | — | **96.91 tok/s** (`44.00 ms` gap p99; C1 `101.25`, C16 `253.53`, C32 `244.64`) |
| **Decode · Code** (5/5 gates) | 122.79 tok/s (P4) | **118.98 tok/s** (P5 `varied-v1`) |
| **Decode · Prose** (5/5 gates) | 79.30 tok/s (P4) | **80.44 tok/s** (P5 `varied-v1`) |
| **Decode · Structured** (5/5 gates) | 162.56 tok/s (P4) | **160.14 tok/s** (P5 `varied-v1`) |
| **Cold Prefill · 8K / 32K / 64K / 131K / 262K** | 12.8K / 15.9K / 16.4K / 16.3K / 16.0K | **12.98K / 15.97K / 16.52K / 14.96K / 14.89K** |
| **Warm Marconi Replay · 8K–262K** | 0.008–0.137 s (`1.09M–3.43M tok/s`) | **0.007–0.130 s (`1.13M–3.85M tok/s`, peak `4.11M`, 100% exact `cached_tokens`)** |
| **Concurrency · C1 / C2 / C4 / C8** (agg tok/s) | 93.0 / 137.9 / 189.0 / 255.7 | **87.8 / 129.5 / 181.5 / 256.4** |
| **Staggered C4** (median wall / max gap) | 15.81 s (`1.15–1.17 s` gap) | **15.92 s** (best `15.50 s`, `1.16–1.75 s` gap, 100% full streams) |
| **2-Hop Needles** (16K–131K) | 24 / 24 (`55.22 s`) | **24 / 24 (`56.13 s`)** |
| **Prompt NLL** (short / 32K / overall) | 1.29602 / 0.55511 / 0.87229 (0 NaN) | **1.29554 / 0.55369 / 0.87128** (0 NaN) |

## Non-greedy & `json_object` grammar scaling on 4× DGX Spark

Measured on the same uninterrupted `v0.7.2` TP=4 process (`max_tokens=128`,
thinking off, pure built-in defaults):

| Mode | C=1 (agg tok/s) | C=2 (agg tok/s) | C=4 (agg tok/s) | C=8 (agg tok/s) |
|---|---:|---:|---:|---:|
| Greedy (`t=0`) | 67.9 | 105.3 | 164.4 | 240.4 |
| Sampled tools (`t=0.7, p=1.0`) | **72.1** | **112.2** | 151.1 | 221.6 |
| Sampled chat (`t=0.7, p=0.95`) | **68.5** | **107.3** | **165.2** | 220.8 |
| `json_object` grammar (`t=0.2, p=0.95`, 100% valid JSON) | **68.1** | **118.8** | **196.5** | **258.4** |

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
