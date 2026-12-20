<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# SparkModelBench on three Sparks: SparkSeek `0.6.5` at engine pin `57d1103db` (2026-12-20)

Official full 7-lane non-portable [SparkModelBench](https://github.com/Enntity/sparkmodelbench)
receipt for SparkSeek `0.6.5` serving DeepSeek's published
`deepseek-ai/DeepSeek-V4.1-Flash-1214` checkpoint lossless as published on
**three** NVIDIA DGX Sparks (GB10, 128 GB unified memory each, 384 GB total,
governed by [Enntity/sparkgov](https://github.com/Enntity/sparkgov) `v0.1.3`
`balanced` profile with dynamic GPU boost and `2,205 MHz` safe clamp floor,
`2,042 MiB` `DISPLAY_FRM` display carveout reclaimed per node) over a
switchless 3-node dual-rail ConnectX-7 RoCE v2 open chain (zero physical
recabling from a 4-Spark ring).

- **Published leaderboard run**: `deepseek-v41-flash-1214-sparkseek-v065-tp3`
  (tier `tp3-384gb`, SparkIndex **`83.9 / 100`**, `#2` overall on TP=3, up from
  `83.5` in `v0.6.0` and `81.8` in `v0.5.0`; `native = true`, `0` lossy flags,
  `0` harness errors, `portable = false`, `--effort low`)
- **Engine pin**: `Enntity/atlas` commit `57d1103db66a6c0772061afaf5d1b343b6b78c74`,
  tree `4794c3d5e4a14c28ea71fa2a5ffe65c1be9f9244`, branch
  `upstream/deepseek-v41-flash-1214` ([Atlas-Inf/atlas#529](https://github.com/Atlas-Inf/atlas/pull/529))
- **Image**: `ghcr.io/enntity/atlas-sparkseek:0.6.5` (`63c6ffc1fd2e`, digest
  `sha256:657507447866f1f31a635ad8f50bc5a42dce3d4c93219d6c5d2987302a951784`)
- **Launch**: `install/serve.py` TP=3 defaults (`--world-size 3 --ep-size 3`,
  `ATLAS_RDMA_TOPOLOGY=chain`, `--max-prefill-tokens 32768`, `--max-seq-len 1048576`,
  `--max-num-seqs 16`, `--max-batch-size 16`, `--gpu-memory-utilization 0.97`,
  `--speculative --num-drafts 7`, `--enable-prefix-caching`,
  `--ssm-cache-slots 256`, `--tool-call-parser deepseek_v41`,
  `--tool-max-tokens 65536`, `--request-timeout 0`, `16 GiB` O_DIRECT NVMe
  Marconi spill tier, `512`/`1024` LRU piecewise CUDA graphs, `262K` Engram
  cache, `6144` C4 decode-share chunk, `1:7,2:7,4:5,8:5,16:2` MTP ladder, and
  native `MODEL.toml` core presets with GPU-argmax `<think>` fast path under the
  5-repeat think-loop watchdog).
- **`sparkgov v0.1.3` 1 Hz 3-node telemetry (24m39s wall, 0 crashes, 0 Xids, 0 power-offs)**:
  - Rank 0: `90.1%` unlocked, `2,437 MHz` med SM, `85.8 W` peak, `83.0 °C` GPU / `92.5 °C` TSOC, `5` clamps, `0` panics, `min_cap = 2,235 MHz`
  - Rank 1: `87.5%` unlocked, `2,522 MHz` med SM, `84.3 W` peak, `82.0 °C` GPU / `93.7 °C` TSOC, `10` clamps, `10` panics, `min_cap = 2,205 MHz`
  - Rank 2: `92.9%` unlocked, `2,470 MHz` med SM, `86.2 W` peak, `83.0 °C` GPU / `89.5 °C` TSOC, `6` clamps, `0` panics, `min_cap = 2,355 MHz`

## `v0.6.5` (`sparkgov v0.1.3`) vs `v0.6.0` (`2,200 MHz` cap) on 3 Sparks, and vs 4 Sparks

| Metric | 3× `v0.6.0` (`2,200 MHz`) | 3× `v0.6.5` (`sparkgov v0.1.3`) | 4× Ring (`fbcf7d9d0`) | 3× `v0.6.5` / 4× |
|---|---:|---:|---:|---:|
| **SparkIndex** | 83.5 / 100 | **83.9 / 100** (`#2` TP=3) | 91.4 / 100 | **91.8%** |
| **Decode · Code** (5/5 gates) | 92.25 tok/s | **92.95 tok/s** (peak 112.4) | 117.81 tok/s | **78.9%** |
| **Decode · Prose** (5/5 gates) | 60.10 tok/s | **60.97 tok/s** (peak 85.3) | 75.47 tok/s | **80.8%** |
| **Decode · Structured** (5/5 gates) | 125.25 tok/s | **126.08 tok/s** (peak 128.7) | 161.12 tok/s | **78.3%** |
| **Cold Prefill · 8K / 32K / 64K / 131K / 262K** | 8.8K / 11.4K / 11.6K / 11.6K / 11.4K | **8.7K / 11.8K / 12.0K / 12.0K / 11.7K** | 10.5K / 13.9K / 14.4K / 14.4K / 14.2K | **82.5%–84.6%** |
| **Warm Marconi Replay · 8K–262K** | 0.009–0.156 s | **0.10–0.20 s** (`79.7K–1.28M tok/s`) | 0.08–0.29 s | full `6.0/6.0` pts |
| **Concurrency · C1 / C2 / C4 / C8** (agg) | 61.2 / 97.9 / 142.9 / 193.9 | **67.3 / 100.7 / 144.6 / 205.2** | 82.4 / 132.6 / 185.1 / 260.7 | **75.9%–81.6%** |
| **Staggered C4** (median wall / max gap) | 21.28 s (0.74–1.32 s) | **21.54 s (`0.70–0.72 s` gap)** | 17.15 s (0.58 s) | **79.6%** |
| **RigMark Quality** | 10 / 12 | **10 / 12** (all 4 coding suites) | 10 / 12 | **100%** |
| **2-Hop Needles** (16K–131K) | 24 / 24 (105.86 s) | **24 / 24 (`79.27 s`)** | 24 / 24 (66.17 s) | **100%** |
| **Prompt NLL** (short / 32K / overall) | 1.29446 / 0.55468 / 0.87138 | **1.29535 / 0.55606 / 0.87255** (0 NaN) | 1.29915 / 0.55530 / 0.87374 | exact parity |

## Files

- `raw/`: unedited SparkModelBench receipts (`CARD.md`, `result.json`,
  `rigmark.json`, `rigmark.card.txt`, `prefill-*.json`, `c4-*.json`,
  `concurrency.json`, `fidelity.json`, `needles.json`, `quality/*.json`,
  `SHA256SUMS`).
