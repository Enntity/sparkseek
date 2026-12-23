<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# SparkModelBench on four Sparks: SparkSeek `0.7.0` at engine pin `d6f367672` (2026-12-23)

Official full 7-lane non-portable [SparkModelBench](https://github.com/Enntity/sparkmodelbench)
Protocol-4 receipt for SparkSeek `0.7.0` serving DeepSeek's published
`deepseek-ai/DeepSeek-V4.1-Flash-1214` checkpoint lossless as published on
**four** NVIDIA DGX Sparks (GB10, 128 GB unified memory each, 512 GB total,
kernel `7.0.0-1027-nvidia`, governed by [Enntity/sparkgov](https://github.com/Enntity/sparkgov)
dynamic GPU boost, `2,042 MiB` `DISPLAY_FRM` display carveout reclaimed per
node) over a switchless 4-node dual-rail 200 Gb/s ConnectX-7 RoCE v2 closed
ring.

- **Published leaderboard run**: `deepseek-v41-flash-1214-sparkseek-v070-tp4`
  (tier `tp4-512gb`, Protocol-4 SparkIndex **`91.7 / 100`**, **`12/12` perfect
  RigMark Quality**, `+5.4` over `v0.5.0`/`fbcf7d9d0` `86.3`, ahead of
  `spark-ds41f` `91.1`, `aldrise-v2` `90.9`, and `flare-v075` `90.0`; `#1`
  among open-source zero-conversion as-shipped engines; `native = true`,
  `exact` KV, `0` lossy flags, `0` harness errors, `portable = false`,
  `--effort low`)
- **Engine pin**: `Enntity/atlas` commit `d6f367672bf3877aeddd3c3ca8f224a806488913`,
  tree `4d85be4a8ba9d05e5640b53db99770b2841669b9`, branch
  `upstream/deepseek-v41-flash-1214` (Rust + SM121 CUDA 13.5)
- **Image**: `ghcr.io/enntity/atlas-sparkseek:0.7.0` (`25663c2a8c89`, digest
  `sha256:5c0e9e84d8aa0db19753fbc05395bfad0e607f89b73d8508761a65e355ac8368`)
- **Launch**: pure built-in `v0.7.0` defaults (`--world-size 4 --ep-size 4`,
  `ATLAS_RDMA_TOPOLOGY=ring`, `--max-prefill-tokens 32768`, `--max-seq-len 1048576`,
  `--max-num-seqs 16`, `--max-batch-size 16`, `--speculative --num-drafts 15`,
  zero env overrides): CUDA 13.5 SM121 build, 4-band `PM_BAND_M=8320` 1-pass
  `w2_direct_nt5` + `sh_w2_data pm_cp16` L2-banded prefill MoE, dense L1 `nc256`
  L2 prefetch and balanced PDL scheduling, MXFP6 draft LM head, `C=2..4`
  per-sequence gate + `C=5..8` D-Cut (`ratio=0.25`, `min_seqs=5`,
  `1:15,2:5,4:3,8:5,16:3` ladder), `16K` C4 decode-share chunk, calibrated TP=4
  verify cost (`18.5,1.35,1.7,2.8` / `18.5,1.35`), reversible 1-bit compact L3
  expert scales, `9.08M` live KV tokens (`567,392` blocks), GPU-argmax `<think>`
  fast path, native `MODEL.toml` core presets, and exact Marconi prefix caching
  with direct resume.

## `v0.7.0` TP=4 vs prior `v0.5.0` (`fbcf7d9d0`) TP=4 (Protocol 4)

| Metric | 4× `v0.5.0` (`fbcf7d9d0`, `2,200 MHz`) | 4× `v0.7.0` (`d6f367672`, `sparkgov`) | Delta |
|---|---:|---:|---:|
| **SparkIndex** (Protocol 4) | 86.3 / 100 | **91.7 / 100** | **+5.4 pts** |
| **RigMark Quality** (Protocol 4) | 10 / 12 | **12 / 12 (perfect)** | **+2 tasks** |
| **Decode · Code** (5/5 gates) | 117.81 tok/s | **122.79 tok/s** (peak 147.7) | **+4.2%** |
| **Decode · Prose** (5/5 gates) | 75.47 tok/s | **79.30 tok/s** (peak 99.1) | **+5.1%** |
| **Decode · Structured** (5/5 gates) | 161.12 tok/s | **162.56 tok/s** (peak 168.3) | **+0.9%** |
| **Cold Prefill · 8K / 32K / 64K / 131K / 262K** | 10.5K / 13.9K / 14.4K / 14.4K / 14.2K | **12.8K / 15.9K / 16.4K / 16.3K / 16.0K** | **+12.8%–22.5%** |
| **Warm Marconi Replay · 8K–262K** | 0.08–0.29 s | **0.008–0.137 s** (`1.09M–3.43M tok/s`) | full `6.0/6.0` pts |
| **Concurrency · C1 / C2 / C4 / C8** (agg) | 82.4 / 132.6 / 185.1 / 260.7 | **93.0 / 137.9 / 189.0 / 255.7** | **+12.9% C1, +4.0% C2, +2.1% C4** |
| **Staggered C4** (median wall / max gap) | 17.15 s (`0.58 s` gap) | **15.81 s (`1.15–1.17 s` gap)** | **-7.8% wall** |
| **2-Hop Needles** (16K–131K) | 24 / 24 (`66.17 s`) | **24 / 24 (`55.22 s`)** | **-16.5% wall** |
| **Prompt NLL** (short / 32K / overall) | 1.29915 / 0.55530 / 0.87374 | **1.29602 / 0.55511 / 0.87229** (0 NaN) | exact parity |

## Attribution

Independent clean-room implementation in `Enntity/atlas` (AGPL-3.0-only),
informed by DeepSeek's reference implementation (MIT), D-Cut
(`arXiv:2607.14647`), `knapcio/ds41-fast`, `christopherowen/spark-ds41f`,
`NVIDIA/hyperflare-inference`, `ALDRISE Engine DSV41`, `Bonelli Systems Pico`,
Alex Ellis / OpenFaaS Ltd (`RigMark` & `RigMark Quality`), and
`Enntity/sparkgov`.

## Files

- `raw/`: unedited SparkModelBench receipts (`CARD.md`, `result.json`,
  `rigmark.json`, `rigmark.card.txt`, `prefill-*.json`, `c4-*.json`,
  `concurrency.json`, `fidelity.json`, `needles.json`, `quality/*.json`,
  `SHA256SUMS`).
- `SHA256SUMS`: SHA-256 checksums covering every file in `raw/`.
