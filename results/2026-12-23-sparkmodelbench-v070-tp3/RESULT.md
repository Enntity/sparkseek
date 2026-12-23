<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# SparkModelBench on three Sparks: SparkSeek `0.7.0` at engine pin `d6f367672` (2026-12-23)

Official full 7-lane non-portable [SparkModelBench](https://github.com/Enntity/sparkmodelbench)
Protocol-4 receipt for SparkSeek `0.7.0` serving DeepSeek's published
`deepseek-ai/DeepSeek-V4.1-Flash-1214` checkpoint lossless as published on
**three** NVIDIA DGX Sparks (GB10, 128 GB unified memory each, 384 GB total,
kernel `7.0.0-1027-nvidia`, governed by [Enntity/sparkgov](https://github.com/Enntity/sparkgov)
dynamic GPU boost, `2,042 MiB` `DISPLAY_FRM` display carveout reclaimed per
node) over a switchless 3-node dual-rail 200 Gb/s ConnectX-7 RoCE v2 open chain
(zero physical recabling from a 4-Spark ring).

- **Published leaderboard run**: `deepseek-v41-flash-1214-sparkseek-v070-tp3`
  (tier `tp3-384gb`, Protocol-4 SparkIndex **`82.6 / 100`**, `#2` overall on
  TP=3, `#1` among zero-conversion as-shipped engines, `#1` on 2-hop chain;
  `+1.4` over `v0.6.5` `81.2` and `+1.4` over `spark-ds41f` / `flare-v075`
  `81.2`; `native = true`, `exact` KV, `0` lossy flags, `0` harness errors,
  `portable = false`, `--effort low`)
- **Engine pin**: `Enntity/atlas` commit `d6f367672bf3877aeddd3c3ca8f224a806488913`,
  tree `4d85be4a8ba9d05e5640b53db99770b2841669b9`, branch
  `upstream/deepseek-v41-flash-1214` (Rust + SM121 CUDA 13.5)
- **Image**: `ghcr.io/enntity/atlas-sparkseek:0.7.0` (`25663c2a8c89`, digest
  `sha256:5c0e9e84d8aa0db19753fbc05395bfad0e607f89b73d8508761a65e355ac8368`)
- **Launch**: pure built-in `v0.7.0` defaults (`--world-size 3 --ep-size 3`,
  `ATLAS_RDMA_TOPOLOGY=chain`, `--max-prefill-tokens 32768`, `--max-seq-len 1048576`,
  `--max-num-seqs 16`, `--max-batch-size 16`, `--gpu-memory-utilization 0.97`,
  `--speculative --num-drafts 15`, zero env overrides): CUDA 13.5 SM121 build,
  4-band `PM_BAND_M=8320` 1-pass `w2_direct_nt5` + `sh_w2_data pm_cp16`
  L2-banded prefill MoE, dense L1 `nc256` L2 prefetch and balanced PDL
  scheduling, MXFP6 draft LM head, `C=2..4` per-sequence gate + `C=5..8` D-Cut
  (`ratio=0.25`, `min_seqs=5`, `1:15,2:5,4:3,8:5,16:3` ladder), `16K` C4
  decode-share chunk, calibrated TP=3 verify cost (`24.0,1.8,2.2,3.8` /
  `24.0,1.8`), reversible 1-bit compact L3 expert scales, `3.91M` live KV
  tokens (`244,356` blocks), and exact Marconi prefix caching with direct
  resume.

## `v0.7.0` TP=3 vs `v0.6.5` TP=3 and `v0.7.0` TP=4 (Protocol 4)

| Metric | 3× `v0.6.5` (`57d1103db`) | 3× `v0.7.0` (`d6f367672`) | 4× `v0.7.0` (`d6f367672`) | 3× / 4× (`v0.7.0`) |
|---|---:|---:|---:|---:|
| **SparkIndex** (Protocol 4) | 81.2 / 100 | **82.6 / 100** (`#2` TP=3, `+1.4`) | **91.7 / 100** (`+5.4` vs `v0.5.0`) | **90.1%** |
| **Decode · Code** (5/5 gates) | 92.95 tok/s | **93.09 tok/s** (peak 116.6) | **122.79 tok/s** (peak 147.7) | **75.8%** |
| **Decode · Prose** (5/5 gates) | 60.97 tok/s | **60.49 tok/s** (peak 65.5) | **79.30 tok/s** (peak 99.1) | **76.3%** |
| **Decode · Structured** (5/5 gates) | 126.08 tok/s | **126.56 tok/s** (peak 127.9) | **162.56 tok/s** (peak 168.3) | **77.9%** |
| **Cold Prefill · 8K / 32K / 64K / 131K / 262K** | 8.7K / 11.8K / 12.0K / 12.0K / 11.7K | **10.3K / 12.5K / 12.4K / 12.6K / 12.6K** | **12.8K / 15.9K / 16.4K / 16.3K / 16.0K** | **75.9%–80.1%** |
| **Warm Marconi Replay · 8K–262K** | 0.10–0.20 s | **0.007–0.229 s** (`1.12M–3.87M tok/s`) | **0.008–0.137 s** (`1.09M–3.43M tok/s`) | full `6.0/6.0` pts |
| **Concurrency · C1 / C2 / C4 / C8** (agg) | 67.3 / 100.7 / 144.6 / 205.2 | **69.4 / 101.9 / 143.0 / 199.0** | **93.0 / 137.9 / 189.0 / 255.7** | **73.9%–77.8%** |
| **Staggered C4** (median wall / max gap) | 21.54 s (`0.70–0.72 s` gap) | **19.39 s (`1.45–1.46 s` gap)** | **15.81 s (`1.15–1.17 s` gap)** | **81.5%** |
| **RigMark Quality** (Protocol 4) | 11 / 12 | **11 / 12** (all 4 coding suites) | **12 / 12** (perfect) | — |
| **2-Hop Needles** (16K–131K) | 24 / 24 (`79.27 s`) | **24 / 24 (`83.66 s`)** | **24 / 24 (`55.22 s`)** | **100%** |
| **Prompt NLL** (short / 32K / overall) | 1.29535 / 0.55606 / 0.87255 | **1.29486 / 0.55390 / 0.87111** (0 NaN) | **1.29602 / 0.55511 / 0.87229** (0 NaN) | exact parity |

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
