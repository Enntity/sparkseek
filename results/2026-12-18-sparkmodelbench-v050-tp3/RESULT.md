<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# SparkModelBench on three Sparks: SparkSeek `0.5.0` at engine pin `41fdbbc2b` (2026-12-18)

Official full 7-lane non-portable [SparkModelBench](https://github.com/Enntity/sparkmodelbench)
receipt for SparkSeek `0.5.0` serving DeepSeek's published
`deepseek-ai/DeepSeek-V4.1-Flash-1214` checkpoint lossless as published on
**three** NVIDIA DGX Sparks (GB10, 128 GB unified memory each, 384 GB total)
over a switchless 3-node dual-rail ConnectX-7 RoCE v2 chain (zero physical
recabling from a 4-Spark ring; 2200 MHz GPU clock cap).

- **Published leaderboard run**: `deepseek-v41-flash-1214-sparkseek-v050-tp3`
  (tier `tp3-384gb`, SparkIndex **`81.8 / 100`**, `native = true`, `0` lossy
  flags, `0` harness errors, `portable = false`, `--effort low`)
- **Engine pin**: `Enntity/atlas` commit `41fdbbc2bb3a4f6808a036068ab3d12f04bf9c80`,
  tree `bf9ff043317e1121a00192c8a263fb02ce1178e3`, branch
  `upstream/deepseek-v41-flash-1214` ([Atlas-Inf/atlas#529](https://github.com/Atlas-Inf/atlas/pull/529))
- **Launch**: `install/serve.py` TP=3 defaults (`--world-size 3 --ep-size 3`,
  `ATLAS_RDMA_TOPOLOGY=chain`, `--max-prefill-tokens 12288`, `--max-seq-len 1048576`,
  `--max-num-seqs 16`, `--max-batch-size 16`, `--gpu-memory-utilization 0.99`,
  `--speculative --num-drafts 7`, `--enable-prefix-caching`,
  `--tool-call-parser deepseek_v41`). Agreed KV pool: **42,915 blocks = 686,640
  live KV tokens**.
- **Stability & soak**: after all 7 lanes plus live ViT vision (`0.75 s`),
  `temperature=0.7`, and a 16-request C8 soak (`2,048` tokens in `13.39 s`,
  `152.9 tok/s`, `0` errors), ranks 0–1 held `0.0 MiB` process swap and all
  three ranks showed `0 MiB` GPU memory drift (`113,047 / 113,652 / 113,653 MiB`).

## 3× vs 4× Summary (75% of the hardware, 100% of the quality)

| Metric | 3× SparkSeek (`41fdbbc2b`) | 4× SparkSeek (`fbcf7d9d0`) | 3× / 4× |
|---|---:|---:|---:|
| **SparkIndex** | **81.8 / 100** | 91.4 / 100 | **89.5%** |
| **Decode · Code** (5/5 gates) | **89.78 tok/s** | 117.81 tok/s | **76.2%** |
| **Decode · Prose** (5/5 gates) | **58.67 tok/s** | 75.47 tok/s | **77.7%** |
| **Decode · Structured** (5/5 gates) | **122.81 tok/s** | 161.12 tok/s | **76.2%** |
| **Cold Prefill · 8K / 32K / 64K / 131K / 262K** | **8.0K / 9.9K / 10.1K / 10.2K / 10.1K** | 10.5K / 13.9K / 14.4K / 14.4K / 14.2K | **70.4%–76.1%** |
| **Warm Marconi Replay · 8K–262K** | **73.7K–338.0K tok/s** (0.11–0.78 s) | 98.2K–893.4K tok/s (0.08–0.29 s) | 100% cached |
| **Concurrency · C1 / C2 / C4 / C8** (agg) | **65.0 / 95.1 / 133.9 / 193.4 tok/s** | 82.4 / 132.6 / 185.1 / 260.7 tok/s | **71.7%–78.8%** |
| **Staggered C4** (median wall / max gap) | **22.75 s** / **0.75–0.83 s** | 17.15 s / 0.58 s | **75.4%** |
| **RigMark Quality** | **10 / 12** (identical tasks) | 10 / 12 | **100%** |
| **2-Hop Needles** (16K–131K) | **24 / 24** (87.76 s) | 24 / 24 (66.17 s) | **100%** |
| **Prompt NLL** (short / 32K / overall) | **1.29656 / 0.55320 / 0.87143** (0 NaN) | 1.29915 / 0.55530 / 0.87374 (0 NaN) | exact parity |

## Files

- `raw/`: unedited SparkModelBench receipts (`CARD.md`, `result.json`,
  `rigmark.json`, `rigmark.card.txt`, `prefill-*.json`, `c4-*.json`,
  `concurrency.json`, `fidelity.json`, `needles.json`, `quality/*.json`,
  `SHA256SUMS`).
