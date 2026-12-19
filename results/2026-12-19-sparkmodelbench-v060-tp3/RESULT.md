<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# SparkModelBench on three Sparks: SparkSeek `0.6.0` at engine pin `e904433a8` (2026-12-19)

Official full 7-lane non-portable [SparkModelBench](https://github.com/Enntity/sparkmodelbench)
receipt for SparkSeek `0.6.0` serving DeepSeek's published
`deepseek-ai/DeepSeek-V4.1-Flash-1214` checkpoint lossless as published on
**three** NVIDIA DGX Sparks (GB10, 128 GB unified memory each, 384 GB total,
`2,200 MHz` `gpu-clock-cap.service` active, `2,042 MiB` `DISPLAY_FRM` display
carveout reclaimed per node) over a switchless 3-node dual-rail ConnectX-7
RoCE v2 open chain (zero physical recabling from a 4-Spark ring).

- **Published leaderboard run**: `deepseek-v41-flash-1214-sparkseek-v060-tp3`
  (tier `tp3-384gb`, SparkIndex **`83.5 / 100`**, up from `81.8` in `v0.5.0`;
  `native = true`, `0` lossy flags, `0` harness errors, `portable = false`,
  `--effort low`)
- **Engine pin**: `Enntity/atlas` commit `e904433a8b19b9dd0e418a42e90f4110c32e1f3b`,
  tree `65916fc06fa828e70abf00992967a3468dd88f2c`, branch
  `upstream/deepseek-v41-flash-1214` ([Atlas-Inf/atlas#529](https://github.com/Atlas-Inf/atlas/pull/529))
- **Image**: `ghcr.io/enntity/atlas-sparkseek:0.6.0` (`12ec7bb88184`, digest
  `sha256:b6f922fcbcaf31f8136cf3917a43a6291193e86eb8683e2cf69eafaac48c37bb`)
- **Launch**: `install/serve.py` TP=3 defaults (`--world-size 3 --ep-size 3`,
  `ATLAS_RDMA_TOPOLOGY=chain`, `--max-prefill-tokens 32768`, `--max-seq-len 1048576`,
  `--max-num-seqs 16`, `--max-batch-size 16`, `--gpu-memory-utilization 0.99`,
  `--speculative --num-drafts 7`, `--enable-prefix-caching`,
  `--tool-call-parser deepseek_v41`). Agreed KV pool: **444,366 blocks =
  7,109,856 live KV tokens** (`6.78×` 1M contexts, up **10.4×** from `v0.5.0`'s
  `686,640` tokens).
- **Stability & smoke checks**: after all 7 lanes (25m50s wall) plus live
  `temperature=0.7` (`62.6 ms` TTFT) and live ViT vision (`263.4 ms` TTFT,
  `200 OK`), all three ranks held **`0 kB` `VmSwap`** and temperatures stayed
  `49–53 °C`.

## `v0.6.0` vs `v0.5.0` on 3 Sparks, and vs 4 Sparks

| Metric | 3× `v0.5.0` (`41fdbbc2b`) | 3× `v0.6.0` (`e904433a8`) | 4× Ring (`fbcf7d9d0`) | 3× `v0.6.0` / 4× |
|---|---:|---:|---:|---:|
| **SparkIndex** | 81.8 / 100 | **83.5 / 100** | 91.4 / 100 | **91.4%** |
| **Agreed Live KV Pool** | 686,640 tok | **7,109,856 tok** (`10.4×`) | 2,000,000+ tok | **6.78× 1M** |
| **Decode · Code** (5/5 gates) | 89.78 tok/s | **92.25 tok/s** | 117.81 tok/s | **78.3%** |
| **Decode · Prose** (5/5 gates) | 58.67 tok/s | **60.10 tok/s** | 75.47 tok/s | **79.6%** |
| **Decode · Structured** (5/5 gates) | 122.81 tok/s | **125.25 tok/s** | 161.12 tok/s | **77.7%** |
| **Cold Prefill · 8K / 32K / 64K / 131K / 262K** | 8.0K / 9.9K / 10.1K / 10.2K / 10.1K | **8.8K / 11.4K / 11.6K / 11.6K / 11.4K** | 10.5K / 13.9K / 14.4K / 14.4K / 14.2K | **80.3%–84.2%** |
| **Warm Marconi Replay · 8K–262K** | 0.11–0.78 s (21.8× @ 32K) | **0.009–0.156 s (`204.9×` @ 32K)** | 0.08–0.29 s | **faster replay** |
| **Concurrency · C1 / C2 / C4 / C8** (agg) | 65.0 / 95.1 / 133.9 / 193.4 | **61.2 / 97.9 / 142.9 / 193.9** | 82.4 / 132.6 / 185.1 / 260.7 | **74.4%–77.2%** |
| **Staggered C4** (median wall) | 22.75 s | **21.28 s** | 17.15 s | **80.6%** |
| **RigMark Quality** | 10 / 12 | **10 / 12** (all 4 coding suites) | 10 / 12 | **100%** |
| **2-Hop Needles** (16K–131K) | 24 / 24 (87.76 s) | **24 / 24** (105.86 s) | 24 / 24 (66.17 s) | **100%** |
| **Prompt NLL** (short / 32K / overall) | 1.29656 / 0.55320 / 0.87143 | **1.29446 / 0.55468 / 0.87138** (0 NaN) | 1.29915 / 0.55530 / 0.87374 | exact parity |

## Files

- `raw/`: unedited SparkModelBench receipts (`CARD.md`, `result.json`,
  `rigmark.json`, `rigmark.card.txt`, `prefill-*.json`, `c4-*.json`,
  `concurrency.json`, `fidelity.json`, `needles.json`, `quality/*.json`,
  `SHA256SUMS`).
