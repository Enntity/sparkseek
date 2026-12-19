<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# SparkModelBench on four Sparks: SparkSeek `0.5.0` TP=4 baseline (`fbcf7d9d0`, 2026-12-17)

Official full 7-lane non-portable [SparkModelBench](https://github.com/Enntity/sparkmodelbench)
receipt for the 4-Spark ring engine stack shipped in SparkSeek `0.5.0` serving
`deepseek-ai/DeepSeek-V4.1-Flash-1214` lossless as published on four NVIDIA DGX
Sparks (GB10, 128 GB unified memory each, 512 GB total) over a closed dual-rail
ConnectX-7 RoCE v2 ring.

- **Published leaderboard run**: `deepseek-v41-flash-1214-sparkseek-atlas-fbcf7d9d0-tp4`
  (tier `tp4-512gb`, SparkIndex **`91.4 / 100`**, `native = true`, `0` lossy
  flags, `0` harness errors, `portable = false`, `--effort low`)
- **Engine commit**: `Enntity/atlas` commit `fbcf7d9d004bc572e25398b94dc9a22e9b88759c`
  (base of the `v0.5.0` pin `41fdbbc2b`, whose TP=3 commits are isolated to
  `world_size == 3` and verified regression-free on 1×/4× GPU parity tests).

## Key Measurements (`fbcf7d9d0`, 4× DGX Spark Ring)

- **Quality & Fidelity (`21.7 / 25` + `20.0 / 20`)**: `10/12` RigMark Quality
  (all 4 coding suites including Go race + `gofmt`), `15/15` decode gates,
  `24/24` 2-hop needles in `66.17 s`, prompt NLL `1.29915` short / `0.55530`
  32K / `0.87374` overall (`0` non-finite).
- **Prefill (`13.7 / 15`)**: cold `10,476` (8K) / `13,892` (32K) / `14,401`
  (64K) / `14,447` (131K) / `14,197` (262K) tok/s; exact Marconi warm replay
  `98.2K` to `893.4K` tok/s (`0.08–0.29 s` TTFT).
- **Decode (`10.3 / 12`)**: `117.81` Code / `75.47` Prose / `161.12` Structured
  tok/s.
- **Concurrency & Staggered C4 (`7.7 / 8` + `18.1 / 20`)**: `82.41` (C1) /
  `132.64` (C2) / `185.13` (C4) / `260.66` (C8) agg tok/s; Staggered C4
  `17.15 s` median wall (`0.58 s` longest visible gap).

## Files

- `raw/`: unedited SparkModelBench receipts (`CARD.md`, `result.json`,
  `rigmark.json`, `rigmark.card.txt`, `SHA256SUMS`, etc.).
