<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# SparkModelBench v2 on four Sparks: SparkSeek `0.4.0` at engine pin `1f5079ae` (2026-12-15)

Official full 7-lane non-portable [SparkModelBench v2](https://github.com/Enntity/sparkmodelbench)
receipt for SparkSeek `0.4.0` serving DeepSeek's published
`deepseek-ai/DeepSeek-V4.1-Flash-1214` checkpoint lossless as published on four
NVIDIA DGX Sparks (GB10, 128 GB unified memory each, 512 GB total) in a closed
dual-rail ConnectX-7 RoCE v2 ring.

- **Published leaderboard run**: `deepseek-v41-flash-1214-sparkseek-v040-tp4`
  (suite `e33ab41416b5`, comparison `dsv41-1214-tp4-20261215`, `portable = false`)
- **Engine pin**: `Enntity/atlas` commit `1f5079ae20b8e4dcd071ac434609f29edace8b80`,
  tree `8567fc8258cc496e0047c86f69c88d11f398b6d6`, branch
  `upstream/deepseek-v41-flash-1214` ([Atlas-Inf/atlas#529](https://github.com/Atlas-Inf/atlas/pull/529))
- **Launch**: baked GB10 defaults (`dsv41_defaults.rs` / `install/serve.py`),
  `--max-seq-len 1048576`, `--max-num-seqs 16`, `--max-batch-size 16`,
  `--max-prefill-tokens 32768`, `--speculative --num-drafts 7`,
  `--enable-prefix-caching`, `--tool-call-parser deepseek_v41`. All 4 Sparks
  maintained 5.2–7.5 GiB available unified memory after full 262K Marconi
  prefix-cache warmup.

## SparkIndex composite leaderboard (DeepSeek-V4.1-Flash, 4× GB10)

| Stack | Total | Quality & Gates (/25) | Fidelity & Needles (/20) | Staggered C4 (/20) | Prefill (/15) | Decode (/12) | Concurrency (/8) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SparkSeek v0.4.0 (this run)** | **93.1** | **21.7** | **20.0** | **19.0** | **15.0** | **9.6** | **7.9** |
| Flare (`deepseek-v41-flash-1214-flare-tp4`) | 77.1 | 21.7 | 15.6 | 20.0 | 2.2 | 9.6 | 8.0 |
| dsgb10 v1.1 (`deepseek-v41-flash-1214-miaai-dsgb10-v11-tp4`) | 75.3 | 21.7 | 15.6 | 17.9 | 2.2 | 10.9 | 7.0 |
| BeastLlama P17 TP2 (`deepseek-v41-flash-beastllama-p17-tp2`) | 68.0 | 20.3 | 15.1 | 9.4 | 6.0 | 12.0 | 5.2 |

## 1. RigMark Quality (`10 / 12` passed, `21.7 / 25` pillar with `15 / 15` decode gates)

| Task | Passed | Finished | Wall (s) | Output tokens |
|---|---|---|---:|---:|
| `python-expiry` | True | True | 10.70 | 1,066 |
| `node-idempotency` | True | True | 18.90 | 2,059 |
| `go-worker-pool` | True | True | 67.10 | 4,565 |
| `go-transfer-ledger` | True | True | 58.70 | 3,831 |
| `statement-redact` | False | False | 112.70 | 10,050 |
| `stock-transfer` | True | True | 4.60 | 395 |
| `payment-recovery` | False | True | 6.50 | 650 |
| `ticket-routing` | True | True | 3.10 | 229 |
| `evidence-revisions` | True | True | 2.70 | 262 |
| `multilingual-evidence` | True | True | 3.30 | 315 |
| `long-context-retrieval` | True | True | 2.80 | 127 |
| `security-boundary` | True | True | 10.20 | 735 |

## 2. Fidelity & long-context 2-hop needles (`20.0 / 20`)

### Prompt NLL (`fidelity.json`, 0 non-finite across 54,957 scored tokens)

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Wall (s) |
|---|---:|---:|---:|---:|---:|
| Short mix | 23,527 | 1.29552 | 3.65 | 0 | 24.79 |
| Long 32K doc | 31,430 | 0.55425 | 1.74 | 0 | 20.53 |
| Overall | 54,957 | 0.87159 | 2.39 | 0 | 45.32 |

### 2-hop needles (`needles.json`, **24 / 24** in `91.12 s`)

| Target depth | Median prompt tokens | Passed | Wall (s) |
|---:|---:|---:|---:|
| 16,384 | 9,595 | 6 / 6 | 8.22 |
| 32,768 | 19,115 | 6 / 6 | 10.93 |
| 65,536 | 38,155 | 6 / 6 | 16.22 |
| 131,072 | 72,325 | 6 / 6 | 55.75 |

## 3. Prefill & exact Marconi prefix-cache replay (`15.0 / 15`)

Every cold run verified zero cached tokens (`cached_tokens = [0, 0, 0]`); every
replay hit 100% of prompt tokens via exact Marconi prefix-cache replay.

| Prompt tokens | Cold TTFT (s) | Cold tok/s | Warm replay TTFT (s) | Warm replay tok/s | Speedup |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 0.973 | 8,419.1 | 0.085 | 96,512.7 | 11.5× |
| 32,768 | 3.359 | 9,756.0 | 0.113 | 288,720.1 | 29.6× |
| 65,536 | 6.642 | 9,867.5 | 0.141 | 466,110.0 | 47.2× |
| 131,072 | 13.647 | 9,604.2 | 0.198 | 662,612.3 | 69.0× |
| 262,144 | 30.033 | 8,728.7 | 0.320 | 819,089.9 | 93.8× |

## 4. Staggered C4 (`19.0 / 20`)

Four 16K-token prompts staggered at 1 s intervals, 400 output tokens each:
median measured wall **18.65 s**, longest visible gap **1.83 s** (`<= 2.0 s`
full gap score `3.0 / 3.0`), **100%** stream completion (`3.0 / 3.0`).

| Round | Wall (s) | Stream TTFTs (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 18.56 | 1.74, 3.36, 4.18, 4.19 | 1.83 | True |
| 1 | 18.47 | 1.83, 3.46, 4.29, 4.31 | 1.83 | True |
| 2 | 18.75 | 1.75, 3.38, 4.21, 4.22 | 1.83 | True |
| 3 | 18.65 | 1.75, 3.38, 4.20, 4.21 | 1.83 | True |

## 5. Single-stream decode (`9.6 / 12`)

Median of 5 runs per workload (`rigmark.json`, all `15 / 15` gates passed):

| Workload | Median tok/s | Last output (s) | Median output tokens | Gates |
|---|---:|---:|---:|---:|
| Code | 109.14 | 53.43 | 5,811 | 5 / 5 |
| Prose | 70.09 | 21.91 | 1,541 | 5 / 5 |
| Structured | 151.65 | 4.71 | 687 | 5 / 5 |

## 6. Concurrency (`7.9 / 8`)

Code prompts started together, 256 output tokens each, median of 3 rounds
(`concurrency.json`):

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) | vs Flare TTFT |
|---:|---:|---:|---:|---:|
| 1 | 81.09 | 86.16 | 0.20 | -17% (0.24 s) |
| 2 | 117.49 | 64.04 | 0.26 | -47% (0.49 s) |
| 4 | 179.57 | 50.25 | 0.35 | -35% (0.54 s) |
| 8 | 247.71 | 34.84 | 0.54 | -31% (0.78 s) |

## Files

- `raw/`: unedited SparkModelBench v2 receipts (`CARD.md`, `result.json`,
  `rigmark.json`, `rigmark.card.txt`, `prefill-*.json`, `c4-*.json`,
  `concurrency.json`, `fidelity.json`, `needles.json`, `quality/*.json`,
  `SHA256SUMS`).
- `SHA256SUMS`: SHA-256 digests of every file under `raw/`.
