# sparkseek · SparkModelBench

4x NVIDIA DGX Spark (GB10, 128 GB each, sparkgov dynamic boost, 2 GiB display-carveout/node) · SparkSeek v0.7.2 (Enntity/atlas CUDA 13.5, pure built-in defaults)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt NLL, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `31583d714a5d`

Ranked Protocol 5 · varied decode · seed SHA-256 `de5341f80122101696c9e92c1eb35d968a64472a4f599fbe2bf580f2aa142d01`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 13.30 | 1300 |
| node-idempotency | True | True | 17.70 | 2034 |
| go-worker-pool | True | True | 81.10 | 6425 |
| go-transfer-ledger | True | True | 57.20 | 3847 |
| statement-redact | True | True | 142.30 | 15201 |
| stock-transfer | True | True | 4.50 | 392 |
| payment-recovery | True | True | 6.00 | 624 |
| ticket-routing | True | True | 2.50 | 184 |
| evidence-revisions | True | True | 2.50 | 262 |
| multilingual-evidence | True | True | 3.20 | 308 |
| long-context-retrieval | True | True | 2.20 | 126 |
| security-boundary | True | True | 6.70 | 559 |

## Enntity · prompt NLL

Compare matching buckets and tokenizers. Lower NLL means higher geometric mean probability on these tokens. Prompt logprobs cannot establish decode parity.

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 23,527 | 1.29554 | 3.65 | 0 | 27.15 |
| Long 32K doc | 31,430 | 0.55369 | 1.74 | 0 | 22.20 |
| Overall | 54,957 | 0.87128 | 2.39 | 0 | 49.35 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 56.13 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,595 | 6/6 | 7.08 |
| 32768 | 19,115 | 6/6 | 8.80 |
| 65536 | 38,155 | 6/6 | 12.60 |
| 131072 | 72,325 | 6/6 | 27.65 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 118.98 | 43.28 | 5220 | 5/5 |
| prose | 80.44 | 21.44 | 1687 | 5/5 |
| structured | 160.14 | 4.82 | 769 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 87.78 | 94.08 | 0.20 |
| 2 | 129.54 | 72.70 | 0.26 |
| 4 | 181.48 | 48.88 | 0.32 |
| 8 | 256.43 | 34.42 | 0.46 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 16.08 | 1.28, 1.45, 1.62, 1.80 | 1.19 | True |
| 1 | 15.92 | 1.14, 1.30, 1.46, 1.64 | 1.19 | True |
| 2 | 16.23 | 1.38, 2.13, 2.29, 2.47 | 1.75 | True |
| 3 | 15.50 | 1.12, 1.26, 1.41, 1.56 | 1.16 | True |

Median measured wall time **15.92 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 0.63 | 12,975.04 | 0.01 | 1,133,840.83 | zero cached tokens reported |
| 32768 | 2.05 | 15,972.34 | 0.01 | 2,614,746.25 | zero cached tokens reported |
| 65536 | 3.97 | 16,516.99 | 0.02 | 3,848,267.76 | zero cached tokens reported |
| 131072 | 8.76 | 14,958.97 | 0.06 | 2,339,109.48 | zero cached tokens reported |
| 262144 | 17.61 | 14,885.87 | 0.13 | 2,012,467.37 | zero cached tokens reported |
