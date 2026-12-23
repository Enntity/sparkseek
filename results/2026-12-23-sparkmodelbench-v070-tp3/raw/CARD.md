# sparkseek · SparkModelBench

3x NVIDIA DGX Spark (GB10, 128 GB each, sparkgov dynamic boost, 2 GiB display-carveout/node) · SparkSeek v0.7.0 (Enntity/atlas CUDA 13.5, pure built-in defaults)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt NLL, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `b0220d2f161c`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 14.00 | 1144 |
| node-idempotency | True | True | 21.90 | 1970 |
| go-worker-pool | True | True | 85.20 | 5089 |
| go-transfer-ledger | True | True | 68.40 | 4003 |
| statement-redact | False | False | 300.90 | 16516 |
| stock-transfer | True | True | 6.20 | 383 |
| payment-recovery | True | True | 9.20 | 679 |
| ticket-routing | True | True | 5.20 | 226 |
| evidence-revisions | True | True | 3.60 | 291 |
| multilingual-evidence | True | True | 4.10 | 309 |
| long-context-retrieval | True | True | 2.80 | 126 |
| security-boundary | True | True | 12.50 | 664 |

## Enntity · prompt NLL

Compare matching buckets and tokenizers. Lower NLL means higher geometric mean probability on these tokens. Prompt logprobs cannot establish decode parity.

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 23,527 | 1.29486 | 3.65 | 0 | 31.74 |
| Long 32K doc | 31,430 | 0.55390 | 1.74 | 0 | 25.43 |
| Overall | 54,957 | 0.87111 | 2.39 | 0 | 57.17 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 83.66 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,595 | 6/6 | 8.94 |
| 32768 | 19,115 | 6/6 | 11.65 |
| 65536 | 38,155 | 6/6 | 18.48 |
| 131072 | 72,325 | 6/6 | 44.59 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 93.09 | 61.46 | 6047 | 5/5 |
| prose | 60.49 | 24.29 | 1457 | 5/5 |
| structured | 126.56 | 5.67 | 687 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 69.36 | 74.09 | 0.25 |
| 2 | 101.87 | 54.38 | 0.30 |
| 4 | 142.95 | 39.49 | 0.38 |
| 8 | 198.98 | 27.40 | 0.55 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 19.80 | 1.45, 1.87, 2.33, 2.81 | 1.49 | True |
| 1 | 20.11 | 1.39, 1.81, 2.24, 2.68 | 1.46 | True |
| 2 | 19.39 | 1.40, 1.82, 2.25, 2.68 | 1.45 | True |
| 3 | 19.37 | 1.40, 1.81, 2.22, 2.65 | 1.45 | True |

Median measured wall time **19.39 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 0.80 | 10,278.20 | 0.01 | 1,117,446.46 | zero cached tokens reported |
| 32768 | 2.63 | 12,460.40 | 0.01 | 2,832,396.92 | zero cached tokens reported |
| 65536 | 5.26 | 12,449.33 | 0.02 | 3,865,062.52 | zero cached tokens reported |
| 131072 | 10.41 | 12,596.22 | 0.06 | 2,146,715.36 | zero cached tokens reported |
| 262144 | 20.81 | 12,597.54 | 0.23 | 1,144,568.69 | zero cached tokens reported |
