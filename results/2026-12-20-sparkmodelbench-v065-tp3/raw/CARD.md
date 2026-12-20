# sparkseek · SparkModelBench

3x NVIDIA DGX Spark (GB10, 128 GB each, sparkgov v0.1.3 dynamic boost, 2 GiB display-carveout/node) · SparkSeek v0.6.5 (Enntity/atlas 57d1103db, image 63c6ffc1fd2e)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt NLL, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `3df93d6f120d`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 16.20 | 1158 |
| node-idempotency | True | True | 29.70 | 2423 |
| go-worker-pool | True | True | 77.10 | 4657 |
| go-transfer-ledger | True | True | 107.00 | 6459 |
| statement-redact | False | True | 303.10 | 24009 |
| stock-transfer | True | True | 6.90 | 392 |
| payment-recovery | False | True | 8.50 | 652 |
| ticket-routing | True | True | 3.70 | 233 |
| evidence-revisions | True | True | 3.50 | 262 |
| multilingual-evidence | True | True | 4.00 | 309 |
| long-context-retrieval | True | True | 3.00 | 126 |
| security-boundary | True | True | 11.90 | 609 |

## Enntity · prompt NLL

Compare matching buckets and tokenizers. Lower NLL means higher geometric mean probability on these tokens. Prompt logprobs cannot establish decode parity.

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 23,527 | 1.29535 | 3.65 | 0 | 34.67 |
| Long 32K doc | 31,430 | 0.55606 | 1.74 | 0 | 28.77 |
| Overall | 54,957 | 0.87255 | 2.39 | 0 | 63.45 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 79.27 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,595 | 6/6 | 8.91 |
| 32768 | 19,115 | 6/6 | 11.90 |
| 65536 | 38,155 | 6/6 | 17.38 |
| 131072 | 72,325 | 6/6 | 41.08 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 92.95 | 54.11 | 5284 | 5/5 |
| prose | 60.97 | 30.28 | 1951 | 5/5 |
| structured | 126.08 | 5.65 | 685 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 67.27 | 72.14 | 0.27 |
| 2 | 100.67 | 56.46 | 0.34 |
| 4 | 144.61 | 40.54 | 0.42 |
| 8 | 205.19 | 28.21 | 0.65 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 21.28 | 1.64, 2.75, 3.78, 4.87 | 0.73 | True |
| 1 | 21.54 | 1.60, 2.55, 3.58, 4.66 | 0.70 | True |
| 2 | 21.64 | 1.59, 2.58, 3.62, 4.73 | 0.72 | True |
| 3 | 21.06 | 1.61, 2.59, 3.65, 4.72 | 0.70 | True |

Median measured wall time **21.54 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 0.95 | 8,650.97 | 0.10 | 79,664.69 | zero cached tokens reported |
| 32768 | 2.79 | 11,756.69 | 0.11 | 293,433.39 | zero cached tokens reported |
| 65536 | 5.45 | 12,024.95 | 0.13 | 514,298.27 | zero cached tokens reported |
| 131072 | 10.96 | 11,958.91 | 0.16 | 831,268.99 | zero cached tokens reported |
| 262144 | 22.32 | 11,747.30 | 0.20 | 1,278,084.12 | zero cached tokens reported |
