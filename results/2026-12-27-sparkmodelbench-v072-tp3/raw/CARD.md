# sparkseek · SparkModelBench

3x NVIDIA DGX Spark (GB10, 128 GB each, sparkgov dynamic boost, 2 GiB display-carveout/node) · SparkSeek v0.7.2 (Enntity/atlas CUDA 13.5, pure built-in defaults)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt NLL, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `31583d714a5d`

Ranked Protocol 5 · varied decode · seed SHA-256 `5eec5766abc990546f3e471f11c11d6a2c3a73f9fcac9199a6e2b5f1587a90fb`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 13.00 | 1071 |
| node-idempotency | True | True | 31.30 | 2646 |
| go-worker-pool | True | True | 121.50 | 6879 |
| go-transfer-ledger | True | True | 66.70 | 3984 |
| statement-redact | False | False | 300.80 | 11028 |
| stock-transfer | True | True | 5.70 | 392 |
| payment-recovery | True | True | 8.70 | 712 |
| ticket-routing | True | True | 3.50 | 231 |
| evidence-revisions | True | True | 3.40 | 289 |
| multilingual-evidence | True | True | 4.00 | 309 |
| long-context-retrieval | True | True | 2.70 | 126 |
| security-boundary | True | True | 8.70 | 523 |

## Enntity · prompt NLL

Compare matching buckets and tokenizers. Lower NLL means higher geometric mean probability on these tokens. Prompt logprobs cannot establish decode parity.

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 23,527 | 1.29734 | 3.66 | 0 | 31.80 |
| Long 32K doc | 31,430 | 0.55465 | 1.74 | 0 | 23.63 |
| Overall | 54,957 | 0.87259 | 2.39 | 0 | 55.42 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 82.43 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,595 | 6/6 | 9.49 |
| 32768 | 19,115 | 6/6 | 12.12 |
| 65536 | 38,155 | 6/6 | 16.65 |
| 131072 | 72,325 | 6/6 | 44.17 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 92.73 | 50.14 | 4804 | 5/5 |
| prose | 61.86 | 30.97 | 1930 | 5/5 |
| structured | 125.35 | 6.55 | 783 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 73.76 | 79.12 | 0.25 |
| 2 | 109.98 | 60.27 | 0.31 |
| 4 | 148.24 | 41.20 | 0.38 |
| 8 | 200.24 | 28.18 | 0.56 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 20.02 | 1.84, 2.31, 2.85, 3.32 | 1.55 | True |
| 1 | 19.81 | 1.41, 1.84, 2.29, 2.74 | 1.47 | True |
| 2 | 19.26 | 1.39, 1.81, 2.24, 2.69 | 1.46 | True |
| 3 | 19.56 | 1.41, 1.82, 2.26, 2.70 | 1.46 | True |

Median measured wall time **19.56 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 0.79 | 10,349.08 | 0.01 | 863,497.42 | zero cached tokens reported |
| 32768 | 2.62 | 12,487.64 | 0.01 | 2,527,614.93 | zero cached tokens reported |
| 65536 | 5.24 | 12,518.63 | 0.02 | 3,871,913.03 | zero cached tokens reported |
| 131072 | 10.44 | 12,554.65 | 0.07 | 1,769,736.58 | zero cached tokens reported |
| 262144 | 20.96 | 12,505.58 | 0.42 | 623,522.92 | zero cached tokens reported |
