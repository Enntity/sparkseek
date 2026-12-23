# sparkseek · SparkModelBench

4x NVIDIA DGX Spark (GB10, 128 GB each, sparkgov dynamic boost, 2 GiB display-carveout/node) · SparkSeek v0.7.0 (Enntity/atlas CUDA 13.5, pure built-in defaults)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt NLL, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `b0220d2f161c`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 9.90 | 1071 |
| node-idempotency | True | True | 26.60 | 2991 |
| go-worker-pool | True | True | 77.70 | 6027 |
| go-transfer-ledger | True | True | 75.80 | 6152 |
| statement-redact | True | True | 160.00 | 16559 |
| stock-transfer | True | True | 4.20 | 390 |
| payment-recovery | True | True | 6.30 | 696 |
| ticket-routing | True | True | 2.80 | 194 |
| evidence-revisions | True | True | 2.50 | 262 |
| multilingual-evidence | True | True | 3.20 | 309 |
| long-context-retrieval | True | True | 2.20 | 126 |
| security-boundary | True | True | 8.40 | 679 |

## Enntity · prompt NLL

Compare matching buckets and tokenizers. Lower NLL means higher geometric mean probability on these tokens. Prompt logprobs cannot establish decode parity.

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 23,527 | 1.29602 | 3.65 | 0 | 27.83 |
| Long 32K doc | 31,430 | 0.55511 | 1.74 | 0 | 17.85 |
| Overall | 54,957 | 0.87229 | 2.39 | 0 | 45.68 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 55.22 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,595 | 6/6 | 6.62 |
| 32768 | 19,115 | 6/6 | 8.70 |
| 65536 | 38,155 | 6/6 | 12.28 |
| 131072 | 72,325 | 6/6 | 27.62 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 122.79 | 40.22 | 4840 | 5/5 |
| prose | 79.30 | 26.72 | 2107 | 5/5 |
| structured | 162.56 | 4.39 | 683 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 93.03 | 99.88 | 0.20 |
| 2 | 137.94 | 76.73 | 0.25 |
| 4 | 188.99 | 50.24 | 0.33 |
| 8 | 255.65 | 35.31 | 0.45 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 15.38 | 1.16, 1.31, 1.45, 1.60 | 1.16 | True |
| 1 | 15.81 | 1.13, 1.26, 1.41, 1.55 | 1.15 | True |
| 2 | 15.55 | 1.13, 1.27, 1.42, 1.57 | 1.16 | True |
| 3 | 15.81 | 1.11, 1.25, 1.39, 1.54 | 1.17 | True |

Median measured wall time **15.81 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 0.64 | 12,832.48 | 0.01 | 1,090,667.02 | zero cached tokens reported |
| 32768 | 2.06 | 15,902.91 | 0.01 | 2,723,857.02 | zero cached tokens reported |
| 65536 | 3.99 | 16,412.02 | 0.02 | 3,427,077.34 | zero cached tokens reported |
| 131072 | 8.04 | 16,294.24 | 0.06 | 2,286,990.51 | zero cached tokens reported |
| 262144 | 16.34 | 16,047.72 | 0.14 | 1,919,091.06 | zero cached tokens reported |
