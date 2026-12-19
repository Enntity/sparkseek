# sparkseek · SparkModelBench

3x NVIDIA DGX Spark (GB10, 128 GB each, 2,200 MHz cap, 2 GiB display-carveout/node) · SparkSeek v0.6.0 (Enntity/atlas e904433a8, image 12ec7bb88184)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt NLL, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `e33ab41416b5`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 12.80 | 1029 |
| node-idempotency | True | True | 24.40 | 2075 |
| go-worker-pool | True | True | 80.20 | 3907 |
| go-transfer-ledger | True | True | 90.60 | 5930 |
| statement-redact | False | False | 144.60 | 11016 |
| stock-transfer | True | True | 5.60 | 388 |
| payment-recovery | False | True | 8.00 | 656 |
| ticket-routing | True | True | 3.70 | 229 |
| evidence-revisions | True | True | 3.10 | 262 |
| multilingual-evidence | True | True | 3.80 | 308 |
| long-context-retrieval | True | True | 3.00 | 127 |
| security-boundary | True | True | 9.50 | 609 |

## Enntity · prompt NLL

Compare matching buckets and tokenizers. Lower NLL means higher geometric mean probability on these tokens. Prompt logprobs cannot establish decode parity.

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 23,527 | 1.29446 | 3.65 | 0 | 30.43 |
| Long 32K doc | 31,430 | 0.55468 | 1.74 | 0 | 33.02 |
| Overall | 54,957 | 0.87138 | 2.39 | 0 | 63.45 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 105.86 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,595 | 6/6 | 13.34 |
| 32768 | 19,115 | 6/6 | 18.21 |
| 65536 | 38,155 | 6/6 | 34.24 |
| 131072 | 72,325 | 6/6 | 40.07 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 92.25 | 54.60 | 5284 | 5/5 |
| prose | 60.10 | 30.67 | 1951 | 5/5 |
| structured | 125.25 | 5.67 | 685 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 61.23 | 65.42 | 0.28 |
| 2 | 97.92 | 53.00 | 0.34 |
| 4 | 142.86 | 39.48 | 0.43 |
| 8 | 193.92 | 26.94 | 0.64 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 21.39 | 1.59, 2.55, 3.60, 4.70 | 0.74 | True |
| 1 | 21.28 | 1.59, 2.54, 3.57, 4.66 | 0.74 | True |
| 2 | 21.26 | 1.59, 2.54, 3.57, 4.66 | 0.74 | True |
| 3 | 21.29 | 1.57, 2.52, 3.54, 4.63 | 1.32 | True |

Median measured wall time **21.28 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 0.93 | 8,818.24 | 0.01 | 950,568.58 | zero cached tokens reported |
| 32768 | 2.87 | 11,424.86 | 0.01 | 2,316,250.79 | zero cached tokens reported |
| 65536 | 5.64 | 11,619.95 | 0.03 | 2,135,627.46 | zero cached tokens reported |
| 131072 | 11.29 | 11,605.69 | 0.07 | 1,944,169.21 | zero cached tokens reported |
| 262144 | 22.94 | 11,429.39 | 0.16 | 1,677,710.86 | zero cached tokens reported |
