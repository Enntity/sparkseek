# sparkseek · SparkModelBench

3x NVIDIA DGX Spark (GB10, 128 GB unified memory each, 384 GB total) · SparkSeek TP=3 RC (Enntity/atlas deepseek-v41-flash-1214-tp3 @ 41fdbbc2b, Rust + SM121 CUDA 13.0, zero-forward 3-rank RDMA chain RS + A2A, K=768 L2-banded MoE, CQSP-64 encoder prefill, 16/24/24 uneven-head attention, column-split Engram, L1/L3 SM121 kernels, exact Marconi prefix cache)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt NLL, and 2-hop long-context needles.

Comparison `dsv41-1214-tp3-20261218` · suite `39c307dd4748`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 13.10 | 1043 |
| node-idempotency | True | True | 34.70 | 2963 |
| go-worker-pool | True | True | 90.50 | 5678 |
| go-transfer-ledger | True | True | 115.80 | 9107 |
| statement-redact | False | False | 120.00 | 8874 |
| stock-transfer | True | True | 5.70 | 389 |
| payment-recovery | False | True | 9.10 | 691 |
| ticket-routing | True | True | 3.30 | 184 |
| evidence-revisions | True | True | 3.40 | 262 |
| multilingual-evidence | True | True | 3.90 | 308 |
| long-context-retrieval | True | True | 3.30 | 128 |
| security-boundary | True | True | 11.10 | 684 |

## Enntity · prompt NLL

Compare matching buckets and tokenizers. Lower NLL means higher geometric mean probability on these tokens. Prompt logprobs cannot establish decode parity.

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 23,527 | 1.29656 | 3.66 | 0 | 32.78 |
| Long 32K doc | 31,430 | 0.55320 | 1.74 | 0 | 22.48 |
| Overall | 54,957 | 0.87143 | 2.39 | 0 | 55.26 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 87.76 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,595 | 6/6 | 9.55 |
| 32768 | 19,115 | 6/6 | 12.25 |
| 65536 | 38,155 | 6/6 | 20.93 |
| 131072 | 72,325 | 6/6 | 45.03 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 89.78 | 55.56 | 5090 | 5/5 |
| prose | 58.67 | 32.84 | 2284 | 5/5 |
| structured | 122.81 | 5.87 | 683 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 64.97 | 69.45 | 0.27 |
| 2 | 95.06 | 50.86 | 0.33 |
| 4 | 133.89 | 35.73 | 0.42 |
| 8 | 193.42 | 26.52 | 0.60 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 23.39 | 2.06, 3.24, 4.46, 5.73 | 0.78 | True |
| 1 | 22.75 | 1.86, 3.00, 4.19, 5.43 | 0.75 | True |
| 2 | 22.67 | 1.86, 3.01, 4.21, 5.45 | 0.76 | True |
| 3 | 22.96 | 1.86, 3.13, 4.32, 5.57 | 0.83 | True |

Median measured wall time **22.75 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 1.03 | 7,972.11 | 0.11 | 73,654.49 | zero cached tokens reported |
| 32768 | 3.31 | 9,890.43 | 0.15 | 215,332.45 | zero cached tokens reported |
| 65536 | 6.47 | 10,133.13 | 0.20 | 323,015.65 | zero cached tokens reported |
| 131072 | 12.79 | 10,245.64 | 0.40 | 330,983.21 | zero cached tokens reported |
| 262144 | 26.06 | 10,058.36 | 0.78 | 338,031.80 | zero cached tokens reported |
