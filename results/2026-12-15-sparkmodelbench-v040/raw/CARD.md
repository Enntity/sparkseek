# sparkseek · SparkModelBench

4x NVIDIA DGX Spark (GB10, 128 GB unified memory each, 512 GB total) · SparkSeek v0.4.0 (Enntity/atlas upstream/deepseek-v41-flash-1214, Rust + SM121 CUDA 13.0, HOST_NUMA RDMA ring, L1/L3 SM121 kernels, exact Marconi prefix cache)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt NLL, and 2-hop long-context needles.

Comparison `dsv41-1214-tp4-20261215` · suite `e33ab41416b5`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 10.70 | 1066 |
| node-idempotency | True | True | 18.90 | 2059 |
| go-worker-pool | True | True | 67.10 | 4565 |
| go-transfer-ledger | True | True | 58.70 | 3831 |
| statement-redact | False | False | 112.70 | 10050 |
| stock-transfer | True | True | 4.60 | 395 |
| payment-recovery | False | True | 6.50 | 650 |
| ticket-routing | True | True | 3.10 | 229 |
| evidence-revisions | True | True | 2.70 | 262 |
| multilingual-evidence | True | True | 3.30 | 315 |
| long-context-retrieval | True | True | 2.80 | 127 |
| security-boundary | True | True | 10.20 | 735 |

## Enntity · prompt NLL

Compare matching buckets and tokenizers. Lower NLL means higher geometric mean probability on these tokens. Prompt logprobs cannot establish decode parity.

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 23,527 | 1.29552 | 3.65 | 0 | 24.79 |
| Long 32K doc | 31,430 | 0.55425 | 1.74 | 0 | 20.53 |
| Overall | 54,957 | 0.87159 | 2.39 | 0 | 45.32 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 91.12 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,595 | 6/6 | 8.22 |
| 32768 | 19,115 | 6/6 | 10.93 |
| 65536 | 38,155 | 6/6 | 16.22 |
| 131072 | 72,325 | 6/6 | 55.75 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 109.14 | 53.43 | 5811 | 5/5 |
| prose | 70.09 | 21.91 | 1541 | 5/5 |
| structured | 151.65 | 4.71 | 687 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 81.09 | 86.16 | 0.20 |
| 2 | 117.49 | 64.04 | 0.26 |
| 4 | 179.57 | 50.25 | 0.35 |
| 8 | 247.71 | 34.84 | 0.54 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 18.56 | 1.74, 3.36, 4.18, 4.19 | 1.83 | True |
| 1 | 18.47 | 1.83, 3.46, 4.29, 4.31 | 1.83 | True |
| 2 | 18.75 | 1.75, 3.38, 4.21, 4.22 | 1.83 | True |
| 3 | 18.65 | 1.75, 3.38, 4.20, 4.21 | 1.83 | True |

Median measured wall time **18.65 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 0.97 | 8,419.06 | 0.09 | 96,512.72 | zero cached tokens reported |
| 32768 | 3.36 | 9,756.04 | 0.11 | 288,720.11 | zero cached tokens reported |
| 65536 | 6.64 | 9,867.49 | 0.14 | 466,110.01 | zero cached tokens reported |
| 131072 | 13.65 | 9,604.20 | 0.20 | 662,612.29 | zero cached tokens reported |
| 262144 | 30.03 | 8,728.66 | 0.32 | 819,089.94 | zero cached tokens reported |
