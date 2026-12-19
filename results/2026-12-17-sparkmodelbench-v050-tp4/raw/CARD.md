# sparkseek · SparkModelBench

4x NVIDIA DGX Spark (GB10, 128 GB unified memory each, 512 GB total) · SparkSeek (Enntity/atlas upstream/deepseek-v41-flash-1214 @ fbcf7d9d0, Rust + SM121 CUDA 13.0, HOST_NUMA RDMA ring, pairwise RS, CQSP-64 encoder prefill, SM121 MXFP4 fused prefill indexer, GPU-planned 96x192 W1W3 + L2-banded 128x256 W2 MoE, graphed stop-on-arrival L2PF, 40-CTA fused HC, piecewise single/tree/multi CUDA graphs, exact Marconi prefix cache)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt NLL, and 2-hop long-context needles.

Comparison `dsv41-1214-tp4-20261217` · suite `39c307dd4748`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 9.30 | 929 |
| node-idempotency | True | True | 16.80 | 1836 |
| go-worker-pool | True | True | 53.00 | 3265 |
| go-transfer-ledger | True | True | 61.70 | 4256 |
| statement-redact | False | False | 82.50 | 8584 |
| stock-transfer | True | True | 4.30 | 393 |
| payment-recovery | False | True | 6.20 | 659 |
| ticket-routing | True | True | 2.70 | 196 |
| evidence-revisions | True | True | 2.60 | 262 |
| multilingual-evidence | True | True | 3.00 | 308 |
| long-context-retrieval | True | True | 2.30 | 126 |
| security-boundary | True | True | 8.20 | 633 |

## Enntity · prompt NLL

Compare matching buckets and tokenizers. Lower NLL means higher geometric mean probability on these tokens. Prompt logprobs cannot establish decode parity.

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 23,527 | 1.29915 | 3.67 | 0 | 25.02 |
| Long 32K doc | 31,430 | 0.55530 | 1.74 | 0 | 19.98 |
| Overall | 54,957 | 0.87374 | 2.40 | 0 | 45.00 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 66.17 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,595 | 6/6 | 8.21 |
| 32768 | 19,115 | 6/6 | 10.51 |
| 65536 | 38,155 | 6/6 | 15.54 |
| 131072 | 72,325 | 6/6 | 31.91 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 117.81 | 45.07 | 5385 | 5/5 |
| prose | 75.47 | 20.07 | 1499 | 5/5 |
| structured | 161.12 | 4.52 | 688 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 82.41 | 88.18 | 0.21 |
| 2 | 132.64 | 71.57 | 0.27 |
| 4 | 185.13 | 53.92 | 0.35 |
| 8 | 260.66 | 36.57 | 0.48 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 17.26 | 1.38, 1.92, 2.53, 3.18 | 0.58 | True |
| 1 | 17.03 | 1.39, 1.93, 2.52, 3.17 | 0.58 | True |
| 2 | 17.29 | 1.43, 1.96, 2.57, 3.21 | 0.59 | True |
| 3 | 17.15 | 1.37, 1.90, 2.51, 3.16 | 0.58 | True |

Median measured wall time **17.15 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 0.78 | 10,475.61 | 0.08 | 98,221.89 | zero cached tokens reported |
| 32768 | 2.36 | 13,891.61 | 0.10 | 340,744.13 | zero cached tokens reported |
| 65536 | 4.55 | 14,400.76 | 0.12 | 547,003.98 | zero cached tokens reported |
| 131072 | 9.07 | 14,447.40 | 0.19 | 694,064.51 | zero cached tokens reported |
| 262144 | 18.46 | 14,196.74 | 0.29 | 893,390.50 | zero cached tokens reported |
