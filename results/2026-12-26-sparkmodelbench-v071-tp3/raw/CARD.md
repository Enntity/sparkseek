# sparkseek · SparkModelBench

3x NVIDIA DGX Spark (GB10, 128 GB each, sparkgov dynamic boost, 2 GiB display-carveout/node) · SparkSeek v0.7.1 (Enntity/atlas CUDA 13.5, pure built-in defaults)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt NLL, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `37fb27adbbcf`

Ranked Protocol 5 · varied decode · seed SHA-256 `ecda3bf9a9f2f7d39d48943b4f39f99a35a3bb902c3fa2e32619655aaac2511c`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 14.50 | 1072 |
| node-idempotency | True | True | 31.80 | 2714 |
| go-worker-pool | True | True | 71.50 | 4359 |
| go-transfer-ledger | True | True | 90.40 | 5771 |
| statement-redact | True | True | 294.90 | 24598 |
| stock-transfer | True | True | 6.10 | 392 |
| payment-recovery | True | True | 10.70 | 787 |
| ticket-routing | True | True | 3.20 | 190 |
| evidence-revisions | True | True | 3.10 | 258 |
| multilingual-evidence | True | True | 4.20 | 308 |
| long-context-retrieval | True | True | 3.00 | 126 |
| security-boundary | True | True | 8.70 | 499 |

## Enntity · prompt NLL

Compare matching buckets and tokenizers. Lower NLL means higher geometric mean probability on these tokens. Prompt logprobs cannot establish decode parity.

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 23,527 | 1.29782 | 3.66 | 0 | 33.39 |
| Long 32K doc | 31,430 | 0.55395 | 1.74 | 0 | 23.16 |
| Overall | 54,957 | 0.87240 | 2.39 | 0 | 56.55 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 83.61 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,595 | 6/6 | 8.84 |
| 32768 | 19,115 | 6/6 | 11.69 |
| 65536 | 38,155 | 6/6 | 17.18 |
| 131072 | 72,325 | 6/6 | 45.90 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 91.96 | 54.13 | 4722 | 5/5 |
| prose | 65.30 | 38.78 | 2684 | 5/5 |
| structured | 124.16 | 6.44 | 766 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 72.23 | 78.31 | 0.27 |
| 2 | 104.03 | 56.67 | 0.34 |
| 4 | 145.52 | 39.26 | 0.40 |
| 8 | 204.71 | 28.59 | 0.58 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 19.96 | 1.53, 1.95, 2.42, 2.87 | 1.47 | True |
| 1 | 19.95 | 1.43, 1.86, 2.29, 2.75 | 1.48 | True |
| 2 | 19.74 | 1.47, 1.88, 2.33, 2.80 | 1.48 | True |
| 3 | 19.56 | 1.42, 1.85, 2.29, 2.74 | 1.46 | True |

Median measured wall time **19.74 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 0.82 | 9,972.68 | 0.03 | 245,659.28 | zero cached tokens reported |
| 32768 | 2.66 | 12,321.02 | 0.04 | 803,412.94 | zero cached tokens reported |
| 65536 | 5.29 | 12,377.07 | 0.06 | 1,076,849.77 | zero cached tokens reported |
| 131072 | 10.48 | 12,504.70 | 0.11 | 1,157,890.09 | zero cached tokens reported |
| 262144 | 20.83 | 12,586.34 | 0.31 | 841,832.13 | zero cached tokens reported |
