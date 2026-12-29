<!-- SPDX-License-Identifier: AGPL-3.0-only -->
![SparkSeek v0.6.0 — DeepSeek-V4.1-Flash-1214 lossless on three or four NVIDIA DGX Sparks](docs/banner.png)

# SparkSeek

DeepSeek-V4.1-Flash-1214 on **three or four** NVIDIA DGX Sparks, served by the
[Atlas](https://github.com/Enntity/atlas) inference engine. It is the sibling
of [SparkGLM](https://github.com/Enntity/sparkglm) and
[SparkQwen](https://github.com/Enntity/sparkqwen), and follows their rules:
a pinned engine, weights loaded as published unless an option says otherwise,
and receipts for every claim.

**Status: v0.8.1 serves DeepSeek-V4.1-Flash-1214 lossless as published on both
3 Sparks (TP=3, switchless RDMA chain or K3 triangle ring — `6/6` full
capability probes, `11/11` API compliance, `24/24` 2-hop needles, **`79.56 tok/s`
stock sampling at `t=1.0, p=1.0` (`+43.7%` vs `v0.7.1`)**, **`204.3 tok/s` C8
`json_object` grammar**, and `73.8 / 110.0 / 148.2 / 200.2` agg tok/s at C1–C8
on SparkModelBench Protocol 5; `12/12` RigMark Quality in `v0.7.1`) and 4
Sparks (TP=4, closed RDMA ring — **`12/12` perfect RigMark Quality**, `6/6`
full capability probes, `11/11` API compliance, `24/24` 2-hop needles,
**`96.91 tok/s` stock sampling / `253.5 tok/s` C16 sampled**, **`258.4 tok/s`
C8 `json_object` grammar**, and up to **`4.11M tok/s` warm Marconi replay** on
SparkModelBench Protocol 5) from the same CUDA 13.5 SM121 image and pure
built-in defaults (`--drafts 15`, `--slots 16`, zero env overrides).** Set
`WORKER` in `.env` to two hosts for 3 Sparks or three hosts for 4 Sparks and
run `./start.sh` — cluster size, topology, and per-size defaults are selected
automatically. The speed and quality figures here were measured on `v0.7.2`;
`v0.8.0` added parallel expert reads and [OneCopy](#onecopy) (weights on one
Spark), and `v0.8.1` maximizes live KV capacity under OneCopy (`4.77M` agreed
live KV tokens on 3 Sparks, `+83.1%` vs `v0.8.0`, with zero dead `PagedKvCache`
allocations, pre-KV OneCopy hang-up + glibc heap trim, `64 KiB` mmap/trim
threshold, and TP=3 `--gpu-memory-utilization 0.985`).

`./start.sh` prepares the pinned engine (`1b1f6e314`,
[Enntity/atlas](https://github.com/Enntity/atlas/tree/1b1f6e314), built on
CUDA 13.5 SM121) and serves the full unmodified 1214 release with 1M-token
context window (`4.77M` live KV tokens on 3 Sparks under OneCopy at default
`--slots 16`, `2.89M+` live KV tokens at `--slots 64`, and `14.48M` max KV
tokens on 4 Sparks via zero-alloc logical `PagedKvCache` + native FP4
compressed KV + MXFP4 indexer storage, reversible lossless 1-bit compact L3
expert scales, and `2,042 MiB/node` `DISPLAY_FRM` display carveout reclamation), batched on-GPU BF16 verify sampling (`sample_bf16_batch`,
`32.8–39.5 µs` for `R=1..32` at `V=129,280`) with overlapped speculative
XGrammar bitmasks, single-gather TP `head_shares` unpack (`13.5 µs`),
zero-allocation CPU fallback + `HeadPick` hold-off (eliminating host page-fault
churn under concurrent sampled and grammar workloads), Marconi prefill-only
tail+branch prefix caching with cached-chunk fast-skip, exact-hit direct
resume, exact `cached_tokens` API usage reporting, and 16 GiB O_DIRECT NVMe
spill (`0.009–0.420 s` replay at 8K–262K on 3×, `0.007–0.130 s` on 4×),
32K-aligned CQSP-64 encoder prefill, SM121 MXFP4 fused prefill indexer, 4-band
`PM_BAND_M=8320` 1-pass `w2_direct_nt5` + `sh_w2_data pm_cp16` L2-banded
prefill MoE, dense L1 `nc256` L2 prefetch and balanced PDL scheduling,
bit-exact TP=3 Token-Owner Engram prefill, SM121 L1/L3 decode and wide MoE
kernels, zero-forward 3-rank RDMA chain ReduceScatter + AllToAll, shipped 3L
DSpark Markov tree drafting (`--drafts 15`) with lossless MXFP6 draft LM head,
`C=2..4` per-sequence gate + `C=5..8` D-Cut (`ratio=0.25`, `min_seqs=5`),
configurable busy prefill chunk (`--busy-chunk 4096|8192|16384`, default
`16384`), 0-ULP BF16-certified `HeadPick`, LRU-managed piecewise single- and
multi-sequence CUDA graphs with opt-in scaling up to 64 concurrent sequences
(`--slots 16|32|64`), native multi-image ViT vision on rank 0, DSML tool
calling (`65K` output cap) with strict `tool_choice: "required"` and
named-function enforcement, and adaptive copy speculation.

![SparkSeek v0.6.0 — 4x Ring vs 3x Chain on SparkModelBench](docs/sparkseek-v060-tp3-launch.png)

Measured on the full 7-lane non-portable
[SparkModelBench](https://github.com/Enntity/sparkmodelbench) suite at
`--effort low` (lossless native weights as published, 1M context, pure
built-in defaults `--drafts 15 --slots 16`, zero sampling clamp, zero harness
errors, governed by [sparkgov](https://github.com/Enntity/sparkgov) dynamic
boost):

| Metric | 3× DGX Spark Chain `v0.7.2` Protocol 5 ([receipt](results/2026-12-27-sparkmodelbench-v072-tp3/RESULT.md)) | 4× DGX Spark Ring `v0.7.2` Protocol 5 ([receipt](results/2026-12-27-sparkmodelbench-v072-tp4/RESULT.md)) | 3× DGX Spark Chain `v0.7.1` Protocol 5 ([receipt](results/2026-12-26-sparkmodelbench-v071-tp3/RESULT.md)) |
|---|---:|---:|---:|
| **RigMark Quality** | 11 / 12 (`statement-redact` 300 s cap) | **12 / 12 (perfect)** (`142.3 s` redact) | **12 / 12 (perfect)** |
| **Capabilities (`DeepSeek-V4.1-Flash`)** | **6 / 6** (`text`, `chat`, `tools`, `reasoning`, `context` 1M, `vision`) | **6 / 6** (`text`, `chat`, `tools`, `reasoning`, `context` 1M, `vision`) | **6 / 6** |
| **Stock Sampling (`t=1.0, p=1.0`, preview)** | **79.56 tok/s (`+43.7%`, C16 `198.4`)** | **96.91 tok/s (`44.0 ms` gap p99, C16 `253.5`)** | 55.36 tok/s (`59.8 ms` gap p99) |
| **`json_object` Grammar C1–C8 (`t=0.2, p=0.95`)** | **58.7 / 119.4 / 150.8 / 204.3 tok/s** (100% valid) | **68.1 / 118.8 / 196.5 / 258.4 tok/s** (100% valid) | — |
| **Decode · Code / Prose / Structured** (15/15 gates) | **92.73 / 61.86 / 125.35 tok/s** (`varied-v1`) | **118.98 / 80.44 / 160.14 tok/s** (`varied-v1`) | **91.96 / 65.30 / 124.16 tok/s** |
| **Cold Prefill · 8K / 32K / 64K / 131K / 262K** | **10.35K / 12.49K / 12.52K / 12.55K / 12.51K** | **12.98K / 15.97K / 16.52K / 14.96K / 14.89K** | **10.0K / 12.3K / 12.4K / 12.5K / 12.6K** |
| **Warm Marconi Replay · 8K–262K** (100% cached) | **0.009–0.420 s** (`624K–3.87M tok/s`, exact `cached_tokens`) | **0.007–0.130 s** (`1.13M–3.85M tok/s`, exact `cached_tokens`) | **0.033–0.311 s** (`246K–1.16M tok/s`) |
| **Concurrency · C1 / C2 / C4 / C8** (agg tok/s) | **73.8 / 110.0 / 148.2 / 200.2** | **87.8 / 129.5 / 181.5 / 256.4** | **72.2 / 104.0 / 145.5 / 204.7** |
| **Staggered C4** (4× 15.5K wall) | **19.56 s** (`1.46–1.47 s` gap) | **15.92 s** (best `15.50 s`, `1.16–1.75 s` gap) | **19.74 s** (`1.46–1.48 s` gap) |
| **2-Hop Needles** (16K–131K) | **24 / 24** (`82.43 s`) | **24 / 24** (`56.13 s`) | **24 / 24** (`83.61 s`) |
| **Prompt NLL** (short / 32K / overall) | **1.29734 / 0.55465 / 0.87259** (0 NaN) | **1.29554 / 0.55369 / 0.87128** (0 NaN) | **1.29782 / 0.55395 / 0.87240** (0 NaN) |

Latest receipts: [2026-12-27 (`0.7.2` 4× Protocol 5)](results/2026-12-27-sparkmodelbench-v072-tp4/RESULT.md)
and [2026-12-27 (`0.7.2` 3× Protocol 5)](results/2026-12-27-sparkmodelbench-v072-tp3/RESULT.md).
Published SparkModelBench runs:
`deepseek-v41-flash-1214-sparkseek-v071-tp3` (3× P5),
`deepseek-v41-flash-1214-sparkseek-v070-tp4` (4× P4), and
`deepseek-v41-flash-1214-sparkseek-v070-tp3` (3× P4). Prior receipts:
[2026-12-26 (`0.7.1` 3×)](results/2026-12-26-sparkmodelbench-v071-tp3/RESULT.md),
[2026-12-23 (`0.7.0` 3×)](results/2026-12-23-sparkmodelbench-v070-tp3/RESULT.md),
[2026-12-23 (`0.7.0` 4×)](results/2026-12-23-sparkmodelbench-v070-tp4/RESULT.md),
[2026-12-20 (`0.6.5` 3×)](results/2026-12-20-sparkmodelbench-v065-tp3/RESULT.md),
[2026-12-19 (`0.6.0` 3×)](results/2026-12-19-sparkmodelbench-v060-tp3/RESULT.md),
[2026-12-18 (`0.5.0` 3×)](results/2026-12-18-sparkmodelbench-v050-tp3/RESULT.md),
[2026-12-17 (`0.5.0` 4×)](results/2026-12-17-sparkmodelbench-v050-tp4/RESULT.md),
[2026-12-15 (`0.4.0`)](results/2026-12-15-sparkmodelbench-v040/RESULT.md),
[2026-12-15 (`0.3.0`)](results/2026-12-15-four-sparks-1214/RESULT.md),
[2026-12-14 (`0.2.0`)](results/2026-12-14-four-sparks-1214/RESULT.md),
[2026-11-19](results/2026-11-19-four-sparks-head-pick/RESULT.md), and
[2026-11-17](results/2026-11-17-four-sparks-base/RESULT.md).

```sh
git clone https://github.com/Enntity/sparkseek.git
cd sparkseek
cp .env.example .env      # set WORKER to 2 Sparks (TP=3) or 3 Sparks (TP=4)
./start.sh
```

## Requirements

- **Three or four** DGX Spark (GB10, 128 GB) systems cabled over ConnectX-7
  with no switch (each pair of connected ports on its own IPv4 subnet;
  `start.sh` reads the topology from those subnets):
  - **4 Sparks (TP=4):** a closed ring, each Spark cabled to two neighbours. A
    4-Spark chain is refused.
  - **3 Sparks (TP=3):** either a **3-node open chain** (three adjacent Sparks
    from an existing 4-Spark ring, zero physical recabling — rank 0 must be an
    end of the chain) or a **closed K3 triangle ring**.
- The ranks come together over sockets on the fabric links before RDMA carries
  the model's traffic, so every Spark must reach rank 0's fabric address
  (far ranks through host routes). `start.sh` configures no cables, addresses
  or routes; `./start.sh fabric` shows the topology it found and changes nothing.
- Docker with the NVIDIA runtime on every Spark, and passwordless `ssh` from
  the Spark that runs `start.sh` to the workers, whose users can run `docker`.
- About 510 GB free on each Spark's own NVMe for the checkpoint, or an
  existing copy at the same path on every Spark (`CHECKPOINT_DIR` in `.env`).
  With [OneCopy](#onecopy) the other Sparks need about 203 GB.
- Nothing else using the GPUs' memory (especially on 3 Sparks, where weights
  take ~99 GiB per rank). GB10 memory is shared with the host.
- The GPU clock governed or capped on every Spark: install
  [sparkgov](https://github.com/Enntity/sparkgov) (`sparkgov.service`, dynamic
  boost with `2,205 MHz` safe clamp floor) or run `./start.sh clock-cap` once
  (`gpu-clock-cap.service`, static `2,200 MHz` cap; asks for `sudo` on each).
  Uncapped and ungoverned, a long cold prefill can power a Spark off with
  nothing in any log; SparkGLM measured this on the same hardware
  ([its results](https://github.com/Enntity/sparkglm/tree/main/results/2026-10-13-clock-cap)).

## What `./start.sh` does

Run it on the Spark that will serve the API (rank 0). `WORKER` in `.env` names
the other two (TP=3) or three (TP=4) Sparks in any order; the cables decide the
ranks and whether 3 Sparks run as a chain or a K3 ring. Each step is skipped
when already done, so running it again restarts the engine.

1. **Checks.** The options, the fabric topology, and `sparkgov.service` or
   `gpu-clock-cap.service` on every Spark (`CLOCK_CAP=0` skips that one),
   before anything is pulled, downloaded or started.
2. **Image.** Pulls `ghcr.io/enntity/atlas-sparkseek:<tag>`, whose tag is the
   git tree of [`install/`](install/). If that image is not published, or
   `BUILD=1` is set, it builds it from source
   ([`install/build.sh`](install/build.sh): Atlas at the commit pinned in
   [`install/atlas-source.json`](install/atlas-source.json), kernel target
   `deepseek-v4.1-flash`; any other engine tree is refused). It then pulls or
   copies the image to the other Sparks.
3. **Weights.** Downloads
   [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
   at the revision pinned in [`install/checkpoints.json`](install/checkpoints.json)
   into `MODEL_ROOT` (default `~/models/sparkseek`) and copies it to the other
   Sparks. It is served as published: there is no conversion step. With
   `CHECKPOINT_DIR` set, nothing is downloaded: that directory must already
   hold the release on every Spark.
4. **Serve.** Starts the worker ranks over ssh, then rank 0 here
   ([`install/start-node.sh`](install/start-node.sh)), waits for the API (up
   to 30 minutes), and asks it one smoke-test question.

Other commands: `./start.sh fabric | clock-cap | stop | status | logs [worker [HOST]] | build | download | --version`.

## Options

Each is a `start.sh` option and a line in `.env`; the command line wins.

| Option | `.env` | Default | |
|---|---|---|---|
| `--sparks N` | `SPARKS` | inferred (3 or 4) | Sparks serving together: 3 or 4. Inferred from `WORKER` (2 workers = 3 Sparks, 3 workers = 4 Sparks) when omitted. |
| `--drafts N` | `DRAFTS` | 15 | Tokens the release's draft head proposes each step (plus Markov tree speculation), 0 to 15. 0 turns the draft head off. |
| `--slots N` | `SLOTS` | 16 | Live concurrent sequence slots (`16`, `32`, or `64`). Lazy compressed-KV slabs and upfront fixed-state KV reservation keep 64-slot mode within 3-Spark memory (`2.89M` live KV tokens on 3×). |
| `--busy-chunk N` | `BUSY_CHUNK` | 16384 | Prefill chunk size in tokens while other sequences are actively decoding (`4096`, `8192`, or `16384`). Solo prefill still uses `PREFILL_ROWS`. |
| `--prefill-rows N` | `PREFILL_ROWS` | 32768 | Rows a prefill pass runs together: `8192`, `12288`, `16384`, or `32768` on both 3 Sparks and 4 Sparks. |
| `--context N` | `CONTEXT` | 1048576 | The longest sequence, prompt and reply, in tokens; at most the model's 1,048,576. |
| `--one-copy` | `ONE_COPY` | 0 | `ONE_COPY=1` keeps the weights on rank 0's Spark only: see [OneCopy](#onecopy). |
| `--port N` | `PORT` | 8894 | The API's port on rank 0. Rank R also listens on this port + R, on its own loopback. |

[`.env.example`](.env.example) lists the rest: where the weights live, the
source build and the clock cap.

## Use it

The API listens on rank 0's loopback, `http://127.0.0.1:8894/v1`, model
`sparkseek`, with no authentication. Put your own authenticated proxy in front
of it before exposing it.

```sh
curl -s http://127.0.0.1:8894/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "sparkseek", "max_tokens": 512,
  "messages": [{"role": "user", "content": "Write a haiku about three small computers."}]}'
```

Limits of this release:

- Default 16 concurrent sequences (`--slots 16`), scalable up to 64 concurrent
  sequences (`--slots 64`) with lazy compressed-KV slabs, batched speculative
  drafting, and wide L3 MoE (verified `64/64` exact at `447.8 tok/s` aggregate
  and `32/32` forced tool calls on 3 Sparks).
- Three Sparks (switchless chain or K3 triangle ring) or four Sparks (closed
  ring); two Sparks do not fit the unmodified 1214 weights losslessly.
- No speed or quality figure is claimed for the served engine until its
  receipt is under [`results/`](results/).

## Three Sparks

Supported natively in `v0.6.0` with **zero quality loss** and **zero physical
recabling**. Listing two worker Sparks in `WORKER` automatically selects
`SPARKS=3`, `PREFILL_ROWS=32768`, and `chain` or `ring` from `fabric.py`.
Every weight stays unmodified (16/24/24 uneven attention heads, `K=768` MoE
slice with reversible 1-bit compact L3 expert scales and 3-stage async prefill
prefetch, `43008/43136/43136` 0-ULP BF16-certified `HeadPick`, Token-Owner
Engram prefill + column-split decode with 262K-slot NVMe cache, zero-forward
3-rank RDMA chain ReduceScatter + AllToAll, `2,042 MiB/node` `DISPLAY_FRM`
display carveout reclamation, native FP4 compressed KV + MXFP4 indexer storage,
exact-hit direct Marconi resume, and `512/1024` CUDA graph caches). Live agreed
KV capacity is **7,109,856 tokens** (444,366 blocks — `6.78×` 1M-context
concurrency, `10.4×` `v0.5.0`), with `0 kB` process swap across all three ranks,
leaving the fourth Spark free for other workloads.

## OneCopy

By default every Spark holds the whole release, about 510 GB. With
`./start.sh --one-copy` only the Spark that runs `start.sh` (rank 0) does. The
others read their part of the weights from it over the fabric while they start,
and keep the Engram tables, about 203 GB, because every token reads those. That
saves about 307 GB on each of the other Sparks; serving is the same.

- Nothing is deleted. A Spark that already has a shard reads its own, so to
  free the space, remove the shards on the other Sparks yourself: every
  `model-*.safetensors` but the two in `engram_files` in
  [`install/checkpoints.json`](install/checkpoints.json). They cannot start
  without rank 0's copy after that.
- Rank 0's copy should be on its NVMe: every rank waits for it.
- Rank 0 serves the shards, read-only and without a password, on its fabric
  address, port 29620. Keep that link private.
- Starting three Sparks took 129 s, against 79 s from a copy on every Spark;
  replies were the same and as fast
  ([measurements](results/2026-12-28-one-copy-start/RESULT.md)). In `v0.8.1`,
  OneCopy closes its transfer sockets and trims glibc arenas (`64 KiB`
  mmap/trim threshold + `malloc_trim(0)`) before KV sizing, raising 3-Spark
  OneCopy live KV capacity from `2.60M` to **`4.77M` tokens** (`297,879` agreed
  blocks, `0 kB` process swap).

The idea is [Herlon Aguiar's (@mxfp0)](https://x.com/mxfp0/status/2137525375865426302),
of Zero Hops, who pooled four Sparks' SSDs with BeeGFS to keep one copy of the
weights: [Can four Sparks share storage faster than local NVMe?](https://zerohops.ai/blog/beegfs-four-sparks/)
OneCopy re-implements it inside the engine, with one SSD in place of the pool
and nothing to install.

## What fits

From the safetensors headers of each pinned revision
([results/2026-10-26-weights](results/2026-10-26-weights/RESULT.md),
[results/2026-10-30-nvfp4-1017](results/2026-10-30-nvfp4-1017/RESULT.md)) and
live GB10 measurements:

| Sparks | Weights | Per rank | Status |
|---|---|---|---|
| **4** | [DeepSeek's 1214 release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (FP8 + MXFP4), as published | 74.2 GiB | served by `./start.sh` (TP=4 ring, 2M+ KV tokens) |
| **3** | [DeepSeek's 1214 release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (FP8 + MXFP4), as published | 99.0 GiB (94.5 GiB w/ 1-bit L3 scales) | served by `./start.sh` (TP=3 chain or K3 ring, **7.11M** KV tokens) |
| **2** | [EXL3 2.5 bpw](https://huggingface.co/bertholomus/DeepSeek-V4.1-Flash-1017-EXL3-2.5bpw) by bertholomus, lossy | 87.1 GiB | the only published pack with KV room at TP2; not served yet |
| 2 | DeepSeek's release | 145.0 GiB | does not fit |
| 2 | EXL3 2.9 bpw (Mia-AiLab EAQ) | 99.3 GiB | no KV room at 0.88; 4-8M positions at 0.90-0.93 |
| 4 | [NVIDIA NVFP4 of 1017](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4), lossy Engram tables | 78.2 GiB | candidate, to test against the release on Sparks |

In every case the two Engram tables stay on each Spark's NVMe behind a row
cache, as TensorFold serves them. They are 203 GB in DeepSeek's release and
104 GB in NVIDIA's pack; held in memory they push four Sparks to 121.5 and
102.5 GiB a rank. KV is not the constraint: 890 bytes a token, so a 1M-token
request needs about 0.9 GB.

`tools/memory_plan.py` recomputes any row from a checkpoint's headers:

```sh
python3 tools/memory_plan.py roles --hf deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170 --out roles.json
python3 tools/memory_plan.py plan roles.json --world 4 --engram nvme
```

## The engine

Atlas already serves DeepSeek-V4-Flash, one request at a time on two Sparks
with expert parallelism. V4.1 reuses its MoE routing, MXFP4 expert kernels,
mHC and attention projections, but its attention cache is new: a 128-token
window on every layer, compressed KV and indexer top-k produced at a few layers
and shared by the layers after them, a two-level top-k, and Engram n-gram
tables. So it is its own model type, `deepseek_v41`, on the Enntity/atlas
branch `upstream/deepseek-v41-flash-1214`, pinned in
[`install/atlas-source.json`](install/atlas-source.json)
([docs/ENGINE.md](docs/ENGINE.md) has the engine's history).

## Credits & Attribution

`start.sh`, `fabric.py`, `gpu-clock-cap.sh` and the tooling in `install/` are
adapted from [SparkGLM](https://github.com/Enntity/sparkglm) (AGPL-3.0-only);
the container flags in `install/start-node.sh` follow
[LLooM](https://github.com/Enntity/lloom)'s Atlas recipe (MIT,
[`LICENSES/MIT-LLooM.txt`](LICENSES/MIT-LLooM.txt)).

DeepSeek-V4.1-Flash and its reference implementation are DeepSeek's (MIT).
SparkSeek `v0.7.1`'s independent clean-room implementations in
[Enntity/atlas](https://github.com/Enntity/atlas) (AGPL-3.0-only) were also
informed by:

- **D-Cut** (`arXiv:2607.14647`): adaptive multi-sequence speculative batch
  pruning (`mtp_dcut.rs`).
- **[knapcio/ds41-fast](https://github.com/knapcio/ds41-fast)**: MXFP6 draft
  LM head compression, 0-ULP certified MXFP4 target LM head screening research,
  TP=3 uneven-head rebalancing analysis, L2-banded MoE prefill tiling ideas,
  and CUDA 13.5 SM121 tuning.
- **[christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f)**
  and **Christopher Owen** (`Enntity/atlas#63`): CUDA 13.5 SM121
  runtime/toolchain upgrades, wide-M prefill routing evaluation, and the
  64-sequence scaling suggestion (`layer_multi_graph` / `mtp_accept_debug`
  bounds and `--slots 64`).
- **NVIDIA/hyperflare-inference**, **ALDRISE Engine DSV41**, and **Bonelli
  Systems Pico**: public DGX Spark GB10 DeepSeek-V4.1-Flash engineering
  references and SparkModelBench comparator baselines.
- **Alex Ellis / OpenFaaS Ltd**: [RigMark](https://github.com/alexellis/rigmark)
  and [RigMark Quality](https://github.com/alexellis/rigmark-quality) benchmark
  suites.
- **[Enntity/sparkgov](https://github.com/Enntity/sparkgov)**: dynamic DGX
  Spark GPU frequency and thermal governor.

Capacity figures for other engines and the TP2 pack's quality are their
authors': MiaAI-Lab's TensorFold recipe for four Sparks, bertholomus's EXL3
packs and two-Spark TensorFold recipe, Mia-AiLab's EAQ packs, NVIDIA's NVFP4
pack and its accuracy results.

## License

AGPL-3.0-only ([LICENSE](LICENSE)); see [NOTICE](NOTICE). The model weights
are not distributed here.
