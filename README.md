<!-- SPDX-License-Identifier: AGPL-3.0-only -->
![SparkSeek v0.6.0 — DeepSeek-V4.1-Flash-1214 lossless on three or four NVIDIA DGX Sparks](docs/banner.png)

# SparkSeek

DeepSeek-V4.1-Flash-1214 on **three or four** NVIDIA DGX Sparks, served by the
[Atlas](https://github.com/Enntity/atlas) inference engine. It is the sibling
of [SparkGLM](https://github.com/Enntity/sparkglm) and
[SparkQwen](https://github.com/Enntity/sparkqwen), and follows their rules:
a pinned engine, weights loaded as published unless an option says otherwise,
and receipts for every claim.

**Status: v0.6.4 serves DeepSeek-V4.1-Flash-1214 lossless as published on both
3 Sparks (TP=3, switchless RDMA chain or K3 triangle ring, ~2.8M–7.1M live KV
tokens with 256-slot / 1.5 GiB RAM + 16 GiB O_DIRECT NVMe Marconi tail+branch
prefix caching, cached-chunk fast-skip, 512K-row Engram cache, native sampling
defaults with thinking-loop & reply-reserve protection, speculative thinking &
strict-grammar decode, and full 2 GB growth headroom) and 4 Sparks (TP=4, closed
RDMA ring) from the same image and config.** Set
`WORKER` in `.env` to two hosts for 3 Sparks or three hosts for 4 Sparks and run
`./start.sh` — cluster size, topology, and per-size defaults are selected
automatically.

`./start.sh` prepares the pinned engine (`bde8e15ce`,
[Atlas-Inf/atlas#529](https://github.com/Atlas-Inf/atlas/pull/529)) and serves
the full unmodified 1214 release with 1M-token context window (multi-million
live KV tokens on 3 Sparks via native FP4 compressed KV + MXFP4 indexer storage,
reversible lossless 1-bit compact L3 expert scales, and `2,042 MiB/node`
`DISPLAY_FRM` display carveout reclamation; `2M+` on 4 Sparks), exact-hit direct
Marconi prefix caching (`0.009–0.014 s` replay at 8K–32K, `0.156 s` at 262K),
32K-aligned CQSP-64 encoder prefill, SM121 MXFP4 fused prefill indexer, 3-stage
async compact-scale prefill MoE, bit-exact TP=3 Token-Owner Engram prefill,
SM121 L1/L3 decode and wide MoE kernels, zero-forward 3-rank RDMA chain
ReduceScatter + AllToAll, shipped 3L DSpark Markov tree drafting (`--drafts 7`)
with 0-ULP BF16-certified `HeadPick`, piecewise single- and multi-sequence CUDA
graphs up to 16 concurrent sequences, native multi-image ViT vision on rank 0,
DSML tool calling (`65K` output cap), and adaptive copy speculation.

![SparkSeek v0.6.0 — 4x Ring vs 3x Chain on SparkModelBench](docs/sparkseek-v060-tp3-launch.png)

Measured on the full 7-lane non-portable
[SparkModelBench](https://github.com/Enntity/sparkmodelbench) suite at
`--effort low` (lossless native weights, 1M context, `2,200 MHz` GPU clock cap,
zero sampling clamp, zero harness errors):

| Metric | 4× DGX Spark Ring ([receipt](results/2026-12-17-sparkmodelbench-v050-tp4/RESULT.md)) | 3× DGX Spark Chain `v0.6.0` ([receipt](results/2026-12-19-sparkmodelbench-v060-tp3/RESULT.md)) | 3× / 4× |
|---|---:|---:|---:|
| **SparkIndex** (native, 0 lossy flags) | **91.4 / 100** | **83.5 / 100** (`+1.7` vs `v0.5.0`) | **91.4%** |
| **Agreed Live KV Capacity** | **2.0M+ tok** | **7,109,856 tok** (`10.4×` `v0.5.0`) | **6.78× 1M** |
| **Decode · Code / Prose / Structured** (15/15 gates) | **117.81 / 75.47 / 161.12 tok/s** | **92.25 / 60.10 / 125.25 tok/s** | **77.7%–79.6%** |
| **Cold Prefill · 8K / 32K / 64K / 131K / 262K** | **10.5K / 13.9K / 14.4K / 14.4K / 14.2K** | **8.8K / 11.4K / 11.6K / 11.6K / 11.4K** | **80.3%–84.2%** |
| **Warm Marconi Replay · 8K–262K** (100% cached) | **0.08–0.29 s** (98K–893K tok/s) | **0.009–0.156 s** (`204.9×` @ 32K) | exact direct resume |
| **Concurrency · C1 / C2 / C4 / C8** (agg tok/s) | **82.4 / 132.6 / 185.1 / 260.7** | **61.2 / 97.9 / 142.9 / 193.9** | **74.4%–77.2%** |
| **Staggered C4** (4× 15.5K wall) | **17.15 s** (0.58 s gap) | **21.28 s** (0.74–1.32 s gap) | **80.6%** |
| **RigMark Quality** | **10 / 12** | **10 / 12** (all 4 coding suites) | **100%** |
| **2-Hop Needles** (16K–131K) | **24 / 24** (66.17 s) | **24 / 24** (105.86 s) | **100%** |
| **Prompt NLL** (short / 32K / overall) | **1.29915 / 0.55530 / 0.87374** (0 NaN) | **1.29446 / 0.55468 / 0.87138** (0 NaN) | exact parity |

Published SparkModelBench runs:
`deepseek-v41-flash-1214-sparkseek-atlas-fbcf7d9d0-tp4` (4×) and
`deepseek-v41-flash-1214-sparkseek-v060-tp3` (3×). Prior receipts:
[2026-12-18 (`0.5.0` 3×)](results/2026-12-18-sparkmodelbench-v050-tp3/RESULT.md),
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
- Nothing else using the GPUs' memory (especially on 3 Sparks, where weights
  take ~99 GiB per rank). GB10 memory is shared with the host.
- The GPU clock capped on every Spark: run `./start.sh clock-cap` once (it
  asks for `sudo` on each). Uncapped, a long cold prefill can power a Spark
  off with nothing in any log; SparkGLM measured this on the same hardware
  ([its results](https://github.com/Enntity/sparkglm/tree/main/results/2026-10-13-clock-cap)),
  and a Spark it capped is capped here too.

## What `./start.sh` does

Run it on the Spark that will serve the API (rank 0). `WORKER` in `.env` names
the other two (TP=3) or three (TP=4) Sparks in any order; the cables decide the
ranks and whether 3 Sparks run as a chain or a K3 ring. Each step is skipped
when already done, so running it again restarts the engine.

1. **Checks.** The options, the fabric topology, and `gpu-clock-cap.service` on
   every Spark (`CLOCK_CAP=0` skips that one), before anything is pulled,
   downloaded or started.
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
| `--drafts N` | `DRAFTS` | 7 | Tokens the release's draft head proposes each step (plus Markov tree speculation), 0 to 15. 0 turns the draft head off. |
| `--prefill-rows N` | `PREFILL_ROWS` | 32768 | Rows a prefill pass runs together: `8192`, `12288`, `16384`, or `32768` on both 3 Sparks and 4 Sparks. |
| `--context N` | `CONTEXT` | 1048576 | The longest sequence, prompt and reply, in tokens; at most the model's 1,048,576. |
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

- Up to 16 concurrent sequences (`--max-num-seqs 16 --max-batch-size 16`) with
  batched speculative drafting and wide L3 MoE across all widths up to C=16.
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

## Credits

`start.sh`, `fabric.py`, `gpu-clock-cap.sh` and the tooling in `install/` are
adapted from [SparkGLM](https://github.com/Enntity/sparkglm) (AGPL-3.0-only);
the container flags in `install/start-node.sh` follow
[LLooM](https://github.com/Enntity/lloom)'s Atlas recipe (MIT,
[`LICENSES/MIT-LLooM.txt`](LICENSES/MIT-LLooM.txt)).

DeepSeek-V4.1-Flash and its reference implementation are DeepSeek's (MIT).
Capacity figures for other engines and the TP2 pack's quality are their
authors': MiaAI-Lab's TensorFold recipe for four Sparks, bertholomus's EXL3
packs and two-Spark TensorFold recipe, Mia-AiLab's EAQ packs, NVIDIA's NVFP4
pack and its accuracy results.

## License

AGPL-3.0-only ([LICENSE](LICENSE)); see [NOTICE](NOTICE). The model weights
are not distributed here.
