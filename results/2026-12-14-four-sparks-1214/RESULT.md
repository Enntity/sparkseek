<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# DeepSeek-V4.1-Flash-1214 on four Sparks at engine pin `65afb47f` (2026-12-14)

First full four-Spark receipt on DeepSeek's updated checkpoint
(`deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522`,
510,296,712,944 bytes across 48 safetensors shards, served as published) and
the pinned Atlas engine (`Enntity/atlas` commit
`65afb47f2f3b459643cd6cec1772fbee15843a52`, branch
`upstream/deepseek-v41-flash-1214`, cut from `Atlas-Inf/main` at `2d67d6f82`).

Every start below ran on four DGX Sparks (GB10, 128 GB) in a closed ConnectX-7
RDMA ring with the launch contract pinned in `install/serve.py`:
`--max-num-seqs 8 --max-batch-size 8 --tool-call-parser deepseek_v41 --enable-prefix-caching`,
`ATLAS_EP_PROTOCOL=v2`, `ATLAS_DSV41_PDL=1`, `ATLAS_GLM_CMD_RDMA=1`,
`ATLAS_PLE_FAULT_POOL=1`, and no profiler enabled. Three starts were run, each
from a fresh restart, with the smoke check (`17*23` -> `391`) passing on all
three.

## Cold 32,000-token prefill

Three cold runs per start on the 1,449-token sequence from
[2026-11-15-reference-depth](../2026-11-15-reference-depth/RESULT.md) repeated
to 32,000 tokens (`max_tokens=1`, greedy). Runs 2 and 3 replace position 0 with
a distinct salt token (`1001`, `1002`) so `cached_tokens` is `0` with prefix
caching enabled.

| Start | Cold 32,000-token prefill (s) | tok/s |
|---|---|---|
| defaults (8,192 rows, 5 drafts) | 5.00, 4.77, 4.77 | 6,406, 6,703, 6,713 |
| `--prefill-rows 16384` (5 drafts) | 20.07, 5.28, 4.59 | 1,595, 6,065, 6,967 |
| `--prefill-rows 16384 --drafts 0` | 4.75, 4.54, 4.54 | 6,736, 7,046, 7,042 |

- All three starts ran with Marconi prefix caching enabled, which saves tail
  and leaf aux snapshots on every cold 32,000-token prompt (~200 ms total across
  the 32-token tail split and two pinned 105 MB D2H copies).
- On `--prefill-rows 16384` with both `--drafts 5` and `--max-num-seqs 8`,
  unified memory on a 128 GB Spark sat near ~99 GiB used and triggered Linux
  page-cache reclaim during runs 1 and 2 (20.07 s and 5.28 s) before settling
  to 4.59 s (6,967 tok/s) on run 3. Neither `default` (8,192 rows) nor
  `--prefill-rows 16384 --drafts 0` hit that pressure.

## Warm prefix cache (Marconi)

Replaying run 1's unsalted 32,000-token prompt immediately after the three cold
runs (`31,984` of `32,000` tokens cached), plus a 29,229-token needle prompt
run cold and then warm (`29,216` tokens cached, greedy `max_tokens=32`):

| Start | Warm 32,000-token prefill | 29,229-token needle (cold -> warm) | Cold == warm |
|---|---|---|---|
| defaults (8,192 rows, 5 drafts) | 0.214 s (149,696 tok/s, TTFT 210.3 ms) | 4.256 s -> 0.312 s (`739184`) | True |
| `--prefill-rows 16384` (5 drafts) | 0.211 s (151,477 tok/s, TTFT 208.1 ms) | 4.272 s -> 0.296 s (`739184`) | True |

## Single-stream decode

Three runs each of the same Prose (500 tokens), Python (500 tokens), and JSON
(400 tokens) prompts from
[2026-11-17-four-sparks-base](../2026-11-17-four-sparks-base/RESULT.md#the-prompts),
greedy, in the order made. Rates are the engine's own `Done:` lines from rank 0
(`raw/*/done-lines.txt`).

| Start | Prose, 500 tokens (tok/s) | Python, 500 tokens (tok/s) | JSON, 400 tokens (tok/s) |
|---|---|---|---|
| defaults (8,192 rows, 5 drafts) | 56.6, 59.8, 58.9 | 99.6, 100.3, 103.5 | 87.9, 96.3, 92.3 |
| `--prefill-rows 16384` (5 drafts) | 55.5, 45.7, 58.8 | 70.5, 100.5, 103.7 | 58.1, 95.9, 92.4 |
| `--prefill-rows 16384 --drafts 0` | 44.4, 47.4, 47.4 | 44.5, 47.3, 47.3 | 45.2, 47.4, 47.4 |

- With `--drafts 5` on `default`, accepted tokens per step (`tok_step`) were
  1.89 to 1.91 on Prose, 4.25 to 4.29 on Python, and 3.61 to 3.68 on JSON; TTFT
  was 119.8 to 163.5 ms. One repetition in three includes the 16-step periodic
  serial refresh (`serial=0.12` or `0.13`), matching the prior engine's schedule.
- On `--prefill-rows 16384` with 5 drafts, the same unified-memory pressure
  stalled rep 1 Python/JSON (70.5 / 58.1 tok/s) and rep 2 Prose (45.7 tok/s)
  before rep 3 settled at 58.8 / 103.7 / 92.4 tok/s. Use the default
  `--prefill-rows 8192` when serving with `--drafts 5` and 8 concurrent slots.
- After salted cold 32,000-token and 9,000-token prompts, all three starts
  (`default`, `rows16384`, and `rows16384-drafts0`) produced the exact same 64
  greedy tokens (`raw/*/tokens.txt`, `raw/*/tokens_raw.json`).

## Concurrent decode, vision, and DSML tool calling (`default`)

Run once each (`n=1`) on the `default` start (`raw/default/concurrent.txt`,
`raw/default/vision-dsml.txt`):

- **Concurrent C=4** (4 requests x 256 tokens): 12.41 s wall, 1,024 output
  tokens, **82.54 agg tok/s** (21.38 tok/s avg/req, 176.6 ms avg TTFT).
- **Concurrent C=8** (8 requests x 256 tokens): 15.23 s wall, 2,048 output
  tokens, **134.43 agg tok/s** (16.82 tok/s avg/req, 178.6 ms avg TTFT).
- **DSML tool calling**: `get_cluster_telemetry` parsed cleanly with
  `{"node": "node-03", "include_rdma": true}` (`0.88 s`, `117.7 tok/s` on
  `done-lines.txt`).
- **Native ViT vision**: `carrots.jpeg` (460 prompt tokens, TTFT 464.9 ms, 1.12 s
  wall) and `corn.jpeg` (205 prompt tokens, TTFT 319.7 ms, 0.84 s wall) both
  described accurately.

## Against the 2026-11-19 receipt

The 2026-11-19 receipt (`fb3b99b6`) measured the earlier 1017 checkpoint with
`--max-num-seqs 1`, text-only (no vision tower), and prefix caching off. This
receipt (`65afb47f`) measures the 1214 checkpoint with Marconi prefix caching
on, up to 8 concurrent sequences, native vision, DSML tool calling, single-collective
column-split MoE `w2`, overlapped per-stripe ReduceScatter, beside-stream MoE
routing overlap, coalesced `dsv41_mxg` output staging, and page-locked Marconi
aux staging. Because the checkpoint and serving features both changed, treat
this as a package-level comparison:

| Metric | 2026-11-19 (`fb3b99b6`, 1017, C=1, no cache) | 2026-12-14 (`65afb47f`, 1214, C=8, Marconi + Vision) |
|---|---|---|
| Cold 32K prefill, defaults (8,192) | 5.04, 4.52, 4.53 s | 5.00, 4.77, 4.77 s |
| Warm 32K prefill, defaults | not supported | 0.214 s (149,696 tok/s) |
| Cold 32K prefill, 16,384, drafts 0 | 4.65, 4.38, 4.38 s | 4.75, 4.54, 4.54 s |
| Prose 500, defaults | 55.2, 58.6, 58.2 tok/s | 56.6, 59.8, 58.9 tok/s |
| Python 500, defaults | 100.6, 100.1, 104.3 tok/s | 99.6, 100.3, 103.5 tok/s |
| JSON 400, defaults | 90.7, 98.0, 92.8 tok/s | 87.9, 96.3, 92.3 tok/s |
| Concurrent C=4 / C=8 | not supported (C=1 only) | 82.54 / 134.43 agg tok/s |
| Vision + DSML tool calling | not supported | native ViT + `deepseek_v41` DSML |

## Files

- `raw/default/`, `raw/rows16384/`, `raw/rows16384-drafts0/`: unedited outputs
  for `smoke.txt`, `prefill-32000.txt`, `marconi.txt` (drafts-on starts),
  `tokens.txt`, `tokens_raw.json`, `decode.txt`, `done-lines.txt`, plus
  `concurrent.txt` and `vision-dsml.txt` on `default`.
- `SHA256SUMS`: SHA-256 digests of every file under `raw/`.
