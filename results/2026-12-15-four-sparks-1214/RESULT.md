<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# DeepSeek-V4.1-Flash-1214 on four Sparks at engine pin `d742c6fb` (2026-12-15)

Four-Spark receipt for SparkSeek `0.3.0` on DeepSeek's published checkpoint
(`deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522`,
510,296,712,944 bytes across 48 safetensors shards, served lossless as published)
and the pinned Atlas engine (`Enntity/atlas` commit
`d742c6fba0b31eeb822bbc43607b41861d505828`, tree
`1a5544b52a5c8f88736ffcd2dfad877039dc680e`, branch
`upstream/deepseek-v41-flash-1214`).

Both starts ran on four DGX Sparks (GB10, 128 GB) in a closed ConnectX-7 RDMA
ring with the `0.3.0` launch contract in `install/serve.py`:
`--max-num-seqs 16 --max-batch-size 16 --max-prefill-tokens 32768 --tool-call-parser deepseek_v41 --enable-prefix-caching`,
`ATLAS_DSV41_ROWS=32768`, `ATLAS_EP_PROTOCOL=v2`, `ATLAS_DSV41_PDL=1`,
`ATLAS_GLM_CMD_RDMA=1`, `ATLAS_PLE_FAULT_POOL=1`, and no profiler enabled.
The default start enables the release's draft head across up to 16 concurrent
sequences (`--speculative --num-drafts 5`, `ATLAS_DSV41_DRAFT=1`,
`ATLAS_MTP_MAX_SEQS=16`, `ATLAS_MTP_DFLASH_CTX_SCOPED=1`,
`ATLAS_MTP_K_LADDER=1:5,4:5,8:5,16:5`, `ATLAS_MTP_GATE_FORCE=1`).
Both starts booted with 16–20 GiB free unified memory per Spark and passed the
smoke check (`17*23` -> `391` in `0.14 s`).

## Cold 32,000-token prefill

Three cold runs per start on the 1,449-token sequence from
[2026-11-15-reference-depth](../2026-11-15-reference-depth/RESULT.md) repeated
to 32,000 tokens (`max_tokens=1`, greedy). Runs 2 and 3 salt position 0 (`1001`,
`1002`) so `cached_tokens` is `0` with Marconi prefix caching active.

| Start | Cold 32,000-token prefill (s) | tok/s |
|---|---|---|
| defaults (`--prefill-rows 32768 --drafts 5`) | 4.04, 3.80, 3.80 | 7,924, 8,419, 8,426 |
| `--prefill-rows 32768 --drafts 0` | 3.99, 3.80, 3.82 | 8,025, 8,412, 8,375 |

- Both starts ran with zero page-reclaim stalls and 16–20 GiB free unified
  memory on every Spark (down from ~99 GiB used and a 20.07 s stall at 16,384
  rows in `0.2.0`, after capping `attn_records` and tiling L1/L3 weights).

## Warm prefix cache (Marconi)

Replaying run 1's unsalted 32,000-token prompt immediately after the three cold
runs (`31,984` of `32,000` tokens cached), plus a 29,229-token needle prompt
run cold and then warm (`29,216` tokens cached, greedy `max_tokens=32`):

| Start | Warm 32,000-token prefill | 29,229-token needle (cold -> warm) | Cold == warm |
|---|---|---|---|
| defaults (`--prefill-rows 32768 --drafts 5`) | 0.202 s (158,801 tok/s, TTFT 197.2 ms) | 3.539 s -> 0.282 s (`739184`) | True |

## Single-stream decode and copy speculation

Three runs each of the Prose (500 tokens), Python (500 tokens), and JSON
(400 tokens) prompts from
[2026-11-17-four-sparks-base](../2026-11-17-four-sparks-base/RESULT.md#the-prompts),
plus three runs of a 1,024-token verbatim Python file rewrite (single-constant
edit, adaptive copy speculation), greedy. Rates are the engine's own `Done:`
lines from rank 0 (`raw/*/done-lines.txt`).

| Start | Prose 500 (tok/s) | Python 500 (tok/s) | JSON 400 (tok/s) | File Rewrite 1024 (tok/s) |
|---|---|---|---|---|
| defaults (`--drafts 5`) | 59.7, 60.6, 58.1 | 108.5, 106.1, 112.1 | 99.4, 105.6, 98.9 | 372.1, 347.1, 342.4 |
| `--drafts 0` | 43.7, 46.4, 46.5 | 43.9, 46.6, 46.5 | 44.6, 46.7, 46.6 | — |

- With `--drafts 5`, accepted tokens per step (`tok_step`) were 1.87–1.97 on
  Prose, 4.27–4.42 on Python, 3.68–3.92 on JSON, and 57.17 on File Rewrite;
  TTFT was 108.9–131.8 ms (warm rewrite TTFT 121.4–123.4 ms).
- **Lossless greedy parity**: after salted cold 32,000-token and 9,000-token
  prompts, `default` (`--drafts 5`), `drafts0` (`--drafts 0`), and the prior
  `0.2.0` (`65afb47f`) receipt all generated the exact same 64 greedy tokens
  (`raw/*/tokens.txt`, `raw/*/tokens_raw.json`).

## Concurrent decode up to C=16

Distinct requests (256 tokens/request, greedy) across concurrency widths C=4,
C=8, and C=16 (`raw/*/concurrent.txt`):

| Start / Workload | C=4 agg (tok/s) | C=8 agg (tok/s) | C=16 agg (tok/s) | C=16 avg/req (tok/s) | C=16 avg TTFT |
|---|---|---|---|---|---|
| defaults (`--drafts 5`), Prose | 130.39 | 155.91 | 218.09 | 14.28 | 119.1 ms |
| defaults (`--drafts 5`), Code | 160.62 | 226.27 | 319.97 | 20.84 | 107.8 ms |
| `--drafts 0`, Prose | 103.84 | 153.82 | 210.37 | 13.16 | 121.2 ms |

## Native ViT vision and DSML tool calling (`default`)

From `raw/default/vision-dsml.txt`:

- **DSML tool calling**: `get_cluster_telemetry` parsed cleanly with
  `{"node": "node-03", "include_rdma": true}` (`0.98 s` wall).
- **Native ViT vision**: `carrots.jpeg` (460 prompt tokens, TTFT 375.9 ms,
  0.82 s wall) and `corn.jpeg` (205 prompt tokens, TTFT 228.8 ms, 0.68 s wall)
  both described accurately.

## Against the 2026-12-14 (`0.2.0`) receipt

Same 1214 checkpoint and same four DGX Sparks (`65afb47f` -> `d742c6fb`):

| Metric | 2026-12-14 (`65afb47f`, `0.2.0`) | 2026-12-15 (`d742c6fb`, `0.3.0`) | Delta |
|---|---|---|---|
| Cold 32K prefill (defaults) | 5.00, 4.77, 4.77 s (6,406–6,713 tok/s) | 4.04, 3.80, 3.80 s (7,924–8,426 tok/s) | +25.5% |
| Warm 32K Marconi hit | 0.214 s (TTFT 210.3 ms) | 0.202 s (TTFT 197.2 ms) | -5.6% wall |
| C=1 Prose 500 (defaults) | 56.6, 59.8, 58.9 tok/s | 59.7, 60.6, 58.1 tok/s | +1.3% best |
| C=1 Python 500 (defaults) | 99.6, 100.3, 103.5 tok/s | 108.5, 106.1, 112.1 tok/s | +8.3% best |
| C=1 JSON 400 (defaults) | 87.9, 96.3, 92.3 tok/s | 99.4, 105.6, 98.9 tok/s | +9.7% best |
| C=1 File Rewrite 1024 | — | 372.1, 347.1, 342.4 tok/s | copy spec |
| Concurrent C=4 Prose | 82.54 agg tok/s | 130.39 agg tok/s | +58.0% |
| Concurrent C=8 Prose | 134.43 agg tok/s | 155.91 agg tok/s | +16.0% |
| Concurrent C=16 Prose | unsupported (C=8 cap) | 218.09 agg tok/s (`drafts 0`: 210.37) | new |
| Concurrent C=4 / 8 / 16 Code | unsupported at C=16 | 160.62 / 226.27 / 319.97 agg tok/s | new |
| Vision TTFT (`carrots` / `corn`) | 464.9 ms / 319.7 ms | 375.9 ms / 228.8 ms | -19% / -28% |
| 32K & 9K 64-tok greedy parity | reference | bit-exact vs `drafts 0` and `0.2.0` | lossless |

## Files

- `raw/default/`, `raw/drafts0/`: unedited outputs for `smoke.txt`,
  `prefill-32000.txt`, `tokens.txt`, `tokens_raw.json`, `decode.txt`,
  `concurrent.txt`, `done-lines.txt`, plus `marconi.txt`, `rewrite.txt`, and
  `vision-dsml.txt` on `default`.
- `SHA256SUMS`: SHA-256 digests of every file under `raw/`.
