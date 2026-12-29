<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# The engine: DeepSeek-V4.1-Flash on Atlas

SparkSeek serves DeepSeek-V4.1-Flash-1214 with
[Atlas](https://github.com/Enntity/atlas), like SparkGLM and SparkQwen. This
page records what Atlas already has, what V4.1 needs that it does not, and the
order the work lands in. Status as of 2026-12-29 (`v0.8.1`): the pinned engine
(`install/atlas-source.json`, commit `1b1f6e314`, tree `a1e6628a134d`, branch
`upstream/deepseek-v41-flash-1214`, built on SM121 CUDA 13.5) loads DeepSeek's
1214 release lossless as published with pure built-in defaults (`--drafts 15`,
`--slots 16`, `--busy-chunk 16384`, zero env overrides) and serves it on **both
three and four Sparks**:
- **4 Sparks (TP=4 closed RDMA ring)**: 32,768-row CED prefill (`8,192` /
  `12,288` / `16,384` / `32,768`), HOST_NUMA RDMA ring + pairwise ReduceScatter,
  CQSP-64 encoder prefill, SM121 native MXFP4 fused prefill indexer, GPU-planned
  96×192 W1W3 + 4-band `PM_BAND_M=8320` 1-pass `w2_direct_nt5` + `sh_w2_data pm_cp16`
  L2-banded prefill MoE, dense L1 `nc256` L2 prefetch and balanced PDL
  scheduling, lossless MXFP6 draft LM head, `C=2..4` per-sequence gate +
  `C=5..8` D-Cut (`ratio=0.25`, `min_seqs=5`, `1:15,2:5,4:3,8:5,16:3` ladder),
  `16K` C4 decode-share, calibrated TP=4 verify cost (`18.5,1.35,1.7,2.8` /
  `18.5,1.35`), batched on-GPU BF16 verify sampling (`sample_bf16_batch`,
  `32.8–39.5 µs` across `R=1..32` at `V=129,280`) with overlapped speculative
  XGrammar bitmasks, single-gather TP `head_shares` unpack (`13.5 µs`),
  zero-alloc fast nucleus CPU fallback + `HeadPick` hold-off, graphed
  stop-on-arrival L2 weight prefetch, 40-CTA 1-wave vectorized fused HC,
  `14.48M` max KV tokens (`905,144` blocks), `12/12` perfect RigMark Quality,
  `6/6` capabilities, `96.91 tok/s` stock sampling (`253.5 tok/s` at C16,
  `258.4 tok/s` C8 `json_object`), up to `16.52K` tok/s cold prefill and
  `4.11M` tok/s peak warm Marconi replay (`0.007–0.130 s`).
- **3 Sparks (TP=3 switchless RDMA chain or K3 triangle ring)**: 32,768-row CED
  prefill aligned to `held.total * 16` (`32,784` rows keeping `Layer::owned()`,
  CQSP-64, and pipelined AllGather/ReduceScatter active), zero-forward 3-rank
  chain ReduceScatter (`oneshot_rs3_chain`) + AllToAll, lossless uneven sharding
  (`16/24/24` attention heads, `K=768` 4-band `PM_BAND_M=8320` 1-pass
  `w2_direct_nt5` + `sh_w2_data pm_cp16` L2-banded MoE with reversible 1-bit
  compact L3 expert scales `135.0 -> 23.1 MiB/layer`, uncompacted `mtp.*` draft
  scales, lossless MXFP6 draft LM head, `43008/43136/43136` 0-ULP BF16-certified
  `HeadPick` and Markov draft head), bit-exact Token-Owner Engram prefill
  (`24×` less RDMA, `max_abs=0.0000` on Layer 1) + column-split decode with
  262K-slot NVMe row cache, 256-slot Marconi prefill-only tail+branch prefix
  cache (1.5 GiB bounded host aux + 16 GiB O_DIRECT NVMe spill tier +
  cached-chunk fast-skip + exact-hit direct resume + exact-leaf `cached_tokens`
  API usage reporting), batched on-GPU BF16 verify sampling with overlapped
  speculative XGrammar bitmasks and single-gather TP `head_shares` unpack
  (`79.56 tok/s` stock sampling `+43.7%` vs `v0.7.1`, `204.3 tok/s` C8
  `json_object` grammar with `0` minor page faults/s), speculative thinking
  (`ATLAS_MTP_SPEC_THINK=1`) and strict-grammar decode (`ATLAS_STRICT_SPEC=1`)
  with forced DSML tool calling (`tool_choice: "required"` and named functions),
  GPU-argmax `<think>` fast path preserved under the 5-repeat think-loop
  watchdog, `2,042 MiB/node` `DISPLAY_FRM` display carveout NVML accounting,
  zero-alloc logical `PagedKvCache` (`0.0 GB` dead pools) + native FP4
  compressed KV + MXFP4 indexer storage (`4.77M` live KV tokens / `297,879`
  blocks under OneCopy at `--slots 16` with TP=3 `--gpu-memory-utilization
  0.985`, `2.89M+` live KV tokens at `--slots 64`), pre-KV OneCopy connection
  hang-up + `malloc_trim(0)` and `64 KiB` glibc mmap/trim threshold (`< 120 KiB`
  TP=3 expert scale slices), lazy compressed-KV slab allocation (`SeqState::alloc_lazy`) with upfront
  fixed-state KV budget reservation, unified `forward_multi_seq_rows` routing
  for `>16`-seq `decode_batch` steps, stream-synchronized LRU piecewise CUDA
  graph caches (`512`/`1024`), calibrated TP=3 DSpark tree speculation
  (`24.0,1.8,2.2,3.8` / `24.0,1.8`, `C=2..4` per-seq gate + `C=5..8` D-Cut
  `0.25` with `min_seqs=5`, `1:15,2:5,4:3,8:5,16:3` ladder), configurable busy
  prefill chunk (`--busy-chunk 4096|8192|16384`, default `16384`), and glibc
  allocator tuning (`mallopt` + `malloc_trim`).

Attribution: built independently in `Enntity/atlas` (AGPL-3.0-only), informed
by DeepSeek's reference implementation (MIT), D-Cut (`arXiv:2607.14647`),
`knapcio/ds41-fast`, `christopherowen/spark-ds41f` and Christopher Owen's
64-sequence draft suggestion (`Enntity/atlas#63`),
`NVIDIA/hyperflare-inference`, `ALDRISE Engine DSV41`, `Bonelli Systems Pico`,
Alex Ellis / OpenFaaS Ltd (`RigMark` & `RigMark Quality`), and
`Enntity/sparkgov`.

Both cluster sizes share fused SM121 `mxf8f6f4` L1/L3 decode and wide MoE
kernels (`17 <= M <= 128`), 1-launch multi-sequence batched sparse attention,
piecewise single- and multi-sequence layer CUDA graphs plus a single-graph
DSpark draft body, Markov speculative tree drafting and verification with
expected-rate draft cut, multi-rank batched short-prompt prefill
(`prefill_multi`), batched speculative and plain multi-sequence decode up to
64 concurrent sequences (`--slots 16|32|64`, default 16), adaptive copy
speculation, zero-flag GB10 defaults (`dsv41_defaults.rs`), native multi-image
ViT vision (chunk-sized 34,832-row window, 65K vision rows/request) with VL
routing bias and Engram VL masking, `deepseek_v41` DSML tool calling (`65K`
output cap, including forced `tool_choice: "required"` and named functions),
literal `<｜deepseek_image｜>` text tokenization fix, full prompt-logprob
fidelity, and Engram tables read from each Spark's NVMe through an async-event
fault-pool row cache. The steps below are the order the work landed in; where
a step still says what is not built, the status here is the later word.

## Branch

`upstream/deepseek-v41-flash-1214`, cut from Atlas-Inf `main` at `2d67d6f82`,
so the series stays proposable upstream. It replaces
`upstream/deepseek-v41-flash-20261114` (cut at `d080d6b7d`) and
`upstream/deepseek-v41-flash-20261026` (cut at `504063ad`). Pinned in
`install/atlas-source.json`.

## What V4.1 changes from V4

From DeepSeek's reference `inference/model.py` and the published config:

| | DeepSeek-V4-Flash (in Atlas) | DeepSeek-V4.1-Flash-1017 |
|---|---|---|
| Shape | 43 layers, hidden 4096, 256 experts, q_lora 1024 | 40 layers, hidden 5120, 384 experts (inter 2304), q_lora 1280 |
| Routing | first 3 layers hash-routed | no hash layers; separate VL bias for image tokens |
| Attention | CSA 4:1 / HCA 128:1, a compressor and indexer per layer | 128-token window everywhere; compressed 2:1 (layers 2-19) and 1:1 (20-39) |
| KV sharing | none | compressed KV and index keys only at layers 2, 8, 14, 20, reused by the layers after each |
| Indexer | per CSA layer | at layers 2, 8, 14, 20, 24, 28, 32, 36 (32 heads x 128), reused in between; a two-level top-k from layer 20 (2048 candidate blocks of 8) |
| KV dtype | FP8 | compressed KV FP4 + E4M3/16; index keys FP4 + E8M0/32; window FP8 + E8M0/32 |
| FP8 weight blocks | 128 x 128 | 32 x 32 (UE8M0) |
| Engram | none | n-gram hash tables at layers 1 and 14 (2 x 384M rows x 256 FP8), a gated add into the mHC stream |
| Drafter | one MTP module, or DSpark stages | three DSpark stages: block of 5, Markov head, confidence head, 128 experts top-3 |
| Vision | none | 32-layer ViT and aligner; image spans skip Engram |
| Prompt format | DSML `tool_calls` blocks | DSML ` calls` / ` invoke` / ` parameter` (leading space), numeric reasoning effort 1-100, mid-conversation `<｜System｜>`, `namespace::name` tools, image placeholders |

KV per token is 890 bytes (results/2026-10-26-weights), so memory goes to
weights, not context.

## What Atlas already has

A read of Atlas-Inf `main` at `504063ad`:

- **Reusable as is or nearly:** sqrtsoftplus/noaux routing with
  `routed_scaling_factor` (`common/moe_topk_sqrtsoftplus.cu`, up to 512
  experts); routed-expert GEMMs on native MXFP4/E8M0 and NVFP4
  (`moe_w4a16_grouped_gemm.cu`, `*_e8m0`); mHC with Sinkhorn
  (`deepseek-v4-flash/nvfp4/hyper_connection.cu`, `ops/hyper_connection*.rs`);
  V4's attention projections, grouped `wo_a`, inverse RoPE on the output and
  attention sink (`decode/attention_forward_v4.rs`); the weight loader's naming
  and expert formats (`weight_loader/deepseek_v4/`); the DSML tokenizer and tool
  parser (`tokenizer/deepseek_v4*`, `tool_parser/deepseek_v4_dsml.rs`).
- **Close templates:** qwen4_exp's PLE layer (`layers/ple/`, `ple.cu`) is
  Engram's shape: host-side hash ids, a cached gather, a key/value projection,
  a gate against each mHC stream, an add into the FP32 highway. The NVMe row
  cache `spark-storage/src/ngram_cache.rs` (pinned GPU-addressable arena,
  CLOCK eviction, O_DIRECT reads straight from safetensors offsets) fits the
  384M-row tables. GLM-5.3's pooled indexer and qwen4_exp's QSA top-k
  (`qsa_radix.cuh`) are the closest working top-k machinery. Lightning's DSpark
  head (`layers/dflash_head/`, with `markov.rs`) is the closest drafter.
- **Not usable for V4.1:** V4's compressed state is one pool per layer shared
  by all requests (batch size 1); the verify and batched paths skip the
  compressor; chunked prefill attends only within the chunk; there is no
  indexer; DSpark is config and preflight only; TP is refused
  (`DeepSeekV4WeightLoader::supports_tp`); the FP8 GEMV hardcodes 128-wide
  blocks (`common/w8a16_gemv.cu`); EXL3 has dense kernels only and is
  allowed for qwen4_exp alone.

So V4.1 is a new `deepseek_v41` model type that reuses V4's MoE, mHC, attention
projections and loader pieces, and brings its own cache, indexer, Engram,
drafter and TP layout.

## Done (CPU-tested on macOS, `cargo test -p atlas-core`)

1. **Config.** `parsers/deepseek_v41.rs`: unwraps `text_config`, shares V4's
   parse body, and refuses a config whose sharing would read a wrong cache:
   a compressing layer without an earlier source of the same ratio, DSpark
   stages with compressed attention, a candidate source that runs no indexer.
   `ModelConfig::kv_source_layer` / `index_source_layer` answer which cache and
   top-k a layer reads. Dispatch accepts `model_type` or the architecture name.
   Pinned to the published 1017 `config.json` (`test_data/`).
2. **Engram hash ids.** `config/engram_dsv41.rs`: bucket primes, offsets,
   numpy's `default_rng` multipliers (SeedSequence, PCG64, Lemire), and row
   ids with sequence-start and image-span breaks. The prime buckets sum to the
   config's `engram_num_embeddings` exactly, which `validate` requires; the
   draws match numpy; row ids match a transcription of the reference
   `NgramHashState` over the 1017 tokenizer.

3. **Compressed vocab.** `tokenizer/engram_dsv41.rs` builds Engram's token
   map with the `tokenizers` crate's normalizers. On the 1017 tokenizer:
   129,280 ids to 99,092, SHA-256 `c60a8632…59fe46481`, as the reference. A
   tokenizer that compresses to another size is refused at serve start.
4. **V4.1 prompt encoding and DSML parser.** `Dialect::V41` inside the V4
   encoder (`tokenizer/deepseek_v4/`). Byte-exact on DeepSeek's five fixture
   pairs and eight more cases from its `encoding.py`. The repository's later
   `chat_template.jinja` (revision `08c8657f`) renders the same bytes on the
   nine cases it accepts; it refuses string tool-call arguments. OpenAI effort
   names map as that template maps them.
5. **Weight manifest.** `preflight/deepseek_v41.rs` equals the headers of the
   release (96,085 tensors), NVIDIA's NVFP4 pack (188,245) and the EXL3
   2.5 bpw pack (192,496). Nothing calls it at load yet. The downloaded
   release's headers equal the pinned ones.

## Parallel expert reads and OneCopy

New in `v0.8.0` (`Enntity/atlas#67`). Started on three Sparks both ways: 79 s
from a copy on every Spark, 129 s with OneCopy, the same replies
([starts](../results/2026-12-28-one-copy-start/RESULT.md)). Four Sparks have
not been tried.

- The routed experts, read one tensor at a time until now, are read eight at a
  time ([measurements](../results/2026-12-28-one-copy-reads/RESULT.md)).
- OneCopy (`crates/spark-runtime/src/fast_weights/one_copy.rs`) re-implements
  Herlon Aguiar's (@mxfp0) idea of one copy of the weights for all the Sparks
  ([his article](https://zerohops.ai/blog/beegfs-four-sparks/)). It is in the
  fast weight loader, so other models with more than one rank can use it. A
  rank closes its connections to rank 0 once its model is loaded.

## Next, in order

Each step names the check that accepts it. "Spark" marks a check that needs
one.

6. **Kernel target.** `kernels/gb10/deepseek-v4.1-flash/` compiles
   deepseek-v4-flash's kernels (`kernel_source`) plus an overlay. Done so far,
   on a Spark (2026-11-15):
   - The target compiles: 216 kernels.
   - FP8 needs no new kernel. The release scales FP8 per 32 x 32 block with
     UE8M0; `weight_map::fp8_block_scales_to_rows` repeats each scale row, and
     decode then runs on GLM's exact tensor-core MXFP8 tiers (`mxfp8_gemv`),
     which the overlay includes. V4's own FP8 kernels assume 128 x 128 blocks.
   - GPU test `block32`: parity with the BF16 GEMV and row invariance at nine
     V4.1 shapes, and on eleven of the release's own projections (attention,
     shared experts, indexer, Engram, DSpark).
   - Every UE8M0 scale in the release is inside the range where the BF16
     expansion is exact: FP8 dense 2^-13 to 2^-6, routed experts 2^-16 to 2^0,
     Engram 2^-18 to 2^-4.

   Not done: `--check-kernels` resolving every handle. It boots `build_model`,
   which loads weights, so it needs the loader below and, for the full model,
   all four Sparks. Prefill needs a 32-block FP8 GEMM; V4's are 128-block.

   What a `deepseek_v41` loader needs (a read of the V4 path, 2026-11-15):
   - Reusable as they are: embed, norm and head names; the attention
     projections, norms and attention sink; the mHC tensors; the router; routed
     experts (V4's native MXFP4 path, `quantized_mxfp4_e8m0`, reads the same
     I8 + E8M0 layout).
   - Decisions on `model_type`: the factory arm, vanilla norm weights, the
     E8M0 expert kernel series, the KV-only prefix cache rule.
   - Different in V4.1: the compressor exists only on KV source layers, has no
     `ape`, and `wgate` only where the ratio is above 1; there is no model-level
     `hc_head`; FP8 projections must go to the MXFP8 path, not V4's FP8 twins,
     which would load and compute wrong values.
   - No V4 equivalent: indexer weights, Engram, the image routing bias, the
     DSpark stages, the vision tower.
7. **Per-sequence attention cache.** Paged window ring (128 slots) per layer,
   compressed FP4 KV and index keys per source layer per sequence, compressor
   partial-group state per sequence; correct across chunked prefill, verify
   and batching. Spark: one-layer numerics against the reference forward on
   recorded activations.

   The reference side is recorded
   ([results/2026-11-15-reference-layers](../results/2026-11-15-reference-layers/RESULT.md)):
   layers 0 to 2 of DeepSeek's code on the release's weights, 1,401 tokens
   prefilled and 48 decoded. What it fixes for this step:
   - The window ring and the compressed KV reproduce bit for bit from a short
     recipe, so the engine's caches are compared for equality.
   - The attention kernel follows the reference kernel's schedule: keys 64
     at a time in index order, a running maximum, weights rounded to BF16.
     An exact softmax is 1.3e-3 from the reference, and the block quantizes
     the attention's output to FP8 before projecting it, which makes that
     1e-2 at the sublayer's output. On the schedule 99.9% of the attention's
     values equal the reference's.
   - The reference has no chunked prefill, and its own decode and prefill
     paths are 5% apart by layer 2. Chunked prefill is checked against a
     single prefill, and no check compares whole-model logits tightly.
   - The reference's 64-head attention kernel does not fit a GB10's shared
     memory; it ran 16 heads at a time.

   Built so far (`layers/deepseek_v41/`, kernels `dsv41_*.cu`), each piece
   replayed on a Spark from its recorded input to its recorded output:
   - FP8 projections with the reference's FP8 activation step: 99.99% of
     values equal. Window keys: bit-identical. Compressed keys: 2 values of
     51,200 differ.
   - Hyper-Connections with `pre` carried from site to site, which is where
     V4.1 differs from V4: 99.99%.
   - MoE: routing identical on 200 of 200 tokens a layer; output bit-identical
     on layer 0 and 99.998% equal on layer 2. The shared expert keeps its FP8
     weights.
   - Compressor at ratio 2 and Engram's gate: 99.95% and 99.995%.
   - The whole block token by token: attention sublayer 1.1e-3 to 1.9e-3 from
     the reference, the rest of the block 98.9% to 99.7% equal.

   Two things this fixes for every later step:
   - The model amplifies single rounding steps. One compressed key that
     differs in 2 of its 512 values moves every later token's attention by
     6e-3. Pieces are checked one at a time from recorded inputs, and a block
     test hands later tokens the reference's key once a group is compared.
   - Decode and prefill build a query's key row the same way, so they give
     the attention kernel the same keys in the same places.

   All 40 blocks, each on 200 tokens from DeepSeek's
   [full-depth recording](../results/2026-11-15-reference-depth/RESULT.md),
   with the role the release's config gives each layer (key source, index
   source, reader, ratio 2 or 1):
   - attention sublayer 1.1e-3 to 7.5e-3 from the reference, the furthest at
     layers 20, 21 and 35. On those three the attention kernel still gives
     99.91% to 99.94% of the reference's values from its recorded operands,
     as on the first layers, so the larger figure is the same rounding steps
     carried through the FP8 step and the output projection;
   - the rest of the block 98.1% to 99.8% of stream values equal, at most
     4e-4 away;
   - compressed keys and index keys at the four key sources: 0 to 3 values
     of up to 102,400 differ;
   - the final collapse after layer 39: every value equal.

   Not built: the per-sequence state is contiguous, not paged; chunked
   prefill, verify and batching; the `TransformerLayer` and loader that would
   serve it. The kernels are one thread per output row.
8. **Indexer and candidate blocks.** Sources compute scores (TP-split heads,
   summed across ranks), consumers reuse top-k; layer 20 picks candidate
   blocks. Spark: top-k agreement with the reference past 32K tokens.

   Built in plain form (`index.rs`, `index_recipe.rs`, `block_index.rs`,
   `dsv41_index.cu`) and wired into the block. What the
   [recording](../results/2026-11-15-reference-layers/RESULT.md) fixes:
   - A score is `BF16(sum_h BF16(relu(BF16(q_h . key)) * w_h))`. Query heads
     and index keys are FP4 values, so each dot product is exact. The kernel
     gives all 490,700 recorded prefill scores bit for bit.
   - Scores are BF16, so equal scores where the top-512 cuts are the usual
     case: three queries in four. The reference keeps the earliest positions,
     and the engine does the same.
   - The sum over heads stays in FP32 until one rounding, so ranks that hold
     some of the heads add their parts first and get the one-rank result.
   - Layer 2 token by token over the 1,449 recorded tokens: 375 of the 376
     prefill queries that choose pick exactly the reference's 512, and the
     other shares 510.
   - Layer 20, the first at ratio 1 and the candidate source: 885 of 889
     exact, the least sharing 509. Layer 24, which scores layer 20's index
     keys with its own queries: 884 of 889, the least sharing 506.
   - On decode steps that score an odd number of keys, the reference's scores
     carry its library's rounding. The engine computes the exact scores
     there and shares 507 or more of the 512; the reference's own two runs
     share 499 to 508.

   Not built: the choice runs on the host from scores copied back. Not
   checked: candidate blocks cutting anything. They hold 16,384 positions and
   the recorded prompt has 1,449, so every position is a candidate there; the
   rule itself is unit-tested against the reference's function. That and the
   Spark check past 32K tokens need a longer recording.
9. **Engram layer.** Generalize the PLE layer to two Engram layers, gather FP8
   rows with E8M0 group scales from the NVMe row cache, gate per mHC stream
   (signed-sqrt sigmoid), zero the gate on image tokens. Spark: layer output
   against the reference; cache hit rate on agent traffic.

   Built in plain form (`engram.rs`, `dsv41_engram_rows`): from the table
   rows a token's hash ids name to the stream. On 64 recorded tokens of each
   Engram layer the looked-up values are bit-identical to the reference's
   and the stream it leaves is 99.98% (layer 1) and 99.997% (layer 14)
   equal. The hash ids and the NVMe row cache are wired to it since; the
   image mask and the hit-rate check on agent traffic are not built.
10. **TP=2 and TP=4.** Head-split attention and indexer, EP experts, vocab-split
    embed/head; latent KV replicated. Spark: TP2 and TP4 logits against TP1 of
    a 4-layer slice; full model on four Sparks.
11. **DSpark drafter.** Three stages over target layers 37-39, Markov head,
    confidence head; exact verify. Spark: greedy output identical with and
    without drafting; acceptance length.
12. **EXL3 MoE for TP2.** Grouped EXL3 expert GEMM (no requant to NVFP4, which
    would not fit), and TP slicing of EXL3 dense tensors. Spark: KL against the
    release on bertholomus's row set.
13. **Vision.** ViT, aligner, VL routing bias.

The Strict TP4 lane (steps 3-11, 13) does not depend on step 12.

## NVIDIA's NVFP4 pack: an optional TP4 lane

`nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` is the same 1017 revision with NVFP4
routed experts and lossy MXFP4 Engram tables
([results/2026-10-30-nvfp4-1017](../results/2026-10-30-nvfp4-1017/RESULT.md)).
It costs 4.0 GiB more per rank than the release, and its Engram tables are half
the size, so the same cache holds about twice the rows. The lossy tables keep it
out of the Strict lane: it stays off by default and is adopted only if it wins.

Beyond the Strict steps it needs:

- **Experts.** Load `weight_scale`, `weight_scale_2` and `input_scale` for the
  main model while DSpark experts keep MXFP4 and `scale`. Atlas has both V4's
  NVFP4 W4A16 kernels and a W4A4 grouped kernel
  (`nemotron-labs-3-puzzle-75b-a9b/nvfp4/moe_w4a4_grouped.cu`). NVIDIA calibrated
  and evaluated W4A4, so that is the mode its figures describe. Compare both
  against the release's logits before choosing.
- **Engram.** Step 9 over MXFP4 rows: 136 bytes each, 256 FP4 values with an
  E8M0 scale per 32.

Accept: on the same Sparks, KL and top-1 against the release, decode speed, and
Engram cache hit rate, with the drafter on. NVIDIA did not exercise it.
