<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Reading the weights in parallel, and from one Spark (OneCopy), 2026-12-28

How long a three-Spark rank's reads of DeepSeek-V4.1-Flash-1214's routed
experts take, with the engine's own loader code (`read_ahead`,
`read_deferred_slice`, `one_copy`) and no GPU. **This is not a load time**: the
copy to the GPU and the kernels that arrange the weights there are left out,
and no engine with this change has been started on Sparks yet. The Sparks were
serving SparkSeek 0.7.2 meanwhile.

| Reads of one layer's experts, one TP=3 rank | Seconds |
|---|---:|
| Its own NVMe, one read at a time (0.7.2's way) | 3.53 |
| Its own NVMe, eight at a time | 0.54-0.65 |
| OneCopy, one rank reading over one cable | 0.84-1.07 |
| OneCopy, the home while two other ranks read from it | 0.78 |
| OneCopy, each of those two, sharing one cable | 1.53-1.57 |

- The release has 43 layers with routed experts, the draft head's three
  included. At these rates that is about 25 s of reads from a rank's own NVMe
  and about 67 s with OneCopy in the last row's worst case (an estimate).
- Where a rank read the same part from its own copy and through OneCopy, the
  bytes were the same (`sum` in `reads.txt`, three pairs).
- Sixteen readers were no faster than eight locally, where the benchmark
  stopped itself for lack of free memory; the engine uses eight.

`reads.txt` holds every run, addresses left out.
