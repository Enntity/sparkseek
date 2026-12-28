<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Starting three Sparks with parallel reads and with OneCopy, 2026-12-28

Whole starts of SparkSeek, from the last container's start to a healthy API,
one of each. The new engine is Enntity/atlas `32ae6ed61`, its binary laid over
the 0.7.2 image, so all three starts used the same CUDA and system libraries.

| Start | Seconds |
|---|---:|
| 0.7.2 as it was deployed: rank 0's weights on a USB SSD | 217 |
| Parallel reads, a copy on every Spark's NVMe | 79 |
| OneCopy, rank 0's NVMe serving both other Sparks | 129 |

- The first row is not a like-for-like baseline: its rank 0 read from a slower
  disk. The last two differ only in where ranks 1 and 2 read from.
- With OneCopy, rank 2 reached rank 0 through rank 1's Spark, so both fetching
  ranks shared one cable. Neither had the 46 shards OneCopy serves.
- Replies were the same, byte for byte, across the three when the engine was
  idle, and as fast (`starts.txt`). This compares a few prompts, not a
  benchmark.
