#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Start one rank of the SparkSeek image on this Spark. Three or four ranks
# serve together, joined in an RDMA ring or a three-Spark chain: start the
# worker ranks first, then rank 0, which serves the OpenAI API on 127.0.0.1.
# start.sh runs this on every Spark; it only starts the prepared image and
# never builds or downloads anything.
#
# Adapted from SparkGLM's install/start-node.sh (AGPL-3.0-only), whose
# container flags follow LLooM's Atlas recipe (MIT, LICENSES/MIT-LLooM.txt).
set -euo pipefail
usage() {
  cat >&2 <<'EOF'
usage: start-node.sh --rank 0-3 --leader-address IP --fabric-interface IFACE
                     --left-hca DEVICE[,DEVICE...]|- --right-hca DEVICE[,DEVICE...]|-
                     --checkpoint DIR --image TAG
                     [--sparks 3|4] [--topology ring|chain]
                     [--drafts 0-15] [--prefill-rows 8192|12288|16384|32768] [--context TOKENS]
                     [--one-copy 0|1] [--port PORT] [--cuda-cache DIR] [--name NAME]

  --leader-address   rank 0's IPv4 address on the fabric; every rank must reach it
  --fabric-interface this node's network interface for the ranks' startup traffic
  --left-hca         RDMA devices on the link to rank - 1 ('-' on rank 0 of a chain)
  --right-hca        RDMA devices on the link to rank + 1 ('-' on rank 2 of a chain)
  --checkpoint       the directory holding DeepSeek-V4.1-Flash-1214 as published;
                     mounted read-only at the same path
  --image            the image tag, install/build.sh --tag
  --sparks           cluster size: 3 or 4 (default 4)
  --topology         RDMA fabric topology: ring or chain (default ring; chain is 3 Sparks only)
  --drafts           tokens the release's draft head proposes a step (default 15);
                     0 turns it off; the same on every rank
  --slots            live sequence slots (16, 32 or 64)
  --busy-chunk       prefill chunk during active decoding (4096, 8192 or 16384)
  --prefill-rows     rows a prefill pass runs together (default 32768)
  --context          the longest sequence, in tokens (default 1048576)
  --one-copy         1: rank 0 serves the checkpoint's shards to the ranks whose
                     checkpoint directory lacks them (default 0); the same on every rank
  --port             rank 0's API port (default 8894); rank R listens on PORT + R
  --cuda-cache       persistent CUDA JIT cache (default: ~/.cache/atlas-cuda)
EOF
  exit 2
}
rank="" leader="" iface="" left_hca="" right_hca="" checkpoint="" image=""
slots=16 busy_chunk=16384 sparks=4 topology=ring drafts=15 rows="" context=1048576 port=8894 one_copy=0
cache="$HOME/.cache/atlas-cuda" name=""
while [[ $# -gt 0 ]]; do
  [[ $# -ge 2 ]] || usage
  case "$1" in
    --rank) rank=$2 ;;
    --leader-address) leader=$2 ;;
    --fabric-interface) iface=$2 ;;
    --left-hca) left_hca=$2 ;;
    --right-hca) right_hca=$2 ;;
    --checkpoint) checkpoint=$2 ;;
    --image) image=$2 ;;
    --sparks) sparks=$2 ;;
    --topology) topology=$2 ;;
    --slots) slots=$2 ;;
    --busy-chunk) busy_chunk=$2 ;;
    --drafts) drafts=$2 ;;
    --prefill-rows) rows=$2 ;;
    --context) context=$2 ;;
    --one-copy) one_copy=$2 ;;
    --port) port=$2 ;;
    --cuda-cache) cache=$2 ;;
    --name) name=$2 ;;
    *) usage ;;
  esac
  shift 2
done
[[ $sparks == 3 || $sparks == 4 ]] || usage
[[ $topology == ring || ($topology == chain && $sparks == 3) ]] || usage
[[ $rank =~ ^[0-3]$ && $rank -lt $sparks && -n $leader && -n $checkpoint && -n $image ]] || usage
if [[ -z $rows ]]; then
  rows=32768
fi
# The image checks their ranges (serve.py); here they only have to be numbers.
for value in "$slots" "$busy_chunk" "$drafts" "$rows" "$context" "$port" "$one_copy"; do
  [[ $value =~ ^[0-9]{1,8}$ ]] || { echo "--slots, --busy-chunk, --drafts, --prefill-rows, --context, --one-copy and --port take whole numbers" >&2; exit 2; }
done

sysfs=${FABRIC_SYSFS:-/sys/class/infiniband}
# check_rails LIST: every device named once, up and well formed.
check_rails() {
  [[ $1 =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*(,[a-zA-Z0-9_][a-zA-Z0-9_.-]*)*$ ]] ||
    { echo "invalid RDMA device list $1" >&2; exit 2; }
  local rail seen=,
  IFS=',' read -r -a rails <<< "$1"
  for rail in "${rails[@]}"; do
    [[ $seen != *,"$rail",* ]] || { echo "duplicate RDMA device $rail" >&2; exit 2; }
    seen+="$rail,"
    grep -qs ACTIVE "$sysfs/$rail/ports/1/state" ||
      { echo "RDMA device $rail is missing or down" >&2; exit 2; }
  done
}
[[ $iface =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]] || { echo "fabric needs --fabric-interface" >&2; exit 2; }
[[ $left_hca == - ]] && left_hca=""
[[ $right_hca == - ]] && right_hca=""
need_left=1 need_right=1
if [[ $topology == chain ]]; then
  ((rank == 0)) && need_left=0
  ((rank == sparks - 1)) && need_right=0
fi
if ((need_left)); then
  [[ -n $left_hca ]] || { echo "rank $rank needs --left-hca" >&2; exit 2; }
  check_rails "$left_hca"
elif [[ -n $left_hca ]]; then
  echo "rank $rank of a chain must not set --left-hca" >&2; exit 2
fi
if ((need_right)); then
  [[ -n $right_hca ]] || { echo "rank $rank needs --right-hca" >&2; exit 2; }
  check_rails "$right_hca"
elif [[ -n $right_hca ]]; then
  echo "rank $rank of a chain must not set --right-hca" >&2; exit 2
fi
if ((need_left && need_right)); then
  # Both together: the two links must use distinct devices.
  check_rails "$left_hca,$right_hca"
fi

[[ $checkpoint == /* && $checkpoint != *,* ]] ||
  { echo "--checkpoint must be an absolute path without commas" >&2; exit 2; }
[[ -f $checkpoint/config.json ]] || { echo "missing $checkpoint/config.json" >&2; exit 2; }
checkpoint=$(realpath "$checkpoint")
# If the checkpoint directory symlinks shards or config out of the directory
# (e.g. Hugging Face hub blobs or split NVMe/USB storage), mount each external
# target directory read-only at the same path so the links resolve in Docker.
extra_mounts=()
seen_mounts="|$checkpoint|"
while IFS= read -r -d '' link; do
  [[ -e $link ]] || continue
  target=$(realpath "$link" 2>/dev/null) || continue
  dir=$(dirname "$target")
  [[ $dir == "$checkpoint" || $dir == "$checkpoint"/* || $seen_mounts == *"|$dir|"* ]] && continue
  [[ $dir != *,* ]] || continue
  seen_mounts+="$dir|"
  extra_mounts+=(--mount "type=bind,src=$dir,dst=$dir,readonly")
done < <(find "$checkpoint" -maxdepth 1 -type l -print0)
mkdir -p "$cache"
ssm_tier_dir=${SPARKSEEK_SSM_TIER_DIR:-$HOME/.cache/sparkseek/ssm-tier}
mkdir -p "$ssm_tier_dir"
carveout_dir=${SPARKSEEK_CARVEOUT_DIR:-/tmp/atlas-carveout}
mkdir -p "$carveout_dir"
chmod 777 "$carveout_dir" 2>/dev/null || true
name=${name:-atlas-sparkseek-rank$rank}
docker rm -f "$name" >/dev/null 2>&1 || true
docker run -d --name "$name" --restart no --network host --ipc host \
  --shm-size 32g --gpus all --device /dev/infiniband:/dev/infiniband \
  --cap-add IPC_LOCK --cap-add SYS_NICE --ulimit memlock=-1:-1 \
  --security-opt no-new-privileges=true --stop-timeout 60 \
  --mount "type=bind,src=$checkpoint,dst=$checkpoint,readonly" \
  ${extra_mounts[@]+"${extra_mounts[@]}"} \
  --mount "type=bind,src=$cache,dst=/atlas-cuda-cache" \
  --mount "type=bind,src=$ssm_tier_dir,dst=/var/cache/sparkseek-ssm-tier" \
  --mount "type=bind,src=$carveout_dir,dst=/run/atlas-carveout" \
  -e NODE_RANK="$rank" -e MASTER_ADDR="$leader" -e MASTER_PORT=29610 \
  -e FABRIC_INTERFACE="$iface" -e FABRIC_LEFT_HCA="$left_hca" -e FABRIC_RIGHT_HCA="$right_hca" \
  -e MODEL_PATH="$checkpoint" -e SERVED_MODEL_NAME=sparkseek \
  -e SPARKSEEK_SPARKS="$sparks" -e SPARKSEEK_TOPOLOGY="$topology" \
  -e SPARKSEEK_SLOTS="$slots" -e SPARKSEEK_BUSY_CHUNK="$busy_chunk" \
  -e SPARKSEEK_DRAFTS="$drafts" -e SPARKSEEK_PREFILL_ROWS="$rows" \
  -e SPARKSEEK_CONTEXT="$context" -e SPARKSEEK_PORT="$port" \
  -e SPARKSEEK_ONE_COPY="$one_copy" \
  -e SPARKSEEK_SSM_TIER_DIR=/var/cache/sparkseek-ssm-tier \
  -e CUDA_CACHE_PATH=/atlas-cuda-cache -e CUDA_CACHE_MAXSIZE=4294967296 \
  "$image"
echo "started $name (rank $rank/$sparks, $topology); follow with: docker logs -f $name"
