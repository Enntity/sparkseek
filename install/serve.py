#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""The image's entrypoint: one rank's `spark serve` command line and environment.

It follows SparkGLM's install/serve.py (AGPL-3.0-only). SparkSeek has one
launch, so it is written out here instead of read from a profile file.
start.sh checks the options with `serve.py --check` before it starts anything.
"""
import ipaddress
import json
import os
from pathlib import Path
import re
import sys

# The pinned engine splits the release's weights three or four ways, lossless.
SUPPORTED_RANKS = (3, 4)
MAX_CONTEXT = 1048576  # the model's window
MAX_DRAFTS = 15        # the most drafts the engine verifies in a step
DEFAULT_ROWS = {3: '32768', 4: '32768'}
ALLOWED_ROWS = {3: (8192, 12288, 16384, 32768), 4: (8192, 12288, 16384, 32768)}
DEFAULTS = {'SPARKSEEK_SPARKS': '4', 'SPARKSEEK_DRAFTS': '15', 'SPARKSEEK_PREFILL_ROWS': '32768',
            'SPARKSEEK_CONTEXT': '1048576', 'SPARKSEEK_PORT': '8894', 'SPARKSEEK_TOPOLOGY': 'ring'}
ONE_COPY_PORT = 29620  # rank 0's weights, on the fabric address (MASTER_PORT and the two after it are taken)
DEVICE = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')

# RDMA fabric between the ranks (four-Spark ring, or three-Spark chain/ring).
FABRIC = {
    'ATLAS_RDMA_ALLREDUCE': '1',
    'ATLAS_RDMA_ONESHOT': '1',
    'ATLAS_RDMA_ONESHOT_MAX': '8388544',
    'ATLAS_RDMA_ONESHOT_SM_STAGE': '1',
    'ATLAS_RDMA_ONESHOT_STRIPE_MIN': '16384',
    'ATLAS_RDMA_PAIR_CHAIN': '1',
    'ATLAS_RDMA_PAIR_SPIN_US': '30000',
}
# NCCL only brings the ranks together, over sockets; the model's traffic rides RDMA.
NCCL = {
    'NCCL_NET': 'Socket',
    'NCCL_IB_DISABLE': '1',
    'NCCL_DEBUG': 'WARN',
    'NCCL_CUMEM_ENABLE': '0',
    'NCCL_CUMEM_HOST_ENABLE': '0',
    'NCCL_NVLS_ENABLE': '0',
    'NCCL_ALGO': 'Ring',
    'NCCL_PROTO': 'Simple',
}
# Tighter unified-memory bounds for three Sparks (~99 GiB/rank weights):
# trim dead multi-channel Socket NCCL buffers, bound CUDA graph / Engram
# pools, and stop glibc's 32 MiB dynamic mmap ratchet / 64 MiB arena hoarding.
TP3_EXTRA = {
    'ATLAS_DSV41_ENGRAM_CACHE_ROWS': '262144',
    'ATLAS_DSV41_GRAPH_MAX_GRAPHS': '512',
    'ATLAS_DSV41_MULTI_GRAPH_MAX_GRAPHS': '1024',
    'ATLAS_OOM_WATCHDOG_MB': '1024',
    'NCCL_MAX_NCHANNELS': '1',
    'NCCL_MIN_NCHANNELS': '1',
    'NCCL_BUFFSIZE': '524288',
    'NCCL_P2P_DISABLE': '1',
    'NCCL_SHM_DISABLE': '1',
    'MALLOC_ARENA_MAX': '4',
    'MALLOC_MMAP_THRESHOLD_': '131072',
    'MALLOC_TRIM_THRESHOLD_': '131072',
}
# Calibrated TP=3 speculative verify cost model (inter_part=768 vs 576 on TP=4).
TP3_DRAFT = {
    'ATLAS_DFLASH_TREE_COST': '24.0,1.8,2.2,3.8',
    'ATLAS_DSV41_GATE_MS': '24.0,1.8',
    'ATLAS_DSV41_DEAD_ROWS_BASE_MS': '16.0',
    'ATLAS_DSV41_DEAD_ROWS_MOE_MS': '0.68',
    'ATLAS_MTP_DCUT_COST': '26.0,0.40,1.0',
}
# Calibrated TP=4 speculative verify cost model.
TP4_DRAFT = {
    'ATLAS_DFLASH_TREE_COST': '18.5,1.35,1.7,2.8',
    'ATLAS_DSV41_GATE_MS': '18.5,1.35',
    'ATLAS_DSV41_DEAD_ROWS_BASE_MS': '12.5',
    'ATLAS_DSV41_DEAD_ROWS_MOE_MS': '0.52',
    'ATLAS_MTP_DCUT_COST': '19.0,0.29,1.5',
}
# On every rank: a decode step's kernels launched with programmatic dependent
# launch, the ranks' commands over the RDMA fabric, Engram row faults read by
# standing workers, v2 multi-rank protocol, exact Marconi prefix-cache replay,
# and bounded decode-share / co-dispatched prefill burst scheduling.
MODEL = {
    'ATLAS_DSV41_PDL': '1',
    'ATLAS_GLM_CMD_RDMA': '1',
    'ATLAS_PLE_FAULT_POOL': '1',
    'ATLAS_EP_PROTOCOL': 'v2',
    'ATLAS_MARCONI_PREFILL_ONLY': '1',
    'ATLAS_MARCONI_EXACT': '1',
    'ATLAS_EXACT_DIRECT': '1',
    'ATLAS_PREFIX_SUBBLOCK': '0',
    'ATLAS_GLM_PC_EVICT': '1',
    'ATLAS_GLM_PC_BRANCH': '1',
    'ATLAS_GLM_PC_BRANCH_MIN': '512',
    'ATLAS_GLM_WARM_SKIP_CACHED': '1',
    'ATLAS_GLM_WARM_CHUNK_RUN': '1',
    'ATLAS_MAX_BODY_BYTES': '268435456',
    'ATLAS_DECODE_SHARE_MAX_CHUNK': '16384',
    'ATLAS_DECODE_SHARE_GRACE_TOKENS': '16384',
    'ATLAS_DECODE_TIME_SHARE': '0.05',
    'ATLAS_PREFILL_BURST': '1',
    'ATLAS_PREFILL_BURST_MAX_TOKENS': '4096',
    'ATLAS_PREFILL_CODISPATCH': '1',
    'ATLAS_PREFILL_CODISPATCH_SETTLE_MS': '3',
    'ATLAS_PREFILL_CODISPATCH_WINDOW_MS': '20',
    'ATLAS_PREFILL_QUEUE_FIRST_CHUNK': '1',
}
# The release's draft head, a part of it on every rank, proposing --num-drafts
# tokens (plus Markov tree speculation, MXFP6 draft head, and adaptive copy
# drafts) across up to 16 concurrent sequences. Left out when drafts are off.
DRAFT = {
    'ATLAS_DSV41_DRAFT': '1',
    'ATLAS_DFLASH_TREE': '16',
    'ATLAS_MTP_MAX_SEQS': '16',
    'ATLAS_MTP_DFLASH_CTX_SCOPED': '1',
    'ATLAS_MTP_GATE_FORCE': '1',
    'ATLAS_MTP_SPEC_THINK': '1',
    'ATLAS_STRICT_SPEC': '1',
    'ATLAS_MTP_DCUT_RATIO': '0.25',
    'ATLAS_MTP_DCUT_MIN_SEQS': '5',
    'ATLAS_MTP_DCUT_ADAPTIVE': '0',
    'ATLAS_MTP_DCUT_TAU': '0.10',
    'ATLAS_MTP_DCUT_BUCKET': '4',
    'ATLAS_DSV41_DEAD_ROWS_TAU': '0',
    'ATLAS_DSV41_DEAD_ROWS_MODE': 'opt',
    'ATLAS_DSV41_DEAD_ROWS_ALPHA': '0.35',
    'ATLAS_DSV41_DEAD_ROWS_FAIR_FLOOR': '0.0',
    'ATLAS_DSV41_MARKOV_LOCAL': '0',
    'ATLAS_DSV41_MARKOV_RESCORE': '0',
    'ATLAS_DSV41_ONLINE_CALIB': '1',
    'ATLAS_DSV41_DRAFT_HEAD': 'fp6',
    'ATLAS_DSV41_HEAD_FP4': '0',
    'ATLAS_DSV41_MARGIN_GAIN': '2.0',
    'ATLAS_DSV41_TREE_ESCAPE_P': '0.85',
    'ATLAS_DSV41_COPY_MATCH': '6',
    'ATLAS_DSV41_COPY_REPLY_MATCH': '8',
    'ATLAS_DSV41_CHAIN_PASSES': '1',
    'ATLAS_DSV41_CHAIN_MIN_SURV': '0.70',
    'ATLAS_DSV41_WIDE_EM_MIN_M': '1',
}


def number(environ, key, option, default=None):
    value = environ.get(key) or (DEFAULTS[key] if default is None else default)
    if not re.fullmatch(r'0|[1-9][0-9]{0,7}', value):
        raise ValueError(f'{option} must be a whole number, got {value!r}')
    return int(value)


def options(environ):
    """The launch options, checked: Sparks, topology, drafts, prefill rows, context and port."""
    sparks = number(environ, 'SPARKSEEK_SPARKS', '--sparks')
    if sparks not in SUPPORTED_RANKS:
        raise ValueError("--sparks must be 3 or 4: DeepSeek's release does not fit lossless on fewer "
                         '(results/2026-10-26-weights), and the pinned engine serves 3 or 4 Sparks')
    topology = environ.get('SPARKSEEK_TOPOLOGY') or DEFAULTS['SPARKSEEK_TOPOLOGY']
    if topology not in ('ring', 'chain'):
        raise ValueError(f"SPARKSEEK_TOPOLOGY must be 'ring' or 'chain', got {topology!r}")
    if sparks == 4 and topology != 'ring':
        raise ValueError('four Sparks require a closed ring topology')
    drafts = number(environ, 'SPARKSEEK_DRAFTS', '--drafts')
    if drafts > MAX_DRAFTS:
        raise ValueError(f'--drafts must be 0 (the draft head off) to {MAX_DRAFTS}')
    rows = number(environ, 'SPARKSEEK_PREFILL_ROWS', '--prefill-rows', default=DEFAULT_ROWS[sparks])
    allowed = ALLOWED_ROWS[sparks]
    if rows not in allowed:
        choices = ', '.join(str(x) for x in allowed[:-1]) + f' or {allowed[-1]}'
        raise ValueError(f'--prefill-rows must be {choices} on {sparks} Sparks')
    context = number(environ, 'SPARKSEEK_CONTEXT', '--context')
    if not 1 <= context <= MAX_CONTEXT:
        raise ValueError(f"--context must be 1 to {MAX_CONTEXT}, the model's window")
    port = number(environ, 'SPARKSEEK_PORT', '--port')
    if not 1024 <= port <= 65535 - (sparks - 1):
        raise ValueError(f'--port must be 1024 to {65535 - (sparks - 1)}: rank R listens on the port + R')
    slots = number(environ, 'SPARKSEEK_SLOTS', '--slots', default='16')
    if slots not in (16, 32, 64):
        raise ValueError('--slots must be 16, 32 or 64')
    chunk = number(environ, 'SPARKSEEK_BUSY_CHUNK', '--busy-chunk', default='16384')
    if chunk not in (4096, 8192, 16384):
        raise ValueError('--busy-chunk must be 4096, 8192 or 16384')
    one_copy = number(environ, 'SPARKSEEK_ONE_COPY', '--one-copy', default='0')
    if one_copy not in (0, 1):
        raise ValueError('ONE_COPY must be 0 or 1')
    return {'one_copy': bool(one_copy), 'slots': slots, 'busy_chunk': chunk, 'sparks': sparks,
            'topology': topology, 'drafts': drafts, 'prefill_rows': rows, 'context': context, 'port': port}


def fabric_rails(environ, rank, sparks, topology):
    """This rank's RDMA devices toward the rank below (left) and the rank above
    (right). In a ring every rank has both; in a 3-Spark chain rank 0 has right
    only, rank 1 has both, and rank 2 has left only."""
    need_left = topology == 'ring' or rank > 0
    need_right = topology == 'ring' or rank < sparks - 1
    rails, seen = {}, set()
    for side, needed in (('LEFT', need_left), ('RIGHT', need_right)):
        value = environ.get(f'FABRIC_{side}_HCA', '')
        if value == '-':
            value = ''
        if not needed:
            if value:
                raise ValueError(f'FABRIC_{side}_HCA must be empty on rank {rank} of a {topology}')
            continue
        names = value.split(',')
        if not all(DEVICE.fullmatch(name) for name in names) or len(names) != len(set(names)):
            raise ValueError(f'FABRIC_{side}_HCA must list unique RDMA device names: '
                             f'rank {rank} of a {topology} needs a neighbour on the {side.lower()} side')
        if seen.intersection(names):
            raise ValueError('Left and right links must use distinct RDMA devices')
        seen.update(names)
        rails[f'ATLAS_RDMA_{side}_RAILS'] = value
    return rails


def launch(environ):
    chosen = options(environ)
    sparks = chosen['sparks']
    topology = chosen['topology']
    rank = environ.get('NODE_RANK', '')
    if rank not in [str(r) for r in range(sparks)]:
        raise ValueError(f'NODE_RANK must be 0 to {sparks - 1}')
    rank = int(rank)
    master = str(ipaddress.IPv4Address(environ.get('MASTER_ADDR', '')))
    master_port = environ.get('MASTER_PORT', '29610')
    if not re.fullmatch(r'[1-9][0-9]{0,4}', master_port) or int(master_port) > 65535:
        raise ValueError('Invalid MASTER_PORT')
    interface = environ.get('FABRIC_INTERFACE', '')
    if not DEVICE.fullmatch(interface):
        raise ValueError('Invalid FABRIC_INTERFACE')
    model = environ.get('MODEL_PATH', '')
    if not Path(model).is_absolute() or any(c in model for c in '\r\n\0'):
        raise ValueError('MODEL_PATH must be an absolute path')
    name = environ.get('SERVED_MODEL_NAME', 'sparkseek')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._/-]{0,127}', name):
        raise ValueError('Invalid SERVED_MODEL_NAME')
    # The launch below is the one that was checked on Sparks, so engine
    # switches from the surroundings are dropped. Logging knobs may pass:
    # they change what is reported, not what is computed.
    env = {key: value for key, value in environ.items()
           if not key.startswith('ATLAS_') or key.startswith('ATLAS_LOG_')}
    env.update(FABRIC, ATLAS_RDMA_TOPOLOGY=topology)
    env.update(fabric_rails(environ, rank, sparks, topology))
    env.update(NCCL, NCCL_SOCKET_IFNAME=interface)
    env.update(MODEL, ATLAS_DSV41_ROWS=str(chosen['prefill_rows']))
    # Change both: grace can otherwise admit an entire 16K turn despite a smaller cap.
    slots = str(chosen['slots'])
    chunk = str(chosen['busy_chunk'])
    env.update(ATLAS_DECODE_SHARE_MAX_CHUNK=chunk, ATLAS_DECODE_SHARE_GRACE_TOKENS=chunk)
    ssm_tier_dir = environ.get('SPARKSEEK_SSM_TIER_DIR', '')
    if ssm_tier_dir:
        if not Path(ssm_tier_dir).is_absolute() or any(c in ssm_tier_dir for c in '\r\n\0'):
            raise ValueError('SPARKSEEK_SSM_TIER_DIR must be an absolute path')
        disk_gb = number(environ, 'SPARKSEEK_SSM_TIER_DISK_GB', '--ssm-tier-disk-gb', default='16')
        if not 1 <= disk_gb <= 1024:
            raise ValueError('SPARKSEEK_SSM_TIER_DISK_GB must be 1 to 1024')
        env.update({
            'ATLAS_SSM_TIER': '1',
            'ATLAS_SSM_TIER_UNIFIED': '1',
            'ATLAS_SSM_TIER_SWAP_DIR': ssm_tier_dir,
            'ATLAS_SSM_TIER_DISK_GB': str(disk_gb),
            'ATLAS_SSM_TIER_SLOTS': '16',
            'ATLAS_SSM_SPILL_MIN_TOKENS': '2048',
            'ATLAS_SSM_FAULT_MIN_TOKENS': '2048',
        })
    if sparks == 3:
        env.update(TP3_EXTRA)
    argv = ['/usr/local/bin/spark', 'display-carveout',
            '--lock', '/run/atlas-carveout/display.lock', '--',
            '/usr/local/bin/spark', 'serve', model,
            '--port', str(chosen['port'] + rank), '--no-tui', '--model-name', name,
            '--rank', str(rank), '--world-size', str(sparks), '--ep-size', str(sparks), '--tp-size', '1',
            '--master-addr', master, '--master-port', master_port,
            '--max-seq-len', str(chosen['context']),
            '--max-num-seqs', slots, '--max-batch-size', slots,
            '--max-prefill-tokens', str(chosen['prefill_rows'])]
    if sparks == 3:
        argv += ['--gpu-memory-utilization', '0.97']
    argv += ['--vision-max-request-rows', '65536',
             '--vision-max-inflight-rows', '131072',
             '--tool-call-parser', 'deepseek_v41', '--tool-max-tokens', '65536',
             '--request-timeout', '0', '--enable-prefix-caching',
             '--ssm-cache-slots', '256']
    if chosen['one_copy']:
        argv += ['--fetch-weights' if rank else '--serve-weights', f'{master}:{ONE_COPY_PORT}']
    if chosen['drafts']:
        d = chosen['drafts']
        ladder = f'1:{d},2:{min(d, 5)},4:{min(d, 3)},8:{min(d, 5)},16:{min(d, 3)}'
        if chosen['slots'] > 16:
            ladder += f',{slots}:1'
        env.update(DRAFT, ATLAS_MTP_K_LADDER=ladder, ATLAS_MTP_MAX_SEQS=slots)
        env.update(TP3_DRAFT if sparks == 3 else TP4_DRAFT)
        argv += ['--speculative', '--num-drafts', str(d)]
    return argv, env


def release_info(here):
    release = json.loads((here/'release.json').read_text())
    source_path = here/'source-manifest.json'
    if not source_path.is_file():
        source_path = here/'atlas-source.json'
    source = json.loads(source_path.read_text())
    return {'product': release['product'], 'version': release['version'],
            'engine_commit': source['commit'], 'engine_tree': source['tree']}


def print_version(here):
    info = release_info(here)
    print(f"{info['product']} {info['version']}")
    print(f"Atlas {info['engine_commit']}")
    print(f"Engine tree {info['engine_tree']}")


def main():
    here = Path(__file__).resolve().parent
    if sys.argv[1:] == ['--version']:
        print_version(here)
        return 0
    try:
        if sys.argv[1:] == ['--check']:
            options(os.environ)
            return 0
        argv, env = launch(os.environ)
        if not (Path(env['MODEL_PATH'])/'config.json').is_file():
            raise ValueError(f"no checkpoint at {env['MODEL_PATH']} (config.json is missing)")
    except ValueError as error:
        print(f'sparkseek: {error}', file=sys.stderr)
        return 2
    print(json.dumps({'event': 'atlas-recipe-start', **release_info(here), 'rank': env['NODE_RANK'],
                      **options(os.environ)}), flush=True)
    os.execve(argv[0], argv, env)


if __name__ == '__main__':
    sys.exit(main())
