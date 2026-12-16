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

# The pinned engine splits the release's weights four ways, one part a rank.
RANKS = 4
MAX_CONTEXT = 1048576  # the model's window
MAX_DRAFTS = 15        # the most drafts the engine verifies in a step
DEFAULTS = {'SPARKSEEK_SPARKS': '4', 'SPARKSEEK_DRAFTS': '7', 'SPARKSEEK_PREFILL_ROWS': '32768',
            'SPARKSEEK_CONTEXT': '1048576', 'SPARKSEEK_PORT': '8894'}
DEVICE = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')

# The ring between the four ranks, as SparkGLM's four-Spark profile sets it.
RING = {
    'ATLAS_RDMA_ALLREDUCE': '1',
    'ATLAS_RDMA_ONESHOT': '1',
    'ATLAS_RDMA_ONESHOT_MAX': '8388544',
    'ATLAS_RDMA_ONESHOT_SM_STAGE': '1',
    'ATLAS_RDMA_ONESHOT_STRIPE_MIN': '16384',
    'ATLAS_RDMA_PAIR_CHAIN': '1',
    'ATLAS_RDMA_PAIR_SPIN_US': '30000',
    'ATLAS_RDMA_TOPOLOGY': 'ring',
}
# NCCL only brings the ranks together, over sockets; the model's traffic rides the ring.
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
# On every rank: a decode step's kernels launched with programmatic dependent
# launch, the ranks' commands over the RDMA ring, Engram row faults read by
# standing workers, v2 multi-rank protocol, exact Marconi prefix-cache replay,
# and bounded decode-share / co-dispatched prefill burst scheduling.
MODEL = {
    'ATLAS_DSV41_PDL': '1',
    'ATLAS_GLM_CMD_RDMA': '1',
    'ATLAS_PLE_FAULT_POOL': '1',
    'ATLAS_EP_PROTOCOL': 'v2',
    'ATLAS_MARCONI_EXACT': '1',
    'ATLAS_EXACT_DIRECT': '1',
    'ATLAS_MARCONI_PREFILL_ONLY': '1',
    'ATLAS_GLM_PC_EVICT': '1',
    'ATLAS_GLM_PC_BRANCH': '1',
    'ATLAS_GLM_PC_BRANCH_MIN': '2048',
    'ATLAS_MAX_BODY_BYTES': '268435456',
    'ATLAS_DECODE_SHARE_MAX_CHUNK': '8192',
    'ATLAS_DECODE_TIME_SHARE': '0.03',
    'ATLAS_PREFILL_BURST': '1',
    'ATLAS_PREFILL_CODISPATCH': '1',
    'ATLAS_PREFILL_CODISPATCH_SETTLE_MS': '3',
    'ATLAS_PREFILL_CODISPATCH_WINDOW_MS': '20',
}
# The release's draft head, a part of it on every rank, proposing --num-drafts
# tokens (plus Markov tree speculation and adaptive copy drafts) across up to
# 16 concurrent sequences. Left out when drafts are off (--drafts 0).
DRAFT = {
    'ATLAS_DSV41_DRAFT': '1',
    'ATLAS_DFLASH_TREE': '16',
    'ATLAS_MTP_MAX_SEQS': '16',
    'ATLAS_MTP_DFLASH_CTX_SCOPED': '1',
    'ATLAS_MTP_GATE_FORCE': '1',
    'ATLAS_MTP_DCUT_RATIO': '0.75',
    'ATLAS_DSV41_COPY_MATCH': '6',
    'ATLAS_DSV41_COPY_REPLY_MATCH': '8',
}


def number(environ, key, option):
    value = environ.get(key) or DEFAULTS[key]
    if not re.fullmatch(r'0|[1-9][0-9]{0,7}', value):
        raise ValueError(f'{option} must be a whole number, got {value!r}')
    return int(value)


def options(environ):
    """The launch options, checked: Sparks, drafts, prefill rows, context and port."""
    sparks = number(environ, 'SPARKSEEK_SPARKS', '--sparks')
    if sparks == 3:
        raise ValueError('three Sparks are not served yet: they need the weights split three ways, '
                         'and the pinned engine splits them four ways only. SparkSeek serves on four Sparks.')
    if sparks != RANKS:
        raise ValueError(f"--sparks must be {RANKS}: DeepSeek's release does not fit on fewer "
                         '(results/2026-10-26-weights), and the pinned engine serves it on four only')
    drafts = number(environ, 'SPARKSEEK_DRAFTS', '--drafts')
    if drafts > MAX_DRAFTS:
        raise ValueError(f'--drafts must be 0 (the draft head off) to {MAX_DRAFTS}')
    rows = number(environ, 'SPARKSEEK_PREFILL_ROWS', '--prefill-rows')
    if rows not in (8192, 16384, 32768):
        raise ValueError('--prefill-rows must be 8192, 16384 or 32768')
    context = number(environ, 'SPARKSEEK_CONTEXT', '--context')
    if not 1 <= context <= MAX_CONTEXT:
        raise ValueError(f"--context must be 1 to {MAX_CONTEXT}, the model's window")
    port = number(environ, 'SPARKSEEK_PORT', '--port')
    if not 1024 <= port <= 65535 - (RANKS - 1):
        raise ValueError(f'--port must be 1024 to {65535 - (RANKS - 1)}: rank R listens on the port + R')
    return {'sparks': sparks, 'drafts': drafts, 'prefill_rows': rows, 'context': context, 'port': port}


def ring_rails(environ):
    """This rank's RDMA devices toward the rank below (left) and the rank above
    (right). In a ring every rank has both, on distinct devices."""
    rails, seen = {}, set()
    for side in ('LEFT', 'RIGHT'):
        value = environ.get(f'FABRIC_{side}_HCA', '')
        names = value.split(',')
        if not all(DEVICE.fullmatch(name) for name in names) or len(names) != len(set(names)):
            raise ValueError(f'FABRIC_{side}_HCA must list unique RDMA device names: '
                             'every rank of a ring has a neighbour on each side')
        if seen.intersection(names):
            raise ValueError('Left and right links must use distinct RDMA devices')
        seen.update(names)
        rails[f'ATLAS_RDMA_{side}_RAILS'] = value
    return rails


def launch(environ):
    chosen = options(environ)
    rank = environ.get('NODE_RANK', '')
    if rank not in [str(r) for r in range(RANKS)]:
        raise ValueError(f'NODE_RANK must be 0 to {RANKS - 1}')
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
    env.update(RING)
    env.update(ring_rails(environ))
    env.update(NCCL, NCCL_SOCKET_IFNAME=interface)
    env.update(MODEL, ATLAS_DSV41_ROWS=str(chosen['prefill_rows']))
    argv = ['/usr/local/bin/spark', 'serve', model,
            '--port', str(chosen['port'] + rank), '--no-tui', '--model-name', name,
            '--rank', str(rank), '--world-size', str(RANKS), '--ep-size', str(RANKS), '--tp-size', '1',
            '--master-addr', master, '--master-port', master_port,
            '--max-seq-len', str(chosen['context']),
            '--max-num-seqs', '16', '--max-batch-size', '16',
            '--max-prefill-tokens', str(chosen['prefill_rows']),
            '--vision-max-request-rows', '65536',
            '--vision-max-inflight-rows', '131072',
            '--tool-call-parser', 'deepseek_v41', '--tool-max-tokens', '65536',
            '--request-timeout', '0', '--enable-prefix-caching']
    if chosen['drafts']:
        d = chosen['drafts']
        ladder = f'1:{d},2:{min(d, 5)},4:{min(d, 5)},8:{min(d, 5)},16:{min(d, 2)}'
        env.update(DRAFT, ATLAS_MTP_K_LADDER=ladder)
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
