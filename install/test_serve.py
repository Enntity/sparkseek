# SPDX-License-Identifier: AGPL-3.0-only
"""CPU tests for the launch contract: one rank's command line and environment.

In the style of SparkGLM's install/test_install.py (AGPL-3.0-only)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import serve  # noqa: E402

LEFT, RIGHT = 'rocep1s0f1,roceP2p1s0f1', 'rocep1s0f0,roceP2p1s0f0'
MODEL = '/models/deepseek-ai--DeepSeek-V4.1-Flash-1214'


def environment(**changes):
    env = {'NODE_RANK': '0', 'MASTER_ADDR': '192.0.2.17', 'FABRIC_INTERFACE': 'enP2p1s0f0np0',
           'FABRIC_LEFT_HCA': LEFT, 'FABRIC_RIGHT_HCA': RIGHT, 'MODEL_PATH': MODEL, 'PATH': '/usr/bin'}
    env.update(changes)
    return env


class LaunchContract(unittest.TestCase):
    def test_every_rank_gets_the_launch_that_ran_on_four_sparks(self):
        for rank in range(4):
            argv, env = serve.launch(environment(NODE_RANK=str(rank)))
            self.assertEqual(argv, [
                '/usr/local/bin/spark', 'display-carveout',
                '--lock', '/run/atlas-carveout/display.lock', '--',
                '/usr/local/bin/spark', 'serve', MODEL, '--port', str(8894 + rank), '--no-tui',
                '--model-name', 'sparkseek', '--rank', str(rank), '--world-size', '4',
                '--ep-size', '4', '--tp-size', '1', '--master-addr', '192.0.2.17',
                '--master-port', '29610', '--max-seq-len', '1048576', '--max-num-seqs', '16',
                '--max-batch-size', '16', '--max-prefill-tokens', '32768',
                '--vision-max-request-rows', '65536', '--vision-max-inflight-rows', '131072',
                '--tool-call-parser', 'deepseek_v41', '--tool-max-tokens', '65536',
                '--request-timeout', '0', '--enable-prefix-caching', '--ssm-cache-slots', '256',
                '--speculative', '--num-drafts', '15'])
            engine = {key: value for key, value in env.items() if key.startswith(('ATLAS_', 'NCCL_'))}
            self.assertEqual(engine, {
                'ATLAS_DSV41_ROWS': '32768', 'ATLAS_DSV41_PDL': '1', 'ATLAS_GLM_CMD_RDMA': '1',
                'ATLAS_PLE_FAULT_POOL': '1', 'ATLAS_EP_PROTOCOL': 'v2',
                'ATLAS_MARCONI_PREFILL_ONLY': '1', 'ATLAS_MARCONI_EXACT': '1',
                'ATLAS_EXACT_DIRECT': '1', 'ATLAS_PREFIX_SUBBLOCK': '0',
                'ATLAS_GLM_PC_EVICT': '1',
                'ATLAS_GLM_PC_BRANCH': '1', 'ATLAS_GLM_PC_BRANCH_MIN': '512',
                'ATLAS_GLM_WARM_SKIP_CACHED': '1', 'ATLAS_GLM_WARM_CHUNK_RUN': '1',
                'ATLAS_MAX_BODY_BYTES': '268435456', 'ATLAS_DECODE_SHARE_MAX_CHUNK': '16384',
                'ATLAS_DECODE_SHARE_GRACE_TOKENS': '16384',
                'ATLAS_DECODE_TIME_SHARE': '0.05', 'ATLAS_PREFILL_BURST': '1',
                'ATLAS_PREFILL_BURST_MAX_TOKENS': '4096',
                'ATLAS_PREFILL_CODISPATCH': '1', 'ATLAS_PREFILL_CODISPATCH_SETTLE_MS': '3',
                'ATLAS_PREFILL_CODISPATCH_WINDOW_MS': '20', 'ATLAS_PREFILL_QUEUE_FIRST_CHUNK': '1',
                'ATLAS_DSV41_DRAFT': '1', 'ATLAS_DFLASH_TREE': '16', 'ATLAS_MTP_MAX_SEQS': '16',
                'ATLAS_MTP_DFLASH_CTX_SCOPED': '1', 'ATLAS_MTP_GATE_FORCE': '1',
                'ATLAS_MTP_SPEC_THINK': '1', 'ATLAS_STRICT_SPEC': '1',
                'ATLAS_MTP_DCUT_RATIO': '0.25', 'ATLAS_MTP_DCUT_MIN_SEQS': '5',
                'ATLAS_MTP_DCUT_ADAPTIVE': '0', 'ATLAS_MTP_DCUT_TAU': '0.10',
                'ATLAS_MTP_DCUT_BUCKET': '4', 'ATLAS_MTP_DCUT_COST': '19.0,0.29,1.5',
                'ATLAS_DSV41_DEAD_ROWS_TAU': '0', 'ATLAS_DSV41_DEAD_ROWS_MODE': 'opt',
                'ATLAS_DSV41_DEAD_ROWS_ALPHA': '0.35', 'ATLAS_DSV41_DEAD_ROWS_FAIR_FLOOR': '0.0',
                'ATLAS_DSV41_DEAD_ROWS_BASE_MS': '12.5', 'ATLAS_DSV41_DEAD_ROWS_MOE_MS': '0.52',
                'ATLAS_DSV41_MARKOV_LOCAL': '0', 'ATLAS_DSV41_MARKOV_RESCORE': '0',
                'ATLAS_DSV41_ONLINE_CALIB': '1', 'ATLAS_DSV41_DRAFT_HEAD': 'fp6',
                'ATLAS_DSV41_HEAD_FP4': '0', 'ATLAS_DSV41_MARGIN_GAIN': '2.0',
                'ATLAS_DSV41_TREE_ESCAPE_P': '0.85', 'ATLAS_DSV41_COPY_MATCH': '6',
                'ATLAS_DSV41_COPY_REPLY_MATCH': '8', 'ATLAS_DSV41_CHAIN_PASSES': '1',
                'ATLAS_DSV41_CHAIN_MIN_SURV': '0.70', 'ATLAS_DSV41_WIDE_EM_MIN_M': '1',
                'ATLAS_DFLASH_TREE_COST': '18.5,1.35,1.7,2.8', 'ATLAS_DSV41_GATE_MS': '18.5,1.35',
                'ATLAS_MTP_K_LADDER': '1:15,2:5,4:3,8:5,16:3',
                'ATLAS_RDMA_ALLREDUCE': '1', 'ATLAS_RDMA_ONESHOT': '1',
                'ATLAS_RDMA_ONESHOT_MAX': '8388544', 'ATLAS_RDMA_ONESHOT_SM_STAGE': '1',
                'ATLAS_RDMA_ONESHOT_STRIPE_MIN': '16384', 'ATLAS_RDMA_PAIR_CHAIN': '1',
                'ATLAS_RDMA_PAIR_SPIN_US': '30000', 'ATLAS_RDMA_TOPOLOGY': 'ring',
                'ATLAS_RDMA_LEFT_RAILS': LEFT, 'ATLAS_RDMA_RIGHT_RAILS': RIGHT,
                'NCCL_SOCKET_IFNAME': 'enP2p1s0f0np0', 'NCCL_NET': 'Socket', 'NCCL_IB_DISABLE': '1',
                'NCCL_DEBUG': 'WARN', 'NCCL_CUMEM_ENABLE': '0', 'NCCL_CUMEM_HOST_ENABLE': '0',
                'NCCL_NVLS_ENABLE': '0', 'NCCL_ALGO': 'Ring', 'NCCL_PROTO': 'Simple'})
            self.assertEqual(env['PATH'], '/usr/bin')

    def test_interactive_controls_are_independent(self):
        for width in ('16', '32', '64'):
            for chunk in ('4096', '8192', '16384'):
                argv, env = serve.launch(environment(SPARKSEEK_SLOTS=width, SPARKSEEK_BUSY_CHUNK=chunk))
                for flag in ('--max-num-seqs', '--max-batch-size'):
                    self.assertEqual(argv[argv.index(flag) + 1], width)
                self.assertEqual(env['ATLAS_MTP_MAX_SEQS'], width)
                if width != '16':
                    self.assertTrue(env['ATLAS_MTP_K_LADDER'].endswith(f',{width}:1'))
                self.assertEqual(env['ATLAS_DECODE_SHARE_MAX_CHUNK'], chunk)
                self.assertEqual(env['ATLAS_DECODE_SHARE_GRACE_TOKENS'], chunk)
                self.assertEqual(argv[argv.index('--max-prefill-tokens') + 1], '32768')
        for bad in (dict(SPARKSEEK_SLOTS='33'), dict(SPARKSEEK_BUSY_CHUNK='16383')):
            with self.assertRaises(ValueError):
                serve.options(bad)

    def test_up_to_sixteen_concurrent_sequences(self):
        argv, _ = serve.launch(environment())
        self.assertEqual(argv[argv.index('--max-num-seqs') + 1], '16')
        self.assertEqual(argv[argv.index('--max-batch-size') + 1], '16')

    def test_one_copy_serves_from_rank_0_and_fetches_elsewhere(self):
        for sparks in ('4', '3'):
            for rank in range(int(sparks)):
                argv, _ = serve.launch(environment(NODE_RANK=str(rank), SPARKSEEK_SPARKS=sparks, SPARKSEEK_ONE_COPY='1'))
                role, other = ('--fetch-weights', '--serve-weights') if rank else ('--serve-weights', '--fetch-weights')
                address = argv[argv.index('--master-addr') + 1]
                self.assertEqual(argv[argv.index(role) + 1], f'{address}:29620')
                self.assertNotIn(other, argv)
        for off in ({}, {'SPARKSEEK_ONE_COPY': '0'}):
            self.assertFalse([a for a in serve.launch(environment(**off))[0] if a.endswith('-weights')])
        with self.assertRaisesRegex(ValueError, 'ONE_COPY must be 0 or 1'):
            serve.launch(environment(SPARKSEEK_ONE_COPY='2'))

    def test_no_drafts_leaves_the_draft_head_and_its_switches_out(self):
        argv, env = serve.launch(environment(SPARKSEEK_DRAFTS='0', ATLAS_DSV41_DRAFT='1',
                                             ATLAS_NO_MTP_K_LADDER='0', ATLAS_MTP_GATE_FORCE='1',
                                             ATLAS_DFLASH_TREE='16'))
        self.assertNotIn('--speculative', argv)
        self.assertNotIn('--num-drafts', argv)
        for key in ('ATLAS_DSV41_DRAFT', 'ATLAS_DFLASH_TREE', 'ATLAS_NO_MTP_K_LADDER',
                    'ATLAS_MTP_MAX_SEQS', 'ATLAS_MTP_DFLASH_CTX_SCOPED', 'ATLAS_MTP_GATE_FORCE',
                    'ATLAS_MTP_SPEC_THINK', 'ATLAS_STRICT_SPEC',
                    'ATLAS_MTP_DCUT_RATIO', 'ATLAS_MTP_DCUT_MIN_SEQS', 'ATLAS_DSV41_COPY_MATCH',
                    'ATLAS_DSV41_COPY_REPLY_MATCH', 'ATLAS_MTP_K_LADDER', 'ATLAS_DSV41_DRAFT_HEAD',
                    'ATLAS_DFLASH_TREE_COST', 'ATLAS_DSV41_GATE_MS'):
            self.assertNotIn(key, env)
        self.assertEqual(argv[-9:], ['--tool-call-parser', 'deepseek_v41', '--tool-max-tokens',
                                     '65536', '--request-timeout', '0', '--enable-prefix-caching',
                                     '--ssm-cache-slots', '256'])

    def test_options_reach_the_command_line_and_the_environment(self):
        argv, env = serve.launch(environment(
            NODE_RANK='2', SPARKSEEK_DRAFTS='3', SPARKSEEK_PREFILL_ROWS='16384',
            SPARKSEEK_CONTEXT='65536', SPARKSEEK_PORT='9000'))
        value = lambda flag: argv[argv.index(flag) + 1]
        self.assertEqual(value('--num-drafts'), '3')
        self.assertEqual(env['ATLAS_MTP_K_LADDER'], '1:3,2:3,4:3,8:3,16:3')
        self.assertEqual(value('--max-prefill-tokens'), '16384')
        self.assertEqual(env['ATLAS_DSV41_ROWS'], '16384')
        self.assertEqual(value('--max-seq-len'), '65536')
        self.assertEqual(value('--port'), '9002')

    def test_engine_switches_from_the_surroundings_are_dropped_but_logging_passes(self):
        _, env = serve.launch(environment(ATLAS_DSV41_NO_GEMM='1', ATLAS_RDMA_TOPOLOGY='chain',
                                          ATLAS_LOG_LEVEL='debug'))
        self.assertNotIn('ATLAS_DSV41_NO_GEMM', env)
        self.assertEqual(env['ATLAS_RDMA_TOPOLOGY'], 'ring')
        self.assertEqual(env['ATLAS_LOG_LEVEL'], 'debug')

    def test_invalid_cluster_configuration_fails_before_process_launch(self):
        for key, value in [('NODE_RANK', '4'), ('NODE_RANK', ''), ('MASTER_ADDR', 'not-an-address'),
                           ('MASTER_PORT', '0'), ('MASTER_PORT', '70000'),
                           ('FABRIC_INTERFACE', 'eth0\nINJECTED=1'), ('FABRIC_INTERFACE', ''),
                           ('MODEL_PATH', 'relative'), ('MODEL_PATH', ''),
                           ('SERVED_MODEL_NAME', 'bad\nname')]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                serve.launch(environment(**{key: value}))

    def test_three_spark_chain_and_ring_launches(self):
        # Rank 0 (right only), rank 1 (both), rank 2 (left only) on a 3-Spark chain.
        chain_cases = [
            ('0', '', RIGHT, {'ATLAS_RDMA_RIGHT_RAILS': RIGHT}),
            ('1', LEFT, RIGHT, {'ATLAS_RDMA_LEFT_RAILS': LEFT, 'ATLAS_RDMA_RIGHT_RAILS': RIGHT}),
            ('2', LEFT, '', {'ATLAS_RDMA_LEFT_RAILS': LEFT}),
        ]
        for rank, left, right, want_rails in chain_cases:
            with self.subTest(rank=rank):
                argv, env = serve.launch(environment(
                    NODE_RANK=rank, SPARKSEEK_SPARKS='3', SPARKSEEK_TOPOLOGY='chain',
                    FABRIC_LEFT_HCA=left, FABRIC_RIGHT_HCA=right))
                self.assertEqual(argv, [
                    '/usr/local/bin/spark', 'display-carveout',
                    '--lock', '/run/atlas-carveout/display.lock', '--',
                    '/usr/local/bin/spark', 'serve', MODEL, '--port', str(8894 + int(rank)), '--no-tui',
                    '--model-name', 'sparkseek', '--rank', rank, '--world-size', '3',
                    '--ep-size', '3', '--tp-size', '1', '--master-addr', '192.0.2.17',
                    '--master-port', '29610', '--max-seq-len', '1048576', '--max-num-seqs', '16',
                    '--max-batch-size', '16', '--max-prefill-tokens', '32768',
                    '--gpu-memory-utilization', '0.97',
                    '--vision-max-request-rows', '65536', '--vision-max-inflight-rows', '131072',
                    '--tool-call-parser', 'deepseek_v41', '--tool-max-tokens', '65536',
                    '--request-timeout', '0', '--enable-prefix-caching', '--ssm-cache-slots', '256',
                    '--speculative', '--num-drafts', '15'])
                self.assertEqual(env['ATLAS_RDMA_TOPOLOGY'], 'chain')
                self.assertEqual(env['ATLAS_DSV41_ROWS'], '32768')
                self.assertEqual(env['ATLAS_DSV41_ENGRAM_CACHE_ROWS'], '262144')
                self.assertEqual(env['ATLAS_DSV41_GRAPH_MAX_GRAPHS'], '512')
                self.assertEqual(env['ATLAS_DSV41_MULTI_GRAPH_MAX_GRAPHS'], '1024')
                self.assertEqual(env['ATLAS_DFLASH_TREE_COST'], '24.0,1.8,2.2,3.8')
                self.assertEqual(env['ATLAS_DSV41_GATE_MS'], '24.0,1.8')
                self.assertEqual(env['ATLAS_MTP_DCUT_RATIO'], '0.25')
                self.assertEqual(env['ATLAS_MTP_DCUT_MIN_SEQS'], '5')
                self.assertEqual(env['ATLAS_MTP_DCUT_COST'], '26.0,0.40,1.0')
                self.assertEqual(env['ATLAS_DECODE_SHARE_MAX_CHUNK'], '16384')
                self.assertEqual(env['ATLAS_DSV41_DRAFT_HEAD'], 'fp6')
                self.assertEqual(env['ATLAS_MARCONI_PREFILL_ONLY'], '1')
                self.assertEqual(env['ATLAS_PREFIX_SUBBLOCK'], '0')
                self.assertEqual(env['ATLAS_GLM_WARM_SKIP_CACHED'], '1')
                self.assertEqual(env['ATLAS_GLM_WARM_CHUNK_RUN'], '1')
                self.assertEqual(env['ATLAS_OOM_WATCHDOG_MB'], '1024')
                self.assertEqual(env['NCCL_MAX_NCHANNELS'], '1')
                self.assertEqual(env['NCCL_BUFFSIZE'], '524288')
                self.assertEqual(env['MALLOC_ARENA_MAX'], '4')
                self.assertEqual(env['MALLOC_MMAP_THRESHOLD_'], '131072')
                for side_key in ('ATLAS_RDMA_LEFT_RAILS', 'ATLAS_RDMA_RIGHT_RAILS'):
                    if side_key in want_rails:
                        self.assertEqual(env[side_key], want_rails[side_key])
                    else:
                        self.assertNotIn(side_key, env)
        # Closed K3 triangle ring on 3 Sparks keeps both rails on every rank.
        for rank in ('0', '1', '2'):
            _, env = serve.launch(environment(
                NODE_RANK=rank, SPARKSEEK_SPARKS='3', SPARKSEEK_TOPOLOGY='ring'))
            self.assertEqual(env['ATLAS_RDMA_TOPOLOGY'], 'ring')
            self.assertEqual(env['ATLAS_RDMA_LEFT_RAILS'], LEFT)
            self.assertEqual(env['ATLAS_RDMA_RIGHT_RAILS'], RIGHT)
        # Rank 3 and invalid chain ends are refused on 3 Sparks.
        for bad in ({'NODE_RANK': '3', 'SPARKSEEK_SPARKS': '3'},
                    {'NODE_RANK': '0', 'SPARKSEEK_SPARKS': '3', 'SPARKSEEK_TOPOLOGY': 'chain',
                     'FABRIC_LEFT_HCA': LEFT, 'FABRIC_RIGHT_HCA': RIGHT},
                    {'NODE_RANK': '2', 'SPARKSEEK_SPARKS': '3', 'SPARKSEEK_TOPOLOGY': 'chain',
                     'FABRIC_LEFT_HCA': LEFT, 'FABRIC_RIGHT_HCA': RIGHT}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                serve.launch(environment(**bad))

    def test_ssm_nvme_spill_tier_activates_when_dir_mounted(self):
        _, env = serve.launch(environment(
            SPARKSEEK_SPARKS='3', SPARKSEEK_TOPOLOGY='chain',
            FABRIC_LEFT_HCA='', FABRIC_RIGHT_HCA=RIGHT,
            SPARKSEEK_SSM_TIER_DIR='/var/cache/sparkseek-ssm-tier'))
        self.assertEqual(env['ATLAS_SSM_TIER'], '1')
        self.assertEqual(env['ATLAS_SSM_TIER_UNIFIED'], '1')
        self.assertEqual(env['ATLAS_SSM_TIER_SWAP_DIR'], '/var/cache/sparkseek-ssm-tier')
        self.assertEqual(env['ATLAS_SSM_TIER_DISK_GB'], '16')
        self.assertEqual(env['ATLAS_SSM_TIER_SLOTS'], '16')
        self.assertEqual(env['ATLAS_SSM_SPILL_MIN_TOKENS'], '2048')
        self.assertEqual(env['ATLAS_SSM_FAULT_MIN_TOKENS'], '2048')
        with self.assertRaises(ValueError):
            serve.launch(environment(SPARKSEEK_SSM_TIER_DIR='relative/path'))

    def test_a_ring_rank_needs_distinct_devices_on_both_sides(self):
        for changes in ({'FABRIC_LEFT_HCA': ''}, {'FABRIC_RIGHT_HCA': ''},
                        {'FABRIC_LEFT_HCA': RIGHT}, {'FABRIC_LEFT_HCA': 'rocep1s0f1,rocep1s0f1'},
                        {'FABRIC_RIGHT_HCA': 'rocep1s0f0;true'}, {'FABRIC_RIGHT_HCA': 'rocep1s0f0,'},
                        {'FABRIC_LEFT_HCA': 'rocep1s0f1,rocep1s0f0'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                serve.launch(environment(**changes))


class Options(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(serve.options({}), {'one_copy': False, 'sparks': 4, 'topology': 'ring', 'drafts': 15,
                                             'slots': 16, 'busy_chunk': 16384, 'prefill_rows': 32768, 'context': 1048576, 'port': 8894})
        self.assertEqual(serve.options({'SPARKSEEK_SPARKS': '3'}),
                         {'one_copy': False, 'sparks': 3, 'topology': 'ring', 'drafts': 15,
                          'slots': 16, 'busy_chunk': 16384, 'prefill_rows': 32768, 'context': 1048576, 'port': 8894})
        self.assertEqual(serve.options({'SPARKSEEK_SPARKS': '3', 'SPARKSEEK_TOPOLOGY': 'chain'}),
                         {'one_copy': False, 'sparks': 3, 'topology': 'chain', 'drafts': 15,
                          'slots': 16, 'busy_chunk': 16384, 'prefill_rows': 32768, 'context': 1048576, 'port': 8894})
        # An empty value is the default, as an unset one.
        self.assertEqual(serve.options({'SPARKSEEK_DRAFTS': ''})['drafts'], 15)

    def test_three_and_four_sparks_only(self):
        for sparks in ('0', '1', '2', '5', '8'):
            with self.subTest(sparks=sparks), self.assertRaisesRegex(ValueError, '--sparks must be 3 or 4'):
                serve.options({'SPARKSEEK_SPARKS': sparks})
        with self.assertRaisesRegex(ValueError, 'four Sparks require a closed ring'):
            serve.options({'SPARKSEEK_SPARKS': '4', 'SPARKSEEK_TOPOLOGY': 'chain'})
        with self.assertRaisesRegex(ValueError, 'on 3 Sparks'):
            serve.options({'SPARKSEEK_SPARKS': '3', 'SPARKSEEK_PREFILL_ROWS': '65536'})

    def test_ranges(self):
        for key, good, bad in [
                ('SPARKSEEK_DRAFTS', ('0', '1', '15'), ('16', '-1', 'five', '5.0', '05')),
                ('SPARKSEEK_PREFILL_ROWS', ('8192', '12288', '16384', '32768'), ('0', '4096', '8193', '65536')),
                ('SPARKSEEK_CONTEXT', ('1', '34000', '1048576'), ('0', '1048577', '128k')),
                ('SPARKSEEK_PORT', ('1024', '8894', '65532'), ('80', '65533', '8894;id'))]:
            for value in good:
                with self.subTest(key=key, value=value):
                    serve.options({key: value})
            for value in bad:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    serve.options({key: value})

    def test_check_command_reports_without_starting_anything(self):
        def check(**options):
            env = {'PATH': os.environ['PATH'], **options}
            return subprocess.run([sys.executable, str(HERE/'serve.py'), '--check'], env=env,
                                  capture_output=True, text=True)
        self.assertEqual(check().returncode, 0)
        self.assertEqual(check(SPARKSEEK_DRAFTS='0', SPARKSEEK_PREFILL_ROWS='16384').returncode, 0)
        self.assertEqual(check(SPARKSEEK_SPARKS='3').returncode, 0)
        self.assertEqual(check(SPARKSEEK_SPARKS='3', SPARKSEEK_TOPOLOGY='chain').returncode, 0)
        refused = check(SPARKSEEK_SPARKS='2')
        self.assertEqual(refused.returncode, 2)
        self.assertIn('sparkseek: --sparks must be 3 or 4', refused.stderr)
        self.assertEqual(refused.stdout, '')
        self.assertEqual(check(SPARKSEEK_PREFILL_ROWS='4096').returncode, 2)

    def test_a_missing_checkpoint_stops_the_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = environment(MODEL_PATH=tmp, PATH=os.environ['PATH'])
            run = subprocess.run([sys.executable, str(HERE/'serve.py')], env=env,
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn('config.json is missing', run.stderr)


class BuildInputs(unittest.TestCase):
    def test_the_image_builds_the_pinned_kernel_target(self):
        pin = json.loads((HERE/'atlas-source.json').read_text())
        dockerfile = (HERE/'Dockerfile').read_text()
        self.assertIn(f"ENV ATLAS_TARGET_HW=gb10 ATLAS_TARGET_MODEL={pin['kernel_target']} "
                      'ATLAS_TARGET_QUANT=nvfp4\n', dockerfile)
        self.assertIn('cargo build --locked --release -j "$BUILD_JOBS" -p spark-server', dockerfile)
        self.assertIn('install -D target/release/spark /build/dist/spark', dockerfile)
        self.assertIn('ENTRYPOINT ["python3", "/opt/atlas/serve.py"]', dockerfile)
        # Everything the Dockerfile copies from install/ is there.
        for line in dockerfile.splitlines():
            if line.startswith('COPY install/'):
                for source in line.split()[1:-1]:
                    self.assertTrue((HERE.parent/source).exists(), source)

    def test_scripts_start_sh_runs_directly_are_executable(self):
        for script in (HERE.parent/'start.sh', HERE/'build.sh', HERE/'start-node.sh'):
            self.assertTrue(os.access(script, os.X_OK), script.name)

    def test_the_build_refuses_any_other_engine_tree(self):
        build = (HERE/'build.sh').read_text()
        self.assertIn('rev-parse HEAD) == "$commit"', build)
        self.assertIn("rev-parse 'HEAD^{tree}') == \"$pin_tree\"", build)
        self.assertIn('fetched engine is not the pinned', build)


if __name__ == '__main__':
    unittest.main()
