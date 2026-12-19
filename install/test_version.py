# SPDX-License-Identifier: AGPL-3.0-only
"""Version queries must work before configuration or model initialization.

Adapted from SparkGLM's install/test_version.py (AGPL-3.0-only)."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


class VersionQueries(unittest.TestCase):
    def test_engine_pin_is_the_three_and_four_spark_engine(self):
        pin = json.loads((HERE/'atlas-source.json').read_text())
        self.assertEqual(pin['repository'], 'https://github.com/Enntity/atlas.git')
        self.assertEqual(pin['branch'], 'upstream/deepseek-v41-flash-1214')
        self.assertEqual(pin['kernel_target'], 'deepseek-v4.1-flash')
        self.assertEqual(pin['commit'], 'd81f142be266f3610bccb980394e6497ea0b6d48')
        self.assertEqual(pin['tree'], '730eceb8e4f479d4a4344d147b03cc105e5c6460')
        self.assertIn('three Sparks', pin['note'])
        self.assertIn('four Sparks', pin['note'])

    def test_the_served_checkpoint_is_the_release_as_published(self):
        pin = json.loads((HERE/'checkpoints.json').read_text())['checkpoints']['deepseek-fp8-mxfp4']
        self.assertEqual(pin['repo'], 'deepseek-ai/DeepSeek-V4.1-Flash-1214')
        self.assertEqual(pin['revision'], '1589ebaad349c28fa53ee02584ff0b48c1728522')
        self.assertEqual(pin['world'], [3, 4])

    def test_checkout_and_image_entrypoint_report_pin_without_configuration(self):
        release = json.loads((HERE/'release.json').read_text())
        pin = json.loads((HERE/'atlas-source.json').read_text())
        self.assertEqual(release['product'], 'SparkSeek')
        self.assertRegex(release['version'], r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'install').mkdir()
            shutil.copy(HERE.parent/'start.sh', root/'start.sh')
            for name in ('serve.py', 'release.json', 'atlas-source.json'):
                shutil.copy(HERE/name, root/'install'/name)
            # The version path must not even source a user's environment file.
            (root/'.env').write_text('exit 97\n')
            env = {'PATH': os.environ['PATH']}
            checkout = subprocess.check_output(['bash', str(root/'start.sh'), '--version'], env=env, text=True)
            (root/'install'/'atlas-source.json').rename(root/'install'/'source-manifest.json')
            image = subprocess.check_output(['python3', str(root/'install'/'serve.py'), '--version'], env=env, text=True)
            self.assertEqual(checkout, image)
            self.assertIn(f"{release['product']} {release['version']}\n", image)
            self.assertIn(pin['commit'], image)
            self.assertIn(pin['tree'], image)


if __name__ == '__main__':
    unittest.main()
