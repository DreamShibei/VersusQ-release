"""Exercise the training launchers with a fake swift executable, without GPUs."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TRAIN = Path(__file__).resolve().parents[1] / 'train'


class LauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.capture = self.root / 'swift.json'
        swift = self.root / 'swift'
        swift.write_text("""#!/bin/bash
exec "$TEST_PYTHON" - "$@" <<'SCRIPT'
import json, os, sys
with open(os.environ['CAPTURE'], 'w') as f:
    json.dump([sys.argv[1:], dict(os.environ)], f)
SCRIPT
""")
        swift.chmod(0o755)
        self.dataset = self.root / 'pairwise data.jsonl'
        self.dataset.touch()
        self.run = self.root / 'grpo shared'
        self.run.mkdir()
        self.manifest = self.run / 'motion_manifest.json'
        self.manifest.write_text('{}')
        self.state = self.run / 'motion_mlp_state.json'
        self.state.write_text('{}')

    def launch(self, command, *, error=None, **overrides):
        env = dict(PATH=str(self.root) + os.pathsep + os.defpath, TEST_PYTHON=sys.executable,
                   CAPTURE=str(self.capture), CKPT_ROOT=str(self.root), SFT_DATASET=str(self.dataset),
                   SFT_CHECKPOINT='/shared/weights/sft', GRPO_DATASET=str(self.dataset),
                   GRPO_RUN_DIR=str(self.run), VLLM_NODE_IP='127.0.0.1', MASTER_ADDR='127.0.0.1', NODE_RANK='0')
        env.update(overrides)
        argv = ['bash', str(TRAIN / 'sft.sh')] if command == 'sft' else ['bash', str(TRAIN / 'mc_grpo.sh'), command]
        self.capture.unlink(missing_ok=True)
        result = subprocess.run(argv, env=env, cwd=self.root, text=True, capture_output=True, timeout=10)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            self.assertFalse(self.capture.exists())
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        args, actual = json.loads(self.capture.read_text())
        self.assertEqual(args[0], {'sft': 'sft', 'server': 'rollout', 'train': 'rlhf'}[command])
        for key, value in dict(FPS_MIN_FRAMES='8', FPS_MAX_FRAMES='8', MOTION_TOKEN_ID='151669',
                               MOTION_MAX_FRAMES='64').items():
            self.assertEqual(actual[key], value)
        self.assertEqual(actual['USE_MOTION_ENCODER'], 'true')
        return args, actual

    def check_flags(self, argv, **flags):
        for key, value in flags.items():
            self.assertEqual(argv.count('--' + key), 1, key)
            self.assertEqual(argv[argv.index('--' + key) + 1], value, key)

    def test_sft_ignores_rollout_environment(self):
        args, env = self.launch('sft', MOTION_MANIFEST='stale', MOTION_MLP_STATE='stale',
                                VERSUSQ_REQUIRE_MOTION_WEIGHTS='1', VERSUSQ_VLLM_PLUGIN='1')
        self.check_flags(args, num_train_epochs='2', max_length='32768',
                         dataset=str(self.dataset), learning_rate='1e-5')
        for key in ('MOTION_MANIFEST', 'MOTION_MLP_STATE', 'VERSUSQ_VLLM_PLUGIN', 'VERSUSQ_REQUIRE_MOTION_WEIGHTS'):
            self.assertNotIn(key, env)
        self.assertEqual(env['MOTION_MLP_LR'], '1e-4')
        args, _ = self.launch('sft', NUM_TRAIN_EPOCHS='1')
        self.check_flags(args, num_train_epochs='1')

    def test_train_and_server_share_motion_files_by_default(self):
        for command in ('train', 'server'):
            args, env = self.launch(command, USE_MOTION_ENCODER='false')
            self.assertEqual(env['MOTION_MLP_STATE'], str(self.state))
            self.assertEqual(env['MOTION_MANIFEST'], str(self.manifest))
            self.assertEqual(env['VERSUSQ_REQUIRE_MOTION_WEIGHTS'], '1')
            if command == 'server':
                self.assertEqual(env['VERSUSQ_VLLM_PLUGIN'], '1')
                self.check_flags(args, vllm_max_model_len='32768')
            else:
                self.assertNotIn('VERSUSQ_VLLM_PLUGIN', env)
                self.assertEqual(env['GRPO_REGRESSION_AUX_WEIGHT'], '0.1')
                self.assertEqual(env['MOTION_MLP_LR'], '1e-5')
                self.assertNotIn('--resume_from_checkpoint', args)
                self.check_flags(args, temperature='0.9', max_completion_length='1024', dataset_shuffle='true',
                                 seed='42', data_seed='42', padding_free='false', max_length='262144',
                                 dataset=str(self.dataset) + '#60000', learning_rate='1e-6')

    def test_resume_preserves_projector_and_sample_override(self):
        path = self.root / 'resumed state.json'
        path.write_text('{}')
        args, env = self.launch('train', RESUME_FROM_CHECKPOINT='/shared/checkpoint 12',
                                MOTION_MLP_STATE=str(path), GRPO_SAMPLE_SIZE='12')
        self.check_flags(args, resume_from_checkpoint='/shared/checkpoint 12', dataset=str(self.dataset) + '#12')
        self.assertEqual(env['MOTION_MLP_STATE'], str(path))
        self.assertEqual(env['VERSUSQ_REQUIRE_MOTION_WEIGHTS'], '1')

    def test_train_and_server_require_shared_state(self):
        for command in ('train', 'server'):
            for key, path in (('MOTION_MANIFEST', self.manifest), ('MOTION_MLP_STATE', self.state)):
                for bad in (str(path.relative_to(self.root)), str(path) + '.missing'):
                    self.launch(command, error=key, **{key: bad})
            self.launch(command, GRPO_RUN_DIR=str(self.root / 'new run'), error='MOTION_MANIFEST')

    def test_invalid_count_fails_before_swift(self):
        self.launch('train', GRPO_SAMPLE_SIZE='0', error='GRPO_SAMPLE_SIZE')
