import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rtc_sdd import runtime, model, inference
from rtc_sdd.metrics import binary_metrics
from test_training_core import SmallModel


class ReleaseRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def config(self, output):
        return dict(output_dir=str(output), architecture='aasist', seed=42, device='cpu',
                    pretrained_sha256='synthetic-frozen-base', atomic_resume_reserve_gib=0,
                    logical_batch_size=4, micro_batch_size=2, precision='fp32',
                    joint_priors=[[.25,.25],[.25,.25]], class_weights=[.1,.9], noise_factor=1.5,
                    warmup_epochs=1, minimum_epochs=2, max_epochs=2,
                    steps_per_epoch=1, lora_lr=1e-3, backend_lr=1e-3,
                    backend_warmup_lr=1e-3, weight_decay=1e-4, lr_floor_ratio=.1,
                    adaptation_warmup_updates=1, gradient_clip_norm=5.,
                    early_stop_patience=12, early_stop_min_delta=.001,
                    clean_guard_max_drop=.005, proxy_guard_max_drop=0.,
                    reference_metrics=dict(clean=.8, noisy=.6, proxy=.66),
                    log_interval=1, checkpoint_interval=1)

    def build(self, config, base):
        torch.manual_seed(100)
        detector = SmallModel()
        return detector, torch.optim.AdamW(detector.parameters(), lr=.001), {}

    def test_model_adam_and_rng_replay_and_wrong_identity_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            detector, optimizer, _ = self.build(config, {})
            x, y = torch.randn(4,4), torch.tensor([0,1,0,1])
            def update():
                optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(detector(x)+torch.randn(4,2)*.01, y)
                loss.backward()
                optimizer.step()
                return float(loss.detach())
            update()
            path = Path(directory)/'resume.pt'
            runtime.checkpoint(path, config, detector, optimizer, dict(epoch=2), 'contract-a')
            expected_loss = update()
            expected = model.tensor_identity(model.mutable_state(detector))
            runtime.restore(path, config, detector, optimizer, 'contract-a')
            self.assertEqual(update(), expected_loss)
            self.assertEqual(model.tensor_identity(model.mutable_state(detector)), expected)
            with self.assertRaises(ValueError):
                runtime.restore(path, config, detector, optimizer, 'contract-b')
            with self.assertRaises(ValueError):
                runtime.restore(path, dict(config, pretrained_sha256='changed'), detector)

    def test_safe_interrupt_resume_matches_uninterrupted_training(self):
        audio = torch.arange(16, dtype=torch.float32).reshape(4,4)/16
        batch = (audio, torch.tensor([0,1,0,1]),
                 [dict(augmentation=dict(applied=bool(i%2))) for i in range(4)])
        def evaluate(detector, config, ctx, output, epoch, **kwargs):
            score = .5+.1*epoch
            return dict(epoch=epoch, clean=dict(macro_f1=.8), noisy=dict(macro_f1=score),
                        proxy=.3*.8+.7*score, rir5=dict(macro_f1=.5), chain5=dict(macro_f1=.4))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode in ('uninterrupted', 'resumed'):
                output = root/mode
                output.mkdir()
                config = self.config(output)
                with patch.object(runtime.mainline, 'build', side_effect=self.build), \
                     patch.object(runtime.data, 'loader', return_value=[batch]), \
                     patch.object(runtime.evaluation, 'evaluate', side_effect=evaluate) as evaluation:
                    if mode == 'resumed':
                        with patch.object(runtime, 'STOP', True):
                            with self.assertRaises(InterruptedError):
                                runtime.train(config, {}, {}, {}, dict(identity='test'), False)
                        evaluation.assert_not_called()
                        self.assertFalse((output/'completed.json').exists())
                        self.assertTrue((output/'resume.pt').exists())
                    with patch.object(runtime, 'STOP', False):
                        runtime.train(config, {}, {}, {}, dict(identity='test'), mode == 'resumed')
                saved = json.loads((output/'completed.json').read_text())
                self.assertEqual(saved['best_epoch'], 2)
                self.assertEqual(json.loads((output/'status.json').read_text())['status'], 'Completed')
            a = torch.load(root/'uninterrupted/best_model.pth', weights_only=False)
            b = torch.load(root/'resumed/best_model.pth', weights_only=False)
            self.assertEqual(model.tensor_identity(a['model']), model.tensor_identity(b['model']))


class InferenceTests(unittest.TestCase):
    def test_two_unique_probability_votes_and_restore_training_mode(self):
        class Detector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = []
            def forward(self, audio):
                self.calls.append(len(audio))
                z = audio.mean(1)
                return torch.stack((z, -z), 1)
        detector = Detector()
        audio = np.r_[np.full(64600, -.7), np.full(64600, .2)].astype(np.float32)
        actual = inference.score_waveform(detector, audio, 'first_last', 1)
        expected = torch.tensor([[-.7,.7],[.2,-.2]]).softmax(1)[:,0].mean().item()
        self.assertAlmostEqual(actual, expected)
        self.assertEqual(detector.calls, [1,1])
        self.assertTrue(detector.training)
        detector.calls.clear()
        inference.score_waveform(detector, audio[:10])
        self.assertEqual(detector.calls, [1])
        self.assertEqual(binary_metrics([0],[.5])['confusion_matrix'], [[1,0],[0,0]])


if __name__ == '__main__':
    unittest.main()
