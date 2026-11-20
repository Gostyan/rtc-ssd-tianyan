"""CPU-only preparation: stable LPCC, shared geometry, and two learnable gates."""
import unittest

import torch

from rtc_sdd import cepstral as model
from rtc_sdd import dual_model


class DualScratchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_lpcc_silence_and_random_frames_are_finite_and_aligned(self):
        branch=model.LPCCResidual()
        for audio in (torch.zeros(2,64600),torch.randn(2,64600)):
            values=branch.descriptors(audio,201)
            self.assertEqual(values.shape,(2,201,20));self.assertTrue(torch.isfinite(values).all())
        with self.assertRaises(ValueError):branch.descriptors(torch.randn(2,64600),202)

    def test_linear_autocorrelation_matches_direct_positive_lags(self):
        window=torch.randn(2,400)
        r=torch.fft.irfft(torch.fft.rfft(window,n=1024).abs().square(),n=1024)[...,:17]
        direct=torch.stack([(window[:,:400-lag]*window[:,lag:]).sum(-1) for lag in range(17)],-1)
        torch.testing.assert_close(r,direct,rtol=1e-4,atol=1e-4)

    def test_zero_gates_preserve_frames_and_both_branches_receive_gradients(self):
        fusion=model.DualResidual();audio=torch.randn(2,64600);frames=torch.randn(2,201,1024,requires_grad=True)
        result=fusion(audio,frames);torch.testing.assert_close(result,frames,atol=0,rtol=0)
        result.square().mean().backward()
        for branch in (fusion.lfcc,fusion.lpcc):self.assertGreater(float(branch.gate.grad.abs()),0)
        with torch.no_grad():fusion.lfcc.gate.fill_(.01);fusion.lpcc.gate.fill_(.01)
        fusion.zero_grad();fusion(audio,frames).square().mean().backward()
        for branch in (fusion.lfcc,fusion.lpcc):
            self.assertGreater(float(branch.encoder[0].weight.grad.abs().sum()),0)

    def test_scratch_learning_clock_has_two_warmup_epochs_and_fixed_20_epoch_endpoint(self):
        cfg=dict(warmup_epochs=2,max_epochs=20,steps_per_epoch=2751,backend_warmup_lr=1e-4,
                 lora_lr=5e-5,backend_lr=5e-5,fusion_lr=1e-4,lr_floor_ratio=.1,adaptation_warmup_updates=1000)
        self.assertEqual(dual_model.rates(cfg,1,1),(0.,1e-4,1e-4))
        torch.testing.assert_close(torch.tensor(dual_model.rates(cfg,20,2751)),torch.tensor([5e-6,5e-6,1e-5]))
        cfg['max_epochs']=18
        torch.testing.assert_close(torch.tensor(dual_model.rates(cfg,18,2751)),torch.tensor([5e-6,5e-6,1e-5]))


if __name__=='__main__':unittest.main()
