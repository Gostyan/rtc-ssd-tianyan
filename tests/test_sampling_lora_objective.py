"""CPU/synthetic mechanism checks; never load audio, large weights or CUDA."""
import copy
import types
import unittest

import numpy as np
import torch
from torch import nn

from rtc_sdd.sampling import CUT, covering_starts, crop_augmented_waveform, training_window
from rtc_sdd.objective import noise_weighted_ce
from rtc_sdd.lora import (
    LoRALinear, attach_w2vbert_lora,
)
def population_ce(logits, targets, importance, weights, class_priors, audio_count):
    w = logits.new_tensor(weights)
    priors = logits.new_tensor(class_priors)
    terms = torch.nn.functional.cross_entropy(logits.float(), targets, weight=w, reduction='none')
    return (terms*importance).sum()/(audio_count*(w*priors).sum())


class PreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_covering_grid_has_no_gaps_for_boundaries_and_long_inputs(self):
        for length in [1, CUT-1, CUT, CUT+1, 2*CUT-1, 2*CUT, 2*CUT+1,
                       297330, 16000*120]:
            for cycle in range(8):
                starts = covering_starts(length, seed=42, key='synthetic', cycle=cycle)
                self.assertEqual(starts[0], 0)
                self.assertEqual(starts[-1], max(0, length-CUT))
                self.assertTrue(all(0 < b-a <= CUT for a, b in zip(starts, starts[1:])))
                self.assertEqual(len(starts), (length+CUT-1)//CUT)

    def test_each_complete_source_cycle_visits_all_windows(self):
        for length in [CUT+1, 108800, 297330, 16000*60]:
            for key in ['source_a', 'source_b']:
                count = (length+CUT-1)//CUT
                cycles = {}
                for epoch in range(1, count*5+1):
                    row = training_window(length, seed=42, key=key, epoch=epoch)
                    cycles.setdefault(row['cycle'], []).append(row['start'])
                complete = [rows for rows in cycles.values() if len(rows) == count]
                self.assertTrue(complete)
                self.assertEqual(len(cycles[0]),count)
                for rows in complete:
                    starts = sorted(rows)
                    self.assertEqual(len(set(starts)), count)
                    self.assertEqual(starts[0], 0)
                    self.assertEqual(starts[-1], length-CUT)
                    self.assertTrue(all(b-a <= CUT for a, b in zip(starts, starts[1:])))

    def test_resume_is_stateless_and_does_not_consume_global_rng(self):
        before = np.random.get_state()
        old = training_window(297330, seed=42, key='source', epoch=17)
        for epoch in range(1, 40):
            training_window(297330, seed=42, key='different', epoch=epoch)
        self.assertEqual(old, training_window(297330, seed=42, key='source', epoch=17))
        after = np.random.get_state()
        self.assertEqual(before[0], after[0]); np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_crop_uses_full_input_does_not_mutate_and_reaches_tail(self):
        audio = np.arange(108800, dtype=np.float32); original = audio.copy()
        starts = set()
        for epoch in range(1, 7):
            window, row = crop_augmented_waveform(audio, seed=42, key='source', epoch=epoch)
            starts.add(row['start']); self.assertEqual(len(window), CUT)
            np.testing.assert_array_equal(window, audio[row['start']:row['stop']])
        self.assertIn(len(audio)-CUT, starts); np.testing.assert_array_equal(audio, original)

    def test_short_audio_keeps_existing_repeat_policy(self):
        x, meta = crop_augmented_waveform(np.arange(13), seed=42, key='short', epoch=1)
        self.assertEqual(len(x), CUT)
        np.testing.assert_array_equal(x[:39], np.tile(np.arange(13), 3))
        self.assertEqual(meta['repeat_pad_samples'], CUT-13)

    def test_invalid_windows_are_rejected(self):
        for n in [0, -1, 1.5]:
            with self.assertRaises(ValueError): training_window(n, seed=42, key='x', epoch=1)
        with self.assertRaises(ValueError): training_window(100, seed=42, key='x', epoch=0)
        with self.assertRaises(ValueError): crop_augmented_waveform([np.nan], seed=42, key='x', epoch=1)

    def test_weight_one_exactly_matches_original_loss_and_gradient(self):
        priors = [[.4, .3], [.2, .1]]
        x = torch.randn(5, 2, requires_grad=True); y = torch.tensor([0,1,0,0,1])
        flags = torch.tensor([False, True, True, False, True])
        actual = noise_weighted_ce(x,y,flags,joint_priors=priors,noise_factor=1.)
        old = population_ce(x,y,torch.ones(5),[.1,.9],[.7,.3],5)
        torch.testing.assert_close(actual,old,atol=0,rtol=0)
        torch.testing.assert_close(torch.autograd.grad(actual,x,retain_graph=True)[0],
                                   torch.autograd.grad(old,x)[0],atol=0,rtol=0)

    def test_microbatch_gradients_match_logical_batch(self):
        x = torch.randn(7,2,requires_grad=True); y = torch.tensor([0,1,0,1,1,0,0])
        flags = torch.tensor([False,True,True,True,False,False,True]); priors=[[.4,.3],[.2,.1]]
        full = noise_weighted_ce(x,y,flags,joint_priors=priors)
        partial = sum(noise_weighted_ce(x[i:i+2],y[i:i+2],flags[i:i+2],joint_priors=priors,
                                        logical_batch_size=7) for i in range(0,7,2))
        torch.testing.assert_close(full,partial)
        torch.testing.assert_close(torch.autograd.grad(full,x,retain_graph=True)[0],
                                   torch.autograd.grad(partial,x)[0])

    def test_group_multiplier_and_fixed_normalizer(self):
        x = torch.zeros(2,2,requires_grad=True); y = torch.zeros(2,dtype=torch.long)
        loss = noise_weighted_ce(x,y,torch.tensor([False,True]),joint_priors=[[.25,.25],[.25,.25]])
        gradient, = torch.autograd.grad(loss,x)
        torch.testing.assert_close(gradient[1],1.5*gradient[0])
        # Constant losses and matched population frequencies keep mean scale.
        x = torch.zeros(4,2); y=torch.tensor([0,0,1,1]); flags=torch.tensor([False,True,False,True])
        actual=noise_weighted_ce(x,y,flags,joint_priors=[[.25,.25],[.25,.25]])
        torch.testing.assert_close(actual,torch.tensor(np.log(2),dtype=torch.float32))

    def test_missing_group_and_invalid_priors(self):
        x=torch.randn(2,2);y=torch.tensor([0,1]);flags=torch.zeros(2,dtype=torch.bool)
        self.assertTrue(torch.isfinite(noise_weighted_ce(x,y,flags,joint_priors=[[.5,0],[.5,0]])))
        for p in [[[1,0],[0,0]],[[-.1,.6],[.1,.4]],[[.2,.2],[.2,.2]]]:
            with self.assertRaises(ValueError): noise_weighted_ce(x,y,flags,joint_priors=p)
        with self.assertRaises(ValueError): noise_weighted_ce(x,y,flags.long(),joint_priors=[[.25,.25],[.25,.25]])

    def test_lora_zero_delta_and_two_stage_gradients(self):
        base=nn.Linear(8,8); original=copy.deepcopy(base); layer=LoRALinear(base,rank=2,alpha=4)
        x=torch.randn(3,8);torch.testing.assert_close(layer(x),original(x),atol=0,rtol=0)
        layer(x).square().mean().backward()
        self.assertIsNone(layer.base.weight.grad)
        self.assertGreater(float(layer.b.weight.grad.norm()),0)
        self.assertEqual(float(layer.a.weight.grad.norm()),0)
        with torch.no_grad(): layer.b.weight.add_(-.01*layer.b.weight.grad)
        layer.zero_grad();layer(x).square().mean().backward()
        self.assertGreater(float(layer.a.weight.grad.norm()),0)


class InjectionTests(unittest.TestCase):
    def encoder(self):
        model=nn.Module();model.config=types.SimpleNamespace(model_type='wav2vec2-bert',hidden_size=8)
        model.encoder=nn.Module();model.encoder.layers=nn.ModuleList()
        for _ in range(2):
            layer=nn.Module();layer.self_attn=nn.Module()
            layer.self_attn.linear_q=nn.Linear(8,8);layer.self_attn.linear_v=nn.Linear(8,8)
            layer.self_attn.linear_k=nn.Linear(8,8);model.encoder.layers.append(layer)
        return model

    def test_targets_freezing_rng_and_state_roundtrip(self):
        model=self.encoder();state=torch.random.get_rng_state().clone()
        record=attach_w2vbert_lora(model,rank=2,alpha=4,expected_layers=2,expected_hidden=8)
        self.assertEqual(record['trainable_parameters'],128);self.assertEqual(len(record['target_names']),4)
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        self.assertTrue(all(('.a.weight' in n or '.b.weight' in n) for n,p in model.named_parameters() if p.requires_grad))
        restored=self.encoder();attach_w2vbert_lora(restored,rank=2,alpha=4,expected_layers=2,expected_hidden=8)
        restored.load_state_dict(model.state_dict(),strict=True)
        x=torch.randn(2,8)
        torch.testing.assert_close(model.encoder.layers[0].self_attn.linear_q(x),
                                   restored.encoder.layers[0].self_attn.linear_q(x),atol=0,rtol=0)

    def test_failed_target_validation_does_not_partially_mutate(self):
        model=self.encoder();model.encoder.layers[1].self_attn.linear_v=nn.Linear(8,7)
        before={n:p.requires_grad for n,p in model.named_parameters()}
        with self.assertRaises(ValueError): attach_w2vbert_lora(model,expected_layers=2,expected_hidden=8)
        self.assertEqual(before,{n:p.requires_grad for n,p in model.named_parameters()})
        self.assertIsInstance(model.encoder.layers[0].self_attn.linear_q,nn.Linear)


class OfficialBertStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        try:
            from transformers import Wav2Vec2BertConfig, Wav2Vec2BertModel
        except ImportError:
            raise unittest.SkipTest('Optional pinned local transformers dependency required')
        cls.Config, cls.Model = Wav2Vec2BertConfig, Wav2Vec2BertModel

    def encoder(self):
        cfg = self.Config(hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
            intermediate_size=32, feature_projection_input_dim=160,
            conv_depthwise_kernel_size=3, hidden_dropout=0., activation_dropout=0.,
            attention_dropout=0., conformer_conv_dropout=0., feat_proj_dropout=0.,
            apply_spec_augment=False, layerdrop=0.)
        return self.Model(cfg)

    def test_official_structure_zero_delta_and_gradients_through_frozen_layers(self):
        encoder=self.encoder().eval();features=torch.randn(2,12,160)
        mask=torch.ones(2,12,dtype=torch.long);mask[1,9:]=0
        with torch.no_grad(): before=encoder(features,attention_mask=mask).last_hidden_state
        attach_w2vbert_lora(encoder,rank=2,alpha=4.,expected_layers=2,expected_hidden=16)
        actual=encoder(features,attention_mask=mask).last_hidden_state
        torch.testing.assert_close(actual,before,atol=0,rtol=0)
        head=nn.Linear(16,2)
        torch.nn.functional.cross_entropy(head(actual[:,0]),torch.tensor([0,1])).backward()
        for name,p in encoder.named_parameters():
            if '.b.weight' in name:
                self.assertIsNotNone(p.grad);self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(float(p.grad.norm()),0)
            elif not p.requires_grad:
                self.assertIsNone(p.grad)

    def test_nonreentrant_checkpointing_preserves_adapter_gradient(self):
        encoder=self.encoder()
        attach_w2vbert_lora(encoder,rank=2,alpha=4.,expected_layers=2,expected_hidden=16)
        checkpointed=copy.deepcopy(encoder)
        checkpointed.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        encoder.train();checkpointed.train();features=torch.randn(1,9,160)
        probe=torch.randn(1,9,16)
        for model in [encoder,checkpointed]:
            output=model(features,attention_mask=torch.ones(1,9,dtype=torch.long)).last_hidden_state
            (output*probe).sum().backward()
        for (name,a),(other,b) in zip(encoder.named_parameters(),checkpointed.named_parameters()):
            self.assertEqual(name,other)
            if a.requires_grad:
                self.assertIsNotNone(a.grad);self.assertIsNotNone(b.grad)
                torch.testing.assert_close(a.grad,b.grad)
        self.assertGreater(float(checkpointed.encoder.layers[0].self_attn.linear_q.b.weight.grad.norm()),0)


if __name__=='__main__':
    unittest.main()
