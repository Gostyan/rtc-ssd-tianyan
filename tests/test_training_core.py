import copy
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from rtc_sdd.lora import LoRALinear
from rtc_sdd import model, data
from rtc_sdd import selection as runtime

class SmallModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.ssl_model=nn.Module();self.ssl_model.model=nn.Module()
        self.ssl_model.model.linear_q=LoRALinear(nn.Linear(4,4),rank=2,alpha=4)
        self.backend=nn.Linear(4,2);self.bn=nn.BatchNorm1d(4)
    def forward(self,x):
        return self.backend(self.bn(self.ssl_model.model.linear_q(x)))


class CoreTrainingTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def cfg(self):
        return dict(warmup_epochs=2,minimum_epochs=30,max_epochs=50,early_stop_patience=12,
            early_stop_min_delta=.001,steps_per_epoch=2751,lora_lr=5e-5,backend_lr=5e-5,
            backend_warmup_lr=1e-4,lr_floor_ratio=.1,adaptation_warmup_updates=1000,
            clean_guard_max_drop=.005,proxy_guard_max_drop=0.,
            checkpoint_format='mutable_model_optimizer_rng_bound_to_pinned_base_v1',
            pretrained_sha256='test_base_identity',atomic_resume_reserve_gib=0.)

    def test_mutable_checkpoint_excludes_base_preserves_all_bn_buffers(self):
        m=SmallModel();keys=model.mutable_keys(m)
        self.assertNotIn('ssl_model.model.linear_q.base.weight',keys)
        self.assertIn('ssl_model.model.linear_q.a.weight',keys)
        self.assertIn('ssl_model.model.linear_q.b.weight',keys)
        self.assertIn('bn.running_mean',keys)
        saved=model.mutable_state(m);before=model.frozen_identity(m)
        with torch.no_grad():m.backend.weight.add_(1);m.bn.running_mean.add_(2)
        model.restore_mutable(m,saved)
        for name,value in saved.items():torch.testing.assert_close(m.state_dict()[name],value,atol=0,rtol=0)
        self.assertEqual(before,model.frozen_identity(m))

    def test_partial_checkpoint_keys_rejected(self):
        m=SmallModel();s=model.mutable_state(m);s.pop('backend.weight')
        with self.assertRaises(ValueError):model.restore_mutable(m,s)

    def test_phase_freezes_base_always_and_bn_after_warmup(self):
        m=SmallModel();cfg=self.cfg();model.phase(m,cfg,1)
        self.assertTrue(m.bn.training)
        self.assertFalse(any(p.requires_grad for p in m.ssl_model.parameters()))
        model.phase(m,cfg,3)
        self.assertFalse(m.bn.training)
        self.assertFalse(m.ssl_model.model.linear_q.base.weight.requires_grad)
        self.assertTrue(m.ssl_model.model.linear_q.a.weight.requires_grad)

    def test_lr_clock_matches_resumed_epoch_and_update(self):
        cfg=self.cfg();self.assertEqual(model.rates(cfg,1,100),(0.,1e-4))
        self.assertLess(model.rates(cfg,3,1)[0],model.rates(cfg,3,1000)[0])
        self.assertAlmostEqual(model.rates(cfg,50,2751)[0],cfg['lora_lr']*.1)
        self.assertEqual(model.rates(cfg,9,123),model.rates(copy.deepcopy(cfg),9,123))

    def test_noisy_selection_does_not_silently_select_proxy(self):
        s=runtime.state0();cfg=self.cfg()
        a=dict(epoch=1,noisy=dict(macro_f1=.7),proxy=.8)
        b=dict(epoch=2,noisy=dict(macro_f1=.69),proxy=.85)
        self.assertTrue(runtime.select(s,a,cfg)[0]);self.assertFalse(runtime.select(s,b,cfg)[0])
        self.assertEqual(s['best_epoch'],1);self.assertEqual(s['best_proxy_epoch'],2)
        a['epoch']=3;self.assertFalse(runtime.select(s,a,cfg)[0]);self.assertEqual(s['best_epoch'],1)

    def test_no_early_stop_before_full_minimum_budget(self):
        s=runtime.state0();cfg=self.cfg()
        for epoch in range(1,31):
            _,_,stop=runtime.select(s,dict(epoch=epoch,noisy=dict(macro_f1=.7),proxy=.8),cfg)
            self.assertEqual(stop,epoch>=30)

    def test_clean_and_proxy_qualification_is_separate_from_noisy_best(self):
        cfg=self.cfg();r=runtime.qualification(dict(clean=dict(macro_f1=.97),proxy=.89),cfg,dict(clean=.989,proxy=.87))
        self.assertFalse(r['eligible_for_promotion']);self.assertTrue(r['meets_proxy_guard'])

    def test_joint_priors_use_label_view_cross_distribution(self):
        rows=[dict(label=0,uid='offline/a'),dict(label=0,uid='online/b'),dict(label=1,uid='offline/c')]
        np.testing.assert_allclose(data.joint_priors(rows,.6),[[1.4/3,.6/3],[.4/3,.6/3]])

    def test_training_dataset_rejects_nontrain_before_opening_audio(self):
        ds=data.CoveringDataset.__new__(data.CoveringDataset)
        ds.inputs=dict(rows=[dict(new_role='val',key='dev/offline/en/Dev_x.wav')],train_keys=set())
        with self.assertRaises(ValueError):ds[0]

    def test_actual_training_adapter_preserves_full_wave_before_crop(self):
        ds=data.CoveringDataset.__new__(data.CoveringDataset)
        key='train/offline/en/Train_x.wav';row=dict(new_role='train',key=key,uid='offline/en/Train_x.wav',label=0,language='en')
        ds.inputs=dict(rows=[row],train_keys={key});ds.cfg=dict(data_root='/unused',seed=42)
        ds.base=dict(seed=42);seen=[]
        class Aug:
            def transform(self,audio,uid,rng):seen.append(len(audio));return audio,dict(applied=True)
        ds.augmenter=Aug();audio=np.arange(108800,dtype=np.float32);starts=[]
        with patch.object(data,'read_training_source',return_value=audio) as read_source,patch.object(data,'rawboost_audio',side_effect=lambda x,*args:x):
            for epoch in [1,2]:
                ds.epoch=epoch;view,target,meta=ds[0];starts.append(meta['window']['start'])
                self.assertEqual(len(view),64600);self.assertIs(meta['augmentation']['applied'],True)
            self.assertTrue(all(call.kwargs['cut'] is None for call in read_source.call_args_list))
        self.assertEqual(seen,[108800,108800]);self.assertEqual(sorted(starts),[0,44200])
