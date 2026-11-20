import unittest
from unittest import mock
import numpy as np
from rtc_sdd import windows as core
from rtc_sdd import protocol as window_data
from rtc_sdd.metrics import binary_metrics

class WindowTests(unittest.TestCase):
    def test_non_val_and_hidden_keys_are_rejected_before_audio_is_opened(self):
        ctx=dict(val_keys={'dev/offline/en/Dev_000009.wav'},root='/unused')
        with mock.patch.object(window_data,'read_source',side_effect=AssertionError('Must not open')):
            for key in ('progress/online/en/file.wav','train/offline/en/Train_000001.wav',
                        'dev/offline/en/Dev_000010.wav','dev/offline/../Dev_000009.wav'):
                with self.assertRaises(ValueError):window_data.read_val(ctx,key)

    def test_exact_boundaries(self):
        c=core.CUT
        expected={c-1:[0],c:[0],c+1:[0,1],2*c:[0,c],2*c+1:[0,c//2,c+1],3*c:[0,c,2*c]}
        for n,starts in expected.items():
            self.assertEqual(core.starts(n,'adaptive_first_middle_last'),starts)
        self.assertEqual(core.starts(3*c,'first_last'),[0,2*c])

    def test_prefix_is_not_normalized_and_short_padding_repeats(self):
        x=np.array([.2,-.4,.7],dtype=np.float32)
        w,m=core.windows(x)
        np.testing.assert_array_equal(w[0,:9],np.tile(x,3))
        self.assertEqual(w.shape,(1,core.CUT))
        for indices in m['strategy_indices'].values():self.assertEqual(indices,[0])

    def test_windows_are_contiguous_and_reused(self):
        x=np.arange(3*core.CUT+31,dtype=np.float32)
        w,m=core.windows(x)
        self.assertEqual(len(w),3)
        self.assertFalse(m['full_time_covered'])
        for window,start in zip(w,m['starts']):np.testing.assert_array_equal(window,x[start:start+core.CUT])
        self.assertEqual(m['strategy_indices']['first_last'],[0,2])

    def test_probability_mean_not_max_or_logit_average(self):
        indices=dict(prefix=[0],first_last=[0,2],adaptive_first_middle_last=[0,1,2])
        r=core.aggregate([.2,.3,.9],indices)
        self.assertAlmostEqual(r['first_last'],.55)
        self.assertAlmostEqual(r['adaptive_first_middle_last'],1.4/3)
        self.assertEqual(binary_metrics([0],[.5])['confusion_matrix'],[[1,0],[0,0]])

    def test_invalid_inputs_and_duplicate_votes_rejected(self):
        for x in ([],[float('nan')],[[1,2]]):
            with self.assertRaises(ValueError):core.windows(x)
        for p in ([float('nan')],[-.1],[1.1]):
            with self.assertRaises(ValueError):core.aggregate(p,{s:[0] for s in core.STRATEGIES})
        with self.assertRaises(ValueError):core.aggregate([.4],{s:[0,0] for s in core.STRATEGIES})

    def test_pool_confusion_matrices_with_room_weights(self):
        a=binary_metrics([0,1],[.9,.1]);b=binary_metrics([0,1],[.1,.9])
        r=core.pooled([a,b],[.5,.5])
        self.assertEqual(r['confusion_matrix'],[[.5,.5],[.5,.5]])
        self.assertEqual(r['macro_f1'],.5)
        self.assertEqual(r['effective_count'],2)
