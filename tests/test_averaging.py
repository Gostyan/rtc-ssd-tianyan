import copy
import unittest
import torch
from rtc_sdd import averaging as average

class WeightAverageTests(unittest.TestCase):

    def states(self):
        a={'weight':torch.tensor([1.,3.]),'bn.running_mean':torch.tensor([2.]),'counter':torch.tensor(4)}
        b=copy.deepcopy(a);b['weight']=torch.tensor([5.,7.]);return a,b

    def test_exact_endpoints_and_known_parameter_average_leave_inputs_unchanged(self):
        a,b=self.states();saved=copy.deepcopy(a)
        for alpha,expected in [(0,a['weight']),(1,b['weight']),(.25,torch.tensor([2.,4.]))]:
            result=average.interpolate(a,b,alpha)
            self.assertTrue(torch.equal(result['weight'],expected))
            self.assertTrue(torch.equal(result['bn.running_mean'],a['bn.running_mean']))
            result['weight'].zero_()
        self.assertTrue(torch.equal(a['weight'],saved['weight']))

    def test_unsafe_buffer_geometry_dtype_and_nonfinite_states_are_rejected(self):
        a,b=self.states()
        for name,value in [('counter',torch.tensor(5)),('bn.running_mean',torch.tensor([3.])),
                           ('weight',torch.ones(3)),('weight',torch.ones(2,dtype=torch.float64)),
                           ('weight',torch.tensor([float('nan'),1.]))]:
            bad=copy.deepcopy(b);bad[name]=value
            with self.assertRaises(ValueError):average.interpolate(a,bad,.25)
        with self.assertRaises(ValueError):average.interpolate(a,b,1.1)
        with self.assertRaises(ValueError):average.interpolate(a,{'weight':b['weight']},.25)
