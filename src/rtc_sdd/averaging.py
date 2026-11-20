"""Optional parameter interpolation; BN/integer buffers must be identical.

Call only on checkpoints with the same pinned base and training trajectory.
This is one-model weight averaging, not a probability ensemble.
"""
import torch

def interpolate(left,right,alpha):
    if not 0<=alpha<=1 or left.keys()!=right.keys():
        raise ValueError('Interpolation requires the same model and alpha in [0,1]')
    result={}
    for name,a in left.items():
        b=right[name]
        if a.shape!=b.shape or a.dtype!=b.dtype:
            raise ValueError('Model tensor shape/dtype changed: '+name)
        frozen_buffer=name.endswith(('running_mean','running_var','num_batches_tracked'))
        if not a.is_floating_point() or frozen_buffer:
            if not torch.equal(a,b):raise ValueError('Non-averaged buffer differs: '+name)
            value=a.clone()
        else:
            if a.dtype!=torch.float32 or not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError('Expected finite FP32 mutable parameters: '+name)
            value=a.clone() if alpha==0 else b.clone() if alpha==1 else torch.lerp(a,b,alpha)
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError('Nonfinite interpolation result')
        result[name]=value
    return result
