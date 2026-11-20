"""Population-normalized class- and condition-weighted cross entropy."""
import math
import torch
from torch.nn import functional as F

def noise_weighted_ce(logits, targets, augmented, *, joint_priors,
                      class_weights=(.1, .9), noise_factor=1.5,
                      logical_batch_size=None):
    """Fixed population normalization, with priors[label, additional_G3_flag].

    RawBoost and pre-existing online conditions do not automatically set the
    additional-G3 flag. Microbatch losses sum over the full logical batch.
    """
    if (logits.ndim != 2 or logits.shape[1] != 2 or not len(logits)
            or targets.shape != (len(logits),) or augmented.shape != targets.shape
            or targets.dtype != torch.long or augmented.dtype != torch.bool):
        raise ValueError('Two-class logits, long labels and boolean G3 flags required')
    if not math.isfinite(noise_factor) or noise_factor <= 0:
        raise ValueError('Positive finite condition weight required')
    count = len(logits) if logical_batch_size is None else logical_batch_size
    if type(count) is not int or count < len(logits):
        raise ValueError('Normalizer must cover the logical batch')
    device = logits.device
    priors = torch.as_tensor(joint_priors, dtype=torch.float32, device=device)
    weights = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    if (priors.shape != (2, 2) or weights.shape != (2,)
            or not torch.isfinite(priors).all() or not torch.isfinite(weights).all()
            or (priors < 0).any() or (priors.sum(1) <= 0).any()
            or (weights <= 0).any() or not torch.isclose(priors.sum(), priors.new_tensor(1.))):
        raise ValueError('Valid fixed Train joint priors and class weights required')
    group_weights = priors.new_tensor([1., noise_factor])
    normalizer = (priors * weights[:, None] * group_weights[None, :]).sum()
    terms = F.cross_entropy(logits.float(), targets, weight=weights, reduction='none')
    importance = group_weights[augmented.long()]
    return (terms * importance).sum() / (count * normalizer)
