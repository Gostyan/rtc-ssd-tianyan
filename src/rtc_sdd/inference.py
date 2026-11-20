"""FP32 P(spoof), averaging probabilities over unique windows of one waveform."""
import numpy as np
import torch

from .windows import windows, aggregate, STRATEGIES


def score_waveform(model, waveform, strategy='first_last', micro_batch_size=4):
    if strategy not in STRATEGIES or micro_batch_size < 1:
        raise ValueError('Valid window strategy and positive micro-batch size required')
    batch, metadata = windows(waveform)
    indices = metadata['strategy_indices'][strategy]
    values = []
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.inference_mode(), torch.autocast('cuda', enabled=False):
            for start in range(0, len(indices), micro_batch_size):
                part = torch.from_numpy(batch[indices[start:start+micro_batch_size]])
                logits = model(part.float())
                if (logits.shape != (len(part), 2) or logits.dtype != torch.float32
                        or not bool(torch.isfinite(logits).all())):
                    raise ValueError('Finite FP32 [B,2] logits required')
                values.extend(logits.softmax(1)[:, 0].cpu().tolist())
        return float(np.mean(values, dtype=np.float64))
    finally:
        for module, training in modes:
            module.training = training
