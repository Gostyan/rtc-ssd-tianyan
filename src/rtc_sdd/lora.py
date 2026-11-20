"""Zero-delta q/v LoRA for the pinned general w2v-BERT backbone."""
import math
import torch
from torch import nn

class LoRALinear(nn.Module):
    """Zero-initialized delta on a frozen linear layer; no adapter merging."""
    def __init__(self, base, rank=8, alpha=16.):
        super().__init__()
        if (not isinstance(base, nn.Linear) or type(rank) is not int or rank < 1
                or rank > min(base.in_features, base.out_features)
                or not math.isfinite(alpha) or alpha <= 0):
            raise ValueError('Valid linear layer and LoRA geometry required')
        self.base = base
        self.base.requires_grad_(False)
        self.a = nn.Linear(base.in_features, rank, bias=False,
                           device=base.weight.device, dtype=base.weight.dtype)
        self.b = nn.Linear(rank, base.out_features, bias=False,
                           device=base.weight.device, dtype=base.weight.dtype)
        nn.init.zeros_(self.b.weight)
        self.scale = alpha/rank

    def forward(self, value):
        return self.base(value) + self.scale*self.b(self.a(value))


def attach_w2vbert_lora(encoder, *, rank=8, alpha=16., seed=7403,
                       expected_layers=24, expected_hidden=1024):
    """Validate all targets before mutation; inject on CPU before GPU transfer.

    Call the pinned local-general-pretrained factory first. This function does
    not load weights, alter layerdrop/dropout, or choose training/eval mode.
    """
    if (getattr(encoder.config, 'model_type', None) != 'wav2vec2-bert'
            or encoder.config.hidden_size != expected_hidden
            or any(p.device.type != 'cpu' for p in encoder.parameters())):
        raise ValueError('Expected CPU w2v-BERT encoder geometry')
    layers = encoder.encoder.layers
    if len(layers) != expected_layers:
        raise ValueError('Unexpected Conformer layer count')
    targets = []
    for index, layer in enumerate(layers):
        for name in ('linear_q', 'linear_v'):
            base = getattr(layer.self_attn, name)
            if (not isinstance(base, nn.Linear) or base.in_features != expected_hidden
                    or base.out_features != expected_hidden):
                raise ValueError('Unexpected attention target; encoder left unchanged')
            targets.append((index, layer.self_attn, name, base))
    if type(rank) is not int or not 0 < rank <= expected_hidden or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('Invalid LoRA geometry; encoder left unchanged')
    encoder.requires_grad_(False)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for _, attention, name, base in targets:
            setattr(attention, name, LoRALinear(base, rank, alpha))
    return dict(rank=rank, alpha=alpha,
                target_names=[f'encoder.layers.{i}.self_attn.{name}' for i, _, name, _ in targets],
                trainable_parameters=sum(p.numel() for p in encoder.parameters() if p.requires_grad),
                backbone_weights_frozen=True, zero_initial_delta=True)
