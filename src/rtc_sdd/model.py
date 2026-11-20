"""Mainline w2v-BERT/LoRA + upstream AASIST: initialization, warmup and updates."""
import math
import torch
from torch import nn
from .common import seed_everything
from .upstream import official_components
from .backbone import W2vBertFrontend
from .lora import attach_w2vbert_lora
from .objective import noise_weighted_ce
from .checkpoint import mutable_keys, mutable_state, tensor_identity, frozen_identity, restore_mutable
FRONT = "ssl_model.model."

def build(cfg, base):
    seed_everything(cfg['seed'])
    frontend = W2vBertFrontend.from_local_general_pretrained(cfg['pretrained_directory'])
    spec = cfg['lora']
    record = attach_w2vbert_lora(frontend.model, rank=spec['rank'], alpha=spec['alpha'], seed=spec['seed'])
    if record['trainable_parameters'] != 786432:
        raise ValueError('LoRA parameter count changed')
    frontend.model.config.layerdrop = cfg['encoder_layerdrop']
    if cfg['gradient_checkpointing']:
        frontend.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': cfg['gradient_checkpointing_use_reentrant']})
    Official, _ = official_components(base)
    # official_components creates a private module; disk/upstream modules are untouched.
    namespace = Official.__init__.__globals__
    old = namespace['SSLModel']
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg['seed'])
        namespace['SSLModel'] = lambda device: frontend
        try:
            model = Official(None, torch.device('cpu'))
        finally:
            namespace['SSLModel'] = old
    model.to(cfg['device'])
    lora = [p for n,p in model.named_parameters() if n.startswith(FRONT) and p.requires_grad]
    backend = [p for n,p in model.named_parameters() if not n.startswith(FRONT)]
    optimizer = torch.optim.AdamW([
        dict(params=lora, name='lora', lr=0.),
        dict(params=backend, name='backend', lr=cfg['backend_warmup_lr'])],
        weight_decay=cfg['weight_decay'])
    return model, optimizer, record


def phase(model, cfg, epoch):
    warm = epoch <= cfg['warmup_epochs']
    model.train()
    for name, parameter in model.named_parameters():
        if name.startswith(FRONT):
            parameter.requires_grad_(not warm and ('.a.weight' in name or '.b.weight' in name))
    if warm:
        model.ssl_model.eval()
    else:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    return warm


def rates(cfg, epoch, step):
    if epoch <= cfg['warmup_epochs']:
        return 0., cfg['backend_warmup_lr']
    elapsed = (epoch-cfg['warmup_epochs']-1)*cfg['steps_per_epoch']+step
    total = (cfg['max_epochs']-cfg['warmup_epochs'])*cfg['steps_per_epoch']
    cosine = cfg['lr_floor_ratio']+(1-cfg['lr_floor_ratio'])*.5*(1+math.cos(math.pi*min(elapsed,total)/total))
    ramp = min(1., elapsed/cfg['adaptation_warmup_updates'])
    return cfg['lora_lr']*cosine*ramp, cfg['backend_lr']*cosine


def step(model, optimizer, batch, cfg, epoch, update):
    phase(model,cfg,epoch)
    for group, lr in zip(optimizer.param_groups, rates(cfg,epoch,update)):
        group['lr'] = lr
    audio, targets, metadata = batch
    flags = torch.tensor([r['augmentation']['applied'] for r in metadata], dtype=torch.bool, device=cfg['device'])
    targets = targets.to(cfg['device'])
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.; correct = 0
    for start in range(0, len(audio), cfg['micro_batch_size']):
        end = min(len(audio), start+cfg['micro_batch_size'])
        # Official mel extraction is CPU-only. Do not copy waveform CUDA->CPU.
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg['precision']=='bf16'):
            logits = model(audio[start:end])
        loss = noise_weighted_ce(logits, targets[start:end], flags[start:end],
            joint_priors=cfg['joint_priors'], class_weights=cfg['class_weights'],
            noise_factor=cfg['noise_factor'], logical_batch_size=len(audio))
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite training loss; update cancelled')
        loss.backward(); loss_sum += float(loss.detach())
        correct += int((logits.argmax(1)==targets[start:end]).sum())
    parameters = [p for p in model.parameters() if p.requires_grad]
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
        raise FloatingPointError('Nonfinite or missing training gradients; update cancelled')
    norm = float(torch.nn.utils.clip_grad_norm_(parameters,cfg['gradient_clip_norm'],error_if_nonfinite=True))
    lora_b = [p.grad for n,p in model.named_parameters() if n.startswith(FRONT) and '.b.weight' in n and p.grad is not None]
    lora_grad = sum(float(g.float().square().sum()) for g in lora_b)**.5
    optimizer.step()
    return dict(loss=loss_sum, correct=correct, audio=len(audio), augmented=int(flags.sum()),
        gradient_norm=norm, lora_b_gradient_norm=lora_grad,
        lr=[g['lr'] for g in optimizer.param_groups])
