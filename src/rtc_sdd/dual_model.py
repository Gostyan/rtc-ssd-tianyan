"""Experimental LFCC/LPCC fusion; not the best submitted mainline."""
import math
import torch
from . import model as original
from .cepstral import DualFrontend
from .objective import noise_weighted_ce
FRONT = original.FRONT
phase = original.phase

def build(cfg,base):
    # This constructor loads only the public general backbone, zero LoRA and a
    # newly initialized AASIST. It never loads a project detector checkpoint.
    model,discarded,lora=original.build(cfg,base);del discarded
    model.ssl_model=DualFrontend(model.ssl_model,cfg['fusion_seed'])
    groups=[dict(params=[p for n,p in model.named_parameters() if n.startswith(FRONT) and p.requires_grad],name='lora',lr=0.),
            dict(params=[p for n,p in model.named_parameters() if not n.startswith('ssl_model.')],name='backend',lr=cfg['backend_warmup_lr']),
            dict(params=list(model.ssl_model.fusion.parameters()),name='dual_cepstral',lr=cfg['fusion_lr'])]
    optimizer=torch.optim.AdamW(groups,weight_decay=cfg['weight_decay'])
    return model,optimizer,lora


def rates(cfg,epoch,step):
    front,backend=original.rates(cfg,epoch,step)
    if epoch<=cfg['warmup_epochs']:return front,backend,cfg['fusion_lr']
    elapsed=(epoch-cfg['warmup_epochs']-1)*cfg['steps_per_epoch']+step
    total=(cfg['max_epochs']-cfg['warmup_epochs'])*cfg['steps_per_epoch']
    factor=cfg['lr_floor_ratio']+(1-cfg['lr_floor_ratio'])*.5*(1+math.cos(math.pi*min(elapsed,total)/total))
    return front,backend,cfg['fusion_lr']*factor


def step(model,optimizer,batch,cfg,epoch,update):
    phase(model,cfg,epoch)
    for group,lr in zip(optimizer.param_groups,rates(cfg,epoch,update)):group['lr']=lr
    audio,targets,metadata=batch;targets=targets.to(cfg['device'])
    flags=torch.tensor([r['augmentation']['applied'] for r in metadata],dtype=torch.bool,device=cfg['device'])
    optimizer.zero_grad(set_to_none=True);loss_sum=0.;correct=0
    for start in range(0,len(audio),cfg['micro_batch_size']):
        end=min(len(audio),start+cfg['micro_batch_size'])
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg['precision']=='bf16'):
            logits=model(audio[start:end])
        loss=noise_weighted_ce(logits,targets[start:end],flags[start:end],joint_priors=cfg['joint_priors'],
            class_weights=cfg['class_weights'],noise_factor=cfg['noise_factor'],logical_batch_size=len(audio))
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite dual-cepstral loss')
        loss.backward();loss_sum+=float(loss.detach());correct+=int((logits.argmax(1)==targets[start:end]).sum())
    parameters=[p for p in model.parameters() if p.requires_grad]
    gradients=[p.grad for p in parameters if p.grad is not None]
    if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):raise FloatingPointError('Invalid gradients')
    norm=float(torch.nn.utils.clip_grad_norm_(parameters,cfg['gradient_clip_norm'],error_if_nonfinite=True))
    lora_grad=sum(float(p.grad.float().square().sum()) for n,p in model.named_parameters()
                  if n.startswith(FRONT) and '.b.weight' in n and p.grad is not None)**.5
    gate_gradients={name:float(branch.gate.grad.detach()) for name,branch in
                    [('lfcc',model.ssl_model.fusion.lfcc),('lpcc',model.ssl_model.fusion.lpcc)]}
    optimizer.step()
    return dict(loss=loss_sum,correct=correct,audio=len(audio),augmented=int(flags.sum()),gradient_norm=norm,
                lora_b_gradient_norm=lora_grad,gate_gradients=gate_gradients,lr=[g['lr'] for g in optimizer.param_groups])
