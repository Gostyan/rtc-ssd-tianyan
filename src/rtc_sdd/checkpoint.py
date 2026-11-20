"""Mutable-only checkpoints bound to frozen backbone/configuration identity."""
import copy
import hashlib
import random
import shutil
from pathlib import Path
import numpy as np
import torch
from .common import now
FRONT = "ssl_model.model."

def mutable_keys(model):
    buffers = dict(model.named_buffers())
    return sorted(k for k in model.state_dict() if not k.startswith(FRONT)
                  or '.a.weight' in k or '.b.weight' in k or k in buffers)


def mutable_state(model):
    state = model.state_dict()
    return {k: state[k].detach().cpu().clone() for k in mutable_keys(model)}


def tensor_identity(state):
    result = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        result.update(name.encode()); result.update(str((tuple(value.shape), str(value.dtype))).encode())
        result.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def frozen_identity(model):
    mutable = set(mutable_keys(model))
    return tensor_identity({k:v for k,v in model.state_dict().items() if k not in mutable})


def restore_mutable(model, state):
    expected = set(mutable_keys(model))
    if set(state) != expected:
        raise ValueError('Mutable checkpoint key set changed')
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys or set(result.missing_keys) != set(model.state_dict())-expected:
        raise ValueError('Unexpected frozen/mutable checkpoint mismatch')


def atomic_torch_save(value, path, required_free_gib=5):
    path = Path(path)
    size_needed = required_free_gib * 1024**3
    if shutil.disk_usage(path.parent).free < size_needed:
        raise OSError(f"Insufficient disk space for atomic checkpoint (need {required_free_gib} GiB free)")
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])
