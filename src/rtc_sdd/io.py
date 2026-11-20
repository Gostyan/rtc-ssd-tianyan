"""Train/Dev allowlisted reads, exact role scoping and replayable RawBoost."""
import hashlib
import random
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import soundfile as sf
import torch

def safe_key(key,allowed):
    p=Path(key)
    if len(p.parts)!=4 or p.parts[0] not in allowed or p.parts[0] not in ['train','dev'] or p.parts[1] not in ['offline','online'] or p.parts[2] not in ['en','zh']:
        raise ValueError('Source outside explicitly authorized fitting splits')
    prefix={'train':'Train_','dev':'Dev_'}[p.parts[0]]
    if not p.name.startswith(prefix) or p.suffix!='.wav':raise ValueError('Source ID and split disagree')
    return p.parts[0],'/'.join(p.parts[1:])


def read_source(root,key,allowed=('train','dev'),cut=64600):
    split,uid=safe_key(key,allowed);base=(Path(root)/'wav'/split).resolve();path=base/uid
    if path.is_symlink() or not path.resolve().is_relative_to(base):raise ValueError('Source escapes authorized split')
    x,sr=sf.read(path,dtype='float32')
    if sr!=16000 or x.ndim!=1 or not len(x) or not np.isfinite(x).all():raise ValueError('Invalid authorized source audio')
    return x if cut is None else x[:cut]


def seed_for(namespace,seed,epoch,key):return int.from_bytes(hashlib.sha256(f'{namespace}|{seed}|{epoch}|{key}'.encode()).digest()[:4],'big')


def rawboost_audio(x,base,epoch,key,namespace):
    sys.path.insert(0,str(Path(base['baseline_dir'])/'xlsr_aasist'))
    from utils.data_utils import process_rawboost_feature
    old_np,old_py=np.random.get_state(),random.getstate()
    try:
        seed=seed_for(namespace,base['seed'],epoch,key);np.random.seed(seed);random.seed(seed)
        x=process_rawboost_feature(x,16000,SimpleNamespace(**base['rawboost']),base['rawboost']['algo'])
    finally:np.random.set_state(old_np);random.setstate(old_py)
    return np.asarray(x,dtype=np.float32)


def ce_batches(count,batch,seed,epoch,completed=0):
    ids=torch.randperm(count,generator=torch.Generator().manual_seed(seed+epoch)).tolist()
    return [ids[i:i+batch] for i in range(completed*batch,len(ids),batch)]


def read_training_source(root, key, train_keys, cut=None):
    if key not in train_keys:
        raise ValueError(f"Source is outside frozen new Train: {key}")
    return read_source(root, key, ("train", "dev"), cut=cut)
