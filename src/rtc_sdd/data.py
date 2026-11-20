"""Full-wave augmentation followed by one covering view/source/epoch."""
from collections import Counter
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader
from .common import atomic_json, now, sha256
from .io import rawboost_audio, seed_for, read_training_source, ce_batches
from .augmentation import MaterialExpandedG3, FullG3Augmenter, CoverageG3
from .sampling import crop_augmented_waveform, CUT

def joint_priors(rows, probability):
    counts = np.zeros((2,2),dtype=np.float64)
    for row in rows:
        p = probability if row['uid'].startswith('offline/') else 0.
        counts[row['label']] += [1-p,p]
    return (counts/len(rows)).tolist()


class CoveringDataset(Dataset):
    def __init__(self,cfg,base,inputs,epoch):
        self.cfg,self.base,self.inputs,self.epoch=cfg,base,inputs,epoch
        expanded=MaterialExpandedG3(cfg['data_root'],inputs['rows'],base['augmentation'],inputs['train_keys'],cfg['materials'])
        legacy=FullG3Augmenter(cfg['data_root'],inputs['rows'],base['augmentation'],inputs['train_keys'])
        self.augmenter=CoverageG3(expanded,legacy,cfg['legacy_probability'])

    def __len__(self): return len(self.inputs['rows'])

    def __getitem__(self,index):
        row=self.inputs['rows'][index]
        if row['new_role']!='train' or row['key'] not in self.inputs['train_keys']:
            raise ValueError('Non-Train source entered the training stream')
        audio=read_training_source(self.cfg['data_root'],row['key'],self.inputs['train_keys'],cut=None)
        original=len(audio)
        audio=rawboost_audio(audio,self.base,self.epoch,row['key'],'g3-full-ce-rawboost-v1')
        self.augmenter.current=row
        rng=np.random.default_rng(seed_for('g3-full-wave-v1',self.cfg['seed'],self.epoch,row['key']))
        audio,aug=self.augmenter.transform(audio,row['uid'],rng)
        if len(audio)!=original or type(aug.get('applied')) is not bool:
            raise ValueError('Augmentation length or actual-route flag changed')
        audio,window=crop_augmented_waveform(audio,seed=self.cfg['seed'],key=row['key'],epoch=self.epoch)
        return torch.from_numpy(audio),row['label'],dict(key=row['key'],language=row['language'],
            view=row['uid'].split('/')[0],new_role='train',augmentation=aug,window=window)


def collate(rows):
    return torch.stack([r[0] for r in rows]),torch.tensor([r[1] for r in rows],dtype=torch.long),[r[2] for r in rows]


def loader(cfg,base,inputs,epoch,completed=0,workers=None):
    workers=cfg['train_workers'] if workers is None else workers
    return DataLoader(CoveringDataset(cfg,base,inputs,epoch),
        batch_sampler=ce_batches(len(inputs['rows']),cfg['logical_batch_size'],cfg['seed'],epoch,completed),
        collate_fn=collate,num_workers=workers,pin_memory=True,
        multiprocessing_context='spawn' if workers else None,
        generator=torch.Generator().manual_seed(cfg['seed']+epoch+13))


def length_audit(cfg,inputs,output):
    output=Path(output)
    if output.exists():
        import json
        result=json.loads(output.read_text())
        if result['split_manifest_sha256']!=inputs['split_manifest_sha256'] or result['records']!=len(inputs['rows']):
            raise ValueError('Length audit refers to a different Train partition')
        return result
    counts=Counter();frames=[]
    for row in inputs['rows']:
        if row['new_role']!='train' or row['key'] not in inputs['train_keys']:
            raise ValueError('Length audit attempted a non-Train file')
        path=Path(cfg['data_root'])/'wav'/row['key']
        if path.is_symlink():raise ValueError('Source symlink rejected')
        info=sf.info(path)
        if info.samplerate!=16000 or info.channels!=1 or info.frames<1:
            raise ValueError('Unexpected Train header format')
        frames.append(info.frames);counts[str((info.frames+CUT-1)//CUT)]+=1
    result=dict(status='Passed',at=now(),records=len(frames),split_manifest_sha256=inputs['split_manifest_sha256'],
        fitting_role='train',metadata_only=True,original_audio_modified=False,
        samples_min=min(frames),samples_max=max(frames),maximum_covering_cycle=max(map(int,counts)),
        covering_cycle_histogram=dict(counts),fixed_prefix_time_coverage=sum(min(n,CUT) for n in frames)/sum(frames))
    atomic_json(output,result);return result
