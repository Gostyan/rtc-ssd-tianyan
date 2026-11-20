"""Fixed Val waveforms and first/last scores; confusion-matrix pooling."""
import hashlib
import json
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset, DataLoader

from . import protocol
from .checkpoint import rng_state, restore_rng
from .common import atomic_json, now, sha256
from .inference import score_waveform
from .metrics import binary_metrics
from .windows import pooled


class ValidationDataset(Dataset):
    def __init__(self, ctx, job):
        self.ctx, self.job = ctx, job
        self.rows = (ctx['val']['online_rows'] if job['group'] == 'clean' else
                     [ctx['manifest']['v2_rows'][i] for i in ctx['indices']]
                     if job['group'] == 'legacy' else ctx['real']['rows'])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row, group = self.rows[index], self.job['group']
        if group == 'clean':
            key = row['source_key']
            audio = protocol.read_val(self.ctx, key)
        elif group == 'legacy':
            key = 'dev/'+row['offline_id']
            audio = protocol.legacy_full(self.ctx, row, self.job['condition'])
        else:
            key = row['key']
            audio = protocol.real_full(self.ctx, row, self.job['condition'])
        return audio, dict(key=key, label=self.ctx['val_by_key'][key]['label'],
                          waveform_sha256=hashlib.sha256(np.asarray(audio, dtype=np.float32).tobytes()).hexdigest())


def single(rows):
    return rows[0]


def evaluate(model, config, ctx, output, epoch, *, include_real=False, stop=lambda: False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    random = rng_state()
    results = []
    try:
        for job in protocol.jobs(ctx):
            if job['group'] == 'real' and not include_real:
                continue
            labels, scores = [], []
            folder = output/job['name']
            folder.mkdir(exist_ok=True)
            target = folder/'scores.jsonl'
            temporary = target.with_suffix('.jsonl.tmp')
            dataset = ValidationDataset(ctx, job)
            loader = DataLoader(dataset, batch_size=1, collate_fn=single,
                                num_workers=config['eval_workers'],
                                multiprocessing_context='spawn' if config['eval_workers'] else None,
                                generator=__import__('torch').Generator().manual_seed(config['seed']))
            with temporary.open('w') as stream:
                for audio, metadata in loader:
                    if stop():
                        raise InterruptedError('Validation stopped; no completion recorded')
                    value = score_waveform(model, audio, config['validation_window'], config['eval_micro_batch_size'])
                    labels.append(metadata['label'])
                    scores.append(value)
                    stream.write(json.dumps(dict(metadata, score=value))+'\n')
            temporary.replace(target)
            item = dict(job=job, **binary_metrics(labels, scores, .5), scores_sha256=sha256(target))
            atomic_json(folder/'metrics.json', item)
            results.append(item)
        clean = next(row for row in results if row['job']['group'] == 'clean')
        legacy = [row for row in results if row['job']['group'] == 'legacy']
        if len(legacy) != 8:
            raise ValueError('All eight native validation conditions are required')
        noisy = pooled(legacy)
        result = dict(status='Completed', at=now(), epoch=epoch, clean=clean, noisy=noisy,
                      proxy=.3*clean['macro_f1']+.7*noisy['macro_f1'], conditions=results,
                      threshold=.5, window=config['validation_window'], precision='fp32',
                      rir5=next(row for row in legacy if row['job']['name'] == 'v2_rir_noise_5'),
                      chain5=next(row for row in legacy if row['job']['name'] == 'v2_rir_noise_apm_opus_5'))
        real = [row for row in results if row['job']['group'] == 'real']
        if include_real:
            if len(real) != len(ctx['real']['conditions']):
                raise ValueError('Incomplete real-material validation')
            result['real_noisy'] = pooled(real, [row['job']['weight'] for row in real])
            for key, family in [('real_rir5', 'rir_noise'), ('real_chain5', 'rir_noise_ns_agc_opus')]:
                selected = [row for row in real if row['job']['condition']['family'] == family
                            and row['job']['condition']['snr_db'] == 5]
                result[key] = pooled(selected, [row['job']['weight'] for row in selected])
        atomic_json(output/'metrics.json', result)
        return result
    finally:
        restore_rng(random)
