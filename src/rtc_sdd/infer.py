"""Explicit protocol inference; never invoked automatically by training."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from . import model as mainline
from .inference import score_waveform
from .runtime import load_config, restore
from .windows import STRATEGIES


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--protocol', required=True, help='One audio key per line; no labels')
    parser.add_argument('--audio-root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--strategy', choices=STRATEGIES, default='first_last')
    parser.add_argument('--device', default=None)
    args = parser.parse_args(argv)
    config, base = load_config(args.config)
    if args.device is not None:
        config['device'] = args.device
    root, target = Path(args.audio_root).resolve(), Path(args.output)
    if target.exists():
        raise FileExistsError('Scores already exist; choose another output')
    keys = []
    for line in Path(args.protocol).read_text().splitlines():
        fields = line.split()
        if len(fields) != 1:
            raise ValueError('An explicit unlabeled one-column inference protocol is required')
        key = fields[0]
        path = root/key
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('Protocol audio escapes the specified root')
        keys.append(key)
    if not keys or len(keys) != len(set(keys)):
        raise ValueError('Empty or duplicate inference keys')
    module = mainline
    if config['architecture'] == 'dual_cepstral':
        from . import dual_model as module
    torch.set_num_threads(2)
    model, optimizer, _ = module.build(config, base)
    del optimizer
    restore(args.checkpoint, config, model)
    model.eval()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix+'.tmp')
    with temporary.open('x') as stream:
        for key in keys:
            audio, rate = sf.read(root/key, dtype='float32')
            if rate != 16000 or audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
                raise ValueError('Inference expects finite nonempty mono 16 kHz audio')
            value = score_waveform(model, audio, args.strategy, config['eval_micro_batch_size'])
            stream.write(f'{key} {value:.10f}\n')
    temporary.replace(target)
    print(f'Saved {len(keys)} P(spoof) scores to {target.resolve()}; threshold=0.5')


if __name__ == '__main__':
    main()
