"""Portable release runner; preserves core updates, not historical job contracts."""
import argparse
import copy
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import subprocess
import traceback

import torch
import yaml

from . import data, model as mainline, protocol, evaluation
from .checkpoint import mutable_state, restore_mutable, atomic_torch_save, rng_state, restore_rng
from .common import atomic_json, now, sha256
from .inputs import load_inputs
from .selection import state0, select, qualification
from .augmentation import MaterialBank

LOG = logging.getLogger(__name__)
STOP = False


def read(path):
    return json.loads(Path(path).read_text())


def load_config(path):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    if 'extends' in config:
        parent = yaml.safe_load((path.parent/config.pop('extends')).read_text())
        parent.update(config)
        config = parent
    if (config['threshold'] != .5 or config['sample_rate'] != 16000 or config['cut_samples'] != 64600
            or config['validation_window'] != 'first_last'
            or config['architecture'] not in ('aasist', 'dual_cepstral')):
        raise ValueError('Fixed scoring/audio/model convention changed')
    if not 0 < config['micro_batch_size'] <= config['logical_batch_size']:
        raise ValueError('Invalid logical/physical batch size')
    if not 0 <= config['warmup_epochs'] < config['minimum_epochs'] <= config['max_epochs']:
        raise ValueError('Invalid training schedule')
    base = dict(config['base'], seed=config['seed'])
    return config, base


def resources(config):
    """Read-only ownership/resource report; never terminate or alter processes."""
    report = {}
    for name, command in {
        'gpu': ['nvidia-smi', '--query-gpu=index,name,utilization.gpu,memory.used,memory.total', '--format=csv'],
        'gpu_processes': ['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'],
        'cpu_ram': ['sh', '-c', 'uptime; free -h'],
    }.items():
        report[name] = subprocess.check_output(command, text=True).strip()
        print(f'{name}:\n{report[name]}', flush=True)
    output = Path(config['output_dir']).resolve()
    ancestor = output
    while not ancestor.exists():
        ancestor = ancestor.parent
    free = shutil.disk_usage(ancestor).free/1024**3
    print(f'Disk free: {free:.2f} GiB; output: {output}', flush=True)
    if report['gpu_processes']:
        raise RuntimeError('GPU processes exist; inspect ownership and choose resources explicitly')
    if free < config['minimum_free_gib']:
        raise OSError('Insufficient free disk for training and atomic checkpoints')
    if not torch.cuda.is_available() or not config['device'].startswith('cuda'):
        raise RuntimeError('Training requires an explicitly selected CUDA device')
    if config['precision'] == 'bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 unavailable')


def contract(config, inputs):
    sources = {str(path.relative_to(Path(__file__).parent)): sha256(path)
               for path in sorted(Path(__file__).parent.rglob('*'))
               if path.is_file() and path.suffix in ('.py', '.json')}
    fixed = [Path(config['native_manifest']), Path(config['real_protocol_dir'])/'protocol.json',
             Path(config['base']['augmentation']['assets_manifest']), Path(config['materials']['manifest'])]
    fixed += [Path(config['split_dir'])/name for name in
              ('manifest.json', 'train_rows.jsonl', 'val_rows.jsonl', 'train_pairs.jsonl', 'val_pairs.jsonl')]
    fixed += [Path(config['pretrained_directory'])/name for name in ('config.json', 'preprocessor_config.json')]
    value = dict(schema='rtc_sdd.core_release.v1', config=config, sources=sources,
                 split=inputs['split_manifest_sha256'], fixed_inputs={str(path): sha256(path) for path in fixed})
    value['identity'] = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    return value


def checkpoint(path, config, model, optimizer, state, identity):
    value = dict(format='rtc_sdd.core_release.v1', contract=identity,
                 base_sha256=config['pretrained_sha256'], model=mutable_state(model),
                 state=copy.deepcopy(state), saved_at=now())
    if optimizer is not None:
        value.update(optimizer=optimizer.state_dict(), rng=rng_state())
    atomic_torch_save(value, path, config['atomic_resume_reserve_gib'])


def restore(path, config, model, optimizer=None, identity=None):
    # Own/trusted local checkpoints only; optimizer/RNG use Python objects.
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if payload['base_sha256'] != config['pretrained_sha256']:
        raise ValueError('Checkpoint uses a different frozen backbone')
    if identity is not None and payload['contract'] != identity:
        raise ValueError('Training configuration, code or data changed')
    restore_mutable(model, payload['model'])
    if optimizer is not None:
        if payload['format'] != 'rtc_sdd.core_release.v1':
            raise ValueError('Historical research resumes need their original frozen runner')
        optimizer.load_state_dict(payload['optimizer'])
        restore_rng(payload['rng'])
    return payload['state']


def publish(output, status, **fields):
    atomic_json(output/'status.json', dict(status=status, pid=os.getpid(), updated_at=now(), **fields))


def train(config, base, inputs, ctx, record, resume):
    output = Path(config['output_dir']).resolve()
    module = mainline
    if config['architecture'] == 'dual_cepstral':
        from . import dual_model as module
    model, optimizer, _ = module.build(config, base)
    identity = record['identity']
    state = restore(output/'resume.pt', config, model, optimizer, identity) if resume else state0()

    def save():
        checkpoint(output/'resume.pt', config, model, optimizer, state, identity)

    while state['phase'] != 'finalize':
        epoch = state['epoch']
        if state['phase'] == 'train':
            for batch in data.loader(config, base, inputs, epoch, state['step']):
                if STOP:
                    save()
                    raise InterruptedError('Saved at an optimizer-update boundary')
                update = state['step']+1
                result = module.step(model, optimizer, batch, config, epoch, update)
                state.update(step=update, global_step=state['global_step']+1)
                if update == 1 or update % config['log_interval'] == 0:
                    LOG.info('epoch=%d/%d step=%d/%d loss=%.6f lr=%s augmented=%d/%d',
                             epoch, config['max_epochs'], update, config['steps_per_epoch'],
                             result['loss'], result['lr'], result['augmented'], result['audio'])
                    publish(output, 'Running', epoch=epoch, step=update,
                            steps_per_epoch=config['steps_per_epoch'], best_epoch=state['best_epoch'],
                            best_noisy=state['best_noisy'], global_step=state['global_step'])
                if update == 1 or update % config['checkpoint_interval'] == 0:
                    save()
            if state['step'] != config['steps_per_epoch']:
                raise ValueError('Incomplete epoch; validation cancelled')
            state['phase'] = 'validate'
            save()
        if STOP:
            raise InterruptedError('Stopped before validation')
        publish(output, 'Validating', epoch=epoch, best_epoch=state['best_epoch'])
        metrics = evaluation.evaluate(model, config, ctx, output/'val'/f'epoch_{epoch:03d}', epoch, stop=lambda: STOP)
        better, _, early = select(state, metrics, config)
        if better:
            checkpoint(output/'best_model.pth', config, model, None, state, identity)
            atomic_json(output/'best_model.json', dict(epoch=epoch, clean=metrics['clean']['macro_f1'],
                        noisy=metrics['noisy']['macro_f1'], proxy=metrics['proxy'],
                        qualification=qualification(metrics, config, config['reference_metrics'])))
        history = read(output/'history.json') if (output/'history.json').exists() else {}
        history[str(epoch)] = dict(epoch=epoch, clean=metrics['clean']['macro_f1'],
                                  noisy=metrics['noisy']['macro_f1'], proxy=metrics['proxy'],
                                  rir5=metrics['rir5']['macro_f1'], chain5=metrics['chain5']['macro_f1'])
        atomic_json(output/'history.json', history)
        LOG.info('Val epoch=%d clean=%.6f noisy=%.6f proxy=%.6f best=%s', epoch,
                 metrics['clean']['macro_f1'], metrics['noisy']['macro_f1'], metrics['proxy'], state['best_epoch'])
        if early or epoch == config['max_epochs']:
            state.update(phase='finalize', stop_reason='early_stopping' if early else 'maximum_epochs')
        else:
            state.update(epoch=epoch+1, step=0, phase='train')
        save()
    if STOP:
        raise InterruptedError('Stopped before normal completion')
    checkpoint(output/'final_model.pth', config, model, None, state, identity)
    atomic_json(output/'training_complete.json', dict(normal_completion=True, **state))
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    restore(output/'best_model.pth', config, model, identity=identity)
    publish(output, 'Evaluating', best_epoch=state['best_epoch'])
    best = evaluation.evaluate(model, config, ctx, output/'best_val', state['best_epoch'],
                               include_real=True, stop=lambda: STOP)
    if best['noisy']['macro_f1'] != state['best_noisy']:
        raise ValueError('Best checkpoint failed validation replay')
    atomic_json(output/'completed.json', dict(status='Completed', best_epoch=state['best_epoch'], metrics=best))
    publish(output, 'Completed', epoch=state['epoch'], best_epoch=state['best_epoch'], best_noisy=state['best_noisy'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check', action='store_true', help='Read-only preflight; do not construct a model or train')
    args = parser.parse_args(argv)
    config, base = load_config(args.config)
    resources(config)
    inputs = load_inputs(config)
    MaterialBank(config['materials'], 'train')
    config['joint_priors'] = data.joint_priors(inputs['rows'], config['expanded_probability']+config['legacy_probability'])
    config['steps_per_epoch'] = (len(inputs['rows'])+config['logical_batch_size']-1)//config['logical_batch_size']
    ctx = protocol.context(config, inputs)
    record = contract(config, inputs)
    if args.check:
        print(json.dumps(dict(status='Passed', contract=record['identity'], training_started=False)))
        return
    output = Path(config['output_dir']).resolve()
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(output/'suite.log')])
    torch.set_num_threads(2)
    def stop(signum, frame):
        global STOP
        STOP = True
        LOG.warning('Signal %d: stop at safe boundary; skip normal-completion evaluation', signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with (output/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output/'completed.json').exists():
            raise FileExistsError('Completed output is immutable; use a new directory')
        if (output/'contract.json').exists() and read(output/'contract.json') != record:
            raise ValueError('Existing output belongs to a different configuration/source/data contract')
        if not args.resume and (output/'resume.pt').exists():
            raise FileExistsError('Existing resume checkpoint; pass --resume')
        if args.resume and not (output/'resume.pt').exists():
            raise FileNotFoundError('No release resume checkpoint in output directory')
        atomic_json(output/'contract.json', record)
        print(f'tail -f {output}/suite.log\ncat {output}/status.json\nwatch -n 2 nvidia-smi', flush=True)
        try:
            train(config, base, inputs, ctx, record, args.resume)
        except BaseException as error:
            publish(output, 'Interrupted' if isinstance(error, (InterruptedError, KeyboardInterrupt)) else 'Failed',
                    error=str(error), traceback=traceback.format_exc(), resume_supported=(output/'resume.pt').exists())
            LOG.exception('Stopped; checkpoints retained')
            raise


if __name__ == '__main__':
    main()
