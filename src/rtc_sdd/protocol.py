"""Replay frozen validation waveforms before cropping; never inspect hidden splits."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from .common import atomic_json, sha256
from .io import read_source, seed_for, safe_key
from .augmentation import MaterialBank, non_silent_noise_crop
from .signal import apm, bounded, load_noise, load_rir, mix_noise, opus_roundtrip, reverb

def pink_noise(length, rng):
    fft_length = 1 << (length - 1).bit_length()
    spectrum = np.fft.rfft(rng.standard_normal(fft_length))
    bins = np.arange(len(spectrum), dtype=np.float64)
    spectrum[0] = 0
    spectrum[1:] /= np.sqrt(bins[1:])
    return np.fft.irfft(spectrum, n=fft_length)[:length]


def seed_v2(uid, factor):
    return int.from_bytes(hashlib.sha256(f'rtc-stress-dev-v2|20261017|{uid}|{factor}'.encode()).digest()[:16], 'big')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def conditions(rooms):
    result = []
    for family in ('noise', 'rir_noise', 'noise_ns_agc', 'rir_noise_ns_agc_opus'):
        for snr in (15, 5):
            for room in rooms if family.startswith('rir_') else [None]:
                result.append(dict(name=f'{family}_{snr}db'+(f'_{room}' if room else ''),
                    family=family, snr_db=snr, room_id=room, weight=.5 if room else 1.))
    return result


def verify_isolation(manifest):
    for name, field in [('noise', 'dedup_group'), ('rir', 'room_id')]:
        train = [r for r in manifest[name] if r['split']=='train']
        held = [r for r in manifest[name] if r['split']=='dev']
        for key in (field, 'canonical_sha256', 'sha256'):
            if {r[key] for r in train} & {r[key] for r in held}:
                raise ValueError(f'Train/held-out {name} overlap: {key}')
    if any(r['speech_screen']['veto'] or not r['technical']['passed'] for r in manifest['noise']):
        raise ValueError('Unreleased noise in the material manifest')
    if any(not r['measured'] or not r['metrics']['passed'] for r in manifest['rir']):
        raise ValueError('Unreleased measured RIR')


def freeze_protocol(cfg, inputs):
    bank = MaterialBank(cfg['materials'], 'dev')
    verify_isolation(bank.manifest)
    noises = sorted(bank.new_noise, key=lambda r: r['filename'])
    rirs = sorted(bank.measured_rir, key=lambda r: (r['room_id'], r['filename']))
    rooms = sorted({r['room_id'] for r in rirs})
    if (len(noises), len(rirs), len(rooms), len(inputs['val_pairs'])) != (67, 28, 2, 1493):
        raise ValueError('Held-out protocol material/source counts changed')
    cats = defaultdict(list)
    for i, row in enumerate(noises):
        cats[row['category']].append(i)
    categories = sorted(cats)
    per_room = {room:[i for i,r in enumerate(rirs) if r['room_id']==room] for room in rooms}
    # Neither label nor SNR enters ordering/crop seeds. Every category, original
    # recording, room and microphone channel is covered by the frozen assignment.
    pairs = sorted(inputs['val_pairs'], key=lambda r: digest([cfg['seed'],r['offline_id']]))
    rows = []
    for rank, pair in enumerate(pairs):
        off = pair['offline_id']
        if pair['new_role']!='val' or off not in inputs['val_keys'] or off in inputs['train_keys']:
            raise ValueError('A stress speech source is outside frozen Val')
        category = categories[rank % len(categories)]
        pool = cats[category]
        rows.append(dict(key=off, label=pair['label'], new_role='val',
            noise_index=pool[(rank//len(categories)) % len(pool)],
            rir_indices={room:pool[rank % len(pool)] for room,pool in per_room.items()},
            crop_seed=seed_for('real-material-v1-noise-crop',cfg['seed'],0,off)))
    if {r['noise_index'] for r in rows} != set(range(67)):
        raise ValueError('Real noise assignment has incomplete coverage')
    for room,pool in per_room.items():
        if {r['rir_indices'][room] for r in rows} != set(pool):
            raise ValueError('Measured RIR assignment has incomplete coverage')
    asset = lambda r:{k:r[k] for k in ('path','sha256','filename')} | {
        k:r[k] for k in ('category','dedup_group','room_id','member','channel','canonical_sha256') if k in r}
    protocol = dict(schema='rtc_sdd.real_material_val.v1', data_root=cfg['data_root'],
        split_manifest_sha256=inputs['split_manifest_sha256'],
        material_manifest_sha256=cfg['materials']['manifest_sha256'],
        seed=cfg['seed'], threshold=.5, positive_score_class='spoof', label_order=['spoof','bonafide'],
        source_count=1493, rendered_count=17916, rows=rows,
        noises=[asset(r) for r in noises], rirs=[asset(r) for r in rirs], conditions=conditions(rooms),
        signal_chain='full Val offline -> optional RIR -> noise at requested SNR -> optional gain0.5/NS2/AGC3 -> bounded -> optional Opus16k -> fixed prefix/repeat 64600',
        rawboost=False, weak_mix=False, apm_without_ns_agc=False,
        aggregation='pool weighted confusion matrices; each family/SNR equal, RIR rooms half each',
        selection_use=False, audio_cache=False,
        limitations='Two held-out measured rooms; correlated views; automated voice screening, no human listening claim')
    protocol['identity']=digest(protocol)
    folder=Path(cfg['real_protocol_dir']);folder.mkdir(parents=True,exist_ok=True)
    path=folder/'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Frozen real-material protocol changed')
    atomic_json(path,protocol)
    return protocol


def verify_protocol(protocol, inputs):
    record=dict(protocol);identity=record.pop('identity')
    if digest(record)!=identity or protocol['split_manifest_sha256']!=inputs['split_manifest_sha256']:
        raise ValueError('Real-material protocol identity mismatch')
    for row in protocol['rows']:
        if row['new_role']!='val' or row['key'] not in inputs['val_keys'] or row['key'] in inputs['train_keys']:
            raise ValueError('Real-material speech scope violation')
    for row in protocol['noises']+protocol['rirs']:
        if sha256(row['path'])!=row['sha256']:
            raise ValueError('Held-out material content changed')


def read_val(ctx, key):
    safe_key(key, ('dev',))
    if key not in ctx['val_keys'] or not key.startswith('dev/'):
        raise ValueError('Only frozen held-out Val audio may be opened')
    return read_source(ctx['root'],key,('dev',),cut=None)


def legacy_full(ctx, row, condition):
    # Exact order and RNG from rtc_sdd.experiment_eval.StressDataset, before pad_window.
    x = read_val(ctx,'dev/'+row['offline_id']); uid = row['utterance_id']
    family = condition['family']
    if 'rir' in family:
        rirs = ctx['manifest']['v2_rirs']
        x = reverb(x,load_rir(rirs[seed_v2(uid,'room') % len(rirs)]['path']))
    rng = np.random.default_rng(seed_v2(uid,'noise'))
    noise = pink_noise(len(x),rng) if seed_v2(uid,'type') % 2 else rng.standard_normal(len(x))
    x,_ = mix_noise(x,noise,condition['snr'])
    x = apm(x,ns=2 if 'apm' in family else 0,agc=3 if 'apm' in family else 0)
    if 'opus' in family: x = opus_roundtrip(x,condition['bitrate'])
    return x


def real_full(ctx, row, condition):
    # Exact order/RNG from the frozen real_validation.render, before pad_window.
    protocol = ctx['real']; x = read_val(ctx,row['key']); length = len(x)
    room = condition['room_id']
    if room:
        x = reverb(x,load_rir(protocol['rirs'][row['rir_indices'][room]]['path']))
    rng = np.random.default_rng(row['crop_seed'])
    noise,_ = non_silent_noise_crop(load_noise(protocol['noises'][row['noise_index']]['path']),length,rng)
    x,achieved = mix_noise(x,noise,condition['snr_db'])
    if abs(achieved-condition['snr_db']) > 1e-6: raise ValueError('Incorrect requested SNR')
    if 'ns_agc' in condition['family']: x = apm(x*.5,ns=2,agc=3,force=True)
    x = bounded(x)
    if 'opus' in condition['family']: x = opus_roundtrip(x,16000)
    if len(x) != length: raise ValueError('Full-waveform length changed')
    return x


def jobs(ctx):
    return [dict(group='clean',name='clean',condition=None,weight=1.)] + [
        dict(group='legacy',name=c['name'],condition=c,weight=1.) for c in ctx['val']['conditions']
    ] + [dict(group='real',name='real_'+c['name'],condition=c,weight=c['weight']) for c in ctx['real']['conditions']]


def context(config, inputs):
    """Use original native-material metadata and a frozen real-material assignment.

    Both files are private runtime inputs, intentionally excluded from Git.
    Their hashes, source keys and held-out assets are validated before reads.
    """
    manifest_path = Path(config['native_manifest'])
    if sha256(manifest_path) != config['native_manifest_sha256']:
        raise ValueError('Native validation manifest changed')
    manifest = json.loads(manifest_path.read_text())
    for item in manifest['v2_rirs']:
        if item['split'] != 'dev' or sha256(item['path']) != item['sha256']:
            raise ValueError('Held-out synthetic RIR changed')
    bank = MaterialBank(config['materials'], 'dev')
    verify_isolation(bank.manifest)
    real = json.loads((Path(config['real_protocol_dir'])/'protocol.json').read_text())
    verify_protocol(real, inputs)
    if real['identity'] != config['real_protocol_identity']:
        raise ValueError('Real-material assignment changed')
    by_key = {row['key']: row for row in inputs['val_rows']}
    online = [row for row in inputs['val_rows'] if row['uid'].startswith('online/')]
    wanted = {pair['offline_id'] for pair in inputs['val_pairs']}
    indices = [i for i, row in enumerate(manifest['v2_rows']) if 'dev/'+row['offline_id'] in wanted]
    if (len(indices) != len(wanted) or len(online) != len(wanted)
            or len({manifest['v2_rows'][i]['offline_id'] for i in indices}) != len(wanted)):
        raise ValueError('Native Val speech coverage changed')
    for i in indices:
        row = manifest['v2_rows'][i]
        label = int(row['label'] == 'bonafide') if isinstance(row['label'], str) else row['label']
        if label != by_key['dev/'+row['offline_id']]['label']:
            raise ValueError('Native Val label mismatch')
    native_conditions = [dict(protocol='v2', family=family, snr=snr,
                              bitrate=24000 if snr == 15 else 16000,
                              name=f'v2_{family}_{snr}')
                         for family in ('noise', 'rir_noise', 'noise_apm', 'rir_noise_apm_opus')
                         for snr in (15, 5)]
    return dict(root=config['data_root'], val_keys=inputs['val_keys'],
                val_by_key=by_key, manifest=manifest, real=real, indices=indices,
                val=dict(online_rows=online, conditions=native_conditions))
