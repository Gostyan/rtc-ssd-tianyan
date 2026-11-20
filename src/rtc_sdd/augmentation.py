"""Original coverage-preserving RTC augmentation, with isolated material pools."""
from collections import defaultdict
import json
import logging
from pathlib import Path
import numpy as np
from .signal import (apm, bounded, load_noise, load_rir, match_length, mix_noise,
                     opus_roundtrip, reverb, weak_mix, rms)
from .common import sha256
from .io import safe_key, read_source, read_training_source
LOG = logging.getLogger(__name__)

def non_silent_noise_crop(noise, length, rng):
    """Keep the original draw unless silent; center an invalid crop on peak activity."""
    candidate = match_length(noise, length, rng)
    if rms(candidate - np.mean(candidate)) >= 1e-10:
        return candidate, False
    source = np.asarray(noise)
    centered = source - np.mean(source)
    if rms(centered) < 1e-10:
        raise ValueError('Entire external noise asset is silent/constant; inspect its provenance')
    if len(source) < length:
        source = np.tile(source, (length + len(source) - 1) // len(source))
    anchor = int(np.argmax(np.abs(source - np.mean(source))))
    start = int(np.clip(anchor - length // 2, 0, len(source) - length))
    candidate = source[start:start + length]
    if rms(candidate - np.mean(candidate)) < 1e-10:
        raise ValueError('Cannot construct a non-silent noise crop')
    return candidate, True


def factor_rngs(seed):
    return {name: np.random.default_rng(np.random.SeedSequence([seed, index]))
            for index, name in enumerate(['mix', 'rir', 'noise', 'apm', 'codec'], 1)}


class ComboTrainDataset:
    def transform(self, audio, uid, rng, force=False):
        if not uid.startswith('offline/'):
            return audio, {'applied': False}
        if not force and rng.random() >= self.config['probability_offline']:
            return audio, {'applied': False}
        streams = factor_rngs(int(rng.integers(0, 2**32)))
        arm = self.config['arm']
        meta = dict(applied=True, arm=arm, mix_kind=None, rir=None, opus_bitrate=None)
        # Mix semantic peers before applying the same simulated channel to the mixture.
        mix = streams['mix']
        if arm == 'G3_MIX' and mix.random() < self.config['mix_probability']:
            spectral = bool(mix.integers(2))
            reference, other = self.reference(uid, mix)
            reference = match_length(reference, len(audio), mix)
            weight = float(mix.uniform(*self.config['mix_weight']))
            audio = weak_mix(audio, reference, weight, spectral=spectral)
            meta.update(mix_kind='stft' if spectral else 'waveform', reference=other, secondary_weight=weight)
        room = streams['rir']
        if room.random() < self.config['rir_probability']:
            row = self.rirs[int(room.integers(len(self.rirs)))]
            audio = reverb(audio, load_rir(row['path']))
            meta.update(rir=row['path'], requested_t60=row['requested_t60'])
        noise_rng = streams['noise']
        row = self.noises[int(noise_rng.integers(len(self.noises)))]
        noise, relocated = non_silent_noise_crop(load_noise(row['path']), len(audio), noise_rng)
        if relocated:
            LOG.warning('Relocated silent noise crop uid=%s noise=%s length=%d', uid, row['filename'], len(audio))
        snr = float(noise_rng.uniform(*self.config['snr_db']))
        audio, achieved = mix_noise(audio, noise, snr)
        meta.update(noise=row['filename'], input_snr_db=achieved, noise_crop_relocated=relocated)
        mode = 0 if arm == 'G1_RTC' else int(streams['apm'].integers(4))
        # All groups share the wrapper's fixed high-pass path, including mode 0.
        ns, agc = [(0,0), (2,0), (0,3), (2,3)][mode]
        audio = apm(audio * self.config['apm_input_gain'], ns=ns, agc=agc, force=True)
        meta['apm_saturation_samples'] = int(np.sum(np.abs(audio) >= 32766/32767))
        audio = bounded(audio)
        meta.update(apm_mode=['bypass', 'ns', 'agc', 'ns_agc'][mode])
        codec = streams['codec']
        if codec.random() < self.config['codec_probability']:
            bitrate = int(codec.choice(self.config['opus_bitrates']))
            audio = opus_roundtrip(audio, bitrate)
            meta['opus_bitrate'] = bitrate
        if not np.isfinite(audio).all():
            raise ValueError('Non-finite grouped augmentation output')
        return audio, meta

class OriginalChain(ComboTrainDataset):
    """Reuse the exact G3 transform, with an explicitly scoped reference pool."""
    def __init__(self,root,rows,config,allowed):
        self.root,self.config,self.allowed=Path(root),config,tuple(allowed)
        assets=json.loads(Path(config['assets_manifest']).read_text());assert sha256(config['assets_manifest'])==config['assets_manifest_sha256']
        self.noises=[r for r in assets['noise'] if r['split']=='train'];self.rirs=[r for r in assets['rir'] if r['split']=='train']
        self.references={}
        for r in rows:
            safe_key(r['key'],self.allowed)
            if r['uid'].startswith('offline/'):self.references.setdefault((r['label'],r['language']),[]).append(r['key'])
        assert config['arm']=='G3_MIX' and config['composition']=='rtc_combo_v1'

    def reference(self,uid,rng):
        row=self.current;pool=self.references[row['label'],row['language']];other=row['key']
        while other==row['key']:other=pool[int(rng.integers(len(pool)))]
        return read_source(self.root,other,self.allowed,cut=None),other


class FullG3Augmenter(OriginalChain):
    def __init__(self, root, rows, config, train_keys):
        self.train_keys = frozenset(train_keys)
        if any(row.get("new_role") != "train" or row["key"] not in self.train_keys for row in rows):
            raise ValueError("G3 reference pool contains a non-Train source")
        super().__init__(root, rows, config, ("train", "dev"))

    def reference(self, uid, rng):
        row = self.current
        pool = self.references[row["label"], row["language"]]
        if len(pool) < 2:
            raise ValueError("G3 semantic reference stratum has fewer than two sources")
        other = row["key"]
        while other == row["key"]:
            other = pool[int(rng.integers(len(pool)))]
        return read_training_source(self.root, other, self.train_keys), other


class MaterialBank:
    """Role-scoped hierarchical sampler with fixed 50/50 legacy/new selection."""
    def __init__(self, config, role='train', verify_files=True):
        if role not in ('train', 'dev'):
            raise ValueError('Material role must be train or held-out dev')
        self.role = role
        self.config = config
        for k in ('new_noise_probability', 'measured_rir_probability'):
            if config[k] != .5:
                raise ValueError('Stage A keeps the agreed 50/50 material balance')
        path = Path(config['manifest'])
        if sha256(path) != config['manifest_sha256']:
            raise ValueError('New material manifest changed')
        self.manifest = json.loads(path.read_text())
        if self.manifest['status'] != 'Prepared_AutomatedQA':
            raise ValueError('Material bank has not passed automated release QA')
        legacy = self.manifest['legacy_manifest']
        if sha256(legacy['path']) != legacy['sha256']:
            raise ValueError('Legacy material manifest changed')
        original = json.loads(Path(legacy['path']).read_text())
        self.legacy_noise = [r for r in original['noise'] if r['split']==role]
        self.legacy_rir = [r for r in original['rir'] if r['split']==role]
        self.new_noise = [r for r in self.manifest['noise'] if r['split']==role]
        self.measured_rir = [r for r in self.manifest['rir'] if r['split']==role]
        if not all((self.legacy_noise,self.legacy_rir,self.new_noise,self.measured_rir)):
            raise ValueError('Empty material pool; cannot silently change sampling probabilities')
        self.noise_tree = {}
        for r in self.new_noise:
            self.noise_tree.setdefault(r['group'], {}).setdefault(r['category'], {}).setdefault(
                r['dedup_group'], []).append(r)
        self.rir_tree = {}
        for r in self.measured_rir:
            self.rir_tree.setdefault(r['room_id'], {}).setdefault(r['member'], []).append(r)
        # Defense in depth against source/room leakage, regardless of manifest flags.
        for name, group_key in [('noise','dedup_group'),('rir','room_id')]:
            roles = defaultdict(set)
            for r in self.manifest[name]:
                roles[r[group_key]].add(r['split'])
            if any(len(v)!=1 for v in roles.values()):
                raise ValueError('A material group crosses Train/held-out roles')
        if verify_files:
            for r in self.legacy_noise+self.legacy_rir+self.new_noise+self.measured_rir:
                if sha256(r['path']) != r['sha256']:
                    raise ValueError(f'Material content changed: {r["path"]}')

    @staticmethod
    def choose(pool, rng):
        return pool[int(rng.integers(len(pool)))]

    def noise(self, rng):
        if rng.random() >= self.config['new_noise_probability']:
            return self.choose(self.legacy_noise, rng), 'legacy'
        group = self.choose(sorted(self.noise_tree), rng)
        category = self.choose(sorted(self.noise_tree[group]), rng)
        recording = self.choose(sorted(self.noise_tree[group][category]), rng)
        return self.choose(self.noise_tree[group][category][recording], rng), 'expanded'

    def rir(self, rng):
        if rng.random() >= self.config['measured_rir_probability']:
            return self.choose(self.legacy_rir, rng), 'synthetic'
        room = self.choose(sorted(self.rir_tree), rng)
        pose = self.choose(sorted(self.rir_tree[room]), rng)
        return self.choose(self.rir_tree[room][pose], rng), 'measured'


class MaterialExpandedG3(FullG3Augmenter):
    """Expanded-material route, with fixed probabilities and train-only references."""
    def __init__(self, root, rows, config, train_keys, material_config):
        super().__init__(root, rows, config, train_keys)
        self.bank = MaterialBank(material_config, role='train')
        expected = dict(probability_offline=.35, rir_probability=.5,
                        codec_probability=.5, mix_probability=.5,
                        snr_db=[5,25], mix_weight=[.05,.2], apm_input_gain=.5,
                        opus_bitrates=[16000,24000,32000,48000])
        for name,value in expected.items():
            if config[name] != value:
                raise ValueError(f'Stage A augmentation invariant changed: {name}')

    def transform(self, audio, uid, rng, force=False):
        if not uid.startswith('offline/'):
            return audio, {'applied':False}
        if not force and rng.random() >= self.config['probability_offline']:
            return audio, {'applied':False}
        seed = int(rng.integers(0,2**32))
        streams = factor_rngs(seed)
        # Material selection has its own streams; mix/APM/codec remain independent.
        # Crop/SNR distributions are preserved, but this is not samplewise replay
        # of the legacy asset-index random draws.
        noise_material = np.random.default_rng(np.random.SeedSequence([seed, 101]))
        rir_material = np.random.default_rng(np.random.SeedSequence([seed, 102]))
        meta = dict(applied=True,arm='G3_MIX',mix_kind=None,rir=None,opus_bitrate=None)
        mix = streams['mix']
        if mix.random() < self.config['mix_probability']:
            spectral = bool(mix.integers(2))
            reference,other = self.reference(uid,mix)
            reference = match_length(reference,len(audio),mix)
            weight = float(mix.uniform(*self.config['mix_weight']))
            audio = weak_mix(audio,reference,weight,spectral=spectral)
            meta.update(mix_kind='stft' if spectral else 'waveform',reference=other,secondary_weight=weight)
        room = streams['rir']
        if room.random() < self.config['rir_probability']:
            row,pool = self.bank.rir(rir_material)
            audio = reverb(audio,load_rir(row['path']))
            meta.update(rir=row['path'],rir_pool=pool,requested_t60=row.get('requested_t60'),
                        measured_t20_rt60=row.get('metrics',{}).get('t20_rt60'),
                        room_id=row.get('room_id'),rir_sha256=row['sha256'])
        noise_rng = streams['noise']
        row,pool = self.bank.noise(noise_material)
        noise,relocated = non_silent_noise_crop(load_noise(row['path']),len(audio),noise_rng)
        snr = float(noise_rng.uniform(*self.config['snr_db']))
        audio,achieved = mix_noise(audio,noise,snr)
        meta.update(noise=row['filename'],noise_pool=pool,noise_sha256=row['sha256'],
                    input_snr_db=achieved,requested_snr_db=snr,noise_crop_relocated=relocated)
        mode = int(streams['apm'].integers(4))
        ns,agc = [(0,0),(2,0),(0,3),(2,3)][mode]
        audio = apm(audio*self.config['apm_input_gain'],ns=ns,agc=agc,force=True)
        meta['apm_saturation_samples'] = int(np.sum(np.abs(audio)>=32766/32767))
        audio = bounded(audio)
        meta['apm_mode'] = ['bypass','ns','agc','ns_agc'][mode]
        codec = streams['codec']
        if codec.random() < self.config['codec_probability']:
            bitrate = int(codec.choice(self.config['opus_bitrates']))
            audio = opus_roundtrip(audio,bitrate)
            meta['opus_bitrate'] = bitrate
        if not np.isfinite(audio).all():
            raise ValueError('Nonfinite expanded G3 output')
        return audio,meta


class CoverageG3:
    def __init__(self, expanded, legacy, probability):
        if not 0 <= probability <= .2625:
            raise ValueError('Legacy quota outside agreed range')
        self.expanded, self.legacy, self.probability = expanded, legacy, probability

    @property
    def current(self):
        return self.expanded.current

    @current.setter
    def current(self, row):
        self.expanded.current = self.legacy.current = row

    def transform(self, audio, uid, rng):
        if not uid.startswith('offline/') or self.probability == 0:
            return self.expanded.transform(audio, uid, rng)
        # This is precisely the parent's first gate draw. An expanded view uses
        # the same remaining RNG stream and therefore the identical waveform.
        gate = rng.random()
        if gate < .35:
            result, meta = self.expanded.transform(audio, uid, rng, force=True)
            return result, dict(meta, coverage_route='expanded')
        if gate < .35 + self.probability:
            result, meta = self.legacy.transform(audio, uid, rng, force=True)
            return result, dict(meta, coverage_route='legacy_only')
        return audio, dict(applied=False, coverage_route='bypass')
