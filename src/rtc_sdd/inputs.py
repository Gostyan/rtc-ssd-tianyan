"""Load the frozen pair-preserving split, without historical experiment caches."""
import json
from pathlib import Path

from .common import sha256
from .io import safe_key


def load_inputs(config):
    root, directory = Path(config['data_root']), Path(config['split_dir'])
    manifest = json.loads((directory/'manifest.json').read_text())
    identity = sha256(directory/'manifest.json')
    if identity != config['split_manifest_sha256']:
        raise ValueError('Split manifest SHA256 mismatch')
    if manifest['schema_version'] != 'rtc_sdd.train_val_split.v1':
        raise ValueError('Unsupported split schema')
    if Path(manifest['data_root']).resolve() != root.resolve():
        raise ValueError('Regenerate split provenance for this data root')
    for name, item in manifest['input_files'].items():
        if name not in {'train_label.txt', 'dev_label.txt',
                        'meta/train_offline_online_pairs.csv', 'meta/dev_offline_online_pairs.csv'}:
            raise ValueError('Only labeled Train/Dev metadata may be opened')
        if sha256(root/name) != item['sha256']:
            raise ValueError('Train/Dev metadata changed')
    raw = {}
    expected = {'train_rows.jsonl', 'val_rows.jsonl', 'train_pairs.jsonl', 'val_pairs.jsonl'}
    if set(manifest['outputs']) != expected:
        raise ValueError('Unexpected partition outputs')
    for name, item in manifest['outputs'].items():
        path = directory/name
        if sha256(path) != item['sha256']:
            raise ValueError('Frozen split rows changed')
        raw[name] = [json.loads(line) for line in path.read_text().splitlines()]
        if len(raw[name]) != item['records']:
            raise ValueError('Split row count mismatch')
    result = {'split_manifest_sha256': identity}
    for role in ('train', 'val'):
        rows = []
        for entry in raw[f'{role}_rows.jsonl']:
            split, uid = safe_key(entry['source_key'], ('train', 'dev'))
            if (entry['new_role'] != role or entry['original_split'] != split
                    or entry['language'] != uid.split('/')[1]
                    or entry['label'] not in ('spoof', 'bonafide')):
                raise ValueError('Invalid role/label/language identity')
            rows.append(dict(entry, key=entry['source_key'], split=split, uid=uid,
                             label=int(entry['label'] == 'bonafide')))
        keys = frozenset(row['key'] for row in rows)
        if not rows or len(keys) != len(rows):
            raise ValueError('Empty or duplicate partition')
        index = {row['key']: row for row in rows}
        pairs = raw[f'{role}_pairs.jsonl']
        for pair in pairs:
            if pair['new_role'] != role:
                raise ValueError('Pair role mismatch')
            off, on = pair['offline_id'], pair['online_id']
            if off not in keys or on not in keys or index[on]['pair_anchor'] != off:
                raise ValueError('Registered pair crosses fitting roles')
            if (index[off]['label'] != index[on]['label']
                    or index[off]['label'] != int(pair['label'] == 'bonafide')):
                raise ValueError('Pair label mismatch')
        result['rows' if role == 'train' else 'val_rows'] = rows
        result[f'{role}_keys'] = keys
        result[f'{role}_pairs'] = [dict(pair, label=int(pair['label'] == 'bonafide')) for pair in pairs]
    if (result['train_keys'] & result['val_keys']
            or {row['pair_anchor'] for row in result['rows']}
            & {row['pair_anchor'] for row in result['val_rows']}):
        raise ValueError('Train/Val source or pair-anchor overlap')
    return result
