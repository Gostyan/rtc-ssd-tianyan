"""Cross-epoch full-source coverage; augmentation precedes cropping."""
import hashlib
import numpy as np
CUT = 64600

def _rng(seed, key, purpose, cycle):
    value = hashlib.sha256(f'{seed}|{key}|{purpose}|{cycle}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(value[:8], 'big'))


def covering_starts(length, *, seed, key, cycle=0, cut=CUT):
    """A jittered grid covering [0, length), with gaps never exceeding cut.

    This is a coverage schedule, not uniform sampling over all possible starts.
    Boundaries are retained and interior positions vary between cycles.
    """
    if any(type(v) is not int for v in (length, cycle, cut)) or length < 1 or cut < 1 or cycle < 0:
        raise ValueError('Positive integer lengths and a nonnegative cycle required')
    if length <= cut:
        return [0]
    count = (length + cut - 1) // cut
    span = length - cut
    starts = [i * span // (count - 1) for i in range(count)]
    gaps = [b-a for a, b in zip(starts, starts[1:])]
    # Independent interior jitter cannot break ordering or coverage.
    radius = min(min(gaps)//4, (cut-max(gaps))//4)
    if radius:
        noise = _rng(seed, key, 'covering-grid', cycle)
        for i in range(1, count-1):
            starts[i] += int(noise.integers(-radius, radius+1))
    return starts


def training_window(length, *, seed, key, epoch, cut=CUT):
    """One view per source/epoch; visit every covering window per source cycle."""
    if type(epoch) is not int or epoch < 1:
        raise ValueError('Epochs start at one')
    starts = covering_starts(length, seed=seed, key=key, cut=cut)
    count = len(starts)
    phase = int(_rng(seed, key, 'source-phase', 0).integers(count))
    cycle, position = divmod(epoch-1, count)
    position = (position+phase) % count
    starts = covering_starts(length, seed=seed, key=key, cycle=cycle, cut=cut)
    order = _rng(seed, key, 'covering-order', cycle).permutation(count)
    start = starts[int(order[position])]
    return dict(start=start, stop=min(start+cut, length), original_samples=length,
                repeat_pad_samples=max(0, cut-length), cycle=cycle,
                cycle_position=position, windows_in_cycle=count,
                window_samples=cut, policy='source_phased_covering_grid_v1')


def crop_augmented_waveform(audio, **kwargs):
    """Call only on the complete augmented waveform, before any prefix crop."""
    audio = np.asarray(audio)
    if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError('Finite nonempty mono waveform required')
    meta = training_window(len(audio), **kwargs)
    result = audio[meta['start']:meta['stop']]
    if meta['repeat_pad_samples']:
        result = np.tile(result, (meta['window_samples']+len(result)-1)//len(result))[:meta['window_samples']]
    return np.asarray(result, dtype=np.float32).copy(), meta
