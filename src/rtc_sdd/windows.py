"""Unique prefix/first-last/first-middle-last windows and probability means."""
import numpy as np
CUT = 64600
STRATEGIES = ("prefix", "first_last", "adaptive_first_middle_last")

def starts(length, strategy):
    if not isinstance(length, (int, np.integer)) or length <= 0:
        raise ValueError('A nonempty waveform is required')
    if strategy not in STRATEGIES:
        raise ValueError('Unknown window strategy')
    if length <= CUT or strategy == 'prefix':
        return [0]
    result = [0, length-CUT]
    if strategy == 'adaptive_first_middle_last' and length > 2*CUT:
        result.append((length-CUT)//2)
    return sorted(set(result))


def windows(audio):
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected a finite nonempty mono waveform')
    selections = {name: starts(len(x), name) for name in STRATEGIES}
    union = sorted(set(s for ss in selections.values() for s in ss))
    if len(x) < CUT:
        padded = np.tile(x, (CUT+len(x)-1)//len(x))[:CUT]
        batch = padded[None, :].copy()
    else:
        batch = np.stack([x[s:s+CUT] for s in union])
    indices = {name: [union.index(s) for s in ss] for name, ss in selections.items()}
    return batch, dict(original_samples=len(x), starts=union, strategy_indices=indices,
        full_time_covered=len(x) <= 3*CUT)


def aggregate(probabilities, indices):
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Expected finite spoof probabilities')
    if set(indices) != set(STRATEGIES):
        raise ValueError('Incomplete strategy set')
    result = {}
    for name in STRATEGIES:
        pos = indices[name]
        if not pos or len(pos) != len(set(pos)) or min(pos) < 0 or max(pos) >= len(p):
            raise ValueError('Invalid or duplicate window index')
        result[name] = float(p[pos].mean())
    return result


def pooled(results, weights=None):
    if not results:
        raise ValueError('Cannot pool an empty set')
    weights = [1.]*len(results) if weights is None else weights
    if len(weights) != len(results) or any(w <= 0 for w in weights):
        raise ValueError('Invalid condition weights')
    matrix = sum((np.asarray(r['confusion_matrix'], dtype=np.float64)*w
                  for r, w in zip(results, weights)), np.zeros((2, 2)))
    f1 = []
    for i in (0, 1):
        den = matrix[i].sum()+matrix[:, i].sum()
        f1.append(float(2*matrix[i, i]/den) if den else 0.)
    return dict(macro_f1=sum(f1)/2, spoof_f1=f1[0], bonafide_f1=f1[1],
        accuracy=float(np.trace(matrix)/matrix.sum()), confusion_matrix=matrix.tolist(),
        effective_count=float(matrix.sum()), raw_count=sum(r['count'] for r in results),
        spoof_miss_rate=float(matrix[0, 1]/matrix[0].sum()) if matrix[0].sum() else None,
        bonafide_false_alarm_rate=float(matrix[1, 0]/matrix[1].sum()) if matrix[1].sum() else None,
        threshold=.5, positive_score_class='spoof')
