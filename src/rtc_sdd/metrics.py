"""Fixed-threshold metrics: spoof=0, bonafide=1, score=P(spoof)."""
import numpy as np

def binary_metrics(labels, spoof_scores, threshold=0.5):
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(spoof_scores, dtype=np.float64)
    if labels.ndim != 1 or scores.shape != labels.shape or not len(labels):
        raise ValueError("Labels and scores must be nonempty, matching vectors")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected spoof=0 and bonafide=1")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Spoof probabilities must be finite and in [0, 1]")
    predictions = np.where(scores >= threshold, 0, 1)
    matrix = np.bincount(2 * labels + predictions, minlength=4).reshape(2, 2)
    f1s = []
    for index in (0, 1):
        true_positive = matrix[index, index]
        denominator = matrix[index].sum() + matrix[:, index].sum()
        f1s.append(float(2 * true_positive / denominator) if denominator else 0.0)
    return {
        "macro_f1": sum(f1s) / 2,
        "spoof_f1": f1s[0],
        "bonafide_f1": f1s[1],
        "accuracy": float(np.trace(matrix) / matrix.sum()),
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_label_order": ["spoof", "bonafide"],
        "count": len(labels),
        "threshold": threshold,
        "positive_score_class": "spoof",
        "threshold_comparison": "spoof_score >= threshold",
        "scale": "fraction_0_to_1",
    }
