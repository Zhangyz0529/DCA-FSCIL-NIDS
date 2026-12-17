"""Independent, explicitly scoped checks of DCA alarm definitions."""
import hashlib
import numpy as np

def rank_threshold(reference, alpha):
    x = np.asarray(reference, dtype=float).reshape(-1)
    if not 0 < alpha < 1 or not np.isfinite(x).all():
        raise ValueError('alpha must lie in (0,1); scores must be finite')
    k = int(np.ceil((len(x) + 1) * (1 - alpha)))
    return float(np.sort(x)[k - 1]) if 0 < k <= len(x) else float('inf')

def per_class_thresholds(reference, alpha):
    x = np.asarray(reference, dtype=float)
    if x.ndim != 2 or x.shape[1] == 0:
        raise ValueError('reference must be a samples-by-classes matrix')
    return np.array([rank_threshold(x[:, j], alpha / x.shape[1]) for j in range(x.shape[1])])

def alarm_excess(margins, thresholds):
    x = np.asarray(margins, dtype=float)
    t = np.asarray(thresholds, dtype=float)
    if x.ndim != 2 or t.shape != (x.shape[1],):
        raise ValueError('shape mismatch')
    excess = x - t
    return excess.max(axis=1) > 0, excess.argmax(axis=1) + 1

def integer_fp_diagnostic(scores, normal_mask, sample_ids, alpha):
    """Offline only: threshold and tie cutoff use evaluation normal labels."""
    scores = np.asarray(scores, dtype=float); normal = np.asarray(normal_mask, dtype=bool)
    ids = np.asarray(sample_ids)
    if scores.ndim != 1 or scores.shape != normal.shape or ids.shape != scores.shape or not normal.any() or not 0 < alpha < 1 or not np.isfinite(scores).all():
        raise ValueError('invalid scores, IDs, normal mask or alpha')
    n = int(normal.sum()); budget = int(np.floor(alpha * n))
    threshold = float(np.sort(scores[normal])[-budget - 1]); hit = scores > threshold
    need = budget - int(hit[normal].sum())
    if need:
        hashes = np.array([int(hashlib.sha256(str(v).encode()).hexdigest()[:16], 16) for v in ids], dtype=np.uint64)
        cutoff = np.sort(hashes[(scores == threshold) & normal])[need - 1]
        hit |= (scores == threshold) & (hashes <= cutoff)
    if int(hit[normal].sum()) != budget:
        raise ValueError('hash collision or inconsistent integer FP budget')
    return hit, threshold

def joint_states(s00, s01, s10, s11):
    xs = [np.asarray(x, dtype=bool).reshape(-1) for x in (s00, s01, s10, s11)]
    if len({len(x) for x in xs}) != 1:
        raise ValueError('all paired masks must have equal lengths')
    return np.bincount(sum(x.astype(np.uint8) << i for i, x in enumerate(xs)), minlength=16)

def violation_rate(fpr, alpha, multiplier=1):
    values = np.asarray(fpr, dtype=float)
    if not len(values) or not np.isfinite(values).all() or not 0 < alpha < 1 or multiplier <= 0:
        raise ValueError('invalid FPR values or budget')
    return float(np.mean(values > alpha * multiplier))
