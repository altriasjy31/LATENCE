"""Common-threshold F-beta for eligible GO on a preselected protein × GO axis."""
from numbers import Real

import numpy as np


_DEFAULT_BETAS = (.1, .25, .5, 1., 2.)
_DEFAULT_FIXED = (.5, .1, .01, .001, 0.)
_GRID = np.arange(1001, dtype=np.float64) / 1000


def _numbers(values, name, *, is_beta):
    nums = tuple(values)
    if not nums or any(not isinstance(v, Real) or isinstance(v, (bool, np.bool_)) for v in nums):
        raise ValueError(f'Provide at least one numeric {name}')
    nums = tuple(float(v) for v in nums)
    if (len(set(nums)) != len(nums) or any(not np.isfinite(v) for v in nums)
            or any(v <= 0 if is_beta else not 0 <= v <= 1 for v in nums)):
        raise ValueError(f'Invalid or repeated {name}')
    return nums


def _counts_and_scores(labels, scores):
    if (labels.ndim != 2 or scores.shape != labels.shape or labels.shape[0] == 0
            or labels.dtype.kind not in 'buif' or scores.dtype.kind not in 'buif'
            or scores.dtype.itemsize > 8):
        raise ValueError('Provide aligned protein × GO arrays of binary labels and probability scores')
    positives = np.zeros(labels.shape[1], dtype=np.int64)
    for start in range(0, labels.shape[1], 256):
        y = labels[:, start:start+256]
        s = scores[:, start:start+256]
        if y.dtype != bool and not np.all((y == 0) | (y == 1)):
            raise ValueError('Expected binary labels')
        if not np.isfinite(s).all() or np.any(s < 0) or np.any(s > 1):
            raise ValueError('Expected finite probability scores in [0,1]')
        positives[start:start+256] = np.count_nonzero(y, axis=0)
    return positives


def _aggregate_states(labels, scores, positives, eligible, betas):
    # A grid point s describes the state AFTER removing all predictions at s.
    # No call can enter from score zero because the minimum threshold is zero.
    levels = np.unique(np.r_[0., np.asarray(scores[:, eligible], dtype=np.float64).ravel(), 1.])
    states = np.zeros((2 + len(betas), len(levels)), dtype=np.longdouble)
    for j in eligible:
        p = np.asarray(scores[:, j], dtype=np.float64)
        ids = np.flatnonzero(p > 0)
        if not ids.size:
            continue
        order = ids[np.argsort(p[ids], kind='stable')[::-1]]
        sorted_scores = p[order]
        ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(order)-1]
        calls = (ends+1).astype(np.longdouble)
        tp = np.cumsum(labels[order, j], dtype=np.int64)[ends].astype(np.longdouble)
        indices = np.searchsorted(levels, sorted_scores[ends])
        cumulative = np.empty((len(states), len(calls)), dtype=np.longdouble)
        cumulative[0] = tp / calls
        cumulative[1] = tp / positives[j]
        for i, beta in enumerate(betas, 2):
            b = np.longdouble(beta)
            if b <= 1:
                b2 = b*b
                cumulative[i] = (1+b2)*tp/(calls+b2*positives[j])
            else:
                inv2 = (1/b)**2
                cumulative[i] = (1+inv2)*tp/(inv2*calls+positives[j])
        # Each GO contributes only at its own scores; tied calls enter together.
        cumulative[:, 1:] -= cumulative[:, :-1]
        states[:, indices] += cumulative
    for series in states:
        series[:-1] = np.cumsum(series[:0:-1])[::-1]
        series[-1] = 0
    states *= np.longdouble(100) / len(eligible)
    np.clip(states, 0, 100, out=states)
    return levels, states


def _first_peak(values):
    # Summing signed GO-level increments through different paths may introduce
    # sub-ulp differences between mathematically identical plateaus.
    top = values.max()
    tol = 32 * np.finfo(np.float64).eps * max(abs(top), np.finfo(np.float64).tiny)
    return int(np.argmax(values >= top - tol))


def rare_operating_report(labels, scores, betas=_DEFAULT_BETAS, fixed=_DEFAULT_FIXED,
                          precision_floors=(5., 10., 20.)):
    """Return (peak_rows, fixed_rows, floor_rows) from a single common-threshold sweep.

    Each GO uses all proteins. GO with at least one test positive contribute
    equally at every threshold. A GO with no calls has precision/recall/F=0.
    A call requires stored score > t. Exact candidates are 0, 1 and every
    distinct score on the eligible axis; each denotes the earliest threshold
    yielding its operating point. The legacy comparison grid is 0:.001:1.
    Both select the first numerical maximum (float64-relative tie tolerance).
    F-beta is averaged directly over GO, separately from precision and recall.
    Each positive precision floor is applied to macro precision (percent).
    The maximum feasible macro recall is attained at the first qualifying t:
    for each GO, recall cannot increase as t increases. If no qualifying t
    exists on a grid, all three associated operating-point fields are None.
    """
    betas = _numbers(betas, 'beta', is_beta=True)
    fixed = _numbers(fixed, 'threshold', is_beta=False)
    floors = tuple(precision_floors)
    if any(not isinstance(v, Real) or isinstance(v, (bool, np.bool_)) for v in floors):
        raise ValueError('precision floors must be numbers in (0,100] percent')
    floors = tuple(map(float, floors))
    if len(set(floors)) != len(floors) or any(not 0 < v <= 100 for v in floors):
        raise ValueError('precision floors must be distinct and in (0,100] percent')
    labels, scores = np.asarray(labels), np.asarray(scores)
    positives = _counts_and_scores(labels, scores)
    eligible = np.flatnonzero(positives > 0)
    n = len(eligible)
    if n:
        levels, states = _aggregate_states(labels, scores, positives, eligible, betas)
        def position(thresholds):
            return np.searchsorted(levels, thresholds, side='right')-1
        grid_idx = position(_GRID)
        fixed_idx = position(fixed)
    peaks, operating = [], []
    for i, beta in enumerate(betas, 2):
        peak = dict(beta=beta, n_eligible_go=n)
        if n:
            fi = _first_peak(states[i])
            gi = _first_peak(states[i, grid_idx])
        for prefix, axis, pidx in [('exact', levels if n else None, fi if n else None),
                                    ('grid', _GRID, gi if n else None)]:
            j = (pidx if prefix == 'exact' else grid_idx[pidx]) if n else None
            peak[prefix+'_threshold'] = float(axis[pidx]) if n else None
            for field, row in [('macro_fbeta_pct', i), ('macro_precision_pct', 0), ('macro_recall_pct', 1)]:
                peak[prefix+'_'+field] = float(states[row,j]) if n else None
        peaks.append(peak)
        for k,t in enumerate(fixed):
            operating.append(dict(beta=beta, n_eligible_go=n, threshold=t,
                macro_fbeta_pct=float(states[i,fixed_idx[k]]) if n else None,
                macro_precision_pct=float(states[0,fixed_idx[k]]) if n else None,
                macro_recall_pct=float(states[1,fixed_idx[k]]) if n else None))
    floor_rows = []
    for floor in floors:
        row = dict(precision_floor_pct=floor, n_eligible_go=n)
        # Work in percentage units and use a floor-relative tolerance for
        # reversible summation roundoff (e.g. 10.000... vs 9.999...).
        lower = np.longdouble(floor)*(1 - 32*np.finfo(np.float64).eps)
        for prefix in ('exact', 'grid'):
            idx = None
            if n:
                precision = states[0] if prefix == 'exact' else states[0,grid_idx]
                qualifying = np.flatnonzero(precision >= lower)
                if qualifying.size:
                    idx = int(qualifying[0])
            if idx is None:
                t = p = r = None
            else:
                j = idx if prefix == 'exact' else grid_idx[idx]
                t = float(levels[idx] if prefix == 'exact' else _GRID[idx])
                p, r = float(states[0,j]), float(states[1,j])
            row.update({prefix+'_threshold':t, prefix+'_macro_precision_pct':p,
                        prefix+'_macro_recall_pct':r})
        floor_rows.append(row)
    return peaks, operating, floor_rows


def exact_rare_peaks(labels, scores, betas=_DEFAULT_BETAS, fixed=_DEFAULT_FIXED):
    """Return only the F-beta peaks and fixed operating points, in percent."""
    peaks, operating, _ = rare_operating_report(labels, scores, betas, fixed, precision_floors=())
    return peaks, operating
