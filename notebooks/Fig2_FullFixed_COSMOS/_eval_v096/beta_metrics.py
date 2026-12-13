"""GO-equal F-beta on the original v096 scoring grid.

Grid points compare score > t, using float64 thresholds and the stored numeric
score. At each t, a GO without a call contributes zero precision, recall and F.
The denominator comprises all eligible GO, regardless of prediction coverage.
"""
import numbers

import numpy as np


GRID = np.arange(1001, dtype=np.float64) / 1000


def _validate_settings(betas, min_support):
    betas = tuple(betas)
    if any(isinstance(b, (bool, np.bool_)) or not isinstance(b, numbers.Real)
           or not np.isfinite(b) or b <= 0 for b in betas):
        raise ValueError('beta values must be finite positive numbers')
    cuts = tuple(min_support)
    if any(isinstance(k, (bool, np.bool_)) or not isinstance(k, numbers.Integral) or k < 1 for k in cuts):
        raise ValueError('test support cutoffs must be positive integers')
    if len(set(betas)) != len(betas) or len(set(cuts)) != len(cuts):
        raise ValueError('Duplicate beta or test support cutoff')
    if 1 not in cuts or 1 not in betas:
        raise ValueError('Include beta=1 and min_support=1 for the primary reference operating points')
    return tuple(map(float, betas)), tuple(map(int, cuts))


def _validate_axis(labels, scores, masks, pair_mask):
    if labels.ndim != 2 or scores.shape != labels.shape or 0 in labels.shape:
        raise ValueError('Expected nonempty, aligned protein × GO labels and scores')
    if labels.dtype.kind not in 'buif' or scores.dtype.kind not in 'buif':
        raise ValueError('Labels and probabilities must be real numeric arrays')
    if pair_mask is not None and (pair_mask.shape != labels.shape or pair_mask.dtype != bool):
        raise ValueError('pair_mask must be boolean and aligned with labels')
    for mask in masks.values():
        if mask.dtype != bool or mask.shape != (labels.shape[1],):
            raise ValueError('Each group must be a boolean mask on the GO axis')
    if 'all' not in masks or not masks['all'].all():
        raise ValueError('Group all must cover the complete GO axis')
    n_pos = np.zeros(labels.shape[1], dtype=np.int64)
    for start in range(0, labels.shape[0], 32):
        sl = slice(start, start+32)
        y, p = labels[sl], scores[sl]
        if pair_mask is not None:
            valid = pair_mask[sl]
            n_pos += ((y == 1) & valid).sum(0, dtype=np.int64)
            y, p = y[valid], p[valid]
        else:
            if y.dtype != bool and not np.all((y == 0) | (y == 1)):
                raise ValueError('Expected binary labels')
            n_pos += y.sum(0, dtype=np.int64)
        if pair_mask is not None and y.dtype != bool and not np.all((y == 0) | (y == 1)):
            raise ValueError('Expected binary labels within pair_mask')
        if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
            raise ValueError('Expected finite scores in [0,1] on candidate pairs')
    return n_pos


def _go_curves(gold, probs, n_pos, betas):
    bins = np.searchsorted(GRID, probs, side='left')
    calls = len(gold) - np.cumsum(np.bincount(bins, minlength=len(GRID)+1)[:-1])
    tp = n_pos - np.cumsum(np.bincount(bins[gold], minlength=len(GRID)+1)[:-1])
    curves = np.empty((len(betas)+2, len(GRID)), dtype=np.float64)
    curves[0] = np.divide(tp, calls, out=np.zeros(len(GRID)), where=calls > 0)
    curves[1] = tp / n_pos
    for i, beta in enumerate(betas, 2):
        if beta == 1:
            curves[i] = (2.0 * tp) / (n_pos + calls)  # v096 accumulation arithmetic
        elif beta > 1:
            # Divide numerator and denominator by beta² to avoid overflow.
            inv_b2 = (1 / beta) ** 2
            curves[i] = ((1 + inv_b2) * tp) / (n_pos + inv_b2 * calls)
        else:
            b2 = beta ** 2
            denom = b2 * n_pos + calls
            curves[i] = np.divide((1 + b2) * tp, denom, out=np.zeros(len(GRID)), where=denom > 0)
    return curves


def _term_f1_at_peak(labels, scores, mask, pair_mask, n_pos, t):
    terms = np.full(len(n_pos), np.nan)
    if t is None:
        return terms
    cols = np.flatnonzero(mask & (n_pos > 0))
    for start in range(0, len(cols), 128):
        ii = cols[start:start+128]
        calls = np.asarray(scores[:, ii], dtype=np.float64) > t
        if pair_mask is not None:
            calls &= pair_mask[:, ii]
        tp = (calls & (labels[:, ii] == 1)).sum(0, dtype=np.int64)
        terms[ii] = 200.0 * tp / (n_pos[ii] + calls.sum(0, dtype=np.int64))
    return terms


def evaluate_beta(labels, scores, masks, betas=(.5, 1., 2.), min_support=(1, 3, 5), pair_mask=None):
    """Return (summary_rows, primary_curves, terms) in percent.

    Each summary row describes one (group, min_test_positive, beta). The
    primary_curves dictionary is keyed by (group, beta) and contains threshold,
    macro_fbeta_pct, macro_precision_pct, and macro_recall_pct vectors at
    min_test_positive=1. terms[group] gives GO F1 percentages at that group's
    beta=1 primary peak, in immutable GO order (NaN for ineligible GO).

    all_f1_threshold and all_beta_threshold optimize over all eligible GO at
    this support cutoff. primary_all_f1_threshold is shared even across cutoff
    sensitivity analyses. Primary cut=1 and beta=1 must be included.
    Threshold peaks determined from test labels are descriptive test-set peaks.
    """
    betas, cuts = _validate_settings(betas, min_support)
    labels, scores = np.asarray(labels), np.asarray(scores)
    masks = {key: np.asarray(mask) for key, mask in masks.items()}
    pair_mask = None if pair_mask is None else np.asarray(pair_mask)
    n_pos = _validate_axis(labels, scores, masks, pair_mask)
    totals = {(group, cut): np.zeros((len(betas)+2, len(GRID)), dtype=np.float64)
              for group in masks for cut in cuts}
    for start in range(0, len(n_pos), 128):
        cols = np.flatnonzero(n_pos[start:start+128]) + start
        if not len(cols):
            continue
        yy = labels[:, cols].T
        ss = scores[:, cols].T
        vv = None if pair_mask is None else pair_mask[:, cols].T
        for j, (i, gold, p) in enumerate(zip(cols, yy, ss)):
            if vv is not None:
                gold, p = gold[vv[j]], p[vv[j]]
            curves = _go_curves(gold.astype(bool, copy=False), p, n_pos[i], betas)
            for group, mask in masks.items():
                if mask[i]:
                    for cut in cuts:
                        if n_pos[i] >= cut:
                            totals[group, cut] += curves

    sizes = {key: int((masks[key[0]] & (n_pos >= key[1])).sum()) for key in totals}
    # Pick each first maximum on the unscaled sum exactly as in the v096 kernel.
    peaks = {(group, cut, b): int(np.argmax(total[i])) if sizes[group, cut] else None
             for (group, cut), total in totals.items() for i, b in enumerate(betas, 2)}
    summary_rows, primary_curves, terms = [], {}, {}
    for (group, cut), total in totals.items():
        n = sizes[group, cut]
        pct = total * 100.0 / n if n else np.full_like(total, np.nan)
        for i, b in enumerate(betas, 2):
            idx = peaks[group, cut, b]
            row = dict(group=group, min_test_positive=cut, beta=b, n_eligible_go=n,
                       macro_fbeta_max_pct=float(pct[i, idx]) if n else None,
                       threshold=float(GRID[idx]) if n else None,
                       precision_at_peak_pct=float(pct[0, idx]) if n else None,
                       recall_at_peak_pct=float(pct[1, idx]) if n else None,
                       macro_fbeta_at_0_5_pct=float(pct[i, 500]) if n else None)
            for ref_name, ref in [('all_f1', ('all', cut, 1.)), ('all_beta', ('all', cut, b)),
                                  ('primary_all_f1', ('all', 1, 1.)),
                                  ('primary_group_beta', (group, 1, b))]:
                ref_idx = peaks[ref]
                row[ref_name+'_threshold'] = float(GRID[ref_idx]) if ref_idx is not None else None
                row['macro_fbeta_at_'+ref_name+'_threshold_pct'] = (
                    float(pct[i, ref_idx]) if n and ref_idx is not None else None)
            summary_rows.append(row)
            if cut == 1:
                primary_curves[group, b] = dict(threshold=GRID, macro_precision_pct=pct[0],
                                                 macro_recall_pct=pct[1], macro_fbeta_pct=pct[i])
                if b == 1:
                    terms[group] = _term_f1_at_peak(labels, scores, masks[group], pair_mask, n_pos, row['threshold'])
    return summary_rows, primary_curves, terms
