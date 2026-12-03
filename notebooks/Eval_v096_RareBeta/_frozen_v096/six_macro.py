"""Equal-weight, term-centric AP, ROC AUC, trapezoidal PR AUC and shared-threshold Fmax."""
import numpy as np

from core.macro import GRID, f1_at_threshold, native_report


def _rank_areas(labels, scores, positives, block_columns=128):
    """Sort once per eligible GO. All proteins with the same score enter together."""
    n_proteins, n_terms = labels.shape
    ap, roc, pr = (np.full(n_terms, np.nan, np.float64) for _ in range(3))
    eligible = np.flatnonzero(positives > 0)
    for start in range(0, len(eligible), block_columns):
        cols = eligible[start:start + block_columns]
        block = np.asarray(scores[:, cols], dtype=np.float64)
        order = np.argsort(-block, axis=0, kind='stable')
        s = np.take_along_axis(block, order, axis=0)
        y = np.take_along_axis(labels[:, cols], order, axis=0)
        cumulative = np.cumsum(y, axis=0, dtype=np.int64)
        for k, j in enumerate(cols):
            ends = np.r_[np.flatnonzero(s[1:, k] != s[:-1, k]), n_proteins - 1]
            called = ends + 1
            tp = cumulative[ends, k]
            pos_step = np.diff(np.r_[0, tp])
            precision = tp / called
            total_pos = tp[-1]
            ap[j] = 100. * np.sum(pos_step * tp / called) / total_pos  # exact v096 summation
            previous_precision = np.r_[1., precision[:-1]]
            pr[j] = 50. * np.dot(pos_step, previous_precision + precision) / total_pos
            total_neg = n_proteins - total_pos
            if total_neg:
                fp = called - tp
                same_score_neg = np.diff(np.r_[0, fp])
                lower_score_neg = total_neg - fp
                credit = np.dot(pos_step, lower_score_neg + .5 * same_score_neg)
                roc[j] = 100. * credit / (float(total_pos) * total_neg)
    return ap, roc, pr


def _inputs(labels, scores, counts):
    labels, scores, counts = np.asarray(labels), np.asarray(scores), np.asarray(counts)
    if labels.ndim != 2 or scores.shape != labels.shape or 0 in labels.shape:
        raise ValueError('Expected nonempty, aligned protein × GO labels and scores')
    if labels.dtype.kind not in 'biuf' or scores.dtype.kind not in 'biuf':
        raise ValueError('Labels and probabilities must be real numeric values')
    if counts.dtype.kind not in 'iu' or counts.shape != (labels.shape[1],) or np.any(counts < 0):
        raise ValueError('Expected nonnegative integer train-core counts per GO')
    for start in range(0, len(labels), 32):
        y, p = labels[start:start + 32], scores[start:start + 32]
        if y.dtype != bool and np.any((y != 0) & (y != 1)):
            raise ValueError('Expected binary labels')
        if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
            raise ValueError('Expected finite probabilities in [0,1]')
    return labels.astype(bool, copy=False), scores, counts


def evaluate_macro(labels, scores, counts):
    """Return dictionaries of aggregate rows by stratum and of 1-D arrays on the frozen GO axis.

    AP, trapezoidal AUPR and Fmax include GO with one or more test positives.
    AUROC additionally requires a test negative. Term arrays contain NaN where
    ineligible. Empty aggregate strata return None and their actual denominators.
    Scores are percentages; thresholds are probabilities. Group thresholds
    maximize the mean GO F1 on the native common grid, with first maximum winning.
    """
    labels, scores, counts = _inputs(labels, scores, counts)
    positives = labels.sum(axis=0, dtype=np.int64)
    ap, roc, pr = _rank_areas(labels, scores, positives)
    masks = {'all': np.ones(len(counts), bool), '1-5': (counts >= 1) & (counts <= 5),
             '6-9': (counts >= 6) & (counts <= 9)}
    maxima = native_report._macro_fmax_by_subset(labels, scores, masks, GRID)
    terms = {'ap_pct': ap, 'auroc_pct': roc, 'aupr_pct': pr,
             'f1_group_threshold_pct': np.full(len(counts), np.nan)}
    rows = {}
    for group, mask in masks.items():
        fmax, peak = maxima[group]
        f1 = f1_at_threshold(labels, scores, mask, positives, peak)
        if group == 'all':
            terms['f1_all_threshold_pct'] = f1
        else:
            terms['f1_group_threshold_pct'][mask] = f1[mask]
        with_gold = mask & (positives > 0)
        both_classes = with_gold & (positives < len(labels))
        n_ap = int(with_gold.sum())
        n_roc = int(both_classes.sum())
        if n_ap and not np.isclose(f1[with_gold].mean(), fmax, atol=1e-10, rtol=0):
            raise ValueError(f'{group}: per-GO F1 does not reproduce the native shared-threshold maximum')
        rows[group] = dict(macro_ap_pct=float(ap[with_gold].mean()) if n_ap else None,
                           macro_aupr_pct=float(pr[with_gold].mean()) if n_ap else None,
                           macro_auroc_pct=float(roc[both_classes].mean()) if n_roc else None,
                           macro_fmax_pct=fmax, macro_fmax_threshold=peak,
                           n_go_ap=n_ap, n_go_auroc=n_roc)
    return rows, terms
