"""Protein-centric IA-weighted Fmax and area under the grid-sampled weighted PR curve.

InterLabelGO+ (Liu et al., 2024, SI §1) defines AUWPR as area in the plane
of protein-centric weighted recall and precision. This module explicitly sets
the numerical integration and endpoint rules for the v096 comparison.
"""
from __future__ import annotations

import math

import numpy as np

from core.weighted import eval_common, weighted_metric


WAUPR_DEFINITION = (
    "Trapezoidal area (%) in the protein-centric weighted PR plane on the specified grid. "
    "Begin with a single empty-call integration anchor (recall=0,precision=1). Visit "
    "thresholds from high to low, keeping points with a positive IA call on at least one "
    "eligible protein. Retain called points with zero TP, repeated recalls and original "
    "threshold order. Stop at the greatest observed recall; no recall=1 extrapolation. "
    "An evaluable group without any weighted calls has area zero. No positive IA gold "
    "produces NA. Audit points without calls use precision=recall=0 and do not enter "
    "the integral. This is a grid approximation to the area, not average precision."
)


def _auc_percent(curve):
    """Integrate observed covered points; repeated recalls contribute zero area."""
    active_descending = np.flatnonzero(curve['n_predicted'] > 0)[::-1]
    if not len(active_descending):
        return 0.0, active_descending
    # The anchor is only for the integral. The original weighted_curve arrays
    # are used as-is when picking Fmax, including the first-peak tie rule.
    precision = np.r_[1., curve['precision'][active_descending]]
    recall = np.r_[0., curve['recall'][active_descending]]
    # Nested calls and gt-normalized weighted recall imply monotonicity.
    if np.any(np.diff(recall) < -1e-12):
        raise ValueError("Weighted recall decreased as the threshold was lowered")
    recall = np.clip(np.maximum.accumulate(recall), 0., 1.)
    if np.any((precision < -1e-12) | (precision > 1+1e-12)):
        raise ValueError("Weighted precision is outside [0,1] beyond rounding tolerance")
    precision = np.clip(precision, 0., 1.)
    areas = np.diff(recall) * (precision[:-1] + precision[1:]) / 2.
    return float(100. * math.fsum(areas)), active_descending


def evaluate_weighted(labels, scores, counts, weights, known, grid='si100', *, pair_mask=None):
    """Return group-keyed summary dictionaries and threshold-ordered lists of audit rows.

    Inputs use the original probability, binary gold, training counts and IA axes.
    A missing IA weight must be encoded as effective zero with known=False.
    Optional pair_mask excludes invalid protein–GO pairs both from gold and calls.
    Output precision, recall, Fmax and area are percentages.
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    counts, weights, known = np.asarray(counts), np.asarray(weights), np.asarray(known)
    if labels.ndim != 2 or scores.shape != labels.shape or 0 in labels.shape:
        raise ValueError("Expected aligned, nonempty protein × GO labels and scores")
    axis_shape = (labels.shape[1],)
    if counts.shape != axis_shape or counts.dtype.kind not in 'iu' or np.any(counts < 0):
        raise ValueError("Expected nonnegative integer train-core counts per GO")
    if (known.dtype != bool or known.shape != axis_shape or weights.shape != axis_shape
            or weights.dtype.kind not in 'iuf' or not np.isfinite(weights).all()
            or np.any(weights < 0) or np.any(weights[~known] != 0)):
        raise ValueError("Expected nonnegative finite IA weights and a boolean known mask; missing IA must have effective weight 0")
    if pair_mask is not None:
        pair_mask = np.asarray(pair_mask)
        if pair_mask.dtype != bool or pair_mask.shape != labels.shape:
            raise ValueError("Expected a boolean protein × GO pair mask aligned with labels")

    thresholds, inclusive = eval_common.threshold_grid(grid)
    summary = {}
    records = {}
    for group in eval_common.GROUPS:
        slots = eval_common.group_mask(group, counts)
        mask = slots
        if pair_mask is not None:
            mask = pair_mask if group == 'all' else pair_mask & slots
        c = weighted_metric.weighted_curve(labels, scores, weights, thresholds, mask,
                                           inclusive=inclusive, recall_norm='gt')
        has_gold = c['n_positive_weight_gold'] > 0
        active = np.array([], dtype=np.intp)
        auc_pct = wf_pct = peak_threshold = None
        peak = None
        if has_gold:
            peak = int(np.argmax(c['f1']))
            peak_threshold = float(thresholds[peak])
            wf_pct = float(100. * c['f1'][peak])
            auc_pct, active = _auc_percent(c)

        last = int(active[-1]) if len(active) else None
        summary[group] = {
            'state': 'ok' if has_gold else 'no_positive_IA_gold',
            'wfmax_pct': wf_pct, 'wfmax_threshold': peak_threshold, 'waupr_pct': auc_pct,
            'n_gt_proteins': int(c['n_eligible']),
            'n_positive_ia_gold_proteins': int(c['n_positive_weight_gold']),
            'n_go_ia_missing': int(np.count_nonzero(slots & ~known)),
            'n_go_ia_zero': int(np.count_nonzero(slots & known & (weights == 0))),
            'n_go_ia_positive': int(np.count_nonzero(slots & (weights > 0))),
            'wprecision_at_peak_pct': float(100. * c['precision'][peak]) if has_gold else None,
            'wrecall_at_peak_pct': float(100. * c['recall'][peak]) if has_gold else None,
            'n_covered_thresholds': int(len(active)),
            'waupr_anchor_wrecall_pct': 0. if has_gold else None,
            'waupr_anchor_wprecision_pct': 100. if has_gold else None,
            'waupr_max_observed_wrecall_pct': (
                float(100. * c['recall'][last]) if last is not None else (0. if has_gold else None)),
            'waupr_last_wprecision_pct': float(100. * c['precision'][last]) if last is not None else None,
            'waupr_last_threshold': float(thresholds[last]) if last is not None else None,
        }
        records[group] = [
            {'threshold': float(t),
             'wprecision_pct': float(100. * c['precision'][i]) if has_gold else None,
             'wrecall_pct': float(100. * c['recall'][i]) if has_gold else None,
             'wf_pct': float(100. * c['f1'][i]) if has_gold else None,
             'n_predicted_proteins': int(c['n_predicted'][i]),
             'n_gt_proteins': int(c['n_eligible']),
             'used_for_waupr': bool(has_gold and c['n_predicted'][i] > 0)}
            for i, t in enumerate(thresholds)
        ]
    return summary, records
