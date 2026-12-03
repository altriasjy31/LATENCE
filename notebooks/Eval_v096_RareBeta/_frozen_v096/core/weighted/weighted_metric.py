"""Protein-centric, IA-weighted precision, recall and F on a fixed threshold grid."""
import numpy as np


def _real_array(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be real numeric values")
    return array


def _tail_mass(bins, weights, n_thresholds):
    # Each entry in bin b is called at thresholds with indices 0 through b-1.
    # Reverse summation retains exact zeros where the selected tail is empty.
    hist = np.bincount(bins, weights=weights, minlength=n_thresholds + 1)
    return np.cumsum(hist[:0:-1], dtype=np.float64)[::-1]


def weighted_curve(labels, scores, weights, thresholds, mask=None, *, inclusive=False, recall_norm="gt"):
    """Return per-threshold protein-centric metrics in [0,1] and their denominators.

    labels and scores are aligned protein × GO arrays. Scores are probabilities.
    Weights are finite nonnegative IA values on the same GO axis. A zero weight
    contributes nothing. mask optionally restricts the GO axis (1-D boolean) or
    restricts individual protein–GO pairs (2-D boolean); it is applied to calls
    and gold alike. Proteins with at least one raw gold term after masking enter the
    evaluation, even when their entire gold set has zero weight. For such proteins,
    weighted recall is zero. The precision average includes eligible proteins with
    positive predicted weight. By default recall averages across all eligible proteins
    ('gt'); 'pred' averages across only those with positive predicted weight.

    Thresholds are strictly increasing. Raw scores are compared with float64
    thresholds using >, or >= with inclusive=True. No GO propagation occurs here.
    n_predicted[t] counts covered eligible *proteins*, i.e. the denominator for
    precision. n_eligible is the number of proteins with raw gold, independent of
    threshold. n_positive_weight_gold counts eligible proteins with nonzero gold weight.
    When a denominator is zero the corresponding numerical curve is zero; use
    n_eligible == 0 to mark a subset as unevaluable in reports.

    Memory beyond the inputs is O(number of GOs + number of thresholds).
    """
    labels = _real_array(labels, "labels")
    scores = _real_array(scores, "scores")
    if labels.ndim != 2 or scores.shape != labels.shape or 0 in labels.shape:
        raise ValueError("labels and scores must share a nonempty protein × GO shape")
    weights = _real_array(weights, "weights").astype(np.float64, copy=False)
    if (weights.shape != (labels.shape[1],) or not np.isfinite(weights).all()
            or np.any(weights < 0) or not np.isfinite(weights.sum())):
        raise ValueError("weights must be one finite nonnegative weight per GO with finite total")
    thresholds = _real_array(thresholds, "thresholds").astype(np.float64, copy=False)
    if (thresholds.ndim != 1 or not thresholds.size or not np.isfinite(thresholds).all()
            or np.any(np.diff(thresholds) <= 0) or thresholds[0] < 0 or thresholds[-1] > 1):
        raise ValueError("thresholds must be strictly increasing finite values in [0,1]")
    if not isinstance(inclusive, (bool, np.bool_)):
        raise ValueError("inclusive must be a boolean")
    if recall_norm not in ("gt", "pred"):
        raise ValueError("recall_norm must be 'gt' or 'pred'")
    active_go = weights > 0
    go_mask = None
    pair_mask = None
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype != np.bool_:
            raise ValueError("mask must be boolean")
        if mask.shape == weights.shape:
            go_mask = mask
            active_go &= go_mask
        elif mask.shape == labels.shape:
            pair_mask = mask
        else:
            raise ValueError("mask must have GO or protein × GO shape")
    columns = np.flatnonzero(active_go)
    if len(columns) == len(weights):
        columns = slice(None)
    fixed_weights = weights[columns]
    n = len(thresholds)
    precision_sum = np.zeros(n, dtype=np.float64)
    recall_sum = np.zeros(n, dtype=np.float64)
    n_predicted = np.zeros(n, dtype=np.int64)
    n_eligible = 0
    n_positive_weight_gold = 0
    side = "right" if inclusive else "left"
    for i, (gold, row_scores) in enumerate(zip(labels, scores)):
        if gold.dtype != np.bool_ and np.any((gold != 0) & (gold != 1)):
            raise ValueError(f"Protein row {i}: expected binary labels")
        if not np.isfinite(row_scores).all() or np.any(row_scores < 0) or np.any(row_scores > 1):
            raise ValueError(f"Protein row {i}: scores must be finite probabilities in [0,1]")
        raw_gold = gold if go_mask is None else gold[go_mask]
        if pair_mask is not None:
            raw_gold = raw_gold[pair_mask[i]]
        if not raw_gold.any():
            continue
        n_eligible += 1
        gold = gold[columns].astype(bool, copy=False)
        row_scores = row_scores[columns]
        w = fixed_weights
        if pair_mask is not None:
            allowed = pair_mask[i, columns]
            gold, row_scores, w = gold[allowed], row_scores[allowed], w[allowed]
        gold_weights = w[gold]
        gold_mass = gold_weights.sum()
        bins = np.searchsorted(thresholds, row_scores.astype(np.float64, copy=False), side=side)
        predicted = _tail_mass(bins, w, n)
        correct = _tail_mass(bins[gold], gold_weights, n)
        covered = predicted > 0
        precision_sum[covered] += correct[covered] / predicted[covered]
        n_predicted += covered
        if gold_mass > 0:
            n_positive_weight_gold += 1
            recall_sum += np.minimum(correct / gold_mass, 1.0)

    precision = np.divide(precision_sum, n_predicted, out=np.zeros(n), where=n_predicted > 0)
    recall_count = n_eligible if recall_norm == "gt" else n_predicted
    recall = np.divide(recall_sum, recall_count, out=np.zeros(n), where=recall_count > 0)
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator, out=np.zeros(n), where=denominator > 0)
    return dict(precision=precision, recall=recall, f1=f1, n_predicted=n_predicted,
                n_eligible=n_eligible, n_positive_weight_gold=n_positive_weight_gold)
