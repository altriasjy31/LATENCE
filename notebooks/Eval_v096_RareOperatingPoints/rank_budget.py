"""Equal-weight ranking of candidate proteins for each GO, at a fixed review budget."""
import numbers

import numpy as np


def budget_rows(labels, scores, masks, ks=(1, 5, 10), pair_mask=None):
    """Return one row per (group, K) in percent.

    Each GO contributes if at least one of its candidate proteins has a positive
    label. Use b=min(K, number of candidates) calls per GO. If the b-th protein
    is in a tie, take the expected number of hits when picking the remaining
    places uniformly from that whole tie block. The random reference samples b
    proteins uniformly without replacement from the identical candidate set.
    Under constant scores the method and random expectations coincide.
    """
    y = np.asarray(labels)
    s = np.asarray(scores)
    if y.ndim != 2 or s.shape != y.shape or y.dtype.kind not in 'buif' or s.dtype.kind not in 'uif':
        raise ValueError('Expected aligned real protein-by-GO scores and binary labels')
    if not masks:
        raise ValueError('Supply at least one named GO group')
    masks = {group: np.asarray(mask) for group, mask in masks.items()}
    for group, mask in masks.items():
        if mask.dtype != bool or mask.shape != (y.shape[1],):
            raise ValueError(f'{group}: expected a boolean mask on the GO axis')
    ks = tuple(ks)
    if (not ks or any(isinstance(k, (bool, np.bool_)) or not isinstance(k, numbers.Integral)
                      or k <= 0 for k in ks) or len(ks) != len(set(ks))):
        raise ValueError('K values must be unique positive integers')
    ks = tuple(map(int, ks))
    if pair_mask is not None:
        pair_mask = np.asarray(pair_mask)
        if pair_mask.shape != y.shape or pair_mask.dtype != bool:
            raise ValueError('Expected a boolean candidate mask aligned to the score matrix')

    group_union = np.logical_or.reduce(list(masks.values()))
    metrics = np.full((y.shape[1], len(ks), 4), np.nan)
    eligible = np.zeros(y.shape[1], bool)
    for j in np.flatnonzero(group_union):
        truth, score = y[:, j], s[:, j]
        if pair_mask is not None:
            truth, score = truth[pair_mask[:, j]], score[pair_mask[:, j]]
        if not np.isfinite(score).all() or (truth.dtype != bool and not np.all((truth == 0) | (truth == 1))):
            raise ValueError(f'GO column {j}: non-finite score or nonbinary candidate label')
        n = len(truth)
        n_pos = np.count_nonzero(truth)
        if not n_pos:
            continue
        eligible[j] = True
        budgets = np.array([min(k, n) for k in ks], dtype=np.intp)
        indices = n - budgets
        # The k-th largest value specifies the cutoff without imposing an ID-based tie order.
        cutoffs = np.partition(score, np.unique(indices))[indices]
        for i, (b, cutoff) in enumerate(zip(budgets, cutoffs)):
            higher = score > cutoff
            tied = score == cutoff
            slots = b - np.count_nonzero(higher)
            hits = (np.count_nonzero(truth[higher])
                    + slots * np.count_nonzero(truth[tied]) / np.count_nonzero(tied))
            metrics[j, i] = (hits/n_pos, hits/b, b/n, n_pos/n)

    rows = []
    fields = ('macro_recall_at_k_pct', 'macro_precision_at_k_pct',
              'random_macro_recall_at_k_pct', 'random_macro_precision_at_k_pct')
    for group, mask in masks.items():
        selected = mask & eligible
        count = int(selected.sum())
        for i, k in enumerate(ks):
            means = metrics[selected, i, :].mean(axis=0)*100 if count else (None,)*len(fields)
            row = dict(group=group, k=k, n_eligible_go=count)
            row.update({name: None if value is None else float(value) for name, value in zip(fields, means)})
            rows.append(row)
    return rows
