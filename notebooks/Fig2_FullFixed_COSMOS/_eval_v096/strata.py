"""Frozen full-axis training-support quartiles and absolute few-shot bins."""
import numpy as np


def make_strata(counts):
    """Build the same group masks for every method before applying test eligibility.

    Q1 and Q3 use NumPy's linear quantile of one positive training-core count per
    GO, across the full ontology-specific classifier axis. Ties at a cut point
    stay in the lower-frequency group. Absolute few-shot bins are independent
    views of the same axis and can cross these quartile boundaries.
    """
    counts = np.asarray(counts)
    if counts.ndim != 1 or counts.dtype.kind not in 'iu' or np.any(counts < 0):
        raise ValueError('Expected a 1D nonnegative integer train_core_count vector on the full GO axis')
    positive = counts > 0
    q1 = q3 = None
    if np.any(positive):
        q1, q3 = map(float, np.quantile(counts[positive], [.25, .75], method='linear'))
        rare = positive & (counts <= q1)
        medium = (counts > q1) & (counts <= q3)
        common = counts > q3
    else:
        rare, medium, common = (np.zeros_like(positive) for _ in range(3))

    masks = {
        'all': np.ones_like(positive),
        'rare': rare,
        'medium': medium,
        'common': common,
        'few_1_5': positive & (counts <= 5),
        'few_6_9': (counts >= 6) & (counts <= 9),
    }
    meta = {
        'protocol': 'full_positive_train_core_Q25_Q75_linear',
        'q1': q1,
        'q3': q3,
        'n_training_positive_go': int(positive.sum()),
        'n_training_zero_go': int((~positive).sum()),
        'ranges': {'all': 'all frozen GO columns including train=0',
                   'rare': '0 < train <= Q1', 'medium': 'Q1 < train <= Q3',
                   'common': 'Q3 < train', 'few_1_5': '1 <= train <= 5',
                   'few_6_9': '6 <= train <= 9'},
        'n_axis_go_by_group': {key: int(value.sum()) for key,value in masks.items()},
        'few_to_tier_overlap': {
            few: {tier: int((masks[few] & masks[tier]).sum()) for tier in ('rare','medium','common')}
            for few in ('few_1_5','few_6_9')
        },
    }
    return masks, meta
