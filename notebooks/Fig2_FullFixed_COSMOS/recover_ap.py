#!/usr/bin/env python3
"""Reconstruct full-axis COSMOS AP from the archived masked, per-GO AP and coverage."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from contract import DATA, TASKS, rows, write_rows
from cosmos_priority import frozen_axis, native
from strata import make_strata


def full_ap(positive, n_proteins, scored_positive, scored_count, scored_ap):
    """Finite scored logits rank above one final, tied abstention block."""
    p, m, n, ap = map(np.asarray, (positive, scored_positive, scored_count, scored_ap))
    if (p.shape != m.shape or p.shape != n.shape or p.shape != ap.shape
            or np.any((p < 0) | (p > n_proteins) | (m < 0) | (m > p)
                      | (m > n) | (n - m > n_proteins - p))
            or not np.array_equal(np.isfinite(ap), m > 0) or np.any((ap < 0) | (ap > 100 + 1e-10))):
        raise ValueError('Invalid COSMOS AP or score coverage for the full gold axes')
    eligible = p > 0
    result = np.full(p.shape, np.nan)
    result[eligible] = ((m[eligible] * np.nan_to_num(ap[eligible]) / p[eligible])
                        + 100. * (p[eligible] - m[eligible]) / n_proteins)
    return result


def recover(out):
    mapped = {task: {} for task in TASKS}
    for row in rows(DATA / 'COSMOS_mapped_per_go.tsv.gz'):
        if row['method'] != 'COSMOS':
            continue
        if row['protocol'] != 'cosmos_fewshot_exclude_direct':
            raise ValueError('Expected the archived COSMOS direct-context-excluded protocol')
        group = mapped[row['task']]
        j = int(row['go_idx'])
        if j in group:
            raise ValueError(f'{row["task"]}: duplicate mapped GO index {j}')
        group[j] = row
    terms, headline, coverage = [], [], []
    for task in TASKS:
        axis = frozen_axis(task, None)
        p = axis.test_positive_count.to_numpy()
        counts = axis.train_core_count.to_numpy()
        masks, meta = make_strata(counts)
        n_proteins = native.SOURCES[task]['num_proteins']
        m = np.zeros(len(axis), dtype=np.int64)
        n = np.zeros(len(axis), dtype=np.int64)
        mapped_ap = np.full(len(axis), np.nan)
        for j, r in mapped[task].items():
            if not 0 <= j < len(axis) or (r['go_id'], int(r['train_core_count'])) != (axis.go_id.iat[j], counts[j]):
                raise ValueError(f'{task}: archived mapped column differs from the frozen GO registry')
            m[j], n[j] = int(r['test_positive_count']), int(r['candidate_proteins'])
            if m[j]:
                mapped_ap[j] = float(r['ap_pct'])
        ap = full_ap(p, n_proteins, m, n, mapped_ap)
        eligible = p > 0
        rare = eligible & masks['rare']
        f1_zero = (200. * m[eligible] / (p[eligible] + n[eligible])).mean()
        headline.append(dict(protocol='full_fixed', task=task, method='COSMOS',
                             macro_ap_pct=float(ap[eligible].mean()), macro_fmax_pct='NA',
                             rare_macro_ap_pct=float(ap[rare].mean()), n_all=int(eligible.sum()),
                             n_rare=int(rare.sum()), rare_train_count_max=int(meta['q1']),
                             macro_f1_at_t0_pct=float(f1_zero), source='archived paired AP + full gold counts'))
        coverage.append(dict(task=task, n_test_proteins=n_proteins, n_full_go=len(axis),
                             n_full_test_positive_go=int(eligible.sum()), n_test_positive_go_scored=int((m>0).sum()),
                             n_full_pairs=n_proteins*len(axis), n_pairs_scored=int(n.sum()),
                             n_test_positive_pairs=int(p.sum()), n_test_positive_pairs_scored=int(m.sum()),
                             n_rare=int(rare.sum()), n_rare_with_scored_positive=int((rare & (m>0)).sum())))
        for j in np.flatnonzero(eligible):
            terms.append(dict(protocol='full_fixed', task=task, method='COSMOS', go_idx=j, go_id=axis.go_id.iat[j],
                              train_core_count=counts[j], test_positive_count=p[j], ap_pct=ap[j],
                              scored_positive=m[j], scored_pairs=n[j], rare=int(rare[j])))
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / 'COSMOS_full_AP_headline.tsv', headline)
    write_rows(out / 'COSMOS_full_per_go_AP.tsv.gz', terms)
    write_rows(out / 'COSMOS_coverage.tsv', coverage)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DATA)
    recover(parser.parse_args().out)
