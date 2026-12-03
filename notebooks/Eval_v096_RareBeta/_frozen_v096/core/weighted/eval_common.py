"""Common reporting pipeline for frozen-score CLI and integrated v096 notebooks."""
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

if __package__:
    from .weighted_metric import weighted_curve
else:
    from weighted_metric import weighted_curve

HERE = Path(__file__).resolve().parent
BUNDLED_IA = HERE / 'resources' / 'CAFA5_IA.txt'
BUNDLED_SHA = '9612326576384847c02ab08a5e9ea0558766a6ce3ec076a1664f975344cf498f'
GROUPS = ('all', '1-5', '6-9')
STAT_KEYS = ('task','method','group','state','wfmax_pct','threshold','wprecision_pct','wrecall_pct',
             'at_all_threshold','wf_at_all_threshold_pct','n_gt_proteins','n_positive_ia_gold_proteins',
             'n_weighted_predictions_proteins_at_peak','coverage_at_peak','n_go','n_test_positive_go',
             'n_go_ia_missing','n_go_ia_zero','n_go_ia_positive','n_positive_pairs_ia_missing',
             'n_positive_pairs_ia_zero','n_positive_pairs_ia_positive')
CURVE_KEYS = ('task','method','group','threshold','wprecision_pct','wrecall_pct','wf_pct',
              'n_predicted_proteins','n_gt_proteins')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_ia(path):
    result = {}
    with Path(path).open(encoding='utf-8-sig') as source:
        for lineno, line in enumerate(source, 1):
            line = line.partition('#')[0].strip()
            if not line:
                continue
            fields = line.split()
            if len(fields) != 2 or not re.fullmatch(r'GO:\d{7}', fields[0]):
                raise ValueError(f'{path}:{lineno}: expected GO:0000000 and numeric IA')
            term, value = fields[0], float(fields[1])
            if not np.isfinite(value) or value < 0 or term in result:
                raise ValueError(f'{path}:{lineno}: duplicated GO or invalid IA for {term}')
            result[term] = value
    if not result:
        raise ValueError(f'{path}: empty IA table')
    sha = digest(path)
    if Path(path).resolve() == BUNDLED_IA.resolve() and sha != BUNDLED_SHA:
        raise ValueError('Bundled CAFA5 IA hash differs; pass an explicit --ia file to change IA source')
    return result, sha


def read_weights(go_ids, ia, missing_policy):
    known = np.array([go in ia for go in go_ids], dtype=bool)
    if not known.any():
        raise ValueError('No matching GO IDs between frozen vocabulary and IA')
    if missing_policy == 'error' and not known.all():
        examples = [go_ids[i] for i in np.flatnonzero(~known)[:6]]
        raise ValueError(f'Missing IA for {sum(~known)} GO columns, e.g. {examples}')
    weights = np.array([ia.get(go, 0.) for go in go_ids], dtype=np.float64)
    return weights, known


def write_tsv(path, fields, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ('NA' if row[k] is None else row[k]) for k in fields})


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def threshold_grid(grid):
    if grid == 'si100':
        return np.arange(1, 101, dtype=np.float64) / 100, True
    if grid == 'cafa99':
        return np.arange(.01, 1, .01, dtype=np.float64), True
    if grid == 'v096':
        return np.arange(1001, dtype=np.float64) / 1000, False
    raise ValueError(f'Unknown grid: {grid}')


def group_mask(group, counts):
    if group == 'all':
        return np.ones(len(counts), bool)
    if group == '1-5':
        return (counts >= 1) & (counts <= 5)
    if group == '6-9':
        return (counts >= 6) & (counts <= 9)
    raise ValueError(f'Unknown group: {group}')


def evaluate(task, method, labels, scores, go_ids, counts, weights, known, grid):
    thresholds, inclusive = threshold_grid(grid)
    counts = np.asarray(counts)
    if counts.dtype.kind not in 'iu' or np.any(counts < 0) or counts.shape != (len(go_ids),):
        raise ValueError('Expected frozen integer train-core counts on the GO axis')
    positive = labels.sum(axis=0, dtype=np.int64)
    summary, curves = [], []
    all_peak = None
    for group in GROUPS:
        mask = group_mask(group, counts)
        c = weighted_curve(labels, scores, weights, thresholds, mask, inclusive=inclusive)
        has_gold = c['n_positive_weight_gold'] > 0
        peak = int(np.argmax(c['f1'])) if has_gold else None
        if group == 'all':
            all_peak = peak
        def at_peak(key):
            return float(c[key][peak] * 100) if has_gold else None
        valid_all = all_peak is not None and has_gold
        row = dict(task=task,method=method,group=group,state='ok' if has_gold else 'no_positive_IA_gold',
                   wfmax_pct=at_peak('f1'),threshold=float(thresholds[peak]) if has_gold else None,
                   wprecision_pct=at_peak('precision'),wrecall_pct=at_peak('recall'),
                   at_all_threshold=float(thresholds[all_peak]) if valid_all else None,
                   wf_at_all_threshold_pct=float(c['f1'][all_peak]*100) if valid_all else None,
                   n_gt_proteins=c['n_eligible'],n_positive_ia_gold_proteins=c['n_positive_weight_gold'],
                   n_weighted_predictions_proteins_at_peak=int(c['n_predicted'][peak]) if has_gold else None,
                   coverage_at_peak=float(c['n_predicted'][peak]/c['n_eligible']) if has_gold else None,
                   n_go=int(mask.sum()),n_test_positive_go=int(np.count_nonzero(positive[mask])))
        for status, slots in [('missing',~known),('zero',known & (weights == 0)),('positive',weights > 0)]:
            row['n_go_ia_' + status] = int((mask & slots).sum())
            row['n_positive_pairs_ia_' + status] = int(positive[mask & slots].sum())
        summary.append(row)
        for i, t in enumerate(thresholds):
            curves.append(dict(task=task,method=method,group=group,threshold=float(t),
                               wprecision_pct=float(c['precision'][i]*100) if has_gold else None,
                               wrecall_pct=float(c['recall'][i]*100) if has_gold else None,
                               wf_pct=float(c['f1'][i]*100) if has_gold else None,
                               n_predicted_proteins=int(c['n_predicted'][i]),n_gt_proteins=c['n_eligible']))
    return summary, curves


def ia_axis_rows(go_ids, weights, known, counts, positive):
    for i, go in enumerate(go_ids):
        status = 'missing' if not known[i] else ('explicit_zero' if weights[i] == 0 else 'positive')
        yield dict(go_idx=i, go_id=go, ia_status=status, effective_ia=weights[i],
                   train_core_count=int(counts[i]), test_positive_count=int(positive[i]))


IA_KEYS = ('go_idx','go_id','ia_status','effective_ia','train_core_count','test_positive_count')
