"""Secondary metrics on the same frozen full-panel GO groups as the primary report."""
import csv
import json
from pathlib import Path

import numpy as np

from core import fit_train_ia
from core.weighted import eval_common
from core.weighted.weighted_metric import weighted_curve
from six_macro import _inputs, _rank_areas
from six_weighted import _auc_percent


def _validate_training_axis(audit_file, ref):
    size = 0
    with audit_file.open(encoding='utf-8', newline='') as stream:
        for i, row in enumerate(csv.DictReader(stream, delimiter='\t')):
            if (i >= len(ref.go_ids) or int(row['go_idx']) != i
                    or row['go_id'] != ref.go_ids[i]
                    or int(row['raw_core_count']) != int(ref.train_counts[i])):
                raise ValueError(f'{audit_file}: training GO or support mismatch at column {i}')
            size += 1
    if size != len(ref.go_ids):
        raise ValueError(f'{audit_file}: training GO axis length mismatch')


def _previous_fit(task, previous_run, ref):
    """Reuse a pinned six-metric run without requiring another copy of its raw inputs."""
    root = Path(previous_run)
    if not (root / 'run.json').is_file():
        return None
    run = json.loads((root / 'run.json').read_text(encoding='utf-8'))
    if run.get('schema') != 'v096_six_metrics_train_IA_v1':
        return None
    record = run.get('inputs', {}).get(task, {})
    if not record.get('ia_sha256'):
        return None
    folder = root / task / 'train_ia'
    manifest = folder / 'manifest.json'
    if record.get('ia_fit_manifest_sha256') != eval_common.digest(manifest):
        raise ValueError(f'{manifest}: training IA manifest hash differs from the previous report')
    fit = json.loads(manifest.read_text(encoding='utf-8'))
    files = fit['source_files']
    if (fit.get('schema') != 'v096_frozen_core_conditional_ia_v2' or fit.get('task') != task
            or fit.get('unit') != 'bits' or fit.get('pseudocount') != 1
            or fit.get('relations') != ['is_a', 'part_of'] or fit.get('test_labels_used') is not False
            or fit.get('weak_labels_used') is not False
            or files['unified_manifest']['sha256'] != fit_train_ia.FROZEN[task][1]
            or fit.get('ordered_raw_go_sha256') != fit_train_ia.ordered_sha(list(ref.go_ids))):
        raise ValueError(f'{manifest}: mismatch with the frozen training corpus, ontology axis or IA definition')
    if 'extra_train_annotations' in files or fit.get('n_extra_input_rows', 0) > 0:
        # The default corpus has no optional historical extra train memberships.
        return None
    ia_path = folder / 'ia.tsv'
    if (record['ia_sha256'] != fit.get('ia_sha256') or record['ia_sha256'] != eval_common.digest(ia_path)
            or fit['audit_sha256'] != eval_common.digest(folder / 'ia_audit.tsv')):
        raise ValueError(f'{folder}: training IA or training-axis audit hash mismatch')
    return ia_path


def fit_weights(task, ref, out_dir, project_root, data_root, *, ia_manifest=None, ia_obo=None,
                gg_manifest=None, extra_train_annotations=None, previous_run=None, missing_ia='report'):
    """Load verified, dataset-fitted conditional IA and align the weights to the frozen GO axis.

    out_dir is the per-aspect IA directory. Explicit training inputs force the fit/check
    on those inputs. The caller handles missing corpus files and journals the exception.
    """
    if missing_ia not in ('report', 'error'):
        raise ValueError(f'Unknown policy for missing IA: {missing_ia}')
    ia_path = None
    if previous_run and not any((ia_manifest, ia_obo, gg_manifest, extra_train_annotations)):
        ia_path = _previous_fit(task, previous_run, ref)
    source = 'reused_v096_six_metric_run' if ia_path is not None else 'fitted_train_core'
    if ia_path is None:
        ia_path = fit_train_ia.fit_for_task(task, out_dir, project_root, data_root, manifest=ia_manifest,
                                            obo=ia_obo, gg_manifest=gg_manifest,
                                            extra_train_annotations=extra_train_annotations)
    _validate_training_axis(ia_path.parent / 'ia_audit.tsv', ref)
    ia, sha = eval_common.read_ia(ia_path)
    weights, known = eval_common.read_weights(ref.go_ids, ia, missing_ia)
    # A fresh fit lives under the report's temporary staging tree until publication.
    reported_path = str(ia_path.resolve()) if source.startswith('reused') else f'{task}/{ia_path.parent.name}/{ia_path.name}'
    info = dict(source=source, ia_sha256=sha, ia_path=reported_path,
                fit_manifest_sha256=eval_common.digest(ia_path.parent / 'manifest.json'))
    return weights, known, info


def _group_mean(values, mask):
    selected = values[mask & np.isfinite(values)]
    return (float(selected.mean()) if selected.size else None), int(selected.size)


def supplement_rows(task, method, ref, scores, masks, weights=None, known=None, rank_terms=None, *,
                    grid='si100', weighted_scores=None):
    """Full-panel metrics in percent. Pass percent-scale exact (AP, ROC, PR) to reuse rankings.

    An unavailable IA file or a stratum without any positive-weight gold yields
    missing weighted values with a reason. No calls on evaluable truth yields zero.
    Optional weighted_scores supplies a separately propagated score matrix for weighted metrics.
    """
    labels, scores, counts = _inputs(ref.labels, scores, ref.train_counts)
    n_pos = labels.sum(axis=0, dtype=np.int64)
    if rank_terms is None:
        rank_terms = _rank_areas(labels, scores, n_pos)
    if len(rank_terms) != 3:
        raise ValueError('Expected three percent-scale ranking arrays (AP, ROC, PR)')
    _, roc, pr = (np.asarray(v, dtype=np.float64) for v in rank_terms)
    for values, expected in ((roc, (n_pos > 0) & (n_pos < len(labels))), (pr, n_pos > 0)):
        if (values.shape != counts.shape or not np.array_equal(np.isfinite(values), expected)
                or np.any(np.isinf(values)) or np.any(values[expected] < -1e-10)
                or np.any(values[expected] > 100. + 1e-10)):
            raise ValueError('Rank values or eligible GO axis differ from the frozen reference')
    if (weights is None) != (known is None):
        raise ValueError('Supply both IA weights and known mask, or omit both')
    if weights is not None:
        weights, known = np.asarray(weights), np.asarray(known)
        weighted_scores = scores if weighted_scores is None else np.asarray(weighted_scores)
        if weighted_scores.shape != labels.shape:
            raise ValueError('Weighted scores must match the same protein and GO axes')
        if (weights.shape != counts.shape or known.shape != counts.shape or known.dtype != bool
                or weights.dtype.kind not in 'iuf' or not np.isfinite(weights).all()
                or np.any(weights < 0) or np.any(weights[~known] != 0)):
            raise ValueError('Expected aligned finite nonnegative weights and zero weight for missing IA')
    thresholds, inclusive = eval_common.threshold_grid(grid)
    result = []
    for group, mask in masks.items():
        mask = np.asarray(mask)
        if mask.shape != counts.shape or mask.dtype != bool:
            raise ValueError(f'{group}: expected a boolean mask on the frozen GO axis')
        auroc, n_roc = _group_mean(roc, mask)
        aupr, n_pr = _group_mean(pr, mask)
        row = dict(task=task, method=method, group=group, macro_auroc_pct=auroc, macro_aupr_pct=aupr,
                   n_go_auroc=n_roc, n_go_aupr=n_pr, weighted_grid=grid,
                   wfmax_pct=None, wfmax_threshold=None, waupr_pct=None, n_gt_proteins=None,
                   n_positive_ia_gold_proteins=None, n_go_ia_missing=None, n_go_ia_zero=None,
                   n_go_ia_positive=None, weighted_status='ia_unavailable')
        if weights is not None:
            curve = weighted_curve(labels, weighted_scores, weights, thresholds, mask,
                                   inclusive=inclusive, recall_norm='gt')
            row.update(n_gt_proteins=int(curve['n_eligible']),
                       n_positive_ia_gold_proteins=int(curve['n_positive_weight_gold']),
                       n_go_ia_missing=int(np.count_nonzero(mask & ~known)),
                       n_go_ia_zero=int(np.count_nonzero(mask & known & (weights == 0))),
                       n_go_ia_positive=int(np.count_nonzero(mask & (weights > 0))),
                       weighted_status='no_positive_IA_gold')
            if curve['n_positive_weight_gold'] > 0:
                peak = int(np.argmax(curve['f1']))
                row.update(wfmax_pct=float(100. * curve['f1'][peak]),
                           wfmax_threshold=float(thresholds[peak]), waupr_pct=_auc_percent(curve)[0],
                           weighted_status='ok')
        result.append(row)
    return result
