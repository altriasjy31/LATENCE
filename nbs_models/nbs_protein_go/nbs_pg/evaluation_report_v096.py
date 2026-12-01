"""Exact overall/rare/Stage2-unseen metrics for the v096 prediction artifact."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = 'nbs-v096-unified-evaluation-v1'
BINS = ((0, 0), (1, 5), (1, 9), (10, 99), (100, 999), (1000, None))
MACRO_FMAX_DEFINITION = (
    'For each method and subset, maximize the unweighted mean of per-GO F1 '
    'over GO columns with at least one test positive. Each GO uses all test '
    'proteins and the same threshold. Use strict score > threshold on the '
    'v096 float64 grid 0, 0.001, ..., 1; the first maximum wins. Report '
    'percent; an eligible term with no predictions contributes zero. Return '
    'null for the score and threshold if the subset has no eligible terms.'
)


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def per_go_average_precision(labels, probabilities, block_columns=128):
    """Return percent AP; no-positive columns are NaN, score ties stay grouped."""
    y, p = np.asarray(labels, bool), np.asarray(probabilities)
    if y.ndim != 2 or y.shape != p.shape or block_columns < 1:
        raise ValueError('AP requires matching protein-by-GO matrices')
    result = np.full(y.shape[1], np.nan, np.float64)
    eligible = np.flatnonzero(y.any(0))
    for start in range(0, len(eligible), block_columns):
        columns = eligible[start:start+block_columns]
        scores = np.asarray(p[:, columns], np.float64)
        order = np.argsort(-scores, axis=0, kind='stable')
        sorted_scores = np.take_along_axis(scores, order, axis=0)
        sorted_labels = np.take_along_axis(y[:, columns], order, axis=0)
        positives = sorted_labels.cumsum(0)
        for local, column in enumerate(columns):
            ends = np.r_[np.flatnonzero(sorted_scores[:-1, local] != sorted_scores[1:, local]), len(y)-1]
            cumulative = positives[ends, local]
            gains = np.diff(np.r_[0, cumulative])
            result[column] = 100 * np.sum(gains * cumulative / (ends+1)) / cumulative[-1]
    return result


def _macro_fmax_by_subset(labels, probabilities, masks, thresholds):
    """Accumulate each eligible GO's threshold curve into all matching subsets."""
    positives = labels.sum(axis=0, dtype=np.int64)
    eligible = np.flatnonzero(positives)
    totals = {key: np.zeros(len(thresholds), np.float64) for key in masks}
    # Reading columns in blocks also works with memory-mapped score matrices.
    # A histogram counts predictions at all thresholds in one pass per GO.
    for start in range(0, len(eligible), 128):
        cols = eligible[start:start + 128]
        for col, gold, scores in zip(cols, labels[:, cols].T, probabilities[:, cols].T):
            bins = np.searchsorted(thresholds, scores, side='left')
            all_hist = np.bincount(bins, minlength=len(thresholds) + 1)
            pos_hist = np.bincount(bins[gold], minlength=len(thresholds) + 1)
            predicted = len(gold) - np.cumsum(all_hist[:-1], dtype=np.int64)
            tp = positives[col] - np.cumsum(pos_hist[:-1], dtype=np.int64)
            term_f1 = (2.0 * tp) / (positives[col] + predicted)
            for key, mask in masks.items():
                if mask[col]:
                    totals[key] += term_f1
    result = {}
    for key, mask in masks.items():
        size = np.count_nonzero(mask[eligible])
        if size:
            best = int(np.argmax(totals[key]))
            result[key] = (float(100 * totals[key][best] / size), float(thresholds[best]))
        else:
            result[key] = (None, None)
    return result


def summarize_subset(labels, probabilities, mask, metrics, per_go_ap, *, macro_result=None):
    y, p = np.asarray(labels, bool), np.asarray(probabilities)
    selected = np.asarray(mask, bool)
    if selected.shape != (y.shape[1],):
        raise ValueError('Evaluation subset must address immutable GO columns')
    positives = int(y[:, selected].sum())
    result = {'GO_columns': int(selected.sum()), 'test_positive_pairs': positives,
              'GO_columns_with_test_positive': int(np.isfinite(per_go_ap[selected]).sum())}
    if not selected.any() or positives == 0:
        result.update(fmax=None, threshold=None, precision=None, recall=None,
                      micro_ap=None, macro_ap=None, macro_fmax=None, macro_fmax_threshold=None,
                      reason='No positive test labels in this fixed subset')
        return result
    sy, sp = metrics._validate(y[:, selected], p[:, selected])
    thresholds = metrics._thresholds(.001)
    if macro_result is None:
        macro_result = _macro_fmax_by_subset(sy, sp, {'all': np.ones(sy.shape[1], bool)}, thresholds)['all']
    f1, precision, recall, eligible = metrics._protein_curve(sy, sp, thresholds)
    best = int(np.argmax(f1))
    exact = metrics._exact_micro(sy, sp)
    result.update(fmax=100*float(f1[best]), threshold=float(thresholds[best]),
                  precision=100*float(precision[best]), recall=100*float(recall[best]),
                  micro_ap=float(exact['standard_micro_ap']),
                  macro_ap=float(np.nanmean(per_go_ap[selected])),
                  macro_fmax=macro_result[0], macro_fmax_threshold=macro_result[1],
                  protein_fmax_eligible=int(eligible))
    return result


def decision_counts(labels, probabilities, mask, threshold):
    """Pair counts at one fixed global threshold, including no-positive bins."""
    y, p = np.asarray(labels, bool), np.asarray(probabilities)
    selected = np.asarray(mask, bool)
    if selected.shape != (y.shape[1],) or p.shape != y.shape:
        raise ValueError('Decision-count axes differ from the fixed GO subset')
    positives = int(y[:, selected].sum())
    if threshold is None:
        return {'threshold': None, 'tp': None, 'predicted_pairs': None,
                'test_positive_pairs': positives, 'pair_precision': None, 'pair_recall': None}
    predicted = p[:, selected] > float(threshold)
    tp = int((predicted & y[:, selected]).sum())
    count = int(predicted.sum())
    return {'threshold': float(threshold), 'tp': tp, 'true_positive_pairs': tp,
            'predicted_pairs': count, 'test_positive_pairs': positives,
            'pair_precision': 100*tp/count if count else None,
            'pair_recall': 100*tp/positives if positives else None}


def clipped_backbone_reference(probabilities, probability_clip):
    clip = float(probability_clip)
    if not np.isfinite(clip) or not 0 < clip < .5:
        raise ValueError('Loaded-backbone clipping must be finite within (0,.5)')
    values = np.asarray(probabilities, np.float32)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError('Backbone reference must contain probabilities in [0,1]')
    return np.clip(values, clip, 1-clip)


def summarize_predictions(labels, methods, counts, seen_task_mask, metrics):
    y = np.asarray(labels)
    if y.ndim != 2 or not len(y) or not ((y == 0) | (y == 1)).all():
        raise ValueError('Evaluation labels must have nonempty binary protein-by-GO shape')
    y = y.astype(bool, copy=False)
    counts, seen = np.asarray(counts), np.asarray(seen_task_mask)
    if (counts.shape != (y.shape[1],) or counts.dtype.kind not in 'iu'
            or (counts < 0).any() or seen.shape != counts.shape or seen.dtype != np.bool_):
        raise ValueError('Frequency and seen-mask axes must match immutable GO columns')
    if not methods:
        raise ValueError('At least one prediction method is required')
    result = {'num_proteins': len(y), 'num_GO_columns': y.shape[1],
              'test_positive_pairs': int(y.sum()), 'methods': {},
              'frequency_strata': [], 'supervision_subsets': {}}
    frequency_masks = {(low, high): (counts >= low) & (True if high is None else counts <= high)
                       for low, high in BINS}
    supervision_masks = {'seen': seen, 'unseen': ~seen}
    all_columns = np.ones(y.shape[1], bool)
    masks = {'all': all_columns, **frequency_masks, **supervision_masks}
    thresholds = metrics._thresholds(.001)
    per_go, macro = {}, {}
    for name, values in methods.items():
        _, probabilities = metrics._validate(y, values)
        per_go[name] = per_go_average_precision(y, probabilities)
        macro[name] = _macro_fmax_by_subset(y, probabilities, masks, thresholds)
        result['methods'][name] = summarize_subset(y, probabilities, all_columns, metrics, per_go[name],
                                                   macro_result=macro[name]['all'])
    backbone_threshold = result['methods'].get('backbone_base', {}).get('threshold')

    def subset_at_working_points(name, values, key):
        mask = masks[key]
        subset = summarize_subset(y, values, mask, metrics, per_go[name], macro_result=macro[name][key])
        subset['at_overall_fmax'] = decision_counts(y, values, mask, result['methods'][name]['threshold'])
        subset['at_backbone_overall_threshold'] = decision_counts(y, values, mask, backbone_threshold)
        return subset

    for name, values in methods.items():
        overall = result['methods'][name]
        overall['at_overall_fmax'] = decision_counts(y, values, all_columns, overall['threshold'])
        overall['at_backbone_overall_threshold'] = decision_counts(y, values, all_columns, backbone_threshold)
    for (low, high), mask in frequency_masks.items():
        result['frequency_strata'].append({
            'train_core_count_min': low, 'train_core_count_max': high,
            'GO_columns': int(mask.sum()),
            'methods': {name: subset_at_working_points(name, values, (low, high))
                        for name, values in methods.items()}})
    for name, mask in supervision_masks.items():
        result['supervision_subsets'][name] = {
            'GO_columns': int(mask.sum()),
            'methods': {method: subset_at_working_points(method, values, name)
                        for method, values in methods.items()}}
    result.update(score_unit='percent; thresholds in probability units',
                  AP_definition='exact non-interpolated average precision with grouped ties',
                  macro_AP_definition='mean per-GO AP over fixed test-positive GO columns',
                  macro_Fmax_definition=MACRO_FMAX_DEFINITION,
                  frequency_definition='training core gold membership; original protein holdout excluded; raw task columns retained',
                  frequency_bins_overlap=True,
                  frequency_strata_note='1-5 is nested in 1-9; these rows must not be added',
                  threshold_selection='descriptive subset Fmax; not deployment calibration or training label selection',
                  working_point_definition='at_overall_fmax uses each method overall threshold; at_backbone_overall_threshold uses raw backbone overall threshold; all decisions use strict >',
                  unseen_scope='Stage2 supervision holdout/natural-zero only; Stage1 exposure not excluded',
                  strict_pipeline_zero_shot_claimed=False)
    return result


def write_extended_report(args, config, data, *, saved=None):
    """Read the completed v096 export; never run another GNN forward."""
    if saved is None:
        import torch
        saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    checkpoint = Path(args.checkpoint).resolve()
    folder = Path(args.work_dir).resolve()/f"eval_step{saved['step']}"/'full'
    probability_path = folder/'nbs_ind_test_prob.f32.npy'
    manifest_path = folder/'nbs_full_task_prediction_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    input_dir = Path(args.input_dir).resolve()
    checkpoint_sha, probability_sha = _sha256(checkpoint), _sha256(probability_path)
    input_sha = _sha256(input_dir/'ind_test_input_manifest.json')
    if (manifest.get('checkpoint_sha256') != checkpoint_sha
            or manifest.get('output_probability_sha256') != probability_sha
            or manifest.get('input_manifest_sha256') != input_sha
            or manifest.get('step') != saved['step']):
        raise ValueError('Completed v096 prediction identity differs from report inputs')
    helper_path = ROOT/'scripts/nbs/diagnose_nbs_knn_v090.py'
    metrics_path = ROOT/'nbs_models/nbs_protein_go/nbs_pg/full_task_metrics_v085.py'
    helpers = _module(helper_path, '_nbs_v096_report_inputs')
    metrics = _module(metrics_path, '_nbs_v096_original_metric_kernels')
    test = helpers.load_test_inputs(input_dir, Path(args.metadata_file).resolve(), config['task'],
                                   data._signature['representation_manifest_sha256'])
    # v092's frequency reader explicitly excludes core protein holdout and
    # counts original gold memberships, including held-out GO labels for bins.
    from .evaluation_report_v092 import core_counts
    counts = core_counts(data)
    probabilities = np.load(probability_path, mmap_mode='r', allow_pickle=False)
    report = summarize_predictions(test['labels'], {'NBS_final': probabilities, 'backbone_base': test['backbone']},
                                   counts, np.asarray(data.seen_task_mask, bool), metrics)
    report.update(schema=SCHEMA, complete=True, task=config['task'],
                  checkpoint_epoch=saved['epoch'], checkpoint_step=saved['step'],
                  checkpoint_sha256=checkpoint_sha, probability_sha256=probability_sha,
                  input_manifest_sha256=input_sha, prediction_manifest_sha256=_sha256(manifest_path),
                  source_prediction=manifest,
                  backbone_reference_definition='raw saved backbone probability; comparison only, not an NBS forward logit input',
                  uses_dense_backbone_logits_in_forward=False,
                  uses_expert_probability_in_nbs_forward=False,
                  num_training_core_proteins=len(data.core_ids),
                  core_frequency_sha256=hashlib.sha256(np.asarray(counts, dtype='<i8').tobytes()).hexdigest(),
                  seen_task_mask_sha256=hashlib.sha256(np.asarray(data.seen_task_mask, bool).tobytes()).hexdigest(),
                  metric_kernel_sha256=_sha256(metrics_path),
                  evaluation_report_sha256=_sha256(__file__))
    output = folder/'metrics_v096'/'summary.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=output.parent, delete=False, encoding='utf-8') as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    try:
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'[v096 metrics] {output}', flush=True)
    return output
