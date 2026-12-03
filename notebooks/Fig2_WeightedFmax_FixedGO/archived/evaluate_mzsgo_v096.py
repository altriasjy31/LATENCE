#!/usr/bin/env python3
"""Evaluate saved MZSGO full-axis ind_test scores using the shared LATENCE v096 metrics.

From the project root after exporting the requested aspects:
    python notebooks/evaluate_mzsgo_v096.py --task mf
    python notebooks/evaluate_mzsgo_v096.py --task all
"""
import argparse
import json
import pickle
import tempfile
from pathlib import Path

import numpy as np

import evaluate_engine_v096 as common

METHOD = 'MZSGO'
FILES = ('protein_ids.txt', 'go_ids.txt', 'probabilities.npy', 'go_supported.npy',
         'go_coverage.tsv', 'feature_coverage.tsv')


def load_scores(folder, task, ids, terms, metadata_hash, contract):
    manifest = common.read_json(common.checked_file(folder / 'manifest.json'))
    expected = {'schema': 'mzsgo-v096-closed-export-v1', 'complete': True, 'method': METHOD,
                'task': task, 'cohort': 'ind_test', 'metadata_sha256': metadata_hash,
                'shape': [len(ids), len(terms)]}
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f'{folder}: export {key} differs from the current evaluation')
    for key in ('go_registry_sha256', 'task_vocabulary_sha256', 'core_frequency_sha256',
                'seen_task_mask_sha256', 'unified_dataset_manifest_sha256'):
        if manifest['task_contract'][key] != contract[key]:
            raise ValueError(f'{folder}: mismatched v096 {key}')
    for name in FILES:
        digest = manifest['sha256'][name]
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f'{folder}: missing export SHA256 for {name}')
        common.checked_file(folder / name, digest)
    for name, axis in [('protein_ids.txt', ids), ('go_ids.txt', terms)]:
        if (folder / name).read_text(encoding='utf-8').splitlines() != list(axis):
            raise ValueError(f'{folder / name}: identities or ordering differ from v096')
    scores = np.load(folder / 'probabilities.npy', mmap_mode='r', allow_pickle=False)
    supported = np.load(folder / 'go_supported.npy', allow_pickle=False)
    if (scores.shape != (len(ids), len(terms)) or scores.dtype != np.float32
            or supported.shape != (len(terms),) or supported.dtype != np.bool_):
        raise ValueError(f'{folder}: invalid probability matrix or GO support mask')
    if not supported.all():
        for start in range(0, len(ids), 64):
            if np.any(scores[start:start + 64, ~supported] != 0):
                raise ValueError(f'{folder}: unsupported GO columns must contain zeros in the full-axis export')
    return scores, supported, manifest


def group_masks(counts, seen):
    masks = {'all': np.ones_like(seen), 'latence_stage2_seen': seen, 'latence_stage2_unseen': ~seen}
    for (low, high), name in common.BIN_NAMES.items():
        masks[name] = counts >= low
        if high is not None:
            masks[name] &= counts <= high
    return masks


def evaluate_task(args, task, work_dir, metadata, metadata_hash, legacy, metrics, reporter):
    terms, counts, seen, contract = common.load_task_contract(
        args.project_root, task, work_dir, args.go_dir, Path(metrics.__file__))
    block = legacy._task_dict(metadata, 'ind_test', task)
    ids = [str(p) for p in block['proteins']]
    if not ids or len(set(ids)) != len(ids) or not terms or len(set(terms)) != len(terms):
        raise ValueError(f'{task}: expected nonempty unique protein and GO axes')
    field = next((k for k in ('prop_annotations', 'prop_annotation', 'annotations', 'labels') if k in block), None)
    if field is None:
        raise KeyError(f'{task}: missing LATENCE independent-test labels')
    labels = legacy._dense_labels(block[field], len(terms), len(ids))
    if contract['reference_summary_status'] == 'verified':
        ref = common.read_json(contract['reference_summary'])
        if ref['num_proteins'] != len(ids) or ref['test_positive_pairs'] != int(labels.sum()):
            raise ValueError(f'{task}: v096 reference cohort or gold membership count changed')
    folder = args.export_dir / task
    scores, supported, manifest = load_scores(folder, task, ids, terms, metadata_hash, contract)
    report = reporter.summarize_predictions(labels, {METHOD: scores}, counts, seen, metrics)
    positives = labels.sum(axis=0)
    rows = common.metric_rows(task, report, METHOD)
    coverage = {}
    for name, mask in group_masks(counts, seen).items():
        mask = mask & supported
        coverage[name] = {'GO_columns_supported': int(mask.sum()),
                          'GO_columns_supported_with_test_positive': int((mask & (positives > 0)).sum()),
                          'test_positive_pairs_in_supported_GO': int(positives[mask].sum())}
    for row in rows:
        row.update(coverage[row['group']])
    report.update(schema='mzsgo-v096-closed-evaluation-v1', complete=True, task=task, method=METHOD,
                  cohort='ind_test', label_field=field, metadata_sha256=metadata_hash,
                  source_manifest=str(folder / 'manifest.json'), source_manifest_sha256=common.sha256(folder / 'manifest.json'),
                  prediction_sha256=manifest['sha256']['probabilities.npy'],
                  evaluation_report_sha256=common.sha256(Path(reporter.__file__)),
                  support_by_group=coverage,
                  score_policy='Full v096 vocabulary; unsupported OBO columns have score 0, including in macro metrics.',
                  unseen_scope='relative to LATENCE Stage2 supervision; MZSGO training exposure requires independent audit',
                  **contract)
    destination = args.output_dir / task
    destination.mkdir(parents=True, exist_ok=True)
    per_go_ap = reporter.per_go_average_precision(labels, scores)
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        stage = Path(tmp)
        common.write_tsv(stage / 'metrics.tsv', rows)
        common.write_tsv(stage / 'per_go_ap.tsv', [
            {'task': task, 'go_idx': i, 'go_id': term, 'train_core_count': int(counts[i]),
             'test_positive_count': int(positives[i]), 'latence_stage2_seen': int(seen[i]),
             'source_go_supported': int(supported[i]), 'ap': float(per_go_ap[i]) if positives[i] else None}
            for i, term in enumerate(terms)])
        (stage / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        for name in ('metrics.tsv', 'per_go_ap.tsv', 'summary.json'):
            (stage / name).replace(destination / name)
    print(f'\n===== {task.upper()} ===== {len(ids)} proteins; scored GO {int(supported.sum())}/{len(terms)}')
    common.print_metric_rows(rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=common.DEFAULT_PROJECT)
    parser.add_argument('--task', choices=('all', *common.TASKS), default='all')
    parser.add_argument('--export-dir', type=Path, help='Parent directory containing bp/, mf/, cc/ exports')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--go-dir', type=Path)
    parser.add_argument('--work-dir', action='append', default=[], metavar='TASK=DIR')
    parser.add_argument('--metadata-file', type=Path, default=common.DATA_ROOT / 'latence-dataset/unidata_with_exp_train_pseudo.pkl')
    args = parser.parse_args(argv)
    args.project_root = args.project_root.resolve()
    base = args.project_root / 'outputs/latence_nbs_eval'
    args.export_dir = (args.export_dir or base / 'mzsgo_v096_exports').resolve()
    args.output_dir = (args.output_dir or base / 'mzsgo_macro_v096').resolve()
    args.go_dir = (args.go_dir or args.metadata_file.parent).resolve()
    tasks = common.TASKS if args.task == 'all' else (args.task,)
    root = args.project_root / 'outputs/latence_nbs_experiments/v096'
    work = {t: root / (('' if t == 'bp' else t + '_') + 'esm_penultimate_single12800_scratch') for t in tasks}
    overrides = set()
    for item in args.work_dir:
        task, sep, value = item.partition('=')
        if not sep or task not in tasks or not value or task in overrides:
            parser.error('--work-dir expects a unique TASK=DIR for a requested task')
        work[task] = common.resolve(args.project_root, value)
        overrides.add(task)
    for task in tasks:
        common.checked_file(args.export_dir / task / 'manifest.json')
    nbs = args.project_root / 'nbs_models/nbs_protein_go/nbs_pg'
    reporter = common.load_macro_report(nbs / 'evaluation_report_v096.py', '_mzsgo_v096_report')
    metrics = common.load_module(nbs / 'full_task_metrics_v085.py', '_mzsgo_v096_metrics')
    legacy = common.load_module(args.project_root / 'scripts/nbs/eval_nbs_ind_test_predictions.py', '_mzsgo_v096_labels')
    metadata_hash = common.sha256(args.metadata_file)
    with args.metadata_file.open('rb') as f:
        metadata = pickle.load(f)
    rows = []
    for task in tasks:
        rows.extend(evaluate_task(args, task, work[task], metadata, metadata_hash, legacy, metrics, reporter))
    name = 'mzsgo_metrics.tsv' if args.task == 'all' else f'mzsgo_metrics_{args.task}.tsv'
    with tempfile.TemporaryDirectory(dir=args.output_dir) as tmp:
        table = Path(tmp) / name
        common.write_tsv(table, rows)
        table.replace(args.output_dir / name)
    print(f'\n完成: {args.output_dir / name}')


if __name__ == '__main__':
    main()
