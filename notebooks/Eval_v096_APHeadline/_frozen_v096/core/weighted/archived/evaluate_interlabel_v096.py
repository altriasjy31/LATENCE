#!/usr/bin/env python3
"""Evaluate saved InterLabelGO scores before the extra local GO propagation.

Place beside evaluate_engine_v096.py in LATENCE/notebooks/. Examples:
    python notebooks/evaluate_interlabel_v096.py --prediction-dir /path/to/interlabelgo
    python notebooks/evaluate_interlabel_v096.py --task bp --tsv bp=/path/to/BP/InterLabelGO.tsv
    python notebooks/evaluate_interlabel_v096.py --tsv-from-run outputs/latence_nbs_eval/interlabelgo_preprop_v096

The original TSV is preferred because it preserves protein and GO identities.
The old notebook's unpropagated *_pred_result.npy files can also be evaluated
with --input-format paired-npy --old-metadata FILE --old-terms FILE.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import evaluate_engine_v096 as common
except ModuleNotFoundError as error:
    if error.name != 'evaluate_engine_v096':
        raise
    raise SystemExit('请先将 evaluate_engine_v096.py 放在同一 notebooks/ 目录。') from error


METHOD = 'InterLabelGO_preprop'


def test_labels(metadata, task, num_go, legacy):
    block = legacy._task_dict(metadata, 'ind_test', task)
    ids = [str(p) for p in block['proteins']]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError(f'{task}: empty or duplicate protein identities')
    field = next((k for k in ('prop_annotations', 'prop_annotation', 'annotations', 'labels')
                  if k in block), None)
    if field is None:
        raise KeyError(f'{task}: missing independent-test labels')
    return ids, legacy._dense_labels(block[field], num_go, len(ids)), field


def read_raw_tsv(path, ids, go_ids, labels):
    """Reproduce the old notebook's ID alignment and absent-score zero fill."""
    row_index = {p: i for i, p in enumerate(ids)}
    col_index = {g: i for i, g in enumerate(go_ids)}
    if len(col_index) != len(go_ids):
        raise ValueError('Duplicate target GO IDs')
    scores = np.zeros(labels.shape, dtype=np.float32)
    present = np.zeros(labels.shape, dtype=bool)
    proteins, terms = set(), set()
    duplicates, outside_pairs = 0, 0
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        if not {'EntryID', 'term', 'score'} <= set(reader.fieldnames or []):
            raise ValueError(f'{path}: expected EntryID, term, score TSV columns')
        for row in reader:
            p, g = row['EntryID'].strip(), common.normalize_go(row['term'])
            value = float(row['score'])
            if not p or not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'{path}:{reader.line_num}: invalid prediction record')
            proteins.add(p)
            terms.add(g)
            if p not in row_index or g not in col_index:
                outside_pairs += 1
                continue
            i, j = row_index[p], col_index[g]
            if present[i, j]:
                if scores[i, j] != np.float32(value):
                    raise ValueError(f'{path}:{reader.line_num}: conflicting duplicate score for {p}/{g}')
                duplicates += 1
            scores[i, j] = value
            present[i, j] = True
    missing, extra = set(ids) - proteins, proteins - set(ids)
    if missing or extra:
        raise ValueError(f'{path}: protein set differs (missing={len(missing)}, extra={len(extra)}); '
                         'check the original test split and ID mapping')
    coverage = {
        'source_go_terms': len(terms),
        'source_go_terms_in_latence': len(terms & set(go_ids)),
        'source_go_terms_outside_latence': len(terms - set(go_ids)),
        'observed_target_pairs': int(present.sum()),
        'missing_target_pairs': int(present.size - present.sum()),
        'observed_test_positive_pairs': int((present & labels).sum()),
        'duplicate_identical_target_records': duplicates,
        'records_outside_target_axis': outside_pairs,
        'absent_score_policy': 'zero fill (original notebook behavior)',
    }
    print(f"  原始 TSV GO={len(terms)}, 与固定词表交集={coverage['source_go_terms_in_latence']}", flush=True)
    return scores, coverage, present.any(axis=0)


def read_paired_npy(path, ids, go_ids, labels, old_metadata, old_terms, task, legacy):
    """Check both historical axes and the saved gold before using Cell 35 output."""
    ns = legacy._task_key(task)
    source_gos = [common.normalize_go(g) for g in old_terms[ns]]
    source_ids, source_gold, _ = test_labels(old_metadata, task, len(source_gos), legacy)
    if len(set(source_gos)) != len(source_gos):
        raise ValueError(f'{task}: duplicate GO identities in source vocabulary')
    if set(ids) != set(source_ids) or set(go_ids) != set(source_gos):
        raise ValueError(f'{task}: historical dataset/GO axes differ; recover original raw TSV')
    paired = np.load(path, mmap_mode='r', allow_pickle=False)
    if paired.shape != (2, len(source_ids), len(source_gos)):
        raise ValueError(f'{path}: expected shape [2, {len(source_ids)}, {len(source_gos)}]')
    if not np.array_equal(paired[0], source_gold):
        raise ValueError(f'{path}: saved gold differs from the historical metadata')
    ri = {p: i for i, p in enumerate(source_ids)}
    ci = {g: i for i, g in enumerate(source_gos)}
    rows = [ri[p] for p in ids]
    columns = [ci[g] for g in go_ids]
    if not np.array_equal(paired[0][np.ix_(rows, columns)], labels):
        raise ValueError(f'{path}: saved gold differs from current LATENCE metadata')
    scores = np.asarray(paired[1][np.ix_(rows, columns)])
    coverage = {'source_go_terms': len(source_gos),
                'nonzero_score_columns': int(np.any(scores != 0, axis=0).sum()),
                'original_tsv_coverage_status': 'unavailable_from_aligned_matrix',
                'absent_score_policy': 'as saved by original unpropagated alignment'}
    return scores, coverage, None


def previous_tsv(run_dir, task):
    summary_path = run_dir / task / 'summary.json'
    record = common.read_json(common.checked_file(summary_path))
    if (record.get('complete') is not True or record.get('task') != task
            or record.get('model') != METHOD or record.get('cohort') != 'ind_test'
            or record.get('prediction_input_format') != 'tsv'
            or record.get('local_extra_propagation') is not False):
        raise ValueError(f'{summary_path}: 需要该任务已完成的 InterLabelGO preprop 原始 TSV 评估记录')
    source = record.get('prediction_source')
    digest = record.get('prediction_sha256')
    if (not isinstance(source, str) or not Path(source).is_absolute()
            or not isinstance(digest, str) or len(digest) != 64
            or any(c not in '0123456789abcdef' for c in digest)):
        raise ValueError(f'{summary_path}: 缺少有效的原始 TSV 绝对路径或 SHA256')
    return Path(source), digest


def score_path(args, task):
    if task in args.tsv_paths:
        path = args.tsv_paths[task]
    elif args.prediction_dir is not None:
        names = ([f'{task}_InterLabelGO(1).tsv', f'{task}_InterLabelGO.tsv']
                 if args.input_format == 'tsv' else [f'{task}_pred_result.npy'])
        candidates = [args.prediction_dir / name for name in names]
        existing = [p for p in candidates if p.is_file()]
        if len(existing) != 1:
            raise FileNotFoundError(f'{task}: expected exactly one of {candidates}; use --tsv {task}=PATH '
                                    'for original TSV, or recover the pre-propagation cache')
        path = existing[0]
    else:
        raise FileNotFoundError(f'{task}: missing saved predictions; provide --prediction-dir or --tsv {task}=PATH')
    if not path.is_file():
        raise FileNotFoundError(f'{task}: 缺少预测文件 {path}。先确认旧预测文件及导出来源。')
    if args.input_format == 'tsv' and path.suffix.lower() != '.tsv':
        raise ValueError(f'{path}: expected the original pre-propagation TSV')
    return path.resolve()


def metric_rows(task, report):
    return common.metric_rows(task, report, method=METHOD)


def evaluate_task(args, task, work_dir, metadata, old_metadata, old_terms, legacy, report_module, metrics):
    print(f'\n===== {task.upper()} =====', flush=True)
    go_ids, counts, seen, provenance = common.load_task_contract(
        args.project_root, task, work_dir, args.go_dir, Path(metrics.__file__))
    ids, labels, label_key = test_labels(metadata, task, len(go_ids), legacy)
    path = score_path(args, task)
    if args.input_format == 'tsv':
        scores, coverage, source_support = read_raw_tsv(path, ids, go_ids, labels)
    else:
        scores, coverage, source_support = read_paired_npy(
            path, ids, go_ids, labels, old_metadata, old_terms, task, legacy)
    metrics._validate(labels, scores)
    if provenance['reference_summary_status'] == 'verified':
        reference = common.read_json(provenance['reference_summary'])
        if (reference['num_proteins'] != len(ids)
                or reference['test_positive_pairs'] != int(labels.sum())):
            raise ValueError(f'{task}: reference v096 summary uses a different test split')
    print(f'  已核验 {len(ids)} proteins × {len(go_ids)} columns', flush=True)
    report = report_module.summarize_predictions(labels, {METHOD: scores}, counts, seen, metrics)
    report.update(schema='interlabelgo-v096-preprop-evaluation-v1', complete=True, task=task,
                  model=METHOD, cohort='ind_test', prediction_source=str(path),
                  prediction_sha256=(getattr(args, 'prediction_hashes', {}).get(task) or common.sha256(path)),
                  label_field=label_key,
                  metadata_path=str(args.metadata_file), metadata_sha256=args.metadata_sha256,
                  evaluation_report_sha256=common.sha256(Path(report_module.__file__)),
                  local_extra_propagation=False, raw_model_variant_status='not_yet_verified',
                  requested_model_variant='ESM-2-3B', prediction_input_format=args.input_format,
                  coverage=coverage, unseen_scope='LATENCE Stage2 supervision definition', **provenance)
    if args.input_format == 'paired-npy':
        report['historical_axes'] = {'metadata': str(args.old_metadata), 'terms': str(args.old_terms),
                                     'metadata_sha256': args.old_metadata_sha256,
                                     'terms_sha256': args.old_terms_sha256}
    rows = metric_rows(task, report)
    destination = args.output_dir / task
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        stage = Path(temp)
        common.write_tsv(stage / 'metrics.tsv', rows)
        ap = report_module.per_go_average_precision(labels, scores)
        positives = labels.sum(axis=0)
        common.write_tsv(stage / 'per_go_ap.tsv', [
            {'task': task, 'go_idx': i, 'go_id': g, 'train_core_count': int(counts[i]),
             'test_positive_count': int(positives[i]), 'latence_stage2_seen': int(seen[i]),
             'ap': float(ap[i]) if np.isfinite(ap[i]) else None,
             'source_tsv_go_supported': int(source_support[i]) if source_support is not None else None}
            for i, g in enumerate(go_ids)
        ])
        thresholds = metrics._thresholds(.001)
        f1, precision, recall, _ = metrics._protein_curve(labels, scores, thresholds)
        common.write_tsv(stage / 'protein_pr_curve.tsv', [
            {'threshold': float(t), 'precision': 100 * float(p), 'recall': 100 * float(r),
             'fscore': 100 * float(f)} for t, p, r, f in zip(thresholds, precision, recall, f1)
        ])
        (stage / 'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                      allow_nan=False) + '\n', encoding='utf-8')
        for name in ('metrics.tsv', 'per_go_ap.tsv', 'protein_pr_curve.tsv', 'summary.json'):
            (stage / name).replace(destination / name)
    common.print_metric_rows(rows)
    return rows


def task_paths(parser, values):
    paths = {}
    for spec in values:
        task, sep, path = spec.partition('=')
        if task not in common.TASKS or not sep or not path or task in paths:
            parser.error('Use unique assignments bp=PATH, mf=PATH, cc=PATH')
        paths[task] = Path(path).resolve()
    return paths


def load_pickle(path):
    with common.checked_file(path).open('rb') as stream:
        return pickle.load(stream)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=common.DEFAULT_PROJECT)
    parser.add_argument('--metadata-file', type=Path, default=common.DATA_ROOT / 'latence-dataset/unidata_with_exp_train_pseudo.pkl')
    parser.add_argument('--go-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--task', choices=('all', *common.TASKS), default='all')
    parser.add_argument('--work-dir', action='append', default=[], metavar='TASK=PATH')
    parser.add_argument('--prediction-dir', type=Path)
    parser.add_argument('--tsv', action='append', default=[], metavar='TASK=PATH')
    parser.add_argument('--tsv-from-run', type=Path, metavar='DIR',
                        help='Reuse each original TSV identified by DIR/<task>/summary.json and its SHA256')
    parser.add_argument('--input-format', choices=('tsv', 'paired-npy'), default='tsv')
    parser.add_argument('--old-metadata', type=Path)
    parser.add_argument('--old-terms', type=Path)
    args = parser.parse_args(argv)
    args.project_root = args.project_root.resolve()
    args.go_dir = (args.go_dir or args.metadata_file.parent).resolve()
    args.output_dir = (args.output_dir or args.project_root / 'outputs/latence_nbs_eval/interlabelgo_preprop_v096').resolve()
    args.tsv_paths = task_paths(parser, args.tsv)
    if args.tsv_from_run is not None and (args.prediction_dir is not None or args.tsv_paths
            or args.input_format != 'tsv' or args.old_metadata is not None or args.old_terms is not None):
        parser.error('--tsv-from-run takes an existing preprop TSV run and cannot be combined with other prediction inputs')
    if args.input_format == 'paired-npy' and (args.old_metadata is None or args.old_terms is None or args.tsv_paths):
        parser.error('paired-npy requires the Cell 35 prediction directory plus --old-metadata and --old-terms')

    tasks = common.TASKS if args.task == 'all' else (args.task,)
    args.prediction_hashes = {}
    for task in tasks:
        expected = None
        if args.tsv_from_run is not None:
            args.tsv_paths[task], expected = previous_tsv(args.tsv_from_run, task)
        path = score_path(args, task)
        digest = common.sha256(path)
        if expected is not None and digest != expected:
            raise ValueError(f'{task}: 原始 TSV 的 SHA256 与旧评估记录不一致: {path}')
        args.prediction_hashes[task] = digest
        args.tsv_paths[task] = path
    work_root = args.project_root / 'outputs/latence_nbs_experiments/v096'
    work_dirs = {task: work_root / (('' if task == 'bp' else task + '_') +
                                  'esm_penultimate_single12800_scratch') for task in common.TASKS}
    work_dirs.update(task_paths(parser, args.work_dir))

    nbs = args.project_root / 'nbs_models/nbs_protein_go/nbs_pg'
    legacy = common.load_module(args.project_root / 'scripts/nbs/eval_nbs_ind_test_predictions.py', '_interlabel_eval_legacy')
    report_module = common.load_macro_report(nbs / 'evaluation_report_v096.py', '_interlabel_eval_report')
    metrics = common.load_module(nbs / 'full_task_metrics_v085.py', '_interlabel_eval_metrics')
    metadata = load_pickle(args.metadata_file)
    args.metadata_sha256 = common.sha256(args.metadata_file)
    old_metadata, old_terms = None, None
    if args.input_format == 'paired-npy':
        old_metadata, old_terms = load_pickle(args.old_metadata), load_pickle(args.old_terms)
        args.old_metadata_sha256, args.old_terms_sha256 = common.sha256(args.old_metadata), common.sha256(args.old_terms)

    all_rows = []
    for task in tasks:
        all_rows.extend(evaluate_task(args, task, work_dirs[task], metadata, old_metadata, old_terms,
                                      legacy, report_module, metrics))
    name = 'interlabelgo_metrics.tsv' if args.task == 'all' else f'interlabelgo_metrics_{args.task}.tsv'
    with tempfile.TemporaryDirectory(dir=args.output_dir) as temp:
        path = Path(temp) / name
        common.write_tsv(path, all_rows)
        path.replace(args.output_dir / name)
    print(f'\n完成: {args.output_dir / name}')
    print('提醒: 仍需核验旧 TSV 或缓存对应的 InterLabelGO 模型与 ESM-2-3B 配置及训练划分。')


if __name__ == '__main__':
    main()
