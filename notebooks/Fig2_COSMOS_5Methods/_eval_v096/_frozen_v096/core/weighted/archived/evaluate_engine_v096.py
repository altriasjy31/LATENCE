#!/usr/bin/env python3
"""Evaluate the existing ENGINE independent-test predictions with LATENCE v096.

Place this file in latence-project/notebooks/ and run from the project root:
    python notebooks/evaluate_engine_v096.py
In a notebook, use %run notebooks/evaluate_engine_v096.py (from the root).

Workflow: inspect the external source and its existing results, export scores
only if they are missing, evaluate the saved scores, then design figures from
the evaluated results. This file covers the evaluation stage only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import pickle
import re
import sys
import tempfile
from pathlib import Path

import numpy as np


DATA_ROOT = Path('/home/dataset-assist-0/datafile')
DEFAULT_PROJECT = Path(__file__).resolve().parent.parent
TASKS = ('bp', 'mf', 'cc')
METHOD = 'ENGINE'
BIN_NAMES = {(0, 0): 'zero', (1, 5): 'rare_le5', (1, 9): 'rare',
             (10, 99): 'medium', (100, 999): 'high', (1000, None): 'very_high'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def resolve(base, path):
    return (Path(base) / Path(path)).resolve()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None or not path.is_file():
        raise FileNotFoundError(f'需要补充 LATENCE 指标源码: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_macro_report(path, name):
    module = load_module(path, name)
    if not hasattr(module, 'MACRO_FMAX_DEFINITION'):
        raise RuntimeError(f'请先更新支持 Macro-Fmax 的 v096 评估模块 {path}')
    return module


def checked_file(path, expected=None):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if expected is not None and sha256(path) != expected:
        raise ValueError(f'SHA256 mismatch: {path}')
    return path


def normalize_go(value):
    match = re.fullmatch(r'GO[:_](\d{7})', str(value).strip(), re.I)
    if not match:
        raise ValueError(f'Invalid GO identifier: {value!r}')
    return 'GO:' + match[1]


def load_task_contract(project, task, work_dir, go_dir, metric_path):
    config_path = checked_file(work_dir / 'resolved_config.json')
    config = read_json(config_path)
    if config['task'] != task:
        raise ValueError(f'Wrong task in {config_path}: {config["task"]}')
    manifest_path = resolve(project, config['data']['unified_dataset_manifest'])
    manifest = read_json(checked_file(manifest_path,
        config.get('v096_experiment', {}).get('unified_dataset_manifest_sha256')))
    if manifest.get('complete') is not True or manifest.get('task') != task:
        raise ValueError(f'Incomplete or wrong-task unified dataset: {manifest_path}')

    def manifest_array(key):
        name = manifest['files'][key]
        path = checked_file(resolve(manifest_path.parent, name), manifest['hashes'][name])
        return np.load(path, allow_pickle=False)

    counts = manifest_array('core_counts')
    seen = manifest_array('seen_task_mask')
    num_go = int(manifest['num_task_go'])
    if (counts.shape != (num_go,) or counts.dtype.kind not in 'iu'
            or np.any(counts < 0) or seen.shape != counts.shape or seen.dtype != np.bool_):
        raise ValueError(f'{task}: invalid frequency or supervision axis')

    registry = manifest['sources']['task_registry']
    registry_path = checked_file(resolve(project, registry['path']), registry['sha256'])
    with registry_path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream, delimiter='\t'))
    if len(rows) != num_go or any(int(row['go_idx']) != i for i, row in enumerate(rows)):
        raise ValueError(f'{task}: GO registry columns differ from the manifest')
    go_ids = [normalize_go(row.get('input_go_id') or row['go_id']) for row in rows]
    go_path = checked_file(go_dir / f'go_terms_{task}.txt')
    metadata_go_ids = [normalize_go(go) for go in go_path.read_text(encoding='utf-8').split()]
    if go_ids != metadata_go_ids:
        raise ValueError(f'{task}: GO registry and original task vocabulary differ in order or membership')

    frequency_hash = hashlib.sha256(np.asarray(counts, dtype='<i8').tobytes()).hexdigest()
    seen_hash = hashlib.sha256(seen.tobytes()).hexdigest()
    metric_hash = sha256(metric_path)
    provenance = {
        'resolved_config': str(config_path),
        'unified_dataset_manifest': str(manifest_path),
        'unified_dataset_manifest_sha256': sha256(manifest_path),
        'go_registry': str(registry_path),
        'go_registry_sha256': registry['sha256'],
        'task_vocabulary_sha256': sha256(go_path),
        'core_frequency_sha256': frequency_hash,
        'seen_task_mask_sha256': seen_hash,
        'metric_kernel_sha256': metric_hash,
        'reference_summary_status': 'not_found',
    }

    summaries = list(work_dir.glob('eval_step*/full/metrics_v096/summary.json'))
    summaries = [p for p in summaries if re.fullmatch(r'eval_step\d+', p.parents[2].name)]
    if summaries:
        reference_path = max(summaries, key=lambda p: int(p.parents[2].name[9:]))
        reference = read_json(reference_path)
        expected = {'task': task, 'num_GO_columns': num_go,
                    'core_frequency_sha256': frequency_hash,
                    'seen_task_mask_sha256': seen_hash, 'metric_kernel_sha256': metric_hash}
        differences = [key for key, value in expected.items() if reference.get(key) != value]
        if reference.get('complete') is not True or differences:
            raise ValueError(f'{task}: reference v096 summary differs: {differences}; {reference_path}')
        provenance.update(reference_summary_status='verified', reference_summary=str(reference_path),
                          reference_summary_sha256=sha256(reference_path))
    else:
        print(f'  提醒: {task} 未找到 v096 summary.json，已核验冻结数据文件；后续可补核 summary 哈希。')
    return go_ids, counts, seen, provenance


def load_aligned_predictions(prediction_path, block, num_go, legacy, metrics):
    ids = [str(p) for p in block['proteins']]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate protein IDs in LATENCE metadata')
    label_key = next((key for key in ('prop_annotations', 'prop_annotation', 'annotations', 'labels')
                      if key in block), None)
    if label_key is None:
        raise KeyError('Independent-test annotation field is missing')
    labels = legacy._dense_labels(block[label_key], num_go, len(ids))

    # This is the already inspected, trusted lab-generated pickle (ID, score, gold).
    if not prediction_path.is_file():
        raise FileNotFoundError(f'缺少既有 ENGINE 预测结果: {prediction_path}。请先补齐既有预测文件或核查此前导出代码。')
    with prediction_path.open('rb') as stream:
        records = pickle.load(stream)
    by_id = {}
    for protein, score, gold in records:
        protein = str(protein)
        if protein in by_id:
            raise ValueError(f'Duplicate ENGINE protein: {protein}')
        by_id[protein] = (np.asarray(score), np.asarray(gold))
    missing, extra = set(ids) - by_id.keys(), by_id.keys() - set(ids)
    if missing or extra:
        raise ValueError(f'Protein sets differ: missing={len(missing)}, extra={len(extra)}')

    for i, protein in enumerate(ids):
        prediction, gold = by_id[protein]
        if prediction.shape != (num_go,) or gold.shape != (num_go,):
            raise ValueError(f'Wrong GO dimension for {protein}')
        if not np.array_equal(gold, labels[i]):
            raise ValueError(f'ENGINE and LATENCE gold vectors differ for {protein}')
    probabilities = np.stack([by_id[protein][0] for protein in ids])
    metrics._validate(labels, probabilities)
    return ids, labels, probabilities, label_key


def metric_rows(task, report, method=METHOD):
    def row(group, values, low=None, high=None):
        result = {'method': method, 'task': task, 'cohort': 'ind_test', 'group': group,
                  'train_core_count_min': low, 'train_core_count_max': high}
        for field in ('GO_columns', 'GO_columns_with_test_positive', 'test_positive_pairs',
                      'fmax', 'micro_ap', 'macro_ap', 'precision', 'recall', 'threshold',
                      'protein_fmax_eligible'):
            result[field] = values.get(field)
        result['macro_fmax'] = values['macro_fmax']
        result['macro_fmax_threshold'] = values['macro_fmax_threshold']
        return result

    rows = [row('all', report['methods'][method])]
    for item in report['frequency_strata']:
        low, high = item['train_core_count_min'], item['train_core_count_max']
        rows.append(row(BIN_NAMES[(low, high)], item['methods'][method], low, high))
    for name, item in report['supervision_subsets'].items():
        rows.append(row(f'latence_stage2_{name}', item['methods'][method]))
    return rows


def print_metric_rows(rows):
    for row in rows:
        if row['group'] in ('all', 'rare_le5', 'rare', 'medium', 'zero'):
            print(f"  {row['group']:>10}  Macro-Fmax={row['macro_fmax']}  "
                  f"t_macro={row['macro_fmax_threshold']}  Macro-AP={row['macro_ap']}  "
                  f"Protein-Fmax={row['fmax']}  Micro-AP={row['micro_ap']}")


def write_tsv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def evaluate_task(args, task, work_dir, metadata, legacy, report_module, metrics):
    print(f'\n===== {task.upper()} =====', flush=True)
    go_ids, counts, seen, provenance = load_task_contract(
        args.project_root, task, work_dir, args.go_dir, Path(metrics.__file__))
    block = legacy._task_dict(metadata, 'ind_test', task)
    prediction_path = args.engine_dir / f'infer_{task}' / f'predictions_{task}.pkl'
    ids, labels, probabilities, label_key = load_aligned_predictions(
        prediction_path, block, len(go_ids), legacy, metrics)
    if provenance['reference_summary_status'] == 'verified':
        reference = read_json(provenance['reference_summary'])
        if (reference['num_proteins'] != len(ids)
                or reference['test_positive_pairs'] != int(labels.sum())):
            raise ValueError(f'{task}: v096 summary uses a different test cohort or positive label count')
    print(f'  已核验 {len(ids)} proteins × {len(go_ids)} columns；真实标签逐行一致。', flush=True)

    report = report_module.summarize_predictions(labels, {METHOD: probabilities}, counts, seen, metrics)
    report.update(schema='engine-v096-external-evaluation-v1', complete=True, task=task,
                  model=METHOD, cohort='ind_test', prediction_source=str(prediction_path),
                  prediction_sha256=sha256(prediction_path), label_field=label_key,
                  metadata_path=str(args.metadata_file), metadata_sha256=args.metadata_sha256,
                  evaluation_report_sha256=sha256(Path(report_module.__file__)),
                  protein_identity='complete ID set; reordered to LATENCE metadata',
                  gold_identity='all rows identical in original task-column order',
                  engine_training_split_status='not_yet_verified',
                  engine_score_source='saved retrained ENGINE sigmoid probabilities',
                  unseen_scope='relative to LATENCE Stage2 supervision; ENGINE label exposure unverified',
                  **provenance)
    rows = metric_rows(task, report)

    destination = args.output_dir / task
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        stage = Path(temp)
        write_tsv(stage / 'metrics.tsv', rows)
        # Preserve numerical data needed for later figures, using the same kernels.
        per_go = report_module.per_go_average_precision(labels, probabilities)
        positive_counts = labels.sum(axis=0)
        write_tsv(stage / 'per_go_ap.tsv', [
            {'task': task, 'go_idx': i, 'go_id': go, 'train_core_count': int(counts[i]),
             'test_positive_count': int(positive_counts[i]), 'latence_stage2_seen': int(seen[i]),
             'ap': float(per_go[i]) if np.isfinite(per_go[i]) else None}
            for i, go in enumerate(go_ids)
        ])
        thresholds = metrics._thresholds(.001)
        f1, precision, recall, _ = metrics._protein_curve(labels, probabilities, thresholds)
        write_tsv(stage / 'protein_pr_curve.tsv', [
            {'threshold': float(t), 'precision': 100 * float(p), 'recall': 100 * float(r),
             'fscore': 100 * float(f)} for t, p, r, f in zip(thresholds, precision, recall, f1)
        ])
        (stage / 'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                        allow_nan=False) + '\n', encoding='utf-8')
        for filename in ('metrics.tsv', 'per_go_ap.tsv', 'protein_pr_curve.tsv', 'summary.json'):
            (stage / filename).replace(destination / filename)
    print_metric_rows(rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=DEFAULT_PROJECT)
    parser.add_argument('--engine-dir', type=Path, default=DATA_ROOT / 'wangziwen/ENGINE/output-old')
    parser.add_argument('--metadata-file', type=Path, default=DATA_ROOT / 'latence-dataset/unidata_with_exp_train_pseudo.pkl')
    parser.add_argument('--go-dir', type=Path, default=None, help='Defaults to the metadata directory')
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--task', choices=('all', *TASKS), default='all')
    parser.add_argument('--work-dir', action='append', default=[], metavar='TASK=PATH',
                        help='Override an aspect experiment directory; repeat if needed')
    args = parser.parse_args(argv)
    args.project_root = args.project_root.resolve()
    args.go_dir = (args.go_dir or args.metadata_file.parent).resolve()
    args.output_dir = (args.output_dir or args.project_root / 'outputs/latence_nbs_eval/engine_v096').resolve()
    work_root = args.project_root / 'outputs/latence_nbs_experiments/v096'
    work_dirs = {task: work_root / (('' if task == 'bp' else task + '_') +
                                  'esm_penultimate_single12800_scratch') for task in TASKS}
    for item in args.work_dir:
        task, sep, path = item.partition('=')
        if not sep or task not in TASKS or not path:
            parser.error('--work-dir expects bp=PATH, mf=PATH or cc=PATH')
        work_dirs[task] = resolve(args.project_root, path)

    nbs = args.project_root / 'nbs_models/nbs_protein_go/nbs_pg'
    legacy = load_module(args.project_root / 'scripts/nbs/eval_nbs_ind_test_predictions.py', '_engine_eval_legacy')
    report_module = load_macro_report(nbs / 'evaluation_report_v096.py', '_engine_eval_report')
    metrics = load_module(nbs / 'full_task_metrics_v085.py', '_engine_eval_metrics')
    checked_file(args.metadata_file)
    args.metadata_sha256 = sha256(args.metadata_file)
    with args.metadata_file.open('rb') as stream:
        metadata = pickle.load(stream)

    tasks = TASKS if args.task == 'all' else (args.task,)
    all_rows = []
    for task in tasks:
        all_rows.extend(evaluate_task(args, task, work_dirs[task], metadata, legacy, report_module, metrics))
    combined_name = 'engine_metrics.tsv' if args.task == 'all' else f'engine_metrics_{args.task}.tsv'
    with tempfile.TemporaryDirectory(dir=args.output_dir) as temp:
        combined = Path(temp) / combined_name
        write_tsv(combined, all_rows)
        combined.replace(args.output_dir / combined_name)
    print(f'\n完成: {args.output_dir / combined_name}')
    print('提醒: ENGINE 的训练划分与训练 GO 暴露仍需追溯；zero/seen/unseen 分组采用 LATENCE 的定义。')


if __name__ == '__main__':
    main()
