#!/usr/bin/env python3
"""Re-evaluate native v096 NBS_final and backbone_base ind_test score exports on CPU.

Run from the project root:
    python notebooks/reevaluate_latence_v096.py --task all
    python notebooks/reevaluate_latence_v096.py --task bp --step bp=9600

By default use the largest exported step number per task. An explicit --step
selects an existing export folder. Each task/step directory also contains
per_go_ap.tsv with paired NBS_final/backbone_base AP in percent. Its signed
differences and per-group summaries use percentage points.
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_engine_v096 as common


AP_TOLERANCE = 1e-10  # percentage points


def select_export(work, requested_step):
    if requested_step is None:
        files = work.glob('eval_step*/full/nbs_full_task_prediction_manifest.json')
        steps = [int(p.parents[1].name[9:]) for p in files
                 if re.fullmatch(r'eval_step\d+', p.parents[1].name)]
        if not steps:
            raise FileNotFoundError(f'{work}: 缺少已导出的 v096 独测概率和预测 manifest。请补齐原评估导出。')
        step = max(steps)
    else:
        step = requested_step
    folder = work / f'eval_step{step}' / 'full'
    prediction_path = common.checked_file(folder / 'nbs_full_task_prediction_manifest.json')
    manifest = common.read_json(prediction_path)
    if (manifest.get('schema') != 'nbs-v096-unified-prediction-v1'
            or manifest.get('complete') is not True or manifest.get('step') != step):
        raise ValueError(f'{prediction_path}: incomplete or incompatible v096 export')
    return folder, prediction_path, manifest


def read_test_data(task, input_dir, input_manifest, metadata, num_go, legacy):
    """Use the v096 label decoder, exported protein order and raw backbone convention."""
    ids_file = common.checked_file(input_dir / 'protein_ids.txt', input_manifest['protein_ids_file_sha256'])
    ids = [line.strip() for line in ids_file.read_text(encoding='utf-8').splitlines() if line.strip()]
    block = legacy._task_dict(metadata, 'ind_test', task)
    metadata_ids = [str(p) for p in block['proteins']]
    if (input_manifest['num_proteins'] != len(ids) or not ids or len(set(ids)) != len(ids)
            or len(set(metadata_ids)) != len(metadata_ids) or set(ids) != set(metadata_ids)):
        raise ValueError(f'{task}: mismatched or duplicate independent-test protein IDs')
    label_key = next((key for key in ('prop_annotations', 'prop_annotation', 'annotations', 'labels')
                      if key in block), None)
    if label_key is None:
        raise ValueError(f'{task}: missing independent-test annotations')
    labels = legacy._dense_labels(block[label_key], num_go, len(metadata_ids))
    row_index = {protein: row for row, protein in enumerate(metadata_ids)}
    labels = labels[[row_index[p] for p in ids]]
    backbone_path = common.checked_file(input_dir / 'backbone_ind_test_prob.f16.npy',
                                        input_manifest['base_probability']['sha256'])
    backbone = np.load(backbone_path, mmap_mode='r', allow_pickle=False)
    if backbone.shape != labels.shape:
        raise ValueError(f'{task}: expected backbone shape {labels.shape}, got {backbone.shape}')
    return labels, np.clip(np.asarray(backbone, np.float32), 0., 1.), label_key


def write_paired_go_ap(stage, task, go_ids, counts, seen, labels, methods, report, report_module):
    """Export every frozen GO column and reconcile the table with the native Macro-AP."""
    positive_counts = labels.sum(axis=0, dtype=np.int64)
    eligible = positive_counts > 0
    # Use the same AP kernel as the installed v096 report. summarize_predictions
    # returns aggregates only, so repeat this per-column pass on the saved scores.
    ap = {name: report_module.per_go_average_precision(labels, scores)
          for name, scores in methods.items()}
    for name, values in ap.items():
        if (values.shape != eligible.shape or not np.isfinite(values[eligible]).all()
                or not np.isnan(values[~eligible]).all()):
            raise ValueError(f'{task}: invalid per-GO AP or eligibility for {name}')
    delta = ap['NBS_final'] - ap['backbone_base']

    # Read the frequency boundaries back from the report. In particular, 1–5
    # and 1–9 overlap; a single categorical group per GO would lose membership.
    groups = [('all', np.ones(len(go_ids), bool), report['methods'])]
    for item in report['frequency_strata']:
        low, high = item['train_core_count_min'], item['train_core_count_max']
        mask = counts >= low
        if high is not None:
            mask &= counts <= high
        groups.append((common.BIN_NAMES[(low, high)], mask, item['methods']))
    for group, mask in (('seen', seen), ('unseen', ~seen)):
        groups.append((f'latence_stage2_{group}', mask, report['supervision_subsets'][group]['methods']))

    paired = {}
    for group, mask, expected in groups:
        selected = mask & eligible
        n = int(selected.sum())
        for name, values in ap.items():
            reference = expected[name]
            mean_ap = float(values[selected].mean()) if n else None
            if (reference['GO_columns'] != int(mask.sum()) or reference['GO_columns_with_test_positive'] != n
                    or (reference['macro_ap'] is None) != (mean_ap is None)
                    or (n and not np.isclose(mean_ap, reference['macro_ap'], rtol=0, atol=AP_TOLERANCE))):
                raise ValueError(f'{task}/{group}/{name}: per-GO rows do not reproduce v096 Macro-AP')
        differences = delta[selected]
        wins = int(np.count_nonzero(differences > AP_TOLERANCE))
        losses = int(np.count_nonzero(differences < -AP_TOLERANCE))
        paired[group] = {
            'n_eligible': n, 'n_wins': wins, 'n_ties': n - wins - losses, 'n_losses': losses,
            'mean_delta_ap': float(differences.mean()) if n else None,
            'median_delta_ap': float(np.median(differences)) if n else None,
        }

    path = stage / 'per_go_ap.tsv'
    common.write_tsv(path, [
        {'task': task, 'go_idx': i, 'go_id': go_id, 'train_core_count': int(counts[i]),
         'test_positive_count': int(positive_counts[i]), 'latence_stage2_seen': int(seen[i]),
         'ap_nbs_final': float(ap['NBS_final'][i]) if eligible[i] else None,
         'ap_backbone_base': float(ap['backbone_base'][i]) if eligible[i] else None,
         'delta_ap': float(delta[i]) if eligible[i] else None}
        for i, go_id in enumerate(go_ids)
    ])
    return {'file': path.name, 'sha256': common.sha256(path), 'ap_unit': 'percent',
            'delta_ap_definition': 'NBS_final minus backbone_base, in percentage points',
            'tie_tolerance_pp': AP_TOLERANCE, 'groups': paired}


def evaluate_task(args, task, work, config, metadata_path, metadata, metadata_hash, legacy, report_module, metrics):
    folder, manifest_path, manifest = select_export(work, args.steps.get(task))
    if manifest['task'] != task or not re.fullmatch(r'[0-9a-f]{64}', manifest['checkpoint_sha256']):
        raise ValueError(f'{manifest_path}: invalid task or checkpoint identity')
    config_eval = config.get('v096_aspect_training', {}).get('evaluation', {})
    fallback = 'bp_shared_full_task_top512_v071_v2' if task == 'bp' else f'{task}_shared_full_task_top512_v096'
    default_input = args.project_root / 'outputs/latence_nbs_eval' / fallback
    input_dir = common.resolve(args.project_root, args.input_dirs.get(task) or config_eval.get('input_dir') or default_input)
    input_manifest_path = common.checked_file(input_dir / 'ind_test_input_manifest.json', manifest['input_manifest_sha256'])
    input_manifest = common.read_json(input_manifest_path)
    go_ids, counts, seen, provenance = common.load_task_contract(
        args.project_root, task, work, args.go_dir or metadata_path.parent, Path(metrics.__file__))
    if len(set(go_ids)) != len(go_ids):
        raise ValueError(f'{task}: duplicate GO IDs prevent one-to-one comparison')
    data_contract = manifest['contract']['data']
    if (input_manifest['task'] != task or input_manifest.get('mode', 'ind_test') != 'ind_test'
            or manifest['num_task_go'] != len(go_ids)
            or data_contract['v094_unified_dataset']['manifest_sha256'] != provenance['unified_dataset_manifest_sha256']):
        raise ValueError(f'{task}: selected score export, input cache and frozen task contract differ')
    signature = input_manifest.get('cache_signature', {})
    if ('go_registry_sha256' in signature
            and signature['go_registry_sha256'] != provenance['go_registry_sha256']):
        raise ValueError(f'{task}: original test GO registry differs from the frozen task registry')
    for key in ('representation_manifest_sha256', 'go_registry_sha256'):
        expected = data_contract.get(key)
        if expected is not None and signature.get(key) != expected:
            raise ValueError(f'{task}: input {key} differs from the export contract')
    source_metadata = input_manifest.get('input', {})
    recorded_metadata_hash = source_metadata.get('metadata_sha256')
    if recorded_metadata_hash and recorded_metadata_hash != metadata_hash:
        print(f'  提醒: 评分标签元数据与构建独测输入时的元数据文件不同；请核对来源。')
    protein_labels, backbone, label_key = read_test_data(task, input_dir, input_manifest, metadata, len(go_ids), legacy)
    score_path = common.checked_file(folder / 'nbs_ind_test_prob.f32.npy', manifest['output_probability_sha256'])
    scores = np.load(score_path, mmap_mode='r', allow_pickle=False)
    if scores.shape != protein_labels.shape:
        raise ValueError(f'{score_path}: expected shape {protein_labels.shape}, got {scores.shape}')
    print(f"\n===== {task.upper()}  epoch={manifest['epoch']}  step={manifest['step']} =====", flush=True)
    methods = {'NBS_final': scores, 'backbone_base': backbone}
    report = report_module.summarize_predictions(protein_labels, methods, counts, seen, metrics)
    report.update(schema=report_module.SCHEMA, complete=True, task=task, cohort='ind_test',
                  checkpoint_epoch=manifest['epoch'], checkpoint_step=manifest['step'],
                  checkpoint_sha256=manifest['checkpoint_sha256'], probability_sha256=manifest['output_probability_sha256'],
                  input_manifest_sha256=manifest['input_manifest_sha256'], prediction_manifest_sha256=common.sha256(manifest_path),
                  source_prediction=manifest, prediction_source=str(score_path), input_dir=str(input_dir),
                  protein_ids_file_sha256=input_manifest['protein_ids_file_sha256'],
                  backbone_probability_sha256=input_manifest['base_probability']['sha256'],
                  metadata_file=str(metadata_path), metadata_sha256=metadata_hash, label_field=label_key,
                  input_cache_metadata_sha256=recorded_metadata_hash,
                  metadata_matches_input_cache=(metadata_hash == recorded_metadata_hash if recorded_metadata_hash else None),
                  backbone_reference_definition='raw saved backbone probability, float32 clipped to [0,1]',
                  evaluation_report_sha256=common.sha256(Path(report_module.__file__)), **provenance)
    # Compare the same exported step when its former v096 evaluation exists.
    original_path = folder / 'metrics_v096' / 'summary.json'
    if original_path.is_file():
        original = common.read_json(original_path)
        keys = ('task', 'checkpoint_step', 'checkpoint_sha256', 'probability_sha256',
                'input_manifest_sha256', 'num_proteins', 'num_GO_columns',
                'test_positive_pairs', 'core_frequency_sha256', 'seen_task_mask_sha256', 'metric_kernel_sha256')
        if original.get('complete') is not True or any(report[k] != original.get(k) for k in keys):
            raise ValueError(f'{original_path}: cached evaluation identity differs from replay')
        if report['prediction_manifest_sha256'] != original.get('prediction_manifest_sha256'):
            # Re-running the export after relocation may only change the two absolute paths.
            original_export = original.get('source_prediction', {})
            path_keys = {'checkpoint_path', 'probability_path'}
            if ({k: v for k, v in manifest.items() if k not in path_keys}
                    != {k: v for k, v in original_export.items() if k not in path_keys}):
                raise ValueError(f'{original_path}: source prediction manifest changed')
        historical = [original['methods'], *(x['methods'] for x in original['frequency_strata']),
                      *(original['supervision_subsets'][key]['methods'] for key in ('seen', 'unseen'))]
        recomputed = [report['methods'], *(x['methods'] for x in report['frequency_strata']),
                      *(report['supervision_subsets'][key]['methods'] for key in ('seen', 'unseen'))]
        if len(historical) != len(recomputed):
            raise ValueError(f'{original_path}: incompatible frequency groups')
        for old_group, new_group in zip(historical, recomputed):
            for method in new_group:
                for key in ('fmax', 'threshold', 'micro_ap', 'macro_ap'):
                    old, new = old_group[method][key], new_group[method][key]
                    if old != new and (old is None or new is None or not np.isclose(old, new, rtol=0, atol=1e-8)):
                        raise ValueError(f'{original_path}: {method}.{key} changed ({old} -> {new})')
        report['same_step_original_metrics_verified'] = True
        report['same_step_original_summary_sha256'] = common.sha256(original_path)
    else:
        report['same_step_original_metrics_verified'] = False
        print(f'  提醒: 本 step 缺少原 summary.json；已校验导出清单和评估输入。')
    rows = []
    for method in report['methods']:
        method_rows = common.metric_rows(task, report, method)
        for row in method_rows:
            row.update(checkpoint_epoch=manifest['epoch'], checkpoint_step=manifest['step'])
        print(method)
        common.print_metric_rows(method_rows)
        rows.extend(method_rows)
    destination = args.output_dir / task / f"eval_step{manifest['step']}"
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        stage = Path(tmp)
        report['paired_go_ap'] = write_paired_go_ap(stage, task, go_ids, counts, seen, protein_labels,
                                                   methods, report, report_module)
        (stage / 'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
                                            + '\n', encoding='utf-8')
        common.write_tsv(stage / 'metrics.tsv', rows)
        (stage / 'metrics.tsv').replace(destination / 'metrics.tsv')
        (stage / 'per_go_ap.tsv').replace(destination / 'per_go_ap.tsv')
        (stage / 'summary.json').replace(destination / 'summary.json')
    print(f"  逐 GO AP 已核验: {destination / 'per_go_ap.tsv'}", flush=True)
    return rows


def assignments(parser, values, numeric=False):
    result = {}
    for item in values:
        task, sep, value = item.partition('=')
        if not sep or task not in common.TASKS or task in result or not value or (numeric and not value.isdigit()):
            parser.error(f'Expected unique task=value, got {item!r}')
        result[task] = int(value) if numeric else Path(value)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=common.DEFAULT_PROJECT)
    parser.add_argument('--task', choices=('all', *common.TASKS), default='all')
    parser.add_argument('--step', action='append', default=[], metavar='TASK=STEP')
    parser.add_argument('--work-dir', action='append', default=[], metavar='TASK=PATH')
    parser.add_argument('--input-dir', action='append', default=[], metavar='TASK=PATH')
    parser.add_argument('--metadata-file', type=Path)
    parser.add_argument('--go-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    args.project_root = args.project_root.resolve()
    args.output_dir = (args.output_dir or args.project_root / 'outputs/latence_nbs_eval/latence_macro_v096').resolve()
    args.steps = assignments(parser, args.step, numeric=True)
    args.input_dirs = assignments(parser, args.input_dir)
    overrides = assignments(parser, args.work_dir)
    tasks = common.TASKS if args.task == 'all' else (args.task,)
    if (set(args.steps) | set(args.input_dirs) | set(overrides)) - set(tasks):
        parser.error('Overrides must belong to a requested task')
    nbs = args.project_root / 'nbs_models/nbs_protein_go/nbs_pg'
    report = common.load_macro_report(nbs / 'evaluation_report_v096.py', '_replay_v096_report')
    metrics = common.load_module(nbs / 'full_task_metrics_v085.py', '_replay_v096_metrics')
    legacy = common.load_module(args.project_root / 'scripts/nbs/eval_nbs_ind_test_predictions.py', '_replay_v096_legacy')
    work_root = args.project_root / 'outputs/latence_nbs_experiments/v096'
    default_metadata = common.DATA_ROOT / 'latence-dataset/unidata_with_exp_train_pseudo.pkl'
    rows = []
    metadata = cached_path = metadata_hash = None
    for task in tasks:
        default_work = work_root / (('' if task == 'bp' else f'{task}_') + 'esm_penultimate_single12800_scratch')
        work = common.resolve(args.project_root, overrides.get(task, default_work))
        config = common.read_json(common.checked_file(work / 'resolved_config.json'))
        configured = config.get('v096_aspect_training', {}).get('evaluation', {}).get('metadata_file')
        metadata_path = common.resolve(args.project_root, args.metadata_file or configured or default_metadata)
        if metadata_path != cached_path:
            metadata_hash = common.sha256(metadata_path)
            with metadata_path.open('rb') as stream:
                metadata = pickle.load(stream)
            cached_path = metadata_path
        rows.extend(evaluate_task(args, task, work, config, metadata_path, metadata, metadata_hash, legacy, report, metrics))
    name = 'latence_metrics.tsv' if args.task == 'all' else f'latence_metrics_{args.task}.tsv'
    with tempfile.TemporaryDirectory(dir=args.output_dir) as tmp:
        table = Path(tmp) / name
        common.write_tsv(table, rows)
        table.replace(args.output_dir / name)
    print(f'\n完成: {args.output_dir / name}')


if __name__ == '__main__':
    main()
