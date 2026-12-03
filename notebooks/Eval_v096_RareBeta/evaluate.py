#!/usr/bin/env python3
"""Evaluate frozen Ind GO22 predictions with all-GO Macro-AP, all-GO Macro-Fmax and rare-GO Macro-Fmax."""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import pickle
import sys
import tempfile
import uuid

import numpy as np

from reporting import LEGACY, ReportWriter, cell, summarize
from beta_metrics import _validate_settings
from strata import make_strata
from core.weighted import eval_common as common, native_inputs

HERE = Path(__file__).resolve().parent
TASKS = ('bp', 'mf', 'cc')
METHODS = ('LATENCE', 'InterLabelGO', 'ENGINE', 'MZSGO')
INPUT_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, ImportError, pickle.UnpicklingError)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=(*TASKS, 'all'), default='bp')
    p.add_argument('--methods', nargs='+', default=list(METHODS))
    p.add_argument('--out', type=Path, help='Parent directory for new independent run reports')
    p.add_argument('--betas', type=float, nargs='+', default=[0.5, 1, 2], help='Include 1 for primary Fmax')
    p.add_argument('--min-test-positive', type=int, nargs='+', default=[1, 3, 5], help='Include 1 for main figures')
    p.add_argument('--supplementary', action='store_true', help='Also compute Macro-AUROC, trapezoidal Macro-AUPR, wFmax and wAUPR')
    p.add_argument('--previous-six-run', type=Path, help='Sealed six-metric run to reuse verified training IA')
    p.add_argument('--ia-obo', type=Path)
    p.add_argument('--weighted-score-obo', type=Path, help='Optional common score propagation only for weighted supplements')
    for flag in ('ia-manifest', 'gg-manifest', 'extra-train-annotations'):
        p.add_argument('--' + flag, action='append', default=[], metavar='TASK=PATH')
    p.add_argument('--missing-ia', choices=('report', 'error'), default='report')
    p.add_argument('--weighted-grid', choices=('si100', 'cafa99', 'v096'), default='si100')
    native_inputs.add_arguments(p)
    return p.parse_args(argv)


def table(file, rows, leading):
    fields = list(dict.fromkeys([*leading, *(key for row in rows for key in row)]))
    with file.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: cell(row.get(k)) for k in fields})


def run(args):
    betas, support = _validate_settings(args.betas, args.min_test_positive)
    tasks = TASKS if args.task == 'all' else (args.task,)
    if (len(set(args.methods)) != len(args.methods)
            or any(not m.strip() or any(c in m for c in '\t\r\n') for m in args.methods)):
        raise ValueError('Specify each method exactly once using a nonempty single-line name')
    args.project_root, args.data_root = args.project_root.resolve(), args.data_root.resolve()
    out = (args.out or args.project_root / 'outputs/latence_nbs_eval/rare_beta_v096').resolve()
    out.mkdir(parents=True, exist_ok=True)
    name = datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8]
    dest = out / name
    inputs, statuses, inventory, secondary = {}, [], [], []
    original_mzsgo = args.mzsgo_export_dir
    def status(task, method, stage, error=None):
        detail = '' if error is None else f'{type(error).__name__}: {error}'
        statuses.append(dict(task=task, method=method, stage=stage, state='ok' if error is None else 'unavailable', detail=detail))
        if error is not None:
            print(f'{task}/{method} {stage}: {detail}', flush=True)

    with tempfile.TemporaryDirectory(dir=out) as temp:
        stage = Path(temp) / 'report'
        with ReportWriter(stage) as writer:
            for task in tasks:
                context = inputs[task] = {'predictions': {}}
                if original_mzsgo is None:
                    rel = Path('outputs/latence_nbs_eval/mzsgo_v096_exports')
                    candidates = (args.project_root / rel, args.data_root / rel)
                    args.mzsgo_export_dir = next((p for p in candidates if (p/task/'manifest.json').is_file()), candidates[0])
                try:
                    ref = native_inputs.load_reference(args, task)
                    masks, metadata = make_strata(ref.train_counts)
                    context.update(reference=ref.provenance, strata=metadata)
                except INPUT_ERRORS as e:
                    status(task, '*', 'reference', e)
                    continue
                pos = ref.labels.sum(axis=0, dtype=np.int64)
                for group, mask in masks.items():
                    inventory.append(dict(task=task, group=group, q1=metadata['q1'], q3=metadata['q3'],
                                          n_axis_go=int(mask.sum()), n_test_singletons=int((mask & (pos==1)).sum()),
                                          **{f'n_test_support_ge{k}':int((mask & (pos>=k)).sum()) for k in support}))
                weights = known = plan = None
                if args.supplementary:
                    from core.weighted.propagation import ontology_plan
                    from six_macro import _rank_areas
                    from supplement import fit_weights, supplement_rows
                    try:
                        weights, known, info = fit_weights(task, ref, stage/task/'train_ia', args.project_root, args.data_root,
                            ia_manifest=native_inputs.override(args.ia_manifest, task), ia_obo=args.ia_obo,
                            gg_manifest=native_inputs.override(args.gg_manifest, task),
                            extra_train_annotations=native_inputs.override(args.extra_train_annotations, task),
                            previous_run=args.previous_six_run, missing_ia=args.missing_ia)
                        if Path(info['ia_path']).is_relative_to(stage):
                            info['ia_path'] = str(Path(info['ia_path']).relative_to(stage))
                        context['train_ia'] = info
                        plan = ontology_plan(args.weighted_score_obo, task, ref.go_ids)
                        plan.validate_gold(ref.labels)
                        context['weighted_score_processing'] = plan.provenance
                    except INPUT_ERRORS as e:
                        weights = known = plan = None
                        status(task, '*', 'weighted_inputs', e)
                for method in args.methods:
                    try:
                        scores, pred = native_inputs.load_method(args, task, method, ref)
                        context['predictions'][method] = pred
                    except INPUT_ERRORS as e:
                        status(task, method, 'predictions', e)
                        continue
                    rank = None
                    if args.supplementary:
                        try:
                            rank = _rank_areas(ref.labels, scores, pos)
                        except INPUT_ERRORS as e:
                            status(task, method, 'supplementary_ranking', e)
                    try:
                        rows, curves, terms = summarize(task, method, ref.labels, scores, scores, ref.train_counts,
                            masks, betas, support, go_ids=ref.go_ids, ap_by_go=None if rank is None else rank[0])
                    except INPUT_ERRORS as e:
                        status(task, method, 'macro', e)
                        continue
                    writer.add(rows, curves, terms)
                    status(task, method, 'macro')
                    main = {r['group']: r for r in rows if r['beta']==1 and r['min_test_positive']==1}
                    print(task, method, 'Macro-AP / Macro-Fmax / Rare Macro-Fmax (%)',
                          cell(main['all']['macro_ap_pct']), cell(main['all']['macro_fmax_pct']),
                          cell(main['rare']['macro_fmax_pct']), flush=True)
                    if args.supplementary:
                        try:
                            extra = supplement_rows(task, method, ref, scores, masks, weights, known, rank,
                                grid=args.weighted_grid, weighted_scores=plan.apply(scores) if plan is not None else None)
                            secondary.extend(dict(protocol='full_fixed', **row) for row in extra)
                            status(task, method, 'supplementary')
                        except INPUT_ERRORS as e:
                            status(task, method, 'supplementary', e)
                    del scores
        args.mzsgo_export_dir = original_mzsgo
        table(stage/'status.tsv', statuses, ('task', 'method', 'stage', 'state', 'detail'))
        table(stage/'strata.tsv', inventory, ('task', 'group', 'q1', 'q3', 'n_axis_go', 'n_test_singletons'))
        if args.supplementary:
            table(stage/'supplementary_metrics.tsv', secondary, ('protocol', 'task', 'method', 'group',
                'macro_auroc_pct', 'macro_aupr_pct', 'wfmax_pct', 'waupr_pct'))
        primary_done = sum(s['stage']=='macro' and s['state']=='ok' for s in statuses)
        complete = primary_done == len(tasks)*len(args.methods) and all(s['state']=='ok' for s in statuses)
        scripts = ['evaluate.py', 'strata.py', 'reporting.py', 'beta_metrics.py', 'focus.py', 'supplement.py']
        native_files = ('core/weighted/native_inputs.py', 'core/archived/evaluation_report_v096.py', 'six_macro.py')
        common.write_json(stage/'run.json', dict(schema='v096_rare_beta_v1', protocol='full_fixed',
            cohort='ind_test', label_field='prop_annotations', tasks=tasks, methods=args.methods,
            primary_complete=primary_done == len(tasks)*len(args.methods), complete=complete, inputs=inputs,
            units='percent except threshold in [0,1]', primary_metrics=['macro_ap_pct', 'macro_fmax_pct', 'rare_macro_fmax_pct'],
            primary_table='Fig2_headline.tsv', beta_table='rare_beta_thresholds.tsv',
            rare_group='positive train core support <= ontology-specific frozen Q25',
            betas=betas, min_test_positives=support, primary_min_test_positive=1,
            threshold_grid='stored probability > t, t=0:0.001:1; first maximum', macro_score_stage='as_exported',
            threshold_origin='descriptive test-set peak', ap_definition='noninterpolated AP; tied scores enter together; equal weight per eligible GO',
            supplementary_requested=args.supplementary, weighted_grid=args.weighted_grid if args.supplementary else None,
            code_sha256={**{s:common.digest(HERE/s) for s in scripts},
                         **{str(Path('_frozen_v096')/s):common.digest(LEGACY/s) for s in native_files}}))
        stage.rename(dest)
    print(f'Report: {dest}', flush=True)
    return 0 if complete else 2


if __name__ == '__main__':
    sys.exit(run(parse_args()))
