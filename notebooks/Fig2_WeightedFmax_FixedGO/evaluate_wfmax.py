#!/usr/bin/env python3
"""Evaluate frozen Ind GO22 score matrices under one shared protein-centric wFmax protocol."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import uuid

import numpy as np

from eval_common import (BUNDLED_IA, CURVE_KEYS, GROUPS, IA_KEYS, STAT_KEYS, digest,
                         evaluate, ia_axis_rows, read_ia, read_weights, write_json, write_tsv)
import native_inputs
from propagation import ontology_plan

DEFAULT_METHODS = ('LATENCE','InterLabelGO','ENGINE','MZSGO')
STATUS_KEYS = ('task','method','state','detail')
DELTA_KEYS = ('task','group','baseline','latence_wfmax_pct','baseline_wfmax_pct','delta_pp','state')


def comparisons(summary, tasks, methods):
    indexed = {(r['task'],r['method'],r['group']): r['wfmax_pct'] for r in summary}
    for task in tasks:
        for group in GROUPS:
            value = indexed.get((task,'LATENCE',group))
            for method in methods:
                if method == 'LATENCE':
                    continue
                other = indexed.get((task,method,group))
                valid = value is not None and other is not None
                yield dict(task=task,group=group,baseline=method,latence_wfmax_pct=value,
                           baseline_wfmax_pct=other,delta_pp=value-other if valid else None,
                           state='ok' if valid else 'unavailable')


def run(args):
    tasks = ['mf','bp','cc'] if args.task == 'all' else [args.task]
    methods = args.methods
    if not methods or len(set(methods)) != len(methods):
        raise ValueError('Specify each requested method once')
    args.project_root = args.project_root.resolve()
    out = args.out or args.project_root / 'outputs/latence_nbs_eval/wfmax_v096'
    out.mkdir(parents=True, exist_ok=True)
    label = datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8]
    dest = out / label
    all_stats, status, provenance = [], [], {}
    ia, ia_sha = read_ia(args.ia)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)/'report'
        stage.mkdir()
        for task in tasks:
            folder = stage / task
            folder.mkdir()
            try:
                ref = native_inputs.load_reference(args,task)
                weights, known = read_weights(ref.go_ids, ia, args.missing_ia)
                positive = ref.labels.sum(axis=0,dtype=np.int64)
                write_tsv(folder/'ia_axis.tsv', IA_KEYS, ia_axis_rows(ref.go_ids,weights,known,ref.train_counts,positive))
                plan = ontology_plan(args.obo,task,ref.go_ids)
                plan.validate_gold(ref.labels)
            except (OSError,ValueError,KeyError,TypeError,ImportError) as err:
                state = 'reference_missing' if isinstance(err, FileNotFoundError) else 'reference_error'
                for method in methods:
                    status.append(dict(task=task,method=method,state=state,detail=str(err)))
                print(f'{task}: {err}', flush=True)
                continue
            provenance[task] = dict(reference=ref.provenance, ontology=plan.provenance, predictions={})
            curves = []
            for method in methods:
                try:
                    scores, info = native_inputs.load_method(args,task,method,ref)
                    scores = plan.apply(scores)
                    stats, c = evaluate(task,method,ref.labels,scores,ref.go_ids,ref.train_counts,weights,known,args.grid)
                    del scores
                except (OSError,ValueError,KeyError,TypeError,ImportError) as err:
                    state = 'scores_missing' if isinstance(err, FileNotFoundError) else 'evaluation_error'
                    status.append(dict(task=task,method=method,state=state,detail=str(err)))
                    print(f'{task} {method}: {err}', flush=True)
                    continue
                provenance[task]['predictions'][method] = info
                curves.extend(c)
                all_stats.extend(stats)
                status.append(dict(task=task,method=method,state='ok',detail=''))
                print(task, method, [(s['group'],s['wfmax_pct']) for s in stats], flush=True)
            write_tsv(folder/'threshold_curves.tsv',CURVE_KEYS,curves)
        write_tsv(stage/'wfmax.tsv',STAT_KEYS,all_stats)
        write_tsv(stage/'status.tsv',STATUS_KEYS,status)
        write_tsv(stage/'latence_deltas.tsv',DELTA_KEYS,comparisons(all_stats,tasks,methods))
        complete = all(r['state']=='ok' for r in status)
        write_json(stage/'run.json',dict(complete=complete,protocol='v096_full_fixed_IA_protein_wFmax',
                   label_field='prop_annotations',cohort='ind_test',methods=methods,tasks=tasks,
                   threshold_grid=args.grid,threshold_comparator='>' if args.grid=='v096' else '>=',
                   recall_denominator='all proteins with raw gold in selected stratum',
                   precision_denominator='eligible proteins with positive total called IA',
                   propagation='common_max' if args.obo else 'as_exported',
                   ia_file=str(args.ia.resolve()),ia_sha256=ia_sha,missing_ia=args.missing_ia,
                   metric_sha256=digest(Path(__file__).with_name('weighted_metric.py')),inputs=provenance))
        stage.rename(dest)
    print(f'Report: {dest.resolve()}')
    return 0 if complete else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=('bp','mf','cc','all'),default='bp')
    parser.add_argument('--methods',nargs='+',default=list(DEFAULT_METHODS),
                        help='LATENCE InterLabelGO ENGINE MZSGO or additional method names with aligned NPY')
    parser.add_argument('--ia',type=Path,default=BUNDLED_IA,help='Two-column GO ID and IA (default: archived CAFA5 table)')
    parser.add_argument('--missing-ia',choices=('report','error'),default='report',
                        help='Missing GO IA contributes zero with separate audit, or abort that task')
    parser.add_argument('--grid',choices=('si100','cafa99','v096'),default='si100',
                        help='si100: >= 0.01 ... 1.00; cafa99: cafaeval np.arange(.01,1,.01); v096: > 0.000 ... 1.000 by 0.001')
    parser.add_argument('--obo',type=Path,help='Optional historical OBO for common max score propagation; validates frozen gold closure')
    parser.add_argument('--out',type=Path,help='Report parent; each run writes a new child directory')
    native_inputs.add_arguments(parser)
    args = parser.parse_args()
    raise SystemExit(run(args))


if __name__ == '__main__':
    main()
