#!/usr/bin/env python3
"""Fit train-core IA, then evaluate six metrics on frozen Ind GO22 predictions."""
import argparse
import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import pickle
import sys
import tempfile
import uuid

import numpy as np

from core import macro
from core.fit_train_ia import fit_for_task
from core.weighted import eval_common as common, native_inputs
from core.weighted.propagation import ontology_plan
from previous import load_previous, compare
from six_macro import evaluate_macro
from six_weighted import evaluate_weighted

HERE = Path(__file__).resolve().parent
TASKS = ('bp','mf','cc')
METHODS = ('LATENCE','InterLabelGO','ENGINE','MZSGO')
METRICS = ('macro_ap_pct','macro_auroc_pct','macro_aupr_pct','macro_fmax_pct','wfmax_pct','waupr_pct')
MAIN = ('task','method','group',*METRICS,'macro_fmax_threshold','wfmax_threshold','n_go_ap','n_go_auroc',
        'n_gt_proteins','n_positive_ia_gold_proteins','macro_origin','weighted_status','ia_sha256')
TERMS = ('task','method','go_idx','go_id','train_core_count','test_positive_count','ap_pct','auroc_pct',
         'aupr_pct','f1_all_threshold_pct','f1_group_threshold_pct')
HANDLED = (OSError,ValueError,TypeError,KeyError,ImportError,EOFError,pickle.UnpicklingError,IndexError)


def clean(v):
    if v is None or (isinstance(v,(float,np.floating)) and not np.isfinite(v)):
        return 'NA'
    return v


def table(path, rows, first):
    fields = list(first)
    seen = set(fields)
    for row in rows:
        for k in row:
            if k not in seen:
                fields.append(k)
                seen.add(k)
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields,delimiter='\t',lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:clean(row.get(k)) for k in fields})


def read_archive():
    lookup={}
    with (HERE/'reference/archived_macro.tsv').open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            if r['value_pct']!='NA':
                lookup[r['task'],r['method'],r['group'],r['metric']+'_pct']=r
    return lookup


def fill_archived(rows, archive):
    for row in rows:
        origins=set()
        for m in ('macro_ap_pct','macro_fmax_pct'):
            key=(row['task'],row['method'],row['group'],m)
            if key not in archive:
                continue
            r=archive[key]
            row[m]=float(r['value_pct'])
            row['n_go_ap']=int(r['n_go'])
            if m=='macro_fmax_pct':
                row['macro_fmax_threshold']=float(r['threshold'])
            origins.add(r['source_status'])
        if origins:
            row['macro_origin']='archive_only:' + ','.join(sorted(origins))


def write_terms(writer, task, method, ref, pos, cols):
    for i,go in enumerate(ref.go_ids):
        writer.writerow((task,method,i,go,int(ref.train_counts[i]),int(pos[i]),
                         *(clean(cols[field][i]) for field in TERMS[6:])))


def verify_training_axis(audit_file, ref):
    with audit_file.open(encoding='utf-8',newline='') as stream:
        rows=csv.DictReader(stream,delimiter='\t')
        size=0
        for i,row in enumerate(rows):
            if (i>=len(ref.go_ids) or int(row['go_idx'])!=i or row['go_id']!=ref.go_ids[i]
                    or int(row['raw_core_count'])!=int(ref.train_counts[i])):
                raise ValueError(f'IA training GO axis or support differs from frozen reference at column {i}')
            size+=1
        if size!=len(ref.go_ids):
            raise ValueError('IA training-axis length differs from frozen evaluation reference')


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=(*TASKS,'all'),default='bp')
    p.add_argument('--methods',nargs='+',default=list(METHODS))
    p.add_argument('--out',type=Path,help='Parent for a new immutable run directory')
    p.add_argument('--ia-obo',type=Path,help='Historical GO OBO used to fit training IA (otherwise discovered from graph manifest)')
    for option in ('ia-manifest','gg-manifest','extra-train-annotations'):
        p.add_argument('--'+option,action='append',default=[],metavar='TASK=PATH')
    p.add_argument('--previous-run',type=Path,help='Original wFmax run directory; auto-discovers the BP run reported on 2 December')
    p.add_argument('--weighted-grid',choices=('si100','cafa99','v096'),help='Default: previous run grid when specified in its manifest, else si100')
    p.add_argument('--missing-ia',choices=('report','error'),help='Default: previous run policy or report; unmapped and true zero kept separate')
    p.add_argument('--weighted-score-obo',type=Path,help='Propagate scores for the two protein-centric measures; independent of --ia-obo')
    native_inputs.add_arguments(p)
    return p.parse_args(argv)


def run(args):
    tasks=TASKS if args.task=='all' else (args.task,)
    if (len(set(args.methods))!=len(args.methods) or
            any(not m.strip() or any(c in m for c in '\t\r\n') for m in args.methods)):
        raise ValueError('Specify each method exactly once using a nonempty single-line name')
    args.project_root=args.project_root.resolve()
    args.data_root=args.data_root.resolve()
    mz_rel=Path('outputs/latence_nbs_eval/mzsgo_v096_exports')
    project_mz=args.project_root/mz_rel
    data_mz=args.data_root/mz_rel
    try:
        previous, old_manifest, old_source=load_previous(args)
    except (OSError,ValueError,TypeError,KeyError) as error:
        old_source={'origin':'prior_report_unreadable','run_dir':str(args.previous_run) if args.previous_run else None,
                    'detail':str(error),'ia_sha256':None}
        previous,old_manifest={},{}
        print(f'Previous report unavailable: {error}. Continuing with new scores.',flush=True)
    grid = args.weighted_grid or old_manifest.get('threshold_grid','si100')
    missing = args.missing_ia or old_manifest.get('missing_ia','report')
    common.threshold_grid(grid)
    if missing not in ('report','error'):
        raise ValueError(f'Unexpected missing IA policy: {missing}')
    archive=read_archive()
    out=(args.out or args.project_root/'outputs/latence_nbs_eval/six_metrics_train_ia_v096').resolve()
    out.mkdir(parents=True,exist_ok=True)
    name=datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%SZ_')+uuid.uuid4().hex[:8]
    dest=out/name
    summary,status,checks,inputs=[],[],[],{}
    kernel_sha=common.digest(HERE/'core/weighted/weighted_metric.py')
    original_mz=args.mzsgo_export_dir
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage=Path(tmp)/'report'
        stage.mkdir()
        for task in tasks:
            folder=stage/task
            folder.mkdir()
            context=inputs[task]={'predictions':{}}
            if original_mz is None:
                args.mzsgo_export_dir=next((base for base in (project_mz,data_mz) if (base/task/'manifest.json').is_file()),project_mz)
            ia=None
            file_sha=None
            try:
                ia_path=fit_for_task(task,folder/'train_ia',args.project_root,args.data_root,
                                     manifest=native_inputs.override(args.ia_manifest,task),obo=args.ia_obo,
                                     gg_manifest=native_inputs.override(args.gg_manifest,task),
                                     extra_train_annotations=native_inputs.override(args.extra_train_annotations,task))
                ia,file_sha=common.read_ia(ia_path)
                context.update(ia_sha256=file_sha,ia_manifest=f'{task}/train_ia/manifest.json',
                               ia_fit_manifest_sha256=common.digest(folder/'train_ia/manifest.json'))
                status.append(dict(task=task,method='*',stage='fit_train_ia',state='ok'))
            except HANDLED as e:
                detail=f'{type(e).__name__}: {e}'
                status.append(dict(task=task,method='*',stage='fit_train_ia',state='ia_unavailable',detail=detail))
                print(f'{task} train IA: {detail}',flush=True)
                ia=None
            ref=None
            try:
                ref=native_inputs.load_reference(args,task)
                context['reference']=ref.provenance
            except HANDLED as e:
                detail=f'{type(e).__name__}: {e}'
                ref_missing=isinstance(e,FileNotFoundError)
                status.append(dict(task=task,method='*',stage='reference',state='reference_unavailable',detail=detail))
                print(f'{task} reference: {detail}',flush=True)
            pos=None if ref is None else ref.labels.sum(axis=0,dtype=np.int64)
            weights=known=None
            plan=None
            weighted_state='ia_unavailable'
            if ref is not None and ia is not None:
                try:
                    verify_training_axis(folder/'train_ia/ia_audit.tsv',ref)
                    weights,known=common.read_weights(ref.go_ids,ia,missing)
                    table(folder/'ia_axis.tsv',list(common.ia_axis_rows(ref.go_ids,weights,known,ref.train_counts,pos)),common.IA_KEYS)
                    path=args.weighted_score_obo
                    if path is None and old_manifest.get('propagation')=='common_max':
                        old_ontology=old_manifest.get('inputs',{}).get(task,{}).get('ontology',{})
                        if not old_ontology.get('obo_path'):
                            raise ValueError('Previous run used score propagation. Supply --weighted-score-obo for this task.')
                        path=Path(old_ontology['obo_path'])
                    plan=ontology_plan(path,task,ref.go_ids)
                    plan.validate_gold(ref.labels)
                    context['ontology']=plan.provenance
                    weighted_state='ready'
                except HANDLED as e:
                    detail=f'{type(e).__name__}: {e}'
                    weighted_state='ia_axis_or_propagation_error'
                    status.append(dict(task=task,method='*',stage='weighted_inputs',state=weighted_state,detail=detail))
                    print(f'{task} weighted inputs: {detail}',flush=True)
            curves=[]
            with gzip.open(folder/'per_go.tsv.gz','wt',encoding='utf-8',newline='') as f:
                tw=csv.writer(f,delimiter='\t',lineterminator='\n')
                tw.writerow(TERMS)
                for method in args.methods:
                    rows=[dict(task=task,method=method,group=g,macro_origin='unavailable',
                               weighted_status=weighted_state,ia_sha256=file_sha) for g in common.GROUPS]
                    summary.extend(rows)
                    if ref is None:
                        if ref_missing:
                            fill_archived(rows,archive)
                        for row in rows:
                            row['weighted_status']='reference_unavailable'
                        continue
                    try:
                        scores,pred=native_inputs.load_method(args,task,method,ref)
                        context['predictions'][method]=pred
                    except HANDLED as e:
                        if isinstance(e,FileNotFoundError):
                            fill_archived(rows,archive)
                        state='scores_missing' if isinstance(e,FileNotFoundError) else 'scores_error'
                        for row in rows:
                            row['weighted_status']=state
                        detail=f'{type(e).__name__}: {e}'
                        status.append(dict(task=task,method=method,stage='predictions',state=state,detail=detail))
                        print(f'{task}/{method}: {detail}',flush=True)
                        continue
                    try:
                        mr,terms=evaluate_macro(ref.labels,scores,ref.train_counts)
                        for r in rows:
                            g=r['group']
                            r.update(mr[g],macro_origin='recomputed')
                            for metric in ('macro_ap_pct','macro_fmax_pct'):
                                old=archive.get((task,method,g,metric))
                                if old and r[metric] is not None:
                                    archived=float(old['value_pct'])
                                    checks.append(dict(task=task,method=method,group=g,metric=metric,
                                                       archive_pct=archived,new_pct=r[metric],delta_pp=r[metric]-archived,
                                                       state='match' if abs(r[metric]-archived)<1e-5 else 'review',
                                                       source_status=old['source_status']))
                        write_terms(tw,task,method,ref,pos,terms)
                        del terms
                        status.append(dict(task=task,method=method,stage='macro',state='ok'))
                    except HANDLED as e:
                        status.append(dict(task=task,method=method,stage='macro',state='macro_error',detail=str(e)))
                        print(f'{task}/{method} macro: {e}',flush=True)
                    if weighted_state=='ready':
                        try:
                            wr,cr=evaluate_weighted(ref.labels,plan.apply(scores),ref.train_counts,weights,known,grid=grid)
                            for r in rows:
                                g=r['group']
                                r.update({k:v for k,v in wr[g].items() if k!='state'})
                                r['weighted_status']='ok' if r['wfmax_pct'] is not None else 'no_positive_IA_gold'
                                curves.extend(dict(task=task,method=method,group=g,**{k:v for k,v in c.items() if k not in ('task','method','group')}) for c in cr[g])
                            status.append(dict(task=task,method=method,stage='weighted',state='ok'))
                        except HANDLED as e:
                            for row in rows:
                                row['weighted_status']='weighted_error'
                            status.append(dict(task=task,method=method,stage='weighted',state='weighted_error',detail=str(e)))
                            print(f'{task}/{method} weighted: {e}',flush=True)
                    del scores
                    print(task,method,[(r['group'],r.get('macro_ap_pct'),r.get('wfmax_pct')) for r in rows],
                          '(Macro-AP %, wFmax %)',flush=True)
            table(folder/'weighted_pr.tsv',curves,('task','method','group','threshold','wprecision_pct','wrecall_pct'))
        args.mzsgo_export_dir=original_mz
        table(stage/'metrics.tsv',summary,MAIN)
        table(stage/'status.tsv',status,('task','method','stage','state','detail'))
        table(stage/'archive_checks.tsv',checks,('task','method','group','metric','archive_pct','new_pct','delta_pp','state','source_status'))
        differences=compare(summary,previous,old_manifest,inputs,old_source,grid,missing,kernel_sha)
        table(stage/'previous_wfmax.tsv',differences,('task','method','group','old_wfmax_pct','new_wfmax_pct','delta_pp','comparison_status','detail','old_ia_sha256','new_ia_sha256'))
        complete=all(s['state']=='ok' for s in status)
        scripts=('evaluate.py','six_macro.py','six_weighted.py','core/fit_train_ia.py','core/macro.py',
                 'core/weighted/native_inputs.py','core/weighted/weighted_metric.py','core/weighted/eval_common.py',
                 'core/weighted/propagation.py','previous.py')
        common.write_json(stage/'run.json',dict(schema='v096_six_metrics_train_IA_v1',complete=complete,
              cohort='ind_test',label_field='prop_annotations',tasks=list(tasks),methods=args.methods,units='percent',
              groups=list(common.GROUPS),metrics=list(METRICS),previous=old_source,inputs=inputs,
              macro_threshold_grid='strict > 0:0.001:1; first maximum',macro_score_stage='as_exported',
              aupr='GO-level trapezoidal area at distinct scores including empty-call endpoint R=0 P=1',
              ap='GO-level noninterpolated AP; ties enter together',auroc='GO-level rank; both classes; half ties',
              weighted_grid=grid,weighted_comparator='>' if grid=='v096' else '>=',missing_ia=missing,
              waupr='trapezoids on positive-covered weighted PR points in descending threshold order, preceded by empty-call (R=0,P=1), ends at maximum attained recall; no extrapolation',
              primary_metric='macro_ap_pct', macro_kernel_sha256=macro.REPORT_SHA,
              code_sha256={s:common.digest(HERE/s) for s in scripts}))
        stage.rename(dest)
    print(f'Report: {dest}',flush=True)
    return 0 if complete else 2


if __name__=='__main__':
    sys.exit(run(parse_args()))
