#!/usr/bin/env python3
"""Measure Rare GO retrieval and threshold sensitivity on the fixed v096 independent test."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import sys
import tempfile
import uuid

import numpy as np

from exact_rare import rare_operating_report
from frozen_inputs import native_inputs
from rank_budget import budget_rows
from strata import make_strata

HERE = Path(__file__).resolve().parent
TASKS = ('bp', 'mf', 'cc')
METHODS = ('LATENCE','InterLabelGO','ENGINE','MZSGO')


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=(*TASKS,'all'), default='bp')
    p.add_argument('--methods', nargs='+', default=list(METHODS))
    p.add_argument('--betas', nargs='+', type=float, default=[.1,.25,.5,1.,2.])
    p.add_argument('--k', nargs='+', type=int, default=[10], help='Number of candidate proteins per GO')
    p.add_argument('--fixed-thresholds', nargs='+', type=float, default=[.5,.1,.05,.01,.001,.0001,.00001,0.])
    p.add_argument('--out', type=Path, help='Parent folder for a new immutable run')
    native_inputs.add_arguments(p)
    return p.parse_args(argv)


def write_tsv(folder, name, rows, fields):
    with (folder/name).open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream, fieldnames=['protocol','task','method',*fields],delimiter='\t',lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:'NA' if v is None else v for k,v in row.items()})


def run(args):
    if (len(set(args.betas))!=len(args.betas) or any(not np.isfinite(b) or b<=0 for b in args.betas)
            or len(set(args.k))!=len(args.k) or min(args.k)<1 or len(set(args.methods))!=len(args.methods)):
        raise ValueError('Specify unique positive beta values and K, and each method once')
    tasks=TASKS if args.task=='all' else (args.task,)
    args.data_root, args.project_root=args.data_root.resolve(),args.project_root.resolve()
    out=(args.out or args.project_root/'outputs/latence_nbs_eval/rare_operating_points_v096').resolve()
    out.mkdir(parents=True,exist_ok=True)
    name=datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%SZ_')+uuid.uuid4().hex[:8]
    peak_rows,point_rows,rank_rows,floor_rows,status=[],[],[],[],[]
    inputs={}
    mz_parent=args.mzsgo_export_dir
    fixed=tuple(args.fixed_thresholds)
    floors=(5.,10.,20.)
    if len(set(fixed))!=len(fixed) or any(not 0<=t<=1 for t in fixed):
        raise ValueError('Fixed thresholds must be distinct values in [0,1]')
    handled=(OSError,ValueError,TypeError,KeyError,IndexError,EOFError,ImportError,pickle.UnpicklingError)
    def record(task, method, state, detail=''):
        status.append(dict(protocol='full_fixed',task=task,method=method,state=state,detail=detail))
        if detail:
            print(task,method,detail,flush=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage=Path(tmp)/'report'
        stage.mkdir()
        for task in tasks:
            inputs[task]=dict(predictions={})
            if mz_parent is None:
                rel=Path('outputs/latence_nbs_eval/mzsgo_v096_exports')
                args.mzsgo_export_dir=next((x/rel for x in (args.project_root,args.data_root) if (x/rel/task/'manifest.json').is_file()),args.project_root/rel)
            try:
                ref=native_inputs.load_reference(args,task)
                groups,meta=make_strata(ref.train_counts)
                selected=np.flatnonzero(groups['rare'] & ref.labels.any(axis=0))
                gold=ref.labels[:,selected]
                inputs[task].update(reference=ref.provenance, rare_strata=meta,
                                    eligible_rare_go=len(selected), n_proteins=len(gold))
            except handled as e:
                record(task,'*','reference_missing_or_invalid',str(e))
                continue
            for method in args.methods:
                try:
                    scores,provenance=native_inputs.load_method(args,task,method,ref)
                    inputs[task]['predictions'][method]=provenance
                    relevant=scores[:,selected]
                    del scores
                    peaks,points,frontier=rare_operating_report(gold,relevant,betas=args.betas,fixed=fixed,precision_floors=floors)
                    ranks=budget_rows(gold,relevant,{'rare':np.ones(len(selected),dtype=bool)},ks=args.k)
                except handled as e:
                    record(task,method,'unavailable',str(e))
                    continue
                tag={'protocol':'full_fixed','task':task,'method':method}
                for dest,part in ((peak_rows,peaks),(point_rows,points),(rank_rows,ranks),(floor_rows,frontier)):
                    dest.extend({**tag,**row} for row in part)
                record(task,method,'ok')
                print(task,method,'eligible Rare GO',len(selected),flush=True)
        args.mzsgo_export_dir=mz_parent
        write_tsv(stage,'rare_beta_peaks.tsv',peak_rows,('beta','n_eligible_go','exact_threshold','exact_macro_fbeta_pct',
            'exact_macro_precision_pct','exact_macro_recall_pct','grid_threshold','grid_macro_fbeta_pct','grid_macro_precision_pct','grid_macro_recall_pct'))
        write_tsv(stage,'rare_fixed_thresholds.tsv',point_rows,('beta','n_eligible_go','threshold','macro_fbeta_pct','macro_precision_pct','macro_recall_pct'))
        write_tsv(stage,'rare_recall_at_precision.tsv',floor_rows,('precision_floor_pct','n_eligible_go','exact_threshold',
            'exact_macro_precision_pct','exact_macro_recall_pct','grid_threshold','grid_macro_precision_pct','grid_macro_recall_pct'))
        write_tsv(stage,'rare_topk.tsv',rank_rows,('group','k','n_eligible_go','macro_recall_at_k_pct','macro_precision_at_k_pct',
                                               'random_macro_recall_at_k_pct','random_macro_precision_at_k_pct'))
        write_tsv(stage,'status.tsv',status,('state','detail'))
        complete=sum(s['state']=='ok' for s in status)==len(tasks)*len(args.methods)
        manifest=dict(schema='v096_rare_operating_points_v1', protocol='full_fixed',cohort='ind_test',
            label_field='prop_annotations', tasks=tasks,methods=args.methods,betas=args.betas,ks=args.k,complete=complete,
            inputs=inputs, fixed_thresholds=fixed, macro_precision_floors_pct=floors, score_comparison='score > t',units='percent; thresholds on stored score scale',
            threshold_origin='descriptive test-set peaks', peak_domain='0 plus distinct eligible-Rare scores plus 1; parallel v096 .001 grid',
            rank_unit='top K candidate proteins per GO, expected credit for ties across the cutoff, then GO-equal mean',
            eligibility='frozen positive training support <= Q25, independent-test positives >= 1',
            code_sha256={s:hashlib.sha256((HERE/s).read_bytes()).hexdigest() for s in
                ('run.py','exact_rare.py','rank_budget.py','strata.py','frozen_inputs/native_inputs.py')})
        (stage/'run.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        stage.rename(out/name)
    print('Report:',out/name,flush=True)
    return 0 if complete else 2


if __name__=='__main__':
    sys.exit(run(parse_args()))
