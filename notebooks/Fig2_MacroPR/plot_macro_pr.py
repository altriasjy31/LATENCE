#!/usr/bin/env python3
"""Plot v096 threshold-indexed macro PR with the true Macro-Fmax marked."""
from argparse import ArgumentParser
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
BP_CURVES=HERE/'data/bp_macro_pr_curves.tsv.gz'
BP_HEADLINE=HERE/'data/bp_headline.tsv'
EVAL_DIR=Path('outputs/latence_nbs_eval')
DATA_ROOT=Path('/home/dataset-assist-0/datafile/latence-dataset')
TASKS=('mf','bp','cc')
METHODS=('LATENCE','InterLabelGO','MZSGO','ENGINE')
COLORS={'LATENCE':'#287988','InterLabelGO':'#70699C','MZSGO':'#AB6536','ENGINE':'#687783'}
INK='#242C31'


def rows(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8-sig',newline='') as stream:
        yield from csv.DictReader(stream,delimiter='\t')


def read_curves(paths, tasks, methods):
    curves={}
    for path in paths:
        for row in rows(path):
            key=row['task'].lower(),row['method']
            if (key[0] not in tasks or key[1] not in methods or row['protocol']!='full_fixed'
                    or row['group']!='all' or float(row['beta'])!=1 or int(row['min_test_positive'])!=1):
                continue
            t=float(row['threshold'])
            group=curves.setdefault(key,{})
            if t in group:
                raise ValueError(f'{path}: duplicate threshold {t} for {key}')
            group[t]=tuple(float(row[f]) for f in ('macro_recall_pct','macro_precision_pct','macro_fbeta_pct'))+(
                int(row['n_eligible_go']),)
    missing=[f'{t.upper()}/{m}' for t in tasks for m in methods if (t,m) not in curves]
    if missing:
        raise ValueError(f'Missing complete all-GO curves for {", ".join(missing)}')
    grid=np.arange(1001)/1000
    data={}
    for task in tasks:
        expected_n=None
        for method in methods:
            key=task,method
            raw=curves[key]
            if sorted(raw)!=grid.tolist():
                raise ValueError(f'{key}: expected one value for each threshold 0:0.001:1')
            rec,prec,f1,n=np.asarray([raw[t] for t in grid],dtype=float).T
            if (not np.isfinite(np.r_[rec,prec,f1,n]).all() or np.any(np.r_[rec,prec,f1]<-1e-8)
                    or np.any(np.r_[rec,prec,f1]>100+1e-8) or np.any(np.diff(rec)>1e-8)
                    or n[0]<=0 or not np.all(n==n[0])):
                raise ValueError(f'{key}: invalid macro scores or inconsistent GO count')
            if expected_n is None:
                expected_n=int(n[0])
            if expected_n!=n[0]:
                raise ValueError(f'{key}: GO denominators differ across methods')
            # Curve files store percentage-scaled values. Tolerance only resolves numerical ties.
            peak=int(np.flatnonzero(f1>=f1.max()-1e-10)[0])
            data[key]=dict(threshold=grid,recall=rec,precision=prec,f1=f1,peak=peak,n=int(n[0]))
    return data


def peak_table(data):
    table=[]
    for (task,method), d in data.items():
        p=d['peak']
        table.append(dict(task=task,method=method,threshold=float(d['threshold'][p]),
                          macro_recall_pct=float(d['recall'][p]),macro_precision_pct=float(d['precision'][p]),
                          macro_fmax_pct=float(d['f1'][p]),n_eligible_go=d['n']))
    return table


def check_summary(table, path):
    provided={}
    for r in rows(path):
        key=r['task'].lower(),r['method']
        if key in provided:
            raise ValueError(f'{path}: duplicate summary row {key}')
        if r['protocol']!='full_fixed':
            raise ValueError(f'{path}: expected the full_fixed headline protocol')
        provided[key]=r
    for r in table:
        key=r['task'],r['method']
        ref=provided[key]
        if (not np.isclose(r['macro_fmax_pct'],float(ref['macro_fmax_pct']),atol=1e-8,rtol=0)
                or r['n_eligible_go']!=int(ref['n_all'])
                or ('t_all' in ref and ref['t_all'] not in ('NA','') and
                    float(ref['t_all'])!=r['threshold'])):
            raise ValueError(f'{key}: peak does not match the headline summary supplied')


def discover_curves(tasks, methods, search_roots):
    """Choose one complete report per server domain, using the shipped BP report."""
    data, selected = {}, {}
    if 'bp' in tasks:
        data.update(read_curves([BP_CURVES], ('bp',), methods))
        check_summary(peak_table(data), BP_HEADLINE)
        selected['bp'] = dict(curves=str(BP_CURVES), headline=str(BP_HEADLINE),
                              checkpoint_step=9600)
    remaining = [task for task in tasks if task not in selected]
    if not remaining:
        return data, selected

    roots = search_roots or [Path.cwd()/EVAL_DIR, DATA_ROOT/EVAL_DIR, Path.cwd()/'rare_beta_v096']
    roots = list(dict.fromkeys(root.expanduser().resolve() for root in roots))
    candidates = {path.resolve() for root in roots for path in root.rglob('fbeta_thresholds.tsv*')
                  if path.name in ('fbeta_thresholds.tsv.gz', 'fbeta_thresholds.tsv') and path.is_file()}
    # Evaluator run names begin with the sortable UTC creation timestamp.
    ordered = sorted(candidates, key=lambda p: (p.parent.name.startswith('run_'), p.parent.name,
                                                p.suffix == '.gz', str(p)), reverse=True)
    for path in ordered:
        manifest_path = path.with_name('run.json')
        summary_path = path.with_name('Fig2_headline.tsv')
        try:
            manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
            for key, expected in (('protocol', 'full_fixed'), ('cohort', 'ind_test'),
                                  ('label_field', 'prop_annotations')):
                if manifest.get(key, expected) != expected:
                    raise ValueError(f'expected {key}={expected} in {manifest_path.name}')
        except (OSError, ValueError, AttributeError) as error:
            print(f'Skip {path}: {error}', file=sys.stderr)
            continue
        for task in list(remaining):
            if task not in manifest.get('tasks', tasks):
                continue
            try:
                task_data = read_curves([path], (task,), methods)
                headline = str(summary_path) if summary_path.is_file() else None
                if headline:
                    check_summary(peak_table(task_data), summary_path)
            except (OSError, EOFError, KeyError, TypeError, ValueError) as error:
                print(f'Skip {task.upper()} in {path}: {error}', file=sys.stderr)
                continue
            prediction = manifest.get('inputs', {}).get(task, {}).get('predictions', {}).get('LATENCE', {})
            selected[task] = dict(curves=str(path), headline=headline,
                                  run_json=str(manifest_path) if manifest else None,
                                  checkpoint_step=prediction.get('checkpoint_step'),
                                  latence_prediction=prediction.get('path'))
            data.update(task_data)
            remaining.remove(task)
        if not remaining:
            break
    for task in tasks:
        if task in selected:
            report = selected[task]
            step = report['checkpoint_step']
            print(f'{task.upper()}: {report["curves"]} [LATENCE step {step if step is not None else "unrecorded"}]')
    if remaining:
        scanned = '\n  '.join(map(str, roots))
        missing = ', '.join(task.upper() for task in remaining)
        raise ValueError(f'No complete all-GO threshold report for {missing}.\nSearched:\n  {scanned}\n'
                         'Use --search-root for a relocated report or evaluate the missing domains; see README.md.')
    return {(task, method): data[task, method] for task in tasks for method in methods}, selected


def render(data, tasks, methods):
    width=180 if len(tasks)>1 else 112
    fig, grid=plt.subplots(1,len(tasks), figsize=(width/25.4,78/25.4), squeeze=False, sharey=True)
    fig.subplots_adjust(left=.095 if len(tasks)>1 else .126,right=.964 if len(tasks)>1 else .955,top=.825,bottom=.239,wspace=.206)
    for i,(task,ax) in enumerate(zip(tasks,grid[0])):
        ax.set_title(task.upper(),fontsize=9,fontweight='semibold',pad=5,color=INK)
        ax.set(xlim=(0,100),ylim=(0,100),xticks=[0,25,50,75,100],yticks=[0,25,50,75,100])
        ax.tick_params(which='major',direction='in',top=True,right=True,width=.62,length=3,color=INK,
                       labelcolor=INK,labelsize=7.5,pad=3,labelleft=i==0)
        ax.set_xlabel('Macro recall (%)',fontsize=8.2,color=INK,labelpad=3)
        if i==0:
            ax.set_ylabel('Macro precision (%)',fontsize=8.2,color=INK,labelpad=4)
        for s in ax.spines.values():
            s.set_visible(True);s.set_linewidth(.65);s.set_color(INK)
        for method in methods:
            d=data[task,method]
            point=d['peak']
            color=COLORS[method]
            # The empty-prediction endpoint is a display convention.
            observed=d['recall']>0
            recall,precision=d['recall'][observed][::-1],d['precision'][observed][::-1]
            if recall.size:
                ax.plot(np.r_[0,recall],np.r_[100,precision],color=color,lw=1.28 if method=='LATENCE' else 1.0,
                        zorder=4 if method=='LATENCE' else 3,label=method)
            ax.plot(d['recall'][point],d['precision'][point],marker='*',markersize=7.6,linestyle='none',color=color,
                    mec=INK,mew=.38,clip_on=False,zorder=6)
        ax.plot(0,100,marker='o',markersize=3.6,linestyle='none',mfc='white',mec=INK,mew=.68,
                clip_on=False,zorder=7)
        top=max(data[task,m]['f1'][data[task,m]['peak']] for m in methods)
        for j,m in enumerate(methods):
            d=data[task,m]
            value=d['f1'][d['peak']]
            ax.text((j+.5)/len(methods),-.247,f'{value:.2f}',ha='center',va='center',transform=ax.transAxes,
                    fontsize=8,color=COLORS[m],fontweight='semibold' if np.isclose(top,value) else 'normal')
    handles=[Line2D([0],[0],color=COLORS[m],lw=1.3,label=m) for m in methods]
    fig.legend(handles=handles,ncol=len(methods),frameon=False,loc='upper center',bbox_to_anchor=(.536,.986),
               fontsize=7.5,handletextpad=.43,handlelength=1.25,columnspacing=1.0,borderaxespad=0)
    fig.text(.515,.041,'★ Macro-Fmax (%)',fontsize=7.1,color=INK,ha='center',va='center')
    return fig


def run(argv=None):
    p=ArgumentParser(description=__doc__)
    p.add_argument('--curves',type=Path,nargs='+',help='Threshold TSV(.gz) from one or more v096 runs')
    p.add_argument('--search-root',type=Path,action='append',
                   help='Search this report directory instead of the default output roots; repeat as needed')
    p.add_argument('--summary',type=Path,help='Optional all-GO headline TSV to cross-check Fmax')
    p.add_argument('--tasks',nargs='+',choices=TASKS,default=['bp'])
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--formats',nargs='+',choices=('svg','pdf','png'),default=['svg','pdf','png'])
    p.add_argument('--out',type=Path,default=HERE/'figures')
    args=p.parse_args(argv)
    if len(set(args.tasks))!=len(args.tasks) or len(set(args.methods))!=len(args.methods):
        p.error('Choose unique tasks and methods')
    if args.curves and args.search_root:
        p.error('Use either --curves or --search-root')
    selected={}
    try:
        if args.curves:
            source=args.curves
            data=read_curves(source,args.tasks,args.methods)
        else:
            data,selected=discover_curves(args.tasks,args.methods,args.search_root)
            source=list(dict.fromkeys(Path(selected[task]['curves']) for task in args.tasks))
    except (OSError, EOFError, KeyError, ValueError) as error:
        p.exit(2, f'{error}\n')
    peaks=peak_table(data)
    if args.summary:
        check_summary(peaks,args.summary)
    summary=args.summary or (BP_HEADLINE if selected.keys() == {'bp'} else None)
    args.out.mkdir(parents=True,exist_ok=True)
    stem='Fig2_macro_PR_'+'_'.join(args.tasks)
    with plt.rc_context({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
                         'svg.fonttype':'none','pdf.fonttype':42}):
        fig=render(data,args.tasks,args.methods)
        for ext in args.formats:
            fig.savefig(args.out/f'{stem}.{ext}',dpi=400,facecolor='white')
        plt.close(fig)
    path=args.out/f'{stem}_peaks.tsv'
    with path.open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=peaks[0].keys(),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(peaks)
    (args.out/f'{stem}_inputs.json').write_text(json.dumps({
        'cohort':'ind_test','protocol':'full_fixed','group':'all','beta':1,
        'curve_inputs':[str(p) for p in source],'verified_against':str(summary) if summary else None,
        'selected_runs':selected,
        'selection':'Earliest maximum of the stored GO-averaged F1 over score > t; 0:0.001:1',
        'display_origin_pct':{'recall':0,'precision':100},
        'display_origin_policy':'Display only; solid connection to the first positive-recall threshold point'
    },indent=2)+'\n')
    print(args.out.resolve())


if __name__=='__main__':
    run()
