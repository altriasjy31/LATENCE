#!/usr/bin/env python3
"""Plot the v096 COSMOS and LATENCE matched-candidate Macro-F1 curves."""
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
EVAL_DIR=Path('outputs/latence_nbs_eval/cosmos_rare_beta_v096')
DATA_ROOT=Path('/home/dataset-assist-0/datafile/latence-dataset')
TASKS=('mf','bp','cc')
METHODS=('LATENCE','COSMOS')
PROTOCOLS=('exclude_direct','all_candidates')
COLORS={'LATENCE':'#287988','COSMOS':'#a34e70'}
INK='#242C31'
LABEL_FONT_SIZE=7.6


def rows(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8-sig',newline='') as stream:
        yield from csv.DictReader(stream,delimiter='\t')


def read_curves(paths, tasks, protocol):
    curves={}
    for path in paths:
        for row in rows(path):
            key=row['task'].lower(),row['method']
            if (key[0] not in tasks or key[1] not in METHODS or row['protocol']!=protocol
                    or row['group']!='all' or float(row['beta'])!=1 or int(row['min_test_positive'])!=1):
                continue
            t=float(row['threshold'])
            group=curves.setdefault(key,{})
            if t in group:
                raise ValueError(f'{path}: duplicate threshold {t} for {key}')
            group[t]=tuple(float(row[f]) for f in ('macro_recall_pct','macro_precision_pct','macro_fbeta_pct'))+(
                int(row['n_eligible_go']),)
    missing=[f'{t.upper()}/{m}' for t in tasks for m in METHODS if (t,m) not in curves]
    if missing:
        raise ValueError(f'Missing complete all-GO curves for {", ".join(missing)}')
    grid=np.arange(1001)/1000
    data={}
    for task in tasks:
        expected_n=None
        for method in METHODS:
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


def check_summary(table, path, protocol):
    provided={}
    for r in rows(path):
        key=r['task'].lower(),r['method']
        if key in provided:
            raise ValueError(f'{path}: duplicate summary row {key}')
        if r['protocol']!=protocol:
            raise ValueError(f'{path}: expected the {protocol} headline protocol')
        provided[key]=r
    for r in table:
        key=r['task'],r['method']
        ref=provided[key]
        if (not np.isclose(r['macro_fmax_pct'],float(ref['macro_fmax_pct']),atol=1e-8,rtol=0)
                or r['n_eligible_go']!=int(ref['n_all'])
                or ('t_all' in ref and ref['t_all'] not in ('NA','') and
                    float(ref['t_all'])!=r['threshold'])):
            raise ValueError(f'{key}: peak does not match the headline summary supplied')


def discover_curves(tasks, search_roots, mask, protocol):
    """Choose one complete matched-candidate report for each ontology."""
    data, selected = {}, {}
    remaining = set(tasks)
    roots = search_roots or [Path.cwd()/EVAL_DIR, DATA_ROOT/EVAL_DIR]
    roots = list(dict.fromkeys(root.expanduser().resolve() for root in roots))
    candidates = {path.resolve() for root in roots for path in root.rglob('fbeta_thresholds.tsv*')
                  if path.parent.name==mask and path.name in ('fbeta_thresholds.tsv.gz','fbeta_thresholds.tsv')
                  and path.is_file()}
    # Each COSMOS report has TASK_TIMESTAMP_ID/MASK/fbeta_thresholds.tsv.gz.
    ordered = sorted(candidates,key=lambda p:(p.parent.parent.name,p.suffix=='.gz',str(p)),reverse=True)
    for path in ordered:
        manifest_path = path.parent.parent/'run.json'
        summary_path = path.with_name('Fig2_headline.tsv')
        try:
            manifest = json.loads(manifest_path.read_text())
            if manifest.get('protocol')!='paired_cosmos_fewshot_conditional_v096':
                raise ValueError(f'{manifest_path}: unexpected COSMOS evaluation protocol')
            task = manifest['task']
            if task not in remaining:
                continue
            task_data = read_curves([path],(task,),protocol)
            check_summary(peak_table(task_data),summary_path,protocol)
        except (OSError, EOFError, KeyError, TypeError, ValueError, AttributeError) as error:
            print(f'Skip {path}: {error}', file=sys.stderr)
            continue
        selected[task] = dict(curves=str(path),headline=str(summary_path),run_json=str(manifest_path),
                              checkpoint_step=manifest.get('latence_step'))
        data.update(task_data)
        remaining.remove(task)
        if not remaining:
            break
    for task in tasks:
        if task in selected:
            report = selected[task]
            print(f'{task.upper()}: {report["curves"]} [LATENCE step {report["checkpoint_step"]}]')
    if remaining:
        scanned = '\n  '.join(map(str, roots))
        missing = ', '.join(task.upper() for task in tasks if task in remaining)
        raise ValueError(f'No matched {mask} threshold report for {missing}.\nSearched:\n  {scanned}\n'
                         'Use --search-root for a relocated report or see README.md for the evaluation command.')
    return {(task,method):data[task,method] for task in tasks for method in METHODS},selected


def peak_label_offset(threshold):
    if threshold<.085:
        return 6, 6, 'left'
    if threshold>.915:
        return -6, 7, 'right'
    return 0, 8, 'center'


def render(data, tasks, mask, peak_guide='none'):
    width=180 if len(tasks)>1 else 112
    highest=max(d['f1'][d['peak']] for d in data.values())
    ymax=min(100, 10*np.ceil((highest+5)/10))
    heading={'exclude_direct':'COSMOS-mapped candidates (direct edges excluded)',
             'all_candidates':'COSMOS-mapped candidates'}
    fig, grid=plt.subplots(1,len(tasks), figsize=(width/25.4,72/25.4), squeeze=False, sharey=True)
    fig.suptitle(heading[mask],y=.983,fontsize=8.2,color=INK)
    fig.subplots_adjust(left=.091 if len(tasks)>1 else .124,right=.969 if len(tasks)>1 else .948,
                        top=.751,bottom=.144,wspace=.236)
    for i,(task,ax) in enumerate(zip(tasks,grid[0])):
        ax.set_title(task.upper(),fontsize=9,fontweight='semibold',pad=5,color=INK)
        ax.set(xlim=(0,1),ylim=(0,ymax),xticks=[0,.25,.5,.75,1],
               xticklabels=['0','0.25','0.5','0.75','1'])
        ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=4,integer=True))
        ax.tick_params(which='major',direction='in',top=True,right=True,width=.62,length=3,color=INK,
                       labelcolor=INK,labelsize=7.5,pad=3,labelleft=i==0)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#DDE4E7',linewidth=.5)
        ax.set_xlabel('Score threshold',fontsize=8.2,color=INK,labelpad=3)
        if i==0:
            ax.set_ylabel('Macro-F1 (%)',fontsize=8.2,color=INK,labelpad=4)
        for s in ax.spines.values():
            s.set_visible(True);s.set_linewidth(.65);s.set_color(INK)
        best_method=max(METHODS,key=lambda m:data[task,m]['f1'][data[task,m]['peak']])
        best=data[task,best_method]
        best_threshold=best['threshold'][best['peak']]
        best_value=best['f1'][best['peak']]
        guide_style=dict(color=COLORS[best_method],linewidth=.65,linestyle=(0,(3,2)),alpha=.53,zorder=2)
        if peak_guide=='value':
            ax.hlines(best_value,0,best_threshold,**guide_style)
        elif peak_guide=='threshold':
            ax.vlines(best_threshold,0,best_value,**guide_style)
        for method in METHODS:
            d=data[task,method]
            point=d['peak']
            color=COLORS[method]
            ax.plot(d['threshold'],d['f1'],color=color,lw=1.28 if method=='LATENCE' else 1.0,
                    zorder=4 if method=='LATENCE' else 3,label=method)
            ax.plot(d['threshold'][point],d['f1'][point],marker='*',markersize=7.8,linestyle='none',
                    color=color,mec=INK,mew=.38,clip_on=False,zorder=6)
            threshold, value=d['threshold'][point],d['f1'][point]
            dx,dy,align=peak_label_offset(threshold)
            if (ymax-value)/ymax*ax.bbox.height*72/fig.dpi < dy+5:
                dy=-dy
            ax.annotate(f'{value:.2f}',(threshold,value),xytext=(dx,dy),textcoords='offset points',
                        ha=align,va='center',fontsize=LABEL_FONT_SIZE,color=color,zorder=7,
                        fontweight='semibold' if np.isclose(best_value,value,rtol=0,atol=1e-10) else 'normal')
    handles=[Line2D([0],[0],color=COLORS[m],lw=1.3,label=m) for m in METHODS]
    fig.legend(handles=handles,ncol=len(METHODS),frameon=False,loc='upper center',bbox_to_anchor=(.536,.908),
               fontsize=7.5,handletextpad=.43,handlelength=1.25,columnspacing=1.0,borderaxespad=0)
    return fig


def run(argv=None):
    p=ArgumentParser(description=__doc__)
    p.add_argument('--curves',type=Path,nargs='+',help='Threshold TSV(.gz) from one or more v096 runs')
    p.add_argument('--search-root',type=Path,action='append',
                   help='Search this report directory instead of the default output roots; repeat as needed')
    p.add_argument('--summary',type=Path,help='Optional all-GO headline TSV to cross-check Fmax')
    p.add_argument('--tasks',nargs='+',choices=TASKS,default=list(TASKS))
    p.add_argument('--candidate-mask',choices=PROTOCOLS,default='exclude_direct')
    p.add_argument('--peak-guide',choices=('none','value','threshold'),default='none',
                   help='Project the panel winner to the y axis or x axis with a dashed line')
    p.add_argument('--formats',nargs='+',choices=('svg','pdf','png'),default=['svg','pdf','png'])
    p.add_argument('--out',type=Path,default=HERE/'figures')
    args=p.parse_args(argv)
    if len(set(args.tasks))!=len(args.tasks):
        p.error('Choose unique tasks')
    if args.curves and args.search_root:
        p.error('Use either --curves or --search-root')
    selected={}
    protocol='cosmos_fewshot_'+args.candidate_mask
    try:
        if args.curves:
            source=args.curves
            data=read_curves(source,args.tasks,protocol)
        else:
            data,selected=discover_curves(args.tasks,args.search_root,args.candidate_mask,protocol)
            source=list(dict.fromkeys(Path(selected[task]['curves']) for task in args.tasks))
    except (OSError, EOFError, KeyError, ValueError) as error:
        p.exit(2, f'{error}\n')
    peaks=peak_table(data)
    if args.summary:
        check_summary(peaks,args.summary,protocol)
    args.out.mkdir(parents=True,exist_ok=True)
    stem='COSMOS_paired_macro_F1_'+args.candidate_mask+'_'+'_'.join(args.tasks)
    with plt.rc_context({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
                         'svg.fonttype':'none','pdf.fonttype':42}):
        fig=render(data,args.tasks,args.candidate_mask,args.peak_guide)
        for ext in args.formats:
            fig.savefig(args.out/f'{stem}.{ext}',dpi=400,facecolor='white')
        plt.close(fig)
    path=args.out/f'{stem}_peaks.tsv'
    with path.open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=peaks[0].keys(),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(peaks)
    (args.out/f'{stem}_inputs.json').write_text(json.dumps({
        'cohort':'ind_test','protocol':protocol,'group':'all','beta':1,
        'curve_inputs':[str(p) for p in source],'verified_against':str(args.summary) if args.summary else None,
        'selected_runs':selected,
        'peak_guide':args.peak_guide,
        'selection':'Earliest maximum of the stored GO-averaged F1 over score > t; 0:0.001:1'
    },indent=2)+'\n')
    print(args.out.resolve())


if __name__=='__main__':
    run()
