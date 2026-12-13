#!/usr/bin/env python3
"""Compute one method's actual frequency-window Macro-Fmax from aligned v096 matrices."""
from argparse import ArgumentParser
import csv
import math
from pathlib import Path
import sys

import numpy as np

from plot_frequency_hexbin import HERE, METHODS, TASKS, close, collect, windows


def build_curves(labels,scores,axis,observed,grid,go_curves):
    if (labels.ndim!=2 or labels.shape!=scores.shape or labels.shape[1]!=len(axis)
            or len(set(axis))!=len(axis) or not labels.shape[0]):
        raise ValueError('Expected aligned nonempty protein × GO arrays and unique GO column IDs')
    if labels.dtype.kind not in 'buif' or scores.dtype.kind not in 'buif':
        raise ValueError('Expected real label and probability arrays')
    if not set(observed).issubset(axis):
        raise ValueError('The GO axis is missing GO IDs from the full-fixed report')
    values = np.empty((len(observed),len(grid)),dtype=np.float64)
    train = np.empty(len(observed),dtype=np.int64)
    aligned_ids = []
    for j,go in enumerate(axis):
        gold = np.asarray(labels[:,j])
        if not np.all((gold==0)|(gold==1)):
            raise ValueError(f'{go}: expected binary labels')
        pos = int(gold.sum())
        if pos==0 and go not in observed:
            continue
        if go not in observed or pos!=observed[go][1]:
            raise ValueError(f'{go}: test positives differ from the original full-fixed report')
        p=np.asarray(scores[:,j],dtype=np.float64)
        if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
            raise ValueError(f'{go}: invalid threshold-domain probabilities')
        i=len(aligned_ids)
        values[i]=go_curves(gold.astype(bool,copy=False),p,pos,(1.,))[2]
        train[i]=observed[go][0]
        aligned_ids.append(go)
    if len(aligned_ids)!=len(observed):
        raise ValueError('The arrays did not reproduce the original eligible GO set')
    return values,train,aligned_ids


def scan(curves, train, width, min_go):
    xmax=max(.15,math.ceil(10*math.log10(1+int(train.max())))/10)
    order,centers,lo,hi,eligible=windows(train,xmax,width,min_go)
    prefix=np.empty((len(order)+1,curves.shape[1]),dtype=np.float64)
    prefix[0]=0
    np.cumsum(curves[order],axis=0,out=prefix[1:])
    for x,lower,upper,keep in zip(centers,lo,hi,eligible):
        n = upper-lower
        if keep:
            values = prefix[upper]-prefix[lower]
            index=int(values.argmax())
            yield x,n,100*values[index]/n,index
        else:
            yield x,n,'NA',None


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--task',required=True,choices=TASKS)
    parser.add_argument('--method',required=True,choices=METHODS)
    parser.add_argument('--labels',required=True,type=Path,help='Full-fixed truth NPY, aligned to scores')
    parser.add_argument('--scores',required=True,type=Path,help='Aligned threshold-domain score NPY')
    parser.add_argument('--go-ids',required=True,type=Path,help='GO IDs in the exact NPY column order')
    parser.add_argument('--report',required=True,type=Path,help='Original full-fixed report directory for this method')
    parser.add_argument('--data',type=Path,default=HERE/'data')
    parser.add_argument('--window-width',type=float,default=.65)
    parser.add_argument('--min-go',type=int,default=30)
    parser.add_argument('--metric-dir',type=Path,
                        default=HERE.parent/'Fig2_FullFixed_COSMOS/_eval_v096',
                        help='Directory containing the existing v096 beta_metrics.py')
    parser.add_argument('--out',required=True,type=Path,help='Output TSV file')
    args=parser.parse_args()
    if not math.isfinite(args.window_width) or args.window_width<=0 or args.min_go<1:
        parser.error('Require a finite positive --window-width and --min-go >= 1')
    try:
        if not (args.metric_dir/'beta_metrics.py').is_file():
            raise FileNotFoundError(f'{args.metric_dir}/beta_metrics.py is required for the frozen v096 scoring grid')
        sys.path.insert(0,str(args.metric_dir.resolve()))
        from beta_metrics import GRID, _go_curves
        key=args.task,args.method
        primary,data=collect(args.data,(args.task,),(args.method,),{key:args.report})
        observed,summary=data[key],primary[key]
        go_ids=args.go_ids.read_text(encoding='utf-8-sig').splitlines()
        labels=np.load(args.labels,mmap_mode='r',allow_pickle=False)
        scores=np.load(args.scores,mmap_mode='r',allow_pickle=False)
        curves,train,aligned_ids=build_curves(labels,scores,go_ids,observed,GRID,_go_curves)
        optimum=np.zeros(len(GRID),dtype=np.float64)
        for curve in curves:
            optimum+=curve
        t=float(summary['threshold'])
        index=round(1000*t)
        close(GRID[index],t,f'{key} original threshold grid')
        fixed=100*curves[:,index]
        original=np.array([observed[go][2] for go in aligned_ids])
        if not np.allclose(fixed,original,rtol=0,atol=1e-8):
            raise ValueError(f'{key}: supplied scores do not reproduce the original per-GO F1 at its peak')
        global_fmax=float(summary['macro_fmax_pct'])
        close(100*optimum.max()/len(curves),global_fmax,f'{key} All Macro-Fmax')
        result=list(scan(curves,train,args.window_width,args.min_go))
    except (OSError,ValueError,KeyError,ImportError) as error:
        parser.exit(2,f'{error}\n')

    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream,delimiter='\t',lineterminator='\n')
        writer.writerow(('task','method','center_train_count','log10_center_plus_one',
                         'window_macro_fmax_pct','window_threshold','n_go','window_width_log10','min_go',
                         'global_fmax_pct','global_threshold','global_n_go'))
        writer.writerows((*key,10**x-1,x,fmax,GRID[i] if i is not None else 'NA',n,
                          args.window_width,args.min_go,global_fmax,t,len(observed))
                         for x,n,fmax,i in result)


if __name__=='__main__':
    main()
