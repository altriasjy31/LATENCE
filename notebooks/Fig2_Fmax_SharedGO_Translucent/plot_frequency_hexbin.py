#!/usr/bin/env python3
"""Compare all methods in a single frequency/F1 joint panel per GO domain."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np


HERE = Path(__file__).resolve().parent
TASKS = ('mf','bp','cc')
METHODS = ('LATENCE','InterLabelGO','MZSGO','ENGINE','COSMOS')
INK = '#242c31'
COLORS = {'LATENCE':'#176879','InterLabelGO':'#71649a','MZSGO':'#a8582f',
          'ENGINE':'#536772','COSMOS':'#ad4e77'}
COUNT = '#8fa6ab'
CMAP = LinearSegmentedColormap.from_list('go_count',['#f2f5f5','#dce5e6','#b3c5c8','#778e92'])
MARKERS = {'LATENCE':'D','InterLabelGO':'o','MZSGO':'^','ENGINE':'s','COSMOS':'P'}
COSMOS_T0 = {'bp':1800,'cc':1479}


def tsv(path):
    opener = gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8-sig',newline='') as stream:
        yield from csv.DictReader(stream,delimiter='\t')


def close(value, expected, label):
    if not math.isclose(float(value),float(expected),rel_tol=0,abs_tol=1e-8):
        raise ValueError(f'{label}: {value} differs from {expected}')


def overrides(items, pairs):
    paths = {}
    for arg in items:
        key, sep, folder = arg.partition('=')
        task,slash,method = key.partition('/')
        pair = task,method
        if not (sep and slash and folder and pair in pairs) or pair in paths:
            raise ValueError(f'Expected a unique --report TASK/METHOD=DIR for a plotted pair, got {arg}')
        paths[pair] = Path(folder).expanduser()
    return paths


def recover_cosmos_t0(path, task, archive):
    # At t=0 every scored pair is called. Full-fixed abstentions have score zero.
    n_proteins = COSMOS_T0[task]
    points = {}
    for row in tsv(path):
        if (row['task'],row['method']) != (task,'COSMOS'):
            continue
        if row['protocol'] != 'full_fixed':
            raise ValueError(f'{path}: wrong COSMOS coverage protocol for {task}')
        go = row['go_id']
        train,test,calls,tp = (int(row[k]) for k in ('train_core_count','test_positive_count',
                                                    'scored_pairs','scored_positive'))
        ap = float(row['ap_pct'])
        if (go in points or not (train>=0 and 0<test<=n_proteins and 0<=tp<=min(calls,test)
                                and calls-tp<=n_proteins-test and 0<=ap<=100)):
            raise ValueError(f'{path}: invalid or repeated COSMOS coverage for {task}/{go}')
        points[go] = (train,test,200*tp/(test+calls),ap)
    if not points:
        raise ValueError(f'{path}: no COSMOS coverage for {task}')
    close(len(points),archive['n_all'],f'{task} COSMOS eligible GO count')
    value = math.fsum(v[2] for v in points.values())/len(points)
    close(value,archive['macro_fmax_pct'],f'{task} COSMOS reconstructed t=0 F1 versus archived peak')
    peak = dict(macro_fmax_pct=archive['macro_fmax_pct'],macro_ap_pct=archive['macro_ap_pct'],
                threshold='0',n_eligible_go=len(points),f1_source=f'coverage_t0:{path}')
    return peak,points


def collect(data, tasks, methods, override):
    needed = {(t,m) for t in tasks for m in methods}
    inputs = json.loads((data/'rare_fmax_inputs.json').read_text(encoding='utf-8'))['inputs']
    fixed = {(r['task'],r['method']):r for r in tsv(data/'full_fixed_metrics.tsv')
             if r['protocol']=='full_fixed'}
    locations = {(r['task'],r['method']):Path(r['source']).parent
                 for r in tsv(data/'rare_fmax_peaks.tsv')}
    if missing := needed.difference(fixed.keys() & locations.keys()):
        raise ValueError(f'Missing archived full-fixed entries for {sorted(missing)}')
    by_path = defaultdict(set)
    required = ('Fig2_primary.tsv','per_go.tsv.gz','run.json')
    coverage = data/'COSMOS_full_per_go_AP.tsv.gz'
    fallback = set()
    for pair in sorted(needed):
        task,method = pair
        folder = override.get(pair,locations[pair])
        if method=='COSMOS' and pair not in override:
            local = Path('outputs/fig2_cosmos_full_fixed_data')/task
            if all((local/name).is_file() for name in required) and not all((folder/name).is_file() for name in required):
                folder = local
            if (task in COSMOS_T0 and coverage.is_file()
                    and not all((folder/name).is_file() for name in required)):
                fallback.add(pair)
                continue
        by_path[folder].add(pair)
    absent = [f'{folder/name} ({", ".join("/".join(x) for x in sorted(pairs))})'
              for folder,pairs in sorted(by_path.items()) for name in required if not (folder/name).is_file()]
    if absent:
        detail = '\n  '.join(absent)
        raise FileNotFoundError(f'Missing original evaluation files:\n  {detail}\nUse --report TASK/METHOD=DIR if relocated.')
    peaks = {}
    points = {k:{} for k in needed}
    for key in sorted(fallback):
        peaks[key],points[key] = recover_cosmos_t0(coverage,key[0],fixed[key])
        print(f'{key[0].upper()} COSMOS: recovered per-GO F1 at verified peak t=0 from {coverage}',flush=True)
    for path,pairs in by_path.items():
        run = json.loads((path/'run.json').read_text(encoding='utf-8'))
        if run['protocol'] != 'full_fixed':
            raise ValueError(f'{path}: wrong evaluation protocol')
        for t,m in pairs:
            if m=='LATENCE':
                step = run.get('checkpoint_step')
                if step is None:
                    step = run['inputs'][t]['predictions'][m]['checkpoint_step']
                if step != inputs[t]['LATENCE_step']:
                    raise ValueError(f'{path}: expected LATENCE step {inputs[t]["LATENCE_step"]}, found {step}')
        for r in tsv(path/'Fig2_primary.tsv'):
            key = r['task'],r['method']
            if (key not in pairs or (r['protocol'],r['group'],r['min_test_positive']) !=
                    ('full_fixed','all','1')):
                continue
            if key in peaks:
                raise ValueError(f'{path}: duplicate All peak for {key}')
            peaks[key] = dict(r,f1_source=str(path/'per_go.tsv.gz'))
        for r in tsv(path/'per_go.tsv.gz'):
            key = r['task'],r['method']
            if key not in pairs or r['protocol'] != 'full_fixed':
                continue
            test = int(r['test_positive_count'])
            if test == 0:
                continue
            train = int(r['train_core_count'])
            f1,ap = float(r['f1_at_all_threshold_pct']),float(r['ap_pct'])
            go = r['go_id']
            if go in points[key] or not (test>0 and train>=0 and 0<=f1<=100 and 0<=ap<=100):
                raise ValueError(f'{path}: bad or duplicate per-GO row {key}/{go}')
            points[key][go] = (train,test,f1,ap)
    for key in sorted(needed):
        observed = points[key]
        summary = peaks.get(key)
        archive = fixed[key]
        if not observed or summary is None or not 0 <= float(summary['threshold']) <= 1:
            raise ValueError(f'{key}: missing All operating point')
        close(len(observed),summary['n_eligible_go'],f'{key} GO count')
        close(len(observed),archive['n_all'],f'{key} archived GO count')
        for index,field in ((2,'macro_fmax_pct'),(3,'macro_ap_pct')):
            mean = math.fsum(r[index] for r in observed.values())/len(observed)
            close(mean,summary[field],f'{key} per-GO mean of {field}')
            close(mean,archive[field],f'{key} archived {field}')
    for t in tasks:
        first = {go:v[:2] for go,v in points[t,methods[0]].items()}
        for m in methods[1:]:
            if first != {go:v[:2] for go,v in points[t,m].items()}:
                raise ValueError(f'{t}/{m}: different eligible GO IDs or train/test support')
    return peaks,points


def windows(train_count,xmax,full_width,min_go):
    x = np.log10(1+np.asarray(train_count,dtype=np.float64))
    centers = np.linspace(0,xmax,max(2,math.ceil(xmax*32)+1))
    order = np.argsort(x,kind='stable')
    lo = np.searchsorted(x[order],centers-full_width/2,side='left')
    hi = np.searchsorted(x[order],centers+full_width/2,side='right')
    eligible = (hi-lo>=min_go) & (centers>=x[order][0]) & (centers<=x[order][-1])
    return order,centers,lo,hi,eligible


def local_mean(scores,order,lo,hi,eligible):
    prefix = np.r_[0,np.cumsum(np.asarray(scores)[order],dtype=np.float64)]
    result = np.full(len(lo),np.nan)
    result[eligible] = (prefix[hi[eligible]]-prefix[lo[eligible]])/(hi[eligible]-lo[eligible])
    return result


def style_axis(ax):
    ax.tick_params(direction='in',width=.62,length=2.7,labelsize=7.6,pad=3.0,colors=INK)
    for spine in ax.spines.values():
        spine.set(visible=True,color='#526167',linewidth=.60)


def draw_domain(fig, slot, points, task, methods, xmax, curves, window_peaks):
    frame=slot.subgridspec(2,1,height_ratios=(1.03,4),hspace=.08)
    main=fig.add_subplot(frame[1,0])
    top=fig.add_subplot(frame[0,0],sharex=main)
    # collect() requires identical GO IDs and supports across methods.
    gos=sorted(points[task,methods[0]])
    support=np.asarray([points[task,methods[0]][g][0] for g in gos])
    x=np.log10(1+support)
    values=np.asarray([[points[task,m][g][2] for g in gos] for m in methods])
    reference=np.tile(x,len(methods))
    weights=np.full(values.size,1/len(methods),dtype=np.float64)
    density=main.hexbin(reference,values.ravel(),C=weights,reduce_C_function=math.fsum,
                         gridsize=(44,17),extent=(0,xmax,-1.5,101.5),cmap=CMAP,
                         edgecolors='white',linewidths=.40,zorder=2)
    if not math.isclose(math.fsum(density.get_array()),len(gos),abs_tol=1e-8):
        raise ValueError(f'{task}: pooled hexbin does not preserve the eligible GO total')
    show_zero=bool((support==0).any())
    ticks=([0] if show_zero else []) + [1,3,10,30,100,300,1000,3000,10000,30000,100000]
    ticks=[v for v in ticks if np.log10(v+1)<=xmax]
    if not ticks:
        ticks=[0]
    main.set(xlim=(-.045,xmax+.045),ylim=(-3,103),yticks=[0,25,50,75,100],
             xticks=np.log10(np.asarray(ticks)+1),xticklabels=[f'{v:,}' for v in ticks])
    main.set_ylabel('Per-GO F1 (%)',fontsize=8.5,labelpad=5)
    main.set_axisbelow(True)
    main.grid(axis='y',color='#e5ebed',linewidth=.65)
    top.hist(x,bins=np.linspace(0,xmax,32),color=COUNT,edgecolor='white',linewidth=.5)
    top.set_ylabel('GO count',fontsize=8.2,labelpad=5)
    top.tick_params(axis='x',labelbottom=False,bottom=False)
    top.yaxis.set_major_locator(MaxNLocator(nbins=3,integer=True))
    for i,method in enumerate(methods):
        key=task,method
        color=COLORS[method]
        own=method=='LATENCE'
        centers,means,_=curves[key]
        main.plot(centers,means,color='white',linewidth=2.75 if own else 2.45,
                  zorder=5 if own else 3.5)
        main.plot(centers,means,color=color,linewidth=1.79 if own else 1.3,
                  marker=MARKERS[method],markevery=(9+5*i,30),markersize=4.5 if own else 3.8,
                  markeredgecolor='white',markeredgewidth=.6,zorder=6 if own else 4)
        if key in window_peaks:
            p_x,p_y=window_peaks[key]
            main.plot(p_x,p_y,color=color,linestyle=(0,(3,1.8)),linewidth=1.05,zorder=4.5)
    for ax in (main,top):
        style_axis(ax)
    return density,main,top


def draw_scorecard(axis, density, peaks, task, methods, compact):
    rows=[]
    row_height=8.25 if compact else 10.4
    center=row_height/2
    for method in methods:
        color=COLORS[method]
        own=method=='LATENCE'
        appearance=dict(fontsize=7.1 if compact else 7.65,
                        fontweight='semibold' if own else 'normal',color=color if own else INK)
        row=DrawingArea(103,row_height)
        row.add_artist(Line2D([2.5,12],[center,center],color=color,linewidth=1.35,
                              marker=MARKERS[method],markevery=[0],markersize=4.7,
                              markeredgecolor='white',markeredgewidth=.55))
        row.add_artist(Text(17,center,method,va='center',**appearance))
        score=float(peaks[task,method]['macro_fmax_pct'])
        row.add_artist(Text(103,center,f'{score:.2f}',ha='right',va='center',**appearance))
        rows.append(row)
    if compact and len(rows)>3:
        split=(len(rows)+1)//2
        columns=[VPacker(children=part,align='left',pad=0,sep=0) for part in (rows[:split],rows[split:])]
        table=HPacker(children=columns,align='top',pad=0,sep=8)
    else:
        table=VPacker(children=rows,align='left',pad=0,sep=0)
    title=TextArea('Global Macro-Fmax (%)',textprops=dict(fontsize=7.6 if compact else 8.05,fontweight='semibold',color=INK))
    content=VPacker(children=[title,table],align='left',pad=0,sep=2.3 if compact else 4.4)
    card=AnchoredOffsetbox(loc='upper left',child=content,bbox_to_anchor=(.020,.967),
                           bbox_transform=axis.transAxes,borderpad=0,pad=.40 if compact else .52,frameon=True)
    card.patch.set(facecolor=(1,1,1,.72),edgecolor='#aab8bb',linewidth=.57)
    card.set_zorder(8)
    axis.add_artist(card)
    renderer=axis.figure.canvas.get_renderer()
    curve_points=np.vstack([axis.transData.transform(line.get_xydata()) for line in axis.lines])
    hex_centers=axis.transData.transform(density.get_offsets())
    hex_counts=np.asarray(density.get_array())
    size=card.get_window_extent(renderer).width/axis.bbox.width
    anchors=np.linspace(.020,max(.020,.980-size),9)
    costs=[]
    for x in anchors:
        card.set_bbox_to_anchor((x,.967),transform=axis.transAxes)
        box=card.get_window_extent(renderer).padded(1.0)
        on_curve=box.count_contains(curve_points)
        in_card=(hex_centers[:,0]>=box.x0)&(hex_centers[:,0]<=box.x1)&(
            hex_centers[:,1]>=box.y0)&(hex_centers[:,1]<=box.y1)
        costs.append((on_curve,float(hex_counts[in_card].sum())))
    card.set_bbox_to_anchor((anchors[costs.index(min(costs))],.967),transform=axis.transAxes)



def make_figure(peaks,points,tasks,methods,xmax,curves,window_peaks):
    rows=len(tasks)
    single=(rows==1)
    height_mm=106 if single else 72*rows+13
    fig=plt.figure(figsize=(176/25.4,height_mm/25.4))
    panels=fig.add_gridspec(rows,1,left=.116,right=.973,top=.909 if single else .946,
                            bottom=.180 if single else .083,hspace=.37)
    hexes=[]
    for i,task in enumerate(tasks):
        density,main,top=draw_domain(fig,panels[i,0],points,task,methods,xmax,curves,window_peaks)
        hexes.append(density)
        top.set_title(task.upper(),loc='left',fontsize=10.4,fontweight='semibold',pad=4.8)
        draw_scorecard(main,density,peaks,task,methods,compact=not single)
    fig.supxlabel('Training annotations per GO (log scale)',x=.5445,y=.092 if single else .043,fontsize=8.55)
    return fig,hexes


def save_figure(fig,hexes,norm,lower,folder,name,combined=False):
    for density in hexes:
        density.set_norm(norm)
    cbar_y=.020 if combined else .046
    axis=fig.add_axes((.484,cbar_y,.228,.011 if combined else .020))
    ticks=[value for value in (lower,1,3,10,30,100,300,1000,3000)
           if lower<=value<=norm.vmax]
    ticks=sorted(set(ticks))
    bar=fig.colorbar(hexes[0],cax=axis,orientation='horizontal',ticks=ticks,format='%g')
    bar.ax.minorticks_off()
    bar.ax.tick_params(direction='in',labelsize=7.25,length=2.05,pad=.9)
    bar.outline.set_linewidth(.5)
    fig.text(.472,cbar_y+(.0055 if combined else .010),'Mean GO count per hexagon',
             ha='right',va='center',fontsize=7.7)
    for ext in ('svg','pdf','png'):
        fig.savefig(folder/f'{name}.{ext}',dpi=400)
    plt.close(fig)


def export(peaks,points,curves,tasks,methods,out):
    with (out/'global_operating_points.tsv').open('w',encoding='utf-8',newline='') as f, \
            gzip.open(out/'continuous_per_GO.tsv.gz','wt',encoding='utf-8',newline='') as g, \
            (out/'local_mean_F1.tsv').open('w',encoding='utf-8',newline='') as h:
        summary,pergo,trend = (csv.writer(x,delimiter='\t',lineterminator='\n') for x in (f,g,h))
        summary.writerow(('task','method','macro_fmax_pct','threshold','n_go','f1_source'))
        pergo.writerow(('task','method','go_id','train_count','test_positives','f1_pct','ap_pct'))
        trend.writerow(('task','method','center_train_count','log10_center_plus_one','local_macro_f1_pct','n_go'))
        for t in tasks:
            for m in methods:
                key = (t,m)
                peak = peaks[key]
                summary.writerow((*key,peak['macro_fmax_pct'],peak['threshold'],len(points[key]),peak['f1_source']))
                pergo.writerows((*key,go,*v) for go,v in sorted(points[key].items()))
                centers,means,counts = curves[key]
                trend.writerows((*key,10**x-1,x,y if np.isfinite(y) else 'NA',n)
                                for x,y,n in zip(centers,means,counts))


def read_window_peaks(paths, peaks, points, width, minimum):
    curves = {}
    for path in paths:
        for record in tsv(path):
            key = record['task'],record['method']
            if key not in peaks:
                continue
            close(record['global_fmax_pct'],peaks[key]['macro_fmax_pct'],f'{key} window reference score')
            close(record['global_threshold'],peaks[key]['threshold'],f'{key} window reference threshold')
            close(record['global_n_go'],len(points[key]),f'{key} window reference GO count')
            close(record['window_width_log10'],width,f'{key} window width')
            if int(record['min_go']) != minimum:
                raise ValueError(f'{path}: use the same --min-go as the window computation')
            x = float(record['log10_center_plus_one'])
            score = float(record['window_macro_fmax_pct']) if record['window_macro_fmax_pct']!='NA' else np.nan
            series = curves.setdefault(key,{})
            if (x in series or not math.isfinite(x) or
                    (record['window_macro_fmax_pct']!='NA' and not 0<=score<=100)):
                raise ValueError(f'{path}: bad or duplicate window at {key}/{x}')
            series[x] = score
    return {key:tuple(zip(*sorted(series.items()))) for key,series in curves.items()}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS)
    parser.add_argument('--data',type=Path,default=HERE/'data')
    parser.add_argument('--report',action='append',default=[],metavar='TASK/METHOD=DIR')
    parser.add_argument('--window-width',type=float,default=.65,help='Full width on log10(1+support)')
    parser.add_argument('--window-peaks',type=Path,action='append',default=[],metavar='TSV')
    parser.add_argument('--min-go',type=int,default=30)
    parser.add_argument('--bp-preview',action='store_true',help='Use the bundled verified five-method BP inputs')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    tasks,methods = (tuple(dict.fromkeys(x)) for x in (args.tasks,args.methods))
    if args.bp_preview:
        tasks=('bp',)
    if not math.isfinite(args.window_width) or args.window_width<=0 or args.min_go<1:
        parser.error('Require a finite positive --window-width and --min-go >= 1')
    try:
        paths=overrides(args.report,{(t,m) for t in tasks for m in methods})
        if args.bp_preview:
            for method in methods:
                if method!='COSMOS':
                    paths.setdefault(('bp',method),args.data/'bp_preview')
        peaks,points=collect(args.data,tasks,methods,paths)
        window_peaks=read_window_peaks(args.window_peaks,peaks,points,args.window_width,args.min_go)
    except (OSError,ValueError,KeyError) as error:
        parser.exit(2,f'{error}\n')
    xmax = max(.15,math.ceil(10*math.log10(1+max(v[0] for rows in points.values() for v in rows.values())))/10)
    curves={}
    for key,rows in points.items():
        values = np.asarray(list(rows.values()))
        order,centers,lo,hi,eligible = windows(values[:,0],xmax,args.window_width,args.min_go)
        curves[key] = centers,local_mean(values[:,2],order,lo,hi,eligible),hi-lo
    args.out.mkdir(parents=True,exist_ok=True)
    export(peaks,points,curves,tasks,methods,args.out)
    with plt.rc_context({'font.family':'DejaVu Sans','text.color':INK,'svg.fonttype':'none','pdf.fonttype':42}):
        plots=[(t,*make_figure(peaks,points,(t,),methods,xmax,curves,window_peaks)) for t in tasks]
        lower=1/len(methods)
        vmax=max(2,max(float(hb.get_array().max()) for _,_,hexes in plots for hb in hexes))
        norm=LogNorm(vmin=lower,vmax=vmax)
        for t,fig,hexes in plots:
            save_figure(fig,hexes,norm,lower,args.out,f'Fig2_F1_SharedGO_Translucent_{t}')
        if len(tasks)>1:
            fig,hexes=make_figure(peaks,points,tasks,methods,xmax,curves,window_peaks)
            save_figure(fig,hexes,norm,lower,args.out,f'Fig2_F1_SharedGO_Translucent_{"_".join(tasks)}',combined=True)


if __name__=='__main__':
    main()
