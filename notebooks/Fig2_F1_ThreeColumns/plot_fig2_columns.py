#!/usr/bin/env python3
"""Align the MF, BP and CC F1 panels to the paired AP violin figure."""
from argparse import ArgumentParser
import csv
import gzip
from io import BytesIO
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from xml.etree import ElementTree as ET

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


HERE = Path(__file__).resolve().parent
TASKS = ('mf','bp','cc')
METHODS = ('LATENCE','InterLabelGO','MZSGO','ENGINE','COSMOS')
PAIRS = {(t,m) for t in TASKS for m in METHODS}
COLORS = {'LATENCE':'#176879','InterLabelGO':'#71649a','MZSGO':'#a8582f',
          'ENGINE':'#536772','COSMOS':'#ad4e77'}
MARKERS = {'LATENCE':'D','InterLabelGO':'o','MZSGO':'^','ENGINE':'s','COSMOS':'P'}
INK = '#242c31'
CMAP = LinearSegmentedColormap.from_list('go_count',['#f2f5f5','#dce5e6','#b3c5c8','#778e92'])
SVG = 'http://www.w3.org/2000/svg'
for prefix, uri in {
    '':SVG,'xlink':'http://www.w3.org/1999/xlink','rdf':'http://www.w3.org/1999/02/22-rdf-syntax-ns#',
    'dc':'http://purl.org/dc/elements/1.1/','cc':'http://creativecommons.org/ns#',
}.items():
    ET.register_namespace(prefix,uri)


def rows(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8-sig',newline='') as stream:
        yield from csv.DictReader(stream,delimiter='\t')


def key_of(row):
    return row['task'],row['method']


def indexed(path):
    result={}
    for row in rows(path):
        key=key_of(row)
        if key in result:
            raise ValueError(f'{path}: duplicate row for {key}')
        result[key]=row
    if result.keys()!=PAIRS:
        raise ValueError(f'{path}: expected exactly five methods in each of MF, BP and CC')
    return result


def same(a,b,label):
    if not math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-8):
        raise ValueError(f'{label}: mismatched values {a} and {b}')


def find_input(folder, pattern):
    candidates=list(folder.glob(pattern))
    if len(candidates)!=1:
        raise ValueError(f'{folder}: expected one {pattern}, found {len(candidates)}')
    return candidates[0]


def source_axes(svg_path):
    root=ET.parse(svg_path).getroot()
    _,_,width,height=map(float,root.attrib['viewBox'].split())
    axes=[g for g in root.findall(f'.//{{{SVG}}}g') if g.get('id','').startswith('axes_')]
    if len(axes)!=3:
        raise ValueError(f'{svg_path}: expected a three-domain paired-AP figure')
    spans=[]
    for task,axis in zip(TASKS,axes):
        titles={t.text for t in axis.findall(f'.//{{{SVG}}}text')}
        if task.upper() not in titles:
            raise ValueError(f'{svg_path}: paired-AP axis order must be MF, BP, CC')
        patch=axis.find(f'.//{{{SVG}}}path')
        x=np.asarray([float(v) for v in re.findall(r'[-+]?[0-9]+(?:\.[0-9]+)?',patch.attrib['d'])][::2])
        spans.append((float(x.min()),float(x.max())))
    return width,height,spans


def load_export(f1_dir, ap_dir):
    peak=indexed(f1_dir/'global_operating_points.tsv')
    aligned=indexed(find_input(ap_dir,'Fig2_full_fixed_metrics_*.tsv'))
    provenance=json.loads(find_input(ap_dir,'Fig2_full_fixed_inputs_*.json').read_text(encoding='utf-8'))
    if provenance['protocol']!='full_fixed' or provenance['distribution']!='paired':
        raise ValueError('Expected the full-fixed paired-AP reference')
    points={key:{} for key in PAIRS}
    for row in rows(f1_dir/'continuous_per_GO.tsv.gz'):
        key=key_of(row)
        go=row['go_id']
        train,test=int(row['train_count']),int(row['test_positives'])
        f1,ap=float(row['f1_pct']),float(row['ap_pct'])
        if key not in points or go in points[key] or not (train>=0 and test>0 and 0<=f1<=100 and 0<=ap<=100):
            raise ValueError(f'Invalid or repeated per-GO row {key}/{go}')
        points[key][go]=(train,test,f1,ap)
    for task in TASKS:
        ref={go:v[:2] for go,v in points[task,'LATENCE'].items()}
        ap_origin=provenance['inputs'][task]
        expected_path=Path(ap_origin.get('LATENCE_update_report') or ap_origin['full_baseline_report'])
        report_source=Path(peak[task,'LATENCE']['f1_source']).parent
        if report_source.name!=expected_path.name:
            raise ValueError(f'{task}: LATENCE comes from different runs in the AP and F1 figures')
        for method in METHODS:
            key=task,method
            values=points[key]
            if not values or {go:v[:2] for go,v in values.items()}!=ref:
                raise ValueError(f'{key}: different GO labels or train/test support')
            p,a=peak[key],aligned[key]
            same(len(values),p['n_go'],f'{key} F1 GO count')
            same(len(values),a['n_all'],f'{key} AP GO count')
            same(math.fsum(v[2] for v in values.values())/len(values),p['macro_fmax_pct'],f'{key} per-GO F1 mean')
            same(p['macro_fmax_pct'],a['macro_fmax_pct'],f'{key} aligned all Macro-Fmax')
            same(math.fsum(v[3] for v in values.values())/len(values),a['macro_ap_pct'],f'{key} aligned Macro-AP')
    data={key:[] for key in PAIRS}
    for row in rows(f1_dir/'local_mean_F1.tsv'):
        key=key_of(row)
        x=float(row['log10_center_plus_one'])
        score=float(row['local_macro_f1_pct']) if row['local_macro_f1_pct']!='NA' else np.nan
        count=int(row['n_go'])
        if key not in points or not math.isfinite(x) or (row['local_macro_f1_pct']!='NA' and not 0<=score<=100):
            raise ValueError(f'Invalid exported trend for {key}')
        if not 0<=count<=len(points[key]) or (data[key] and x<=data[key][-1][0]):
            raise ValueError(f'Invalid or unordered trend samples for {key}')
        data[key].append((x,score))
    if any(not v for v in data.values()):
        raise ValueError('The trends must include all 15 task-method pairs')
    return peak,points,{key:np.asarray(v).T for key,v in data.items()}


def style(axis):
    axis.tick_params(direction='in',width=.62,length=2.4,labelsize=7.1,pad=3.0,colors=INK)
    for spine in axis.spines.values():
        spine.set(color='#526167',linewidth=.60)


def draw_scores(ax, peaks, task):
    ax.set(xlim=(0,1),ylim=(0,1),xticks=[],yticks=[])
    ax.set_facecolor('#f6f8f8')
    ax.text(.048,.76,'Global Macro-Fmax (%)',transform=ax.transAxes,
            fontsize=6.9,fontweight='semibold',va='center',color=INK)
    for i,method in enumerate(METHODS):
        x=.067+.321*(i%3)
        y=.43-.29*(i//3)
        color=COLORS[method]
        own=method=='LATENCE'
        ax.plot(x,y,marker=MARKERS[method],linestyle='none',color=color,markersize=3.55,
                markeredgecolor='white',markeredgewidth=.33,transform=ax.transAxes,clip_on=False)
        score=float(peaks[task,method]['macro_fmax_pct'])
        ax.text(x+.055,y,f'{score:.2f}',transform=ax.transAxes,ha='left',va='center',
                fontsize=7.1,fontweight='semibold' if own else 'normal',color=color if own else INK)
    for side in ax.spines.values():
        side.set(color='#526167',linewidth=.60)
    # The upper spine of the data axes also borders this strip.
    ax.spines['bottom'].set_visible(False)


def make_f1(peak,points,curves,width,spans,domain_titles=True):
    height=240 if domain_titles else 228
    fig=plt.figure(figsize=(width/72,height/72))
    xmax=math.ceil(10*math.log10(1+max(v[0] for data in points.values() for v in data.values())))/10
    hexes=[]
    for i,(task,(left,right)) in enumerate(zip(TASKS,spans)):
        main=fig.add_axes((left/width,35/height,(right-left)/width,109/height))
        scores=fig.add_axes((left/width,144/height,(right-left)/width,30/height))
        top=fig.add_axes((left/width,180/height,(right-left)/width,25/height),sharex=main)
        gos=sorted(points[task,'LATENCE'])
        x=np.log10(1+np.asarray([points[task,'LATENCE'][g][0] for g in gos]))
        values=np.asarray([[points[task,m][g][2] for g in gos] for m in METHODS])
        density=main.hexbin(np.tile(x,len(METHODS)),values.ravel(),
                            C=np.full(values.size,1/len(METHODS)),reduce_C_function=math.fsum,
                            gridsize=(29,15),extent=(0,xmax,-1.5,101.5),cmap=CMAP,
                            edgecolors='white',linewidths=.32,zorder=2)
        same(math.fsum(density.get_array()),len(gos),f'{task} normalized hexbin count')
        hexes.append(density)
        ticks=[v for v in (1,10,100,1000,10000) if np.log10(v+1)<=xmax]
        if (x==0).any():
            ticks=[0,*ticks]
        labels=[f'{v//1000}k' if v>=1000 else str(v) for v in ticks]
        main.set(xlim=(-.045,xmax+.045),ylim=(-3,103),yticks=[0,25,50,75,100],
                 xticks=np.log10(np.asarray(ticks)+1),xticklabels=labels)
        for j,method in enumerate(METHODS):
            cx,cy=curves[task,method]
            own=method=='LATENCE'
            main.plot(cx,cy,color='white',linewidth=2.05 if own else 1.75,zorder=3.5)
            main.plot(cx,cy,color=COLORS[method],linewidth=1.36 if own else .98,
                      marker=MARKERS[method],markevery=(9+5*j,37),markersize=3.25 if own else 2.85,
                      markeredgecolor='white',markeredgewidth=.42,zorder=5 if own else 4)
        top.hist(x,bins=np.linspace(0,xmax,24),color='#8fa6ab',edgecolor='white',linewidth=.39)
        top.yaxis.set_major_locator(MaxNLocator(nbins=2,integer=True))
        main.set_axisbelow(True)
        main.grid(axis='y',color='#e5ebed',linewidth=.53)
        for ax in (main,top):
            style(ax)
        top.tick_params(axis='x',labelbottom=False,bottom=False)
        if i==0:
            main.set_ylabel('Per-GO F1 (%)',fontsize=8.05,labelpad=5)
            top.set_ylabel('GO count',fontsize=7.55,labelpad=5)
        else:
            main.tick_params(axis='y',labelleft=False)
        if domain_titles:
            top.set_title(task.upper(),fontsize=9.0,fontweight='semibold',pad=4.3)
        draw_scores(scores,peak,task)
    for density in hexes:
        density.set_norm(LogNorm(vmin=.2,vmax=max(2,max(float(hb.get_array().max()) for hb in hexes))))
    handles=[Line2D([],[],color=COLORS[m],linewidth=1.2,marker=MARKERS[m],markersize=4.1,
                    markeredgecolor='white',markeredgewidth=.36,label=m) for m in METHODS]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,(height-4)/height),
               frameon=False,ncol=len(METHODS),fontsize=7.2,handlelength=1.45,
               handletextpad=.42,columnspacing=1.1,borderaxespad=0)
    fig.text(.535,18/height,'Training annotations per GO (log scale)',fontsize=7.6,ha='center')
    bar_axis=fig.add_axes((.535,7/height,.184,3.8/height))
    bar=fig.colorbar(hexes[0],cax=bar_axis,orientation='horizontal',
                     ticks=[v for v in (.2,1,10,100) if v<=hexes[0].norm.vmax],format='%g')
    bar.outline.set_linewidth(.45)
    bar.ax.minorticks_off()
    bar.ax.tick_params(direction='in',length=1.4,labelsize=6.2,pad=.3)
    fig.text(.527,8.4/height,'Mean GO count per hexagon',fontsize=6.6,ha='right',va='center')
    return fig


def rekey(root,prefix):
    ids={node.get('id'):prefix+node.get('id') for node in root.iter() if node.get('id')}
    for node in root.iter():
        for attribute,value in list(node.attrib.items()):
            if attribute=='id':
                node.set(attribute,ids[value])
            elif value.startswith('#') and value[1:] in ids:
                node.set(attribute,'#'+ids[value[1:]])
            elif 'url(#' in value:
                node.set(attribute,re.sub(r'url\(#([^)]*)\)',lambda m:f'url(#{ids.get(m[1],m[1])})',value))


def stitch(ap_path,f1,width,ap_height,path):
    ap=ET.parse(ap_path).getroot()
    carry=BytesIO()
    f1.savefig(carry,format='svg')
    lower=ET.fromstring(carry.getvalue())
    f1_height=float(lower.attrib['viewBox'].split()[-1])
    gap=2
    height=ap_height+gap+f1_height
    result=ET.Element(f'{{{SVG}}}svg',width=f'{width:.8f}pt',height=f'{height:.8f}pt',
                      viewBox=f'0 0 {width:.8f} {height:.8f}',version='1.1')
    ET.SubElement(result,f'{{{SVG}}}rect',width='100%',height='100%',fill='white')
    for svg,y,h,prefix in ((ap,0,ap_height,'ap_'),(lower,ap_height+gap,f1_height,'f1_')):
        rekey(svg,prefix)
        for k,v in dict(x='0',y=str(y),width=f'{width:.8f}',height=f'{h:.8f}').items():
            svg.set(k,v)
        result.append(svg)
    ET.ElementTree(result).write(path,encoding='utf-8',xml_declaration=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--f1-dir',type=Path,default=HERE/'data/f1')
    parser.add_argument('--ap-dir',type=Path,default=HERE/'data/paired_ap')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    try:
        peak,points,curves=load_export(args.f1_dir,args.ap_dir)
        ap=find_input(args.ap_dir,'Fig2_full_fixed_perGO_AP_paired_split_*.svg')
        width,height,spans=source_axes(ap)
    except (OSError,ValueError,KeyError) as error:
        parser.exit(2,f'{error}\n')
    args.out.mkdir(parents=True,exist_ok=True)
    with plt.rc_context({'font.family':'DejaVu Sans','text.color':INK,'svg.fonttype':'none','pdf.fonttype':42}):
        f1=make_f1(peak,points,curves,width,spans)
        for ext in ('svg','pdf','png'):
            f1.savefig(args.out/f'Fig2_F1_MF_BP_CC_columns.{ext}',dpi=400)
        plt.close(f1)
        child=make_f1(peak,points,curves,width,spans,domain_titles=False)
        combined=args.out/'Fig2_AP_F1_two_layers.svg'
        stitch(ap,child,width,height,combined)
        plt.close(child)
    if inkscape:=shutil.which('inkscape'):
        for ext in ('pdf','png'):
            destination=combined.with_suffix('.'+ext)
            subprocess.run([inkscape,str(combined),f'--export-filename={destination}','--export-dpi=400'],
                           check=True)
    else:
        print(f'Two-layer vector output: {combined}. Install Inkscape to also render the combined PNG and PDF.')


if __name__=='__main__':
    main()
