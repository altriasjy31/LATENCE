#!/usr/bin/env python3
"""Render the verified v096 full-fixed comparison and Rare GO AP distributions."""
from argparse import ArgumentParser
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


HERE = Path(__file__).resolve().parent
TASKS = ('mf', 'bp', 'cc')
METHODS = ('LATENCE', 'InterLabelGO', 'MZSGO', 'ENGINE')
METRICS = (
    ('macro_ap_pct', 'Macro-AP', '#1D506E'),
    ('macro_fmax_pct', 'Macro-Fmax', '#8CABBD'),
    ('rare_macro_ap_pct', 'Rare Macro-AP', '#BD6A3F'),
)
NAVY = '#1D506E'
INK = '#242F36'
GRID = '#E5E9EC'


def read_tsv(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def by_summary(rows):
    result = {}
    for row in rows:
        if row['protocol'] != 'full_fixed':
            raise ValueError(f'Expected full_fixed, found {row["protocol"]}')
        key = (row['task'].lower(), row['method'])
        if key in result:
            raise ValueError(f'Duplicate summary row: {key}')
        result[key] = row
    return result


def group_terms(rows):
    groups = {}
    for r in rows:
        if r['protocol'] != 'full_fixed':
            raise ValueError(f'Expected full_fixed per-GO rows, found {r["protocol"]}')
        key = (r['task'].lower(), r['method'])
        terms = groups.setdefault(key, {})
        if r['go_id'] in terms:
            raise ValueError(f'Duplicate GO: {key}/{r["go_id"]}')
        terms[r['go_id']] = r
    return groups


def percent(value):
    x = float(value)
    if not np.isfinite(x) or not 0 <= x <= 100 + 1e-10:
        raise ValueError(f'Expected a finite percentage in [0,100], found {value}')
    return min(x, 100.)


def go_identity(terms):
    return {go: (int(r['go_idx']), int(r['train_core_count']), int(r['test_positive_count']))
            for go, r in terms.items()}


def update_cc(summary, terms, folder):
    update = by_summary(read_tsv(folder/'Fig2_AP_headline.tsv'))
    key = ('cc','LATENCE')
    if set(update) != {key} or key not in summary:
        raise ValueError('CC update must contain exactly the cc/LATENCE row')
    for field in ('n_all','n_rare','rare_train_count_max'):
        if int(summary[key][field]) != int(update[key][field]):
            raise ValueError(f'Updated CC {field} differs from the frozen denominator')
    summary[key] = update[key]
    if terms is not None:
        updated = group_terms(read_tsv(folder/'rare_per_go_ap.tsv.gz'))
        if set(updated) != {key}:
            raise ValueError('CC update must contain only cc/LATENCE per-GO data')
        if key not in terms or go_identity(updated[key]) != go_identity(terms[key]):
            raise ValueError('Updated CC per-GO rows differ from the frozen IDs or supports')
        terms[key] = updated[key]


def series(summary, terms, tasks, methods):
    values = {}
    for task in tasks:
        reference_counts = None
        reference_terms = None
        for method in methods:
            key = task, method
            if key not in summary:
                raise ValueError(f'Missing summary row for {key}')
            r = summary[key]
            stats = [percent(r[field]) for field,_,_ in METRICS]
            counts = tuple(int(r[k]) for k in ('n_all','n_rare','rare_train_count_max'))
            if not (counts[0] >= counts[1] > 0 and counts[2] > 0):
                raise ValueError(f'Invalid GO counts at {key}')
            if reference_counts is None:
                reference_counts = counts
            if counts != reference_counts:
                raise ValueError(f'Inconsistent GO counts or Rare boundary at {key}')
            if terms is None:
                values[key] = stats, None
                continue
            if key not in terms:
                raise ValueError(f'Missing per-GO AP for {key}')
            identity = go_identity(terms[key])
            if len(identity) != counts[1] or len({v[0] for v in identity.values()})!=len(identity):
                raise ValueError(f'Weak or duplicated GO coverage in {key}')
            if not all(0 < c <= counts[2] and p > 0 for _,c,p in identity.values()):
                raise ValueError(f'GO outside the frozen Rare range in {key}')
            if reference_terms is None:
                reference_terms = identity
            if identity != reference_terms:
                raise ValueError(f'GO IDs or supports differ across methods in {key}')
            ap = np.array([percent(t['ap_pct']) for t in terms[key].values()])
            if not np.isclose(ap.mean(),stats[2],rtol=0,atol=1e-7):
                raise ValueError(f'{key}: per-GO mean {ap.mean():.7f} differs from Rare Macro-AP {stats[2]:.7f}')
            values[key] = stats, ap
    return values


def axes(tasks, methods, *, top, y_max, y_label):
    width = 180/25.4 if len(tasks)>1 else 91/25.4
    fig, grid = plt.subplots(1,len(tasks), figsize=(width, 2.48), sharey=True, squeeze=False)
    fig.subplots_adjust(left=.086 if len(tasks)>1 else .166, right=.987, bottom=.287, top=top, wspace=.19)
    for i, (task, ax) in enumerate(zip(tasks, grid[0])):
        ax.set_title(task.upper(), fontsize=9.0, pad=5, color=INK, fontweight='semibold')
        ax.set_ylim(0, y_max)
        ax.set_yticks(np.linspace(0,y_max,5))
        ax.set_xlim(-.52, len(methods)-.48)
        ax.set_xticks(np.arange(len(methods)), methods, rotation=34, ha='right', rotation_mode='anchor')
        ax.tick_params(axis='x', labelsize=7.1, length=0, pad=5)
        ax.tick_params(axis='y', labelsize=7.0, length=0, pad=4, labelleft=i==0)
        ax.tick_params(colors=INK)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=GRID, linewidth=.55)
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color('#A9B2B7')
        ax.spines['bottom'].set_linewidth(.65)
        for label in ax.get_xticklabels():
            if label.get_text() == 'LATENCE':
                label.set_color(NAVY)
                label.set_fontweight('semibold')
    grid[0,0].set_ylabel(y_label, fontsize=8.1, color=INK, labelpad=5)
    return fig, grid[0]


def draw_summary(values, tasks, methods):
    highest = max(max(values[t,m][0]) for t in tasks for m in methods)
    y_max = max(40, min(100, 20 * (int(highest/20)+1)))
    fig, panels = axes(tasks, methods, top=.758, y_max=y_max, y_label='Score (%)')
    for t, ax in zip(tasks, panels):
        x = np.arange(len(methods))
        for i, (_, _, color) in enumerate(METRICS):
            ax.bar(x+(i-1)*.233, [values[t,m][0][i] for m in methods],
                   width=.193, color=color, linewidth=0, zorder=3)
    handles = [Patch(color=color,label=label) for _,label,color in METRICS]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52,.982), ncol=3, frameon=False,
               fontsize=7.7, handlelength=1.15, handletextpad=.45, columnspacing=1.45)
    return fig


def density(points):
    """Gaussian KDE with boundary reflections at 0 and 100."""
    grid = np.linspace(0,100,301)
    sd = points.std(ddof=1)
    iqr = np.diff(np.quantile(points,[.25,.75]))[0]/1.349
    scale = min(sd,iqr) if iqr>0 else sd
    bandwidth = max(1.25, .9*scale*len(points)**(-.2))
    loc = np.r_[points,-points,200-points]
    weights = np.exp(-.5*((grid[:,None]-loc[None,:])/bandwidth)**2).sum(axis=1)
    return grid, weights/weights.max()


def draw_violin(values, tasks, methods):
    fig, panels = axes(tasks, methods, top=.758, y_max=100, y_label='Per-GO AP (%)')
    for t, ax in zip(tasks, panels):
        for i, method in enumerate(methods):
            stats, ap = values[t,method]
            color = '#A4C3D0' if method == 'LATENCE' else '#DCE3E7'
            if len(ap)>1 and np.ptp(ap)>0:
                grid, width = density(ap)
                ax.fill_betweenx(grid, i-.31*width, i+.31*width, color=color, linewidth=0, zorder=2)
            ax.plot([i-.22,i+.22],[stats[2]]*2, color=NAVY, lw=2.1, solid_capstyle='round',
                    zorder=4, clip_on=False)
    fig.legend(handles=[Line2D([0],[0], color=NAVY, lw=2.1,label='Rare Macro-AP')],
               loc='upper center', bbox_to_anchor=(.52,.982), frameon=False, fontsize=7.7,
               handlelength=1.45, handletextpad=.55)
    return fig


def write_figure(fig, out, stem, formats):
    for suffix in formats:
        fig.savefig(out/f'{stem}.{suffix}', dpi=360, facecolor='white')
    plt.close(fig)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=HERE/'data/Fig2_AP_headline.tsv')
    parser.add_argument('--per-go', type=Path, default=HERE/'data/rare_per_go_ap.tsv.gz')
    parser.add_argument('--cc-update', type=Path, help='Directory with a newer frozen-cohort cc/LATENCE bundle')
    parser.add_argument('--out', type=Path, default=HERE/'figures')
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    parser.add_argument('--methods', nargs='+', default=list(METHODS))
    parser.add_argument('--figure', choices=('all','headline','violin'), default='all')
    parser.add_argument('--formats', nargs='+', choices=('svg','pdf','png'), default=['svg','pdf','png'])
    a = parser.parse_args(argv)
    if len(set(a.tasks))!=len(a.tasks) or len(set(a.methods))!=len(a.methods):
        parser.error('Tasks and methods must be unique')
    base = by_summary(read_tsv(a.summary))
    terms = None if a.figure=='headline' else group_terms(read_tsv(a.per_go))
    if a.cc_update is not None:
        update_cc(base, terms, a.cc_update)
    values = series(base, terms, a.tasks, a.methods)
    a.out.mkdir(parents=True, exist_ok=True)
    suffix = '' if a.tasks==list(TASKS) else '_'+'_'.join(a.tasks)
    with plt.rc_context({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
                         'svg.fonttype':'none','pdf.fonttype':42,'axes.unicode_minus':False}):
        if a.figure in ('all','headline'):
            write_figure(draw_summary(values,a.tasks,a.methods),a.out,'Fig2_headline'+suffix,a.formats)
        if a.figure in ('all','violin'):
            write_figure(draw_violin(values,a.tasks,a.methods),a.out,'Fig2_rare_AP_violin'+suffix,a.formats)
    metadata = dict(protocol='full_fixed',tasks=a.tasks,methods=a.methods,summary=str(a.summary),
                    per_go=str(a.per_go) if terms is not None else None,
                    cc_update=str(a.cc_update) if a.cc_update else None)
    if a.cc_update and (a.cc_update/'sources.json').is_file():
        update = json.loads((a.cc_update/'sources.json').read_text())
        metadata['cc_checkpoint_step'] = update.get('checkpoint_step')
        metadata['cc_checkpoint_sha256'] = update.get('checkpoint_sha256')
    elif a.cc_update is None and a.summary==HERE/'data/Fig2_AP_headline.tsv':
        metadata['cc_checkpoint_step'] = 4080
    (a.out/f'plot_inputs{suffix}.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(a.out.resolve())


if __name__ == '__main__':
    main()
