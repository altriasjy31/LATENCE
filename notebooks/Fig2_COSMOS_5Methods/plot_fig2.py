#!/usr/bin/env python3
"""Render the three Fig. 2 views from one five-method COSMOS-mapped evaluation."""
from argparse import ArgumentParser
import csv
import gzip
import json
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch
from matplotlib.transforms import Bbox
import numpy as np

from contract import MASKS, METHODS, METRICS, SCHEMA, TASKS

COLORS = {'LATENCE': '#287988', 'InterLabelGO': '#70699C', 'MZSGO': '#AB6536',
          'ENGINE': '#687783', 'COSMOS': '#A24C70'}
FILLS = {'LATENCE': '#A6CED4', 'InterLabelGO': '#C7C4DA', 'MZSGO': '#DDC0A2',
         'ENGINE': '#D0D8DC', 'COSMOS': '#DDB6C5'}
LABELS = ('Macro-AP', 'Macro-Fmax', 'Rare Macro-AP')
BAR_COLORS = ('#1D506E', '#8CABBD', '#BD6A3F')
INK = '#242C31'
GRID = np.arange(1001) / 1000
CAPTIONS = {'exclude_direct': 'COSMOS-mapped candidates (direct edges excluded)',
            'all_candidates': 'COSMOS-mapped candidates'}


def rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream, delimiter='\t')


def register(store, key, value, path):
    if key in store:
        raise ValueError(f'{path}: duplicate {key}')
    store[key] = value


def percentage(value):
    result = float(value)
    if not np.isfinite(result) or not 0 <= result <= 100 + 1e-10:
        raise ValueError(f'Invalid percentage: {value}')
    return min(result, 100.)


def read_task(folder, task, mask):
    metadata = json.loads((folder / 'run.json').read_text(encoding='utf-8'))
    protocol = 'cosmos_fewshot_' + mask
    if ((metadata.get('schema'), metadata.get('task'), metadata.get('protocol'),
         metadata.get('candidate_mask'), metadata.get('methods'), metadata.get('beta'))
            != (SCHEMA, task, protocol, mask, list(METHODS), 1)):
        raise ValueError(f'{folder}: expected a complete five-method {task}/{mask} report')
    primary, per_go, curves = {}, {m: {} for m in METHODS}, {m: {} for m in METHODS}

    def checked_rows(name):
        path = folder / name
        for row in rows(path):
            if (row['protocol'] != protocol or row['task'] != task or row['method'] not in METHODS):
                raise ValueError(f'{path}: mixed protocol, task or method')
            yield row['method'], row, path

    for method, row, path in checked_rows('Fig2_primary.tsv'):
        if row['min_test_positive'] == '1' and row['group'] in ('all', 'rare'):
            register(primary, (method, row['group']), row, path)
    for method, row, path in checked_rows('per_go.tsv.gz'):
        register(per_go[method], row['go_id'], row, path)
    for method, row, path in checked_rows('fbeta_thresholds.tsv.gz'):
        if row['group'] == 'all' and float(row['beta']) == 1 and row['min_test_positive'] == '1':
            register(curves[method], float(row['threshold']),
                     (percentage(row['macro_fbeta_pct']), int(row['n_eligible_go'])), path)

    reference, result = None, {}
    for method in METHODS:
        full, rare = (primary[method, group] for group in ('all', 'rare'))
        terms = sorted(per_go[method].values(), key=lambda row: int(row['go_idx']))
        ids = [(r['go_id'], int(r['go_idx']), int(r['train_core_count']), int(r['test_positive_count']),
                int(r['candidate_proteins']), r['tier']) for r in terms]
        if len({item[1] for item in ids}) != len(ids) or any(
                idx < 0 or count < 0 or not 0 <= pos <= pairs for _, idx, count, pos, pairs, _ in ids):
            raise ValueError(f'{task}/{method}: invalid GO indices or paired support')
        if reference is None:
            reference = ids
        if reference != ids:
            raise ValueError(f'{task}/{method}: GO IDs, training counts or pair support differ across methods')
        all_ap = np.asarray([percentage(r['ap_pct']) for r in terms if int(r['test_positive_count']) > 0])
        rare_ap = np.asarray([percentage(r['ap_pct']) for r in terms
                              if r['tier'] == 'rare' and int(r['test_positive_count']) > 0])
        n_all, n_rare = int(full['n_eligible_go']), int(rare['n_eligible_go'])
        if len(all_ap) != n_all or len(rare_ap) != n_rare or n_all == 0:
            raise ValueError(f'{task}/{method}: report and plotted GO counts differ')
        stats = (percentage(full['macro_ap_pct']), percentage(full['macro_fmax_pct']),
                 percentage(rare['macro_ap_pct']) if n_rare else np.nan)
        if (not np.isclose(all_ap.mean(), stats[0], rtol=0, atol=1e-8)
                or (n_rare and not np.isclose(rare_ap.mean(), stats[2], rtol=0, atol=1e-8))):
            raise ValueError(f'{task}/{method}: per-GO AP averages differ from the headline')
        if sorted(curves[method]) != GRID.tolist():
            raise ValueError(f'{task}/{method}: expected the complete 1,001-point F1 curve')
        f1, n = np.asarray([curves[method][t] for t in GRID]).T
        peak = int(np.flatnonzero(f1 >= f1.max() - 1e-10)[0])
        if (not np.all(n == n_all) or not np.isclose(f1[peak], stats[1], rtol=0, atol=1e-8)
                or GRID[peak] != float(full['threshold'])):
            raise ValueError(f'{task}/{method}: curve peak, threshold or GO count differs from the headline')
        result[task, method] = dict(stats=stats, all=all_ap, rare=rare_ap, f1=f1, peak=peak)
    return result, metadata


def panels(tasks, mask, ylabel, ylim, ticks, *, categories=False, legend=False):
    width = 180 if len(tasks) > 1 else 112
    fig, grid = plt.subplots(1, len(tasks), figsize=(width / 25.4, 75 / 25.4), sharey=True, squeeze=False)
    fig.suptitle(CAPTIONS[mask], y=.988, fontsize=8, color=INK)
    fig.subplots_adjust(left=.092 if len(tasks) > 1 else .126, right=.978,
                        bottom=.272 if categories else .145, top=.756 if legend else .825, wspace=.23)
    for i, (task, ax) in enumerate(zip(tasks, grid[0])):
        ax.set_title(task.upper(), fontsize=9, fontweight='semibold', color=INK, pad=5)
        ax.set(ylim=ylim, yticks=ticks)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#E4E9EB', linewidth=.48)
        ax.tick_params(direction='in', top=True, right=True, length=3, width=.62,
                       colors=INK, labelsize=7.1, pad=3, labelleft=i == 0)
        for spine in ax.spines.values():
            spine.set_color(INK)
            spine.set_linewidth(.65)
        if categories:
            ax.set_xlim(-.48, len(METHODS) - .52)
            ax.set_xticks(np.arange(len(METHODS)), METHODS, rotation=34, ha='right', rotation_mode='anchor')
            for label, method in zip(ax.get_xticklabels(), METHODS):
                label.set_color(COLORS[method])
    grid[0, 0].set_ylabel(ylabel, fontsize=8.1, color=INK, labelpad=5)
    return fig, grid[0]


def legend(fig, handles):
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.535, .916), frameon=False,
               ncol=len(handles), fontsize=7.5, handlelength=1.25, handletextpad=.42, columnspacing=.94)


def density(points):
    """Reflected KDE, using the same AP bounds and scaling as the original violin panels."""
    y = np.linspace(0, 100, 401)
    sd = points.std(ddof=1)
    iqr = np.diff(np.quantile(points, [.25, .75]))[0] / 1.349
    bandwidth = max(1.05, .9 * (min(sd, iqr) if iqr > 0 else sd) * len(points)**(-.2))
    loc = np.r_[points, -points, 200 - points]
    weights = np.zeros(len(y))
    for block in np.array_split(loc, max(1, (len(loc) + 1023) // 1024)):
        weights += np.exp(-.5 * ((y[:, None] - block[None, :]) / bandwidth)**2).sum(axis=1)
    return y, weights / weights.max()


def plot_per_go(data, tasks, mask, distribution):
    rare = distribution == 'rare'
    fig, axes = panels(tasks, mask, 'Rare per-GO AP (%)' if rare else 'Per-GO AP (%)',
                       (-1.5, 101.5), [0, 25, 50, 75, 100], categories=True, legend=True)
    for task, ax in zip(tasks, axes):
        for i, method in enumerate(METHODS):
            entry = data[task, method]
            points = entry[distribution]
            if len(points) >= 5 and np.ptp(points) > 0:
                y, shape = density(points)
                ax.fill_betweenx(y, i - .35 * shape, i + .35 * shape, where=shape > .004,
                                 interpolate=True, facecolor=FILLS[method], edgecolor=COLORS[method],
                                 linewidth=.45, zorder=2)
            elif 0 < len(points) < 5:
                offsets = np.linspace(-.10, .10, len(points)) if len(points) > 1 else [0]
                ax.scatter(i + np.asarray(offsets), points, s=12, color=COLORS[method], zorder=3)
            center = entry['stats'][2 if rare else 0]
            if np.isfinite(center):
                ax.plot([i - .20, i + .20], [center, center], color=INK, lw=2,
                        solid_capstyle='round', zorder=4)
    legend(fig, [Line2D([0], [0], color=INK, lw=2, label='Rare Macro-AP' if rare else 'Macro-AP')])
    return fig


def plot_summary(data, tasks, mask):
    fig, axes = panels(tasks, mask, 'Score (%)', (0, 100), [0, 25, 50, 75, 100],
                       categories=True, legend=True)
    for task, ax in zip(tasks, axes):
        scores = np.asarray([data[task, method]['stats'] for method in METHODS])
        for j, color in enumerate(BAR_COLORS):
            ax.bar(np.arange(len(METHODS)) + (j - 1) * .235, scores[:, j], width=.195, color=color, zorder=3)
    legend(fig, [Patch(color=color, label=label) for color, label in zip(BAR_COLORS, LABELS)])
    return fig


def annotate_peaks(ax, curves, peaks):
    """Place peak values inside the axes while preferring spaces clear of curves and values."""
    renderer = ax.figure.canvas.get_renderer()
    paths = [line.get_transform().transform_path(line.get_path()) for line in curves]
    marker_radius = renderer.points_to_pixels(4)
    protected = [Bbox.from_bounds(x - marker_radius, y - marker_radius, 2 * marker_radius, 2 * marker_radius)
                 for x, y in (ax.transData.transform((t, v)) for _, t, v in peaks)]
    best = max(v for _, _, v in peaks)
    for method, t, value in sorted(peaks, key=lambda row: -row[2]):
        label = ax.annotate(f'{value:.2f}', (t, value), xytext=(0, 8), textcoords='offset points',
                            ha='center', va='center', fontsize=7.2, color=COLORS[method], zorder=7,
                            fontweight='semibold' if np.isclose(value, best, atol=1e-10, rtol=0) else 'normal')
        placements = ((dx, dy, align) for dy, (dx, align) in product(
            (8, -8, 15, -15, 23, -23, 31, -31, 39, -39, 47, -47),
            ((0, 'center'), (7, 'left'), (-7, 'right'), (18, 'left'), (-18, 'right'),
             (30, 'left'), (-30, 'right'))))
        chosen = None
        lowest = float('inf')
        for dx, dy, align in placements:
            label.set_position((dx, dy))
            label.set_ha(align)
            box = label.get_window_extent(renderer).padded(1)
            if not (ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1)):
                continue
            cost = (20 * sum(box.overlaps(other) for other in protected)
                    + sum(path.intersects_bbox(box, filled=False) for path in paths))
            if cost < lowest:
                chosen, lowest = (dx, dy, align, box), cost
            if cost == 0:
                break
        if chosen is None:
            raise ValueError(f'Cannot place the peak label for {method} inside the axes')
        dx, dy, align, box = chosen
        label.set_position((dx, dy))
        label.set_ha(align)
        protected.append(box)
        if np.hypot(dx, dy) > 24:
            x = np.clip(ax.transData.transform((t, value))[0], box.x0, box.x1)
            y = np.clip(ax.transData.transform((t, value))[1], box.y0, box.y1)
            end = ax.transData.inverted().transform((x, y))
            ax.add_artist(ConnectionPatch((t, value), end, 'data', 'data', axesA=ax, axesB=ax,
                                          shrinkA=4, shrinkB=1, lw=.5, color=COLORS[method],
                                          alpha=.58, zorder=5))


def plot_f1(data, tasks, mask):
    ymax = min(100, 10 * np.ceil((max(d['stats'][1] for d in data.values()) + 6) / 10))
    ticks = plt.MaxNLocator(nbins=5, integer=True).tick_values(0, ymax)
    fig, axes = panels(tasks, mask, 'Macro-F1 (%)', (0, ymax), ticks[ticks <= ymax], legend=True)
    for task, ax in zip(tasks, axes):
        ax.set(xlim=(0, 1), xticks=[0, .25, .5, .75, 1], xticklabels=['0', '0.25', '0.5', '0.75', '1'])
        ax.set_xlabel('Score threshold', fontsize=8.1, color=INK, labelpad=4)
        curves, peaks = [], []
        for method in METHODS:
            entry = data[task, method]
            p = entry['peak']
            t, val = GRID[p], entry['f1'][p]
            line, = ax.plot(GRID, entry['f1'], color=COLORS[method],
                            lw=1.28 if method == 'LATENCE' else 1.0, zorder=4)
            curves.append(line)
            peaks.append((method, t, val))
            ax.plot(t, val, marker='*', markersize=7.0, linestyle='none', color=COLORS[method],
                    mec=INK, mew=.35, clip_on=False, zorder=6)
        annotate_peaks(ax, curves, peaks)
    legend(fig, [Line2D([0], [0], color=COLORS[method], lw=1.3, label=method) for method in METHODS])
    return fig


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=Path('outputs/fig2_cosmos_5methods_data'))
    parser.add_argument('--out', type=Path, default=Path('outputs/fig2_cosmos_5methods'))
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    parser.add_argument('--candidate-mask', choices=MASKS, default='exclude_direct')
    parser.add_argument('--distribution', choices=('rare', 'all'), default='all')
    parser.add_argument('--formats', nargs='+', choices=('svg', 'pdf', 'png'), default=['svg', 'pdf', 'png'])
    args = parser.parse_args(argv)
    if len(set(args.tasks)) != len(args.tasks):
        parser.error('Tasks must be unique')
    data, inputs = {}, {}
    for task in args.tasks:
        folder = args.report / args.candidate_mask / task
        try:
            task_data, metadata = read_task(folder, task, args.candidate_mask)
        except (OSError, EOFError, KeyError, ValueError) as error:
            parser.exit(2, f'{task.upper()}: {error}\n')
        data.update(task_data)
        inputs[task] = {'report': str(folder.resolve()), 'latence': metadata['predictions']['LATENCE'],
                        'eligible_go': metadata['eligible_go']}
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = f'_{args.candidate_mask}_' + '_'.join(args.tasks)
    with plt.rc_context({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'svg.fonttype': 'none', 'pdf.fonttype': 42}):
        figures = ((f'Fig2_COSMOS_perGO_AP_{args.distribution}', plot_per_go(
                       data, args.tasks, args.candidate_mask, args.distribution)),
                   ('Fig2_COSMOS_summary', plot_summary(data, args.tasks, args.candidate_mask)),
                   ('Fig2_COSMOS_MacroF1_threshold', plot_f1(data, args.tasks, args.candidate_mask)))
        for name, fig in figures:
            for ext in args.formats:
                fig.savefig(args.out / f'{name}{suffix}.{ext}', dpi=400, facecolor='white')
            plt.close(fig)
    with (args.out / f'Fig2_COSMOS_metrics{suffix}.tsv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow(['protocol', 'task', 'method', *METRICS, 't_all', 'n_all', 'n_rare'])
        for (task, method), d in data.items():
            stats = ['NA' if np.isnan(v) else v for v in d['stats']]
            writer.writerow(['cosmos_fewshot_' + args.candidate_mask, task, method,
                             *stats, GRID[d['peak']], len(d['all']), len(d['rare'])])
    (args.out / f'Fig2_COSMOS_inputs{suffix}.json').write_text(
        json.dumps(dict(protocol='cosmos_fewshot_' + args.candidate_mask, distribution=args.distribution,
                        methods=list(METHODS), beta=1, inputs=inputs), indent=2) + '\n', encoding='utf-8')
    print(args.out.resolve())


if __name__ == '__main__':
    main()
