#!/usr/bin/env python3
"""Render the original full-test Fig. 2 with coverage-aware COSMOS scores."""
from argparse import ArgumentParser
import csv
import gzip
import json
from itertools import product
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch
from matplotlib.transforms import Bbox
import numpy as np

from contract import BASE_RUNS, DATA, DATA_ROOT, METHODS, TASKS, rows, write_rows

BASE_METHODS = METHODS[:-1]
COLORS = {'LATENCE': '#287988', 'InterLabelGO': '#70699C', 'MZSGO': '#AB6536',
          'ENGINE': '#687783', 'COSMOS': '#A24C70'}
FILLS = {'LATENCE': '#A6CED4', 'InterLabelGO': '#C7C4DA', 'MZSGO': '#DDC0A2',
         'ENGINE': '#D0D8DC', 'COSMOS': '#DDB6C5'}
FIELDS = ('macro_ap_pct', 'macro_fmax_pct', 'rare_macro_ap_pct')
LABELS = ('Macro-AP', 'Macro-Fmax', 'Rare Macro-AP')
BAR_COLORS = ('#1D506E', '#8CABBD', '#BD6A3F')
INK = '#242C31'
GRID = np.arange(1001) / 1000
PAIRED_SCOPE_STYLE = {'all': ('#B8CBD5', '#536F7F'), 'rare': ('#DCAC91', '#976042')}


def complete_baseline(folder, task, expected):
    run = json.loads((folder / 'run.json').read_text(encoding='utf-8'))
    latence = run['inputs'][task]['predictions']['LATENCE']
    if (run['protocol'] != 'full_fixed' or run['cohort'] != 'ind_test'
            or latence['checkpoint_step'] != BASE_RUNS[task][1]):
        raise ValueError(f'{folder}: wrong reference protocol or LATENCE checkpoint')
    table = {r['method']: r for r in rows(folder / 'Fig2_headline.tsv')
             if r['protocol'] == 'full_fixed' and r['task'] == task}
    for method in BASE_METHODS:
        a, b = table[method], expected[task, method]
        if (int(a['n_all']) != int(b['n_all']) or int(a['n_rare']) != int(b['n_rare'])
                or not all(np.isclose(float(a[key]), float(b[key]), rtol=0, atol=1e-7)
                           for key in FIELDS[:2])):
            raise ValueError(f'{folder}: {task}/{method} differs from the original full-test headline')
    return folder


def baseline_folder(args, task, expected, override):
    if override is not None:
        return complete_baseline(override, task, expected)
    roots = (args.data_root, Path.cwd())
    parents = {root / 'outputs/latence_nbs_eval/rare_beta_v096' for root in roots}
    canonical = [parent / BASE_RUNS[task][0] for parent in sorted(parents)]
    older = sorted({path for root in parents for path in root.glob('run_*')} - set(canonical), reverse=True)
    for folder in canonical + older:
        if not (folder / 'run.json').is_file():
            continue
        try:
            return complete_baseline(folder, task, expected)
        except (OSError, KeyError, ValueError) as error:
            if folder in canonical:
                print(f'Skipping {folder}: {error}', file=sys.stderr)
            continue
    return None


def all_go_curves(path, task, methods):
    found = {m: {} for m in methods}
    for row in rows(path):
        if (row['task'] != task or row['method'] not in methods or row['group'] != 'all'
                or row['min_test_positive'] != '1' or float(row['beta']) != 1):
            continue
        if row['protocol'] != 'full_fixed':
            raise ValueError(f'{path}: cannot mix a mapped-subset curve into the full-test figure')
        t = float(row['threshold'])
        curve = found[row['method']]
        if t in curve:
            raise ValueError(f'{path}: duplicate threshold {t} for {row["method"]}')
        curve[t] = float(row['macro_fbeta_pct']), int(row['n_eligible_go'])
    result = {}
    for method, curve in found.items():
        if sorted(curve) != GRID.tolist():
            raise ValueError(f'{path}: {task}/{method} lacks the complete 1,001-point F1 curve')
        f1, n = np.asarray([curve[t] for t in GRID]).T
        if not np.isfinite(f1).all() or np.any((f1 < 0) | (f1 > 100 + 1e-10)) or not np.all(n == n[0]):
            raise ValueError(f'{path}: invalid curve values or GO scope for {method}')
        result[method] = f1, int(n[0])
    return result


def apply_curve(data, task, method, values):
    f1, n = values
    record = data[task, method]
    peak = int(np.flatnonzero(f1 >= f1.max() - 1e-10)[0])
    if n != record['n_all'] or not np.isclose(f1[peak], record['stats'][1], rtol=0, atol=1e-7):
        raise ValueError(f'{task}/{method}: curve peak or denominator differs from the full-test summary')
    record.update(f1=f1, peak=peak)


def read_terms(path, task, methods, distribution, rare_max):
    result = {m: {} for m in methods}
    for row in rows(path):
        if row['task'] != task or row['method'] not in methods:
            continue
        if row['protocol'] != 'full_fixed':
            raise ValueError(f'{path}: found {row["protocol"]} in full-test per-GO AP')
        train, support = int(row['train_core_count']), int(row['test_positive_count'])
        if support < 1 or (distribution == 'rare' and not 0 < train <= rare_max):
            continue
        result_by_go = result[row['method']]
        if row['go_id'] in result_by_go:
            raise ValueError(f'{path}: duplicate GO for {task}/{row["method"]}')
        result_by_go[row['go_id']] = (int(row['go_idx']), train, support, float(row['ap_pct']))
    return result


def read_cc_update(folder):
    source = json.loads((folder / 'run.json').read_text(encoding='utf-8'))
    if (source.get('schema'), source.get('protocol'), source.get('task'), source.get('method'), source.get('beta')) != (
            'v096_fig2_full_fixed_latence_cc_v1', 'full_fixed', 'cc', 'LATENCE', 1):
        raise ValueError(f'{folder}: expected a native full-test CC LATENCE update')
    primary = {r['group']: r for r in rows(folder / 'Fig2_primary.tsv')
               if r['protocol'] == 'full_fixed' and (r['task'], r['method']) == ('cc', 'LATENCE')
               and r['min_test_positive'] == '1'}
    main, rare = primary['all'], primary['rare']
    return source, dict(macro_ap_pct=main['macro_ap_pct'], macro_fmax_pct=main['macro_fmax_pct'],
                        rare_macro_ap_pct=rare['macro_ap_pct'], n_all=main['n_eligible_go'],
                        n_rare=rare['n_eligible_go'], rare_train_count_max=source['rare_train_count_max'])


def assemble(args, overrides):
    baseline = {(row['task'], row['method']): row for row in rows(DATA / 'Fig2_AP_headline.tsv')}
    archived_cosmos = {r['task']: r for r in rows(DATA / 'COSMOS_full_AP_headline.tsv')}
    data, inputs = {}, {}
    for task in args.tasks:
        original = baseline_folder(args, task, baseline, overrides.get(task))
        update = args.latence_cc_report if task == 'cc' else None
        live = args.cosmos_report / task
        has_live = (live / 'run.json').is_file()
        inputs[task] = {'full_baseline_report': str(original) if original else None,
                        'LATENCE_step': BASE_RUNS[task][1], 'cosmos': str(live) if has_live else 'archived AP recovery'}
        cosmos = archived_cosmos[task]
        if has_live:
            run = json.loads((live / 'run.json').read_text(encoding='utf-8'))
            if (run.get('schema'), run.get('task'), run.get('protocol')) != (
                    'v096_cosmos_full_fixed_abstention_v1', task, 'full_fixed'):
                raise ValueError(f'{live}: not a full-test COSMOS report')
            main, rare = (next(r for r in rows(live / 'Fig2_primary.tsv') if r['group'] == g)
                          for g in ('all', 'rare'))
            if (int(main['n_eligible_go']), int(rare['n_eligible_go'])) != (int(cosmos['n_all']), int(cosmos['n_rare'])):
                raise ValueError(f'{live}: full-test eligible GO sets changed')
            if not np.isclose(float(main['macro_ap_pct']), float(cosmos['macro_ap_pct']), atol=1e-8, rtol=0):
                print(f'{task.upper()}: new COSMOS scores give a different AP from the archived export', file=sys.stderr)
            cosmos = dict(cosmos, macro_ap_pct=main['macro_ap_pct'], macro_fmax_pct=main['macro_fmax_pct'],
                          rare_macro_ap_pct=rare['macro_ap_pct'])
        source = {**{m: baseline[task, m] for m in BASE_METHODS}, 'COSMOS': cosmos}
        if update is not None:
            meta, source['LATENCE'] = read_cc_update(update)
            inputs[task].update(LATENCE_step=meta['checkpoint_step'],
                                LATENCE_prediction_sha256=meta['probability_sha256'],
                                LATENCE_update_report=str(update.resolve()))
        rare_max = int(cosmos['rare_train_count_max'])
        for method, record in source.items():
            if (int(record['n_all']), int(record['n_rare']), int(record['rare_train_count_max'])) != (
                    int(cosmos['n_all']), int(cosmos['n_rare']), rare_max):
                raise ValueError(f'{task}/{method}: incompatible frozen GO scope')
            numbers = tuple(float(record[k]) if record[k] != 'NA' else np.nan for k in FIELDS)
            data[task, method] = dict(stats=numbers, n_all=int(record['n_all']), n_rare=int(record['n_rare']))
        if args.figure in ('all', 'per-go'):
            scope = 'all' if args.distribution == 'paired' else args.distribution
            archive_name = 'rare_per_go_ap.tsv.gz' if scope == 'rare' else 'all_per_go_ap_partial.tsv.gz'
            terms = read_terms(DATA / archive_name, task, BASE_METHODS, scope, rare_max)
            n_expected = int(cosmos['n_rare'] if scope == 'rare' else cosmos['n_all'])
            missing = tuple(method for method in BASE_METHODS if len(terms[method]) != n_expected)
            if missing and original is not None:
                terms.update(read_terms(original / 'per_go.tsv.gz', task, missing, scope, rare_max))
            if update is not None:
                terms.update(read_terms(update / 'per_go.tsv.gz', task, ('LATENCE',), scope, rare_max))
            c_path = live / 'per_go.tsv.gz' if has_live else DATA / 'COSMOS_full_per_go_AP.tsv.gz'
            terms.update(read_terms(c_path, task, ('COSMOS',), scope, rare_max))
            reference = {g: r[:3] for g, r in terms['COSMOS'].items()}
            for method, method_terms in terms.items():
                if len(method_terms) != n_expected:
                    continue
                if {g: r[:3] for g, r in method_terms.items()} != reference:
                    raise ValueError(f'{task}/{method}: per-GO AP uses different GO IDs/supports from full-test COSMOS')
                ap = np.asarray([r[3] for r in method_terms.values()])
                entry = data[task, method]
                mean = entry['stats'][2 if scope == 'rare' else 0]
                if not np.isfinite(ap).all() or not np.isclose(ap.mean(), mean, rtol=0, atol=1e-7):
                    raise ValueError(f'{task}/{method}: per-GO average differs from the restored headline')
                entry[scope] = ap
                if args.distribution == 'paired':
                    within_rare = [score for _, train, _, score in method_terms.values() if 0 < train <= rare_max]
                    rare_ap = np.asarray(within_rare)
                    if (len(rare_ap) != entry['n_rare']
                            or not np.isclose(rare_ap.mean(), entry['stats'][2], rtol=0, atol=1e-7)):
                        raise ValueError(f'{task}/{method}: Rare GO subset differs from the full-test headline')
                    entry['rare'] = rare_ap
        if args.figure in ('all', 'threshold'):
            curve_path = (original / 'fbeta_thresholds.tsv.gz' if original else
                          DATA / 'bp_f1_curves.tsv.gz' if task == 'bp' else None)
            if curve_path and curve_path.is_file():
                baseline_methods = BASE_METHODS[1:] if update is not None else BASE_METHODS
                for method, curve in all_go_curves(curve_path, task, baseline_methods).items():
                    apply_curve(data, task, method, curve)
            if update is not None:
                apply_curve(data, task, 'LATENCE',
                            all_go_curves(update / 'fbeta_thresholds.tsv.gz', task, ('LATENCE',))['LATENCE'])
            if has_live:
                apply_curve(data, task, 'COSMOS',
                            all_go_curves(live / 'fbeta_thresholds.tsv.gz', task, ('COSMOS',))['COSMOS'])
    return data, inputs


def panels(tasks, ylabel, ylim, ticks, *, categories=False, legend=False):
    width = 180 if len(tasks) > 1 else 112
    fig, grid = plt.subplots(1, len(tasks), figsize=(width / 25.4, 75 / 25.4), sharey=True, squeeze=False)
    fig.suptitle('Full v096 independent test', y=.988, fontsize=8, color=INK)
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


def density(points, bandwidth=None):
    """Reflected KDE, using the same AP bounds and scaling as the original violin panels."""
    y = np.linspace(0, 100, 401)
    if bandwidth is None:
        sd = points.std(ddof=1)
        iqr = np.diff(np.quantile(points, [.25, .75]))[0] / 1.349
        bandwidth = max(1.05, .9 * (min(sd, iqr) if iqr > 0 else sd) * len(points)**(-.2))
    loc = np.r_[points, -points, 200 - points]
    weights = np.zeros(len(y))
    for block in np.array_split(loc, max(1, (len(loc) + 1023) // 1024)):
        weights += np.exp(-.5 * ((y[:, None] - block[None, :]) / bandwidth)**2).sum(axis=1)
    return y, weights / weights.max()


def plot_per_go(data, tasks, distribution):
    rare = distribution == 'rare'
    fig, axes = panels(tasks, 'Rare per-GO AP (%)' if rare else 'Per-GO AP (%)',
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


def plot_paired_violin(data, tasks, layout):
    fig, axes = panels(tasks, 'Per-GO AP (%)', (-2.5, 102.5), [0, 25, 50, 75, 100],
                       categories=True, legend=True)
    for task, ax in zip(tasks, axes):
        for i, method in enumerate(METHODS):
            entry = data[task, method]
            for scope, sign, metric in (('all', -1, 0), ('rare', 1, 2)):
                points = entry[scope]
                fill, edge = PAIRED_SCOPE_STYLE[scope]
                if layout == 'split':
                    anchor = i + sign * .027
                    x_for_points = anchor + sign * np.linspace(.035, .24, len(points))
                    span = sorted((anchor + sign * .036, anchor + sign * .28))
                else:
                    anchor = i + sign * .208
                    x_for_points = anchor + np.linspace(-.11, .11, len(points))
                    span = (anchor - .12, anchor + .12)
                if len(points) >= 5 and np.ptp(points) > 0:
                    y, shape = density(points, bandwidth=3.0)
                    if layout == 'split':
                        left, right = anchor, anchor + sign * .37 * shape
                    else:
                        left, right = anchor - .165 * shape, anchor + .165 * shape
                    ax.fill_betweenx(y, left, right, where=shape > .004, interpolate=True,
                                     facecolor=fill, edgecolor=edge, linewidth=.45, zorder=2)
                if len(points) <= 30 or np.ptp(points) == 0:
                    if len(points) > 30:
                        ax.scatter(x_for_points.mean(), points[0], s=5, color=edge, zorder=3)
                    else:
                        ax.scatter(x_for_points, np.sort(points), s=5, color=edge, alpha=.68,
                                   linewidth=0, zorder=3)
                ax.plot(span, [entry['stats'][metric]] * 2, color=INK, lw=1.65,
                        solid_capstyle='round', zorder=4)
    scope_keys = [Patch(facecolor=PAIRED_SCOPE_STYLE[scope][0], edgecolor=PAIRED_SCOPE_STYLE[scope][1],
                        linewidth=.45, label=label)
                  for scope, label in (('all', 'All GO'), ('rare', 'Rare GO (subset)'))]
    legend(fig, [*scope_keys, Line2D([0], [0], color=INK, lw=1.65, label='Macro-AP')])
    return fig


def plot_summary(data, tasks):
    fig, axes = panels(tasks, 'Score (%)', (0, 100), [0, 25, 50, 75, 100],
                       categories=True, legend=True)
    for task, ax in zip(tasks, axes):
        scores = np.asarray([data[task, method]['stats'] for method in METHODS])
        for j, color in enumerate(BAR_COLORS):
            x = np.arange(len(METHODS)) + (j - 1) * .235
            ax.bar(x, scores[:, j], width=.195, color=color, zorder=3)
            for i in np.flatnonzero(~np.isfinite(scores[:, j])):
                ax.text(x[i], 2, 'n/a', ha='center', va='bottom', color=INK, fontsize=5.8)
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


def plot_f1(data, tasks):
    ymax = min(100, 10 * np.ceil((max(d['stats'][1] for d in data.values() if 'f1' in d) + 6) / 10))
    ticks = plt.MaxNLocator(nbins=5, integer=True).tick_values(0, ymax)
    fig, axes = panels(tasks, 'Macro-F1 (%)', (0, ymax), ticks[ticks <= ymax], legend=True)
    for task, ax in zip(tasks, axes):
        ax.set(xlim=(0, 1), xticks=[0, .25, .5, .75, 1], xticklabels=['0', '0.25', '0.5', '0.75', '1'])
        ax.set_xlabel('Score threshold', fontsize=8.1, color=INK, labelpad=4)
        curves, peaks = [], []
        for method in METHODS:
            entry = data[task, method]
            if 'f1' not in entry:
                continue
            p = entry['peak']
            t, val = GRID[p], entry['f1'][p]
            line, = ax.plot(GRID, entry['f1'], color=COLORS[method],
                            lw=1.28 if method == 'LATENCE' else 1.0, zorder=4)
            curves.append(line)
            peaks.append((method, t, val))
            ax.plot(t, val, marker='*', markersize=7.0, linestyle='none', color=COLORS[method],
                    mec=INK, mew=.35, clip_on=False, zorder=6)
        annotate_peaks(ax, curves, peaks)
    legend(fig, [Line2D([0], [0], color=COLORS[method], lw=1.3, label=method)
                 for method in METHODS if any('f1' in data[task, method] for task in tasks)])
    return fig


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--baseline-run', action='append', metavar='TASK=PATH', default=[])
    parser.add_argument('--latence-cc-report', type=Path, help='Full-test CC LATENCE report from evaluate_latence_cc.py')
    parser.add_argument('--cosmos-report', type=Path, default=Path('outputs/fig2_cosmos_full_fixed_data'))
    parser.add_argument('--out', type=Path, default=Path('outputs/fig2_full_fixed_restored'))
    parser.add_argument('--distribution', choices=('rare', 'all', 'paired'), default='all')
    parser.add_argument('--violin-layout', choices=('split', 'side-by-side'), default='split',
                        help='Layout when --distribution paired is selected')
    parser.add_argument('--figure', choices=('all', 'headline', 'per-go', 'threshold'), default='all')
    parser.add_argument('--formats', nargs='+', choices=('svg', 'pdf', 'png'), default=['svg', 'pdf', 'png'])
    args = parser.parse_args(argv)
    overrides = {}
    for option in args.baseline_run:
        task, separator, path = option.partition('=')
        if not separator or task not in TASKS or not path or task in overrides:
            parser.error(f'Expected a unique --baseline-run TASK=PATH, received {option}')
        overrides[task] = Path(path).expanduser().resolve()
    if len(set(args.tasks)) != len(args.tasks):
        parser.error('Tasks must be unique')
    if args.latence_cc_report is not None and 'cc' not in args.tasks:
        parser.error('--latence-cc-report requires CC among the requested tasks')
    try:
        data, inputs = assemble(args, overrides)
    except (OSError, StopIteration, KeyError, ValueError) as error:
        parser.exit(2, f'{error}\n')
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = '_'.join(args.tasks)
    output = []
    with plt.rc_context({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'svg.fonttype': 'none', 'pdf.fonttype': 42}):
        if args.figure in ('all', 'headline'):
            output.append(('Fig2_full_fixed_headline', plot_summary(data, args.tasks)))
        if args.figure in ('all', 'per-go'):
            wanted = ('all', 'rare') if args.distribution == 'paired' else (args.distribution,)
            missing = [f'{t.upper()}/{m}' for t in args.tasks for m in METHODS
                       if any(scope not in data[t, m] for scope in wanted)]
            if missing:
                print(f'Per-GO AP needs original run files for {", ".join(missing)}; use --baseline-run. '
                      'The bundled Rare data are complete.', file=sys.stderr)
            elif args.distribution == 'paired':
                shape_name = args.violin_layout.replace('-', '_')
                output.append((f'Fig2_full_fixed_perGO_AP_paired_{shape_name}',
                               plot_paired_violin(data, args.tasks, args.violin_layout)))
            else:
                output.append((f'Fig2_full_fixed_perGO_AP_{args.distribution}',
                               plot_per_go(data, args.tasks, args.distribution)))
        if args.figure in ('all', 'threshold'):
            missing = [f'{t.upper()}/{m}' for t in args.tasks for m in BASE_METHODS if 'f1' not in data[t, m]]
            if missing:
                print(f'F1 curves need original full-test reports for {", ".join(missing)}; '
                      'use --baseline-run or the restored existing figures.', file=sys.stderr)
            else:
                absent = [t.upper() for t in args.tasks if 'f1' not in data[t, 'COSMOS']]
                if absent:
                    print(f'COSMOS F1 curve pending for {", ".join(absent)}; run evaluate_cosmos.py.', file=sys.stderr)
                output.append(('Fig2_full_fixed_MacroF1_threshold', plot_f1(data, args.tasks)))
        for name, figure in output:
            for ext in args.formats:
                figure.savefig(args.out / f'{name}_{suffix}.{ext}', dpi=400, facecolor='white')
            plt.close(figure)
    if not output:
        parser.exit(2, 'No complete figure for the requested inputs\n')
    table = []
    for (task, method), d in data.items():
        stats = {field: float(v) if np.isfinite(v) else 'NA' for field, v in zip(FIELDS, d['stats'])}
        table.append(dict(protocol='full_fixed', task=task, method=method, **stats,
                          n_all=d['n_all'], n_rare=d['n_rare']))
    write_rows(args.out / f'Fig2_full_fixed_metrics_{suffix}.tsv', table)
    (args.out / f'Fig2_full_fixed_inputs_{suffix}.json').write_text(
        json.dumps(dict(protocol='full_fixed', inputs=inputs, plots=[key for key, _ in output],
                        distribution=args.distribution,
                        violin_layout=args.violin_layout if args.distribution == 'paired' else None,
                        missing_cosmos_fmax=[t for t in args.tasks if not np.isfinite(data[t, 'COSMOS']['stats'][1])]),
                   indent=2) + '\n', encoding='utf-8')
    print(args.out.resolve())


if __name__ == '__main__':
    main()


