#!/usr/bin/env python3
"""Plot the v096 Rare GO Macro-F1 threshold scans on the full independent test."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from contract import BASE_RUNS, DATA, DATA_ROOT, HERE, METHODS, TASKS, rows, write_rows
from plot_fig2 import COLORS, GRID, INK, Line2D, annotate_peaks, baseline_folder, legend, panels, plt, read_cc_update

LOCAL_BP = HERE / 'rare_fmax_data'


def report_curves(primary_path, curve_path, task, methods, expected_go):
    rare_summary = {}
    for row in rows(primary_path):
        if (row['task'] != task or row['method'] not in methods or row['group'] != 'rare'
                or int(row['min_test_positive']) != 1):
            continue
        method = row['method']
        if row['protocol'] != 'full_fixed' or method in rare_summary:
            raise ValueError(f'{primary_path}: mixed protocol or duplicate Rare summary for {task}/{method}')
        rare_summary[method] = row
    points = {method: {} for method in methods}
    for row in rows(curve_path):
        if (row['task'] != task or row['method'] not in points or row['group'] != 'rare'
                or int(row['min_test_positive']) != 1 or float(row['beta']) != 1):
            continue
        method, threshold = row['method'], float(row['threshold'])
        if row['protocol'] != 'full_fixed' or threshold in points[method]:
            raise ValueError(f'{curve_path}: mixed protocol or duplicate {task}/{method} threshold')
        f1, precision, recall = (float(row[k]) for k in ('macro_fbeta_pct', 'macro_precision_pct', 'macro_recall_pct'))
        if int(row['n_eligible_go']) != expected_go:
            raise ValueError(f'{curve_path}: expected {expected_go} Rare GO for {task}/{method}')
        points[method][threshold] = f1, precision, recall
    result = {}
    for method in methods:
        if method not in rare_summary or sorted(points[method]) != GRID.tolist():
            raise ValueError(f'{curve_path}: {task}/{method} needs the complete Rare 1,001-point report')
        curve = np.asarray([points[method][threshold] for threshold in GRID])
        summary = rare_summary[method]
        t_peak, fmax = (float(summary[field]) for field in ('threshold', 'macro_fmax_pct'))
        peak = int(np.searchsorted(GRID, t_peak))
        if (not np.isfinite(curve).all() or np.any((curve < -1e-10) | (curve > 100 + 1e-10))
                or int(summary['n_eligible_go']) != expected_go or peak == len(GRID) or GRID[peak] != t_peak
                or not np.isclose(fmax, curve[peak, 0], rtol=0, atol=1e-8)
                or not np.isclose(fmax, curve[:, 0].max(), rtol=0, atol=1e-8)):
            raise ValueError(f'{task}/{method}: Rare GO count, scores or reported peak do not match')
        result[task, method] = dict(f1=curve[:, 0], precision=curve[:, 1], recall=curve[:, 2],
                                    peak=peak, n_rare=expected_go, rare_ap=float(summary['macro_ap_pct']),
                                    threshold_table=str(curve_path.resolve()))
    return result


def from_report(folder, task, methods, expected_go):
    return report_curves(folder / 'Fig2_primary.tsv', folder / 'fbeta_thresholds.tsv.gz',
                         task, methods, expected_go)


def load_curves(args, overrides):
    figures = {}
    meta = {}
    baseline = {(row['task'], row['method']): row for row in rows(DATA / 'Fig2_AP_headline.tsv')}
    for task in args.tasks:
        count = int(baseline[task, 'LATENCE']['n_rare'])
        update = args.latence_cc_report if task == 'cc' and 'LATENCE' in args.methods else None
        methods = tuple(m for m in args.methods if m != 'COSMOS' and (not update or m != 'LATENCE'))
        original = baseline_folder(args, task, baseline, overrides.get(task)) if methods else None
        meta[task] = {'full_baseline_report': str(original) if original else None,
                      'LATENCE_step': BASE_RUNS[task][1],
                      'Rare_train_support_max': int(baseline[task, 'LATENCE']['rare_train_count_max'])}
        if methods:
            if original is not None:
                cached = from_report(original, task, methods, count)
            elif task == 'bp':
                cached = report_curves(LOCAL_BP / 'bp_Fig2_primary.tsv',
                                       LOCAL_BP / 'bp_fbeta_thresholds.tsv.gz', task, methods, count)
            else:
                raise FileNotFoundError(f'{task.upper()}: missing the original full-test RareBeta report; '
                                        f'use --baseline-run {task}=PATH')
            for key, entry in cached.items():
                if not np.isclose(entry['rare_ap'], float(baseline[key]['rare_macro_ap_pct']), rtol=0, atol=1e-7):
                    raise ValueError(f'{key}: Rare Macro-AP differs from the original full-test report')
            figures.update(cached)
        if update is not None:
            source, _ = read_cc_update(update)
            meta[task].update(LATENCE_step=source['checkpoint_step'], LATENCE_update_report=str(update.resolve()))
            figures.update(from_report(update, task, ('LATENCE',), count))
        if 'COSMOS' in args.methods:
            folder = args.cosmos_report / task
            run = json.loads((folder / 'run.json').read_text(encoding='utf-8'))
            if (run.get('schema'), run.get('task'), run.get('protocol')) != (
                    'v096_cosmos_full_fixed_abstention_v1', task, 'full_fixed'):
                raise ValueError(f'{folder}: expected the full-axis COSMOS report')
            meta[task]['COSMOS_report'] = str(folder.resolve())
            figures.update(from_report(folder, task, ('COSMOS',), count))
    return figures, meta


def render(data, tasks, methods, peak_labels):
    maximum = max(d['f1'][d['peak']] for d in data.values())
    ymax = min(100, 10 * np.ceil((maximum + 6) / 10))
    ticks = plt.MaxNLocator(nbins=5, integer=True).tick_values(0, ymax)
    fig, axes = panels(tasks, 'Rare Macro-F1 (%)', (0, ymax), ticks[ticks <= ymax], legend=True)
    fig.suptitle('Rare GO in the full v096 independent test', y=.988, fontsize=8, color=INK)
    for task, ax in zip(tasks, axes):
        ax.set(xlim=(0, 1), xticks=[0, .25, .5, .75, 1], xticklabels=['0', '0.25', '0.5', '0.75', '1'])
        ax.set_xlabel('Score threshold', fontsize=8.1, color=INK, labelpad=4)
        curves, peaks = [], []
        for method in methods:
            score = data[task, method]['f1']
            idx = data[task, method]['peak']
            threshold, value = GRID[idx], score[idx]
            weight = 1.35 if method == 'LATENCE' else 1.0
            line, = ax.plot(GRID, score, color=COLORS[method], lw=weight, zorder=4)
            curves.append(line)
            peaks.append((method, threshold, value))
            ax.plot(threshold, value, marker='*', markersize=6.9, linestyle='none', color=COLORS[method],
                    mec=INK, mew=.35, clip_on=False, zorder=6)
        labels = peaks if peak_labels == 'all' else sorted(peaks, key=lambda x: -x[2])[:2]
        annotate_peaks(ax, curves, labels)
    legend(fig, [Line2D([0], [0], color=COLORS[method], lw=1.25, label=method) for method in methods])
    return fig


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--baseline-run', action='append', metavar='TASK=PATH', default=[])
    parser.add_argument('--latence-cc-report', type=Path)
    parser.add_argument('--cosmos-report', type=Path, default=Path('outputs/fig2_cosmos_full_fixed_data'))
    parser.add_argument('--peak-labels', choices=('top-two', 'all'), default='top-two')
    parser.add_argument('--out', type=Path, default=Path('outputs/fig2_rare_macro_f1'))
    args = parser.parse_args(argv)
    overrides = {}
    for option in args.baseline_run:
        task, separator, path = option.partition('=')
        if not separator or task not in TASKS or not path or task in overrides:
            parser.error(f'Expected a unique --baseline-run TASK=PATH, received {option}')
        overrides[task] = Path(path).expanduser().resolve()
    if len(set(args.tasks)) != len(args.tasks) or len(set(args.methods)) != len(args.methods):
        parser.error('Tasks and methods must be unique')
    if args.latence_cc_report is not None and ('cc' not in args.tasks or 'LATENCE' not in args.methods):
        parser.error('--latence-cc-report requires the CC task and LATENCE')
    try:
        data, meta = load_curves(args, overrides)
    except (OSError, EOFError, KeyError, ValueError) as error:
        parser.exit(2, f'Rare Macro-F1: {error}\n')
    args.out.mkdir(parents=True, exist_ok=True)
    name = 'Fig2_Rare_MacroF1_threshold_' + '_'.join(args.tasks)
    with plt.rc_context({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'svg.fonttype': 'none', 'pdf.fonttype': 42}):
        fig = render(data, args.tasks, args.methods, args.peak_labels)
        for suffix in ('svg', 'pdf', 'png'):
            fig.savefig(args.out / f'{name}.{suffix}', dpi=400, facecolor='white')
        plt.close(fig)
    table = []
    for task in args.tasks:
        for method in args.methods:
            d = data[task, method]
            idx = d['peak']
            table.append(dict(task=task, method=method, n_rare_go=d['n_rare'],
                              rare_macro_ap_pct=d['rare_ap'],
                              rare_macro_fmax_pct=d['f1'][idx], t_rare=GRID[idx],
                              rare_macro_precision_at_peak_pct=d['precision'][idx],
                              rare_macro_recall_at_peak_pct=d['recall'][idx],
                              source=d['threshold_table']))
    write_rows(args.out / f'{name}_peaks.tsv', table)
    (args.out / f'{name}_inputs.json').write_text(
        json.dumps(dict(protocol='full_fixed', group='rare', beta=1, score_call='score > t',
                        threshold_grid='0:0.001:1', peak_labels=args.peak_labels, inputs=meta),
                   indent=2) + '\n', encoding='utf-8')
    for row in table:
        print(f'{row["task"].upper():2} {row["method"]:12} {row["rare_macro_fmax_pct"]:6.2f}% '
              f'at t={row["t_rare"]:.3f}')
    print(args.out.resolve())


if __name__ == '__main__':
    main()
