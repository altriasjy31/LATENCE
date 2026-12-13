#!/usr/bin/env python3
"""Re-evaluate five methods on a shared COSMOS candidate set from frozen scores."""
from argparse import ArgumentParser, Namespace
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from contract import MASKS, METHODS, SCHEMA, TASKS

sys.path.insert(0, str(Path(__file__).resolve().parent / '_eval_v096'))
import cosmos_priority as paired
from reporting import ReportWriter, summarize
from strata import make_strata

native = paired.native
EXPORT_REL = Path('outputs/latence_nbs_eval/mzsgo_v096_exports')


def export_root(args, task, run):
    if args.mzsgo_export_dir is not None:
        return args.mzsgo_export_dir.resolve()
    roots = (run.parent / EXPORT_REL.name, args.project_root / EXPORT_REL, args.data_root / EXPORT_REL)
    for root in roots:
        folder = root / task
        if (folder / 'manifest.json').is_file() and (folder / 'probabilities.npy').is_file():
            return root.resolve()
    raise FileNotFoundError(f'{task}: missing MZSGO closed export ({EXPORT_REL.name}/{task}/manifest.json '
                            'and probabilities.npy). Pass --mzsgo-export-dir.')


def select_axis(ref, plan, gi, terms, counts, gold):
    proteins = {protein: i for i, protein in enumerate(ref.proteins)}
    try:
        pi = [proteins[protein] for _, protein, _ in plan['rows']]
    except KeyError as error:
        raise ValueError(f'COSMOS protein ID {error.args[0]} is missing from the frozen reference') from error
    axis = np.ix_(pi, gi)
    if (list(terms) != [ref.go_ids[j] for j in gi]
            or not np.array_equal(ref.train_counts[gi], counts)
            or not np.array_equal(ref.labels[axis], gold)):
        raise ValueError('COSMOS and frozen v096 protein/GO labels or training counts differ')
    return axis


def signature(args, task):
    options = ('metadata_file', 'reference_dir', 'mzsgo_export_dir', 'project_root', 'data_root')
    assignments = ('cosmos_run', 'protein_axis', 'latence_score', 'engine_pkl', 'interlabel_tsv')
    sources = {opt: getattr(args, opt) for opt in options}
    sources.update({opt: native.override(getattr(args, opt), task) for opt in assignments})
    for opt in ('aligned_npy', 'aligned_proteins', 'aligned_go'):
        sources[opt] = native.override(getattr(args, opt), f'LATENCE:{task}')
    return {opt: str(path.expanduser().resolve()) if path is not None else None
            for opt, path in sources.items()}


def evaluate_task(args, task):
    mask = args.candidate_mask
    protocol = 'cosmos_fewshot_' + mask
    target = args.out.resolve() / mask / task
    request = signature(args, task)
    if target.exists():
        run = json.loads((target / 'run.json').read_text())
        if ((run.get('schema'), run.get('task'), run.get('candidate_mask'), run.get('methods'))
                != (SCHEMA, task, mask, list(METHODS)) or run.get('arguments') != request
                or not all((target / name).is_file()
                           for name in ('per_go.tsv.gz', 'fbeta_thresholds.tsv.gz', 'Fig2_primary.tsv'))):
            raise ValueError(f'{target}: existing report differs from the requested inputs; choose a fresh --out')
        print(f'{task.upper()}: reusing {target}', flush=True)
        return

    run_dir = paired.reader.run_dir_for(Namespace(**{
        **vars(args), 'task': task, 'run_dir': native.override(args.cosmos_run, task)}))
    opts = Namespace(**vars(args))
    opts.mzsgo_export_dir = export_root(args, task, run_dir)
    opts.metadata_file = native.locate(native.SOURCES[task]['metadata_file'], args, args.metadata_file)
    ref = native.load_reference(opts, task)
    plan = json.loads((run_dir / f'{task}_plan.json').read_text())
    masks, strata = make_strata(ref.train_counts)
    # This pinned reader checks score-row order, graph/checkpoint hashes, and the complete mapped rectangle.
    legacy = paired.reader.load_legacy()
    original_report = legacy.conditional_reports
    legacy.load_fmax_kernels = lambda _project: (native.metrics, paired.reader.native_report)
    audit = dict(schema=SCHEMA, task=task, cohort='ind_test', label_field='prop_annotations',
                 candidate_mask=mask, protocol=protocol, methods=list(METHODS), beta=1,
                 threshold_rule='score > t, t=0:0.001:1; compare COSMOS logits with logit(t)',
                 arguments=request, reference=ref.provenance, rare_train_count_max=strata['q1'],
                 predictions={})
    target.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / 'report'
        legacy_path = Path(tmp) / 'cosmos_validation'

        def summarize_shared(_task, gi, terms, counts, gold, models, third, query_only, direct, kernels):
            axis = select_axis(ref, plan, gi, terms, counts, gold)
            subset = {name: selection[gi] for name, selection in masks.items()}
            keep = ~direct if mask == 'exclude_direct' else None
            old, old_go = original_report(task, gi, terms, counts, gold, models,
                                         third, query_only, direct, kernels)
            audit['n_mapped_proteins'], audit['n_mapped_go'] = map(int, gold.shape)
            audit['n_candidate_pairs'] = int(gold.size if keep is None else keep.sum())
            audit['n_positive_pairs'] = int(gold.sum() if keep is None else (gold & keep).sum())
            cosmos_ap = old_go.loc[old_go.protocol == mask, 'COSMOS_ap_pct'].to_numpy()
            with ReportWriter(stage, protocol=protocol) as writer:
                for method in METHODS:
                    ap = None
                    if method == 'COSMOS':
                        rank = models['COSMOS']
                        probability = paired.grid_scores(rank)
                        ap = cosmos_ap
                    else:
                        if method == 'LATENCE' and any(request[k] is not None for k in
                                                       ('aligned_npy', 'aligned_proteins', 'aligned_go')):
                            full_scores, info = native.extra_method(opts, task, method, ref)
                            native.metrics._validate(ref.labels, full_scores)
                        else:
                            full_scores, info = native.load_method(opts, task, method, ref)
                        rank = probability = full_scores[axis]
                        del full_scores
                        audit['predictions'][method] = info
                    records, curves, terms_ap = summarize(
                        task, method, gold, rank, probability, counts, subset, [1.], [1],
                        pair_mask=keep, go_ids=terms, go_indices=gi, ap_by_go=ap)
                    if method == 'COSMOS':
                        paired.check_legacy(records, old, method, mask)
                    writer.add(records, curves, terms_ap)
                    headline = next(r for r in records if r['group'] == 'all')
                    print(f'{task.upper()} {method}: Macro-AP {headline["macro_ap_pct"]:.4f}, '
                          f'Macro-Fmax {headline["macro_fmax_pct"]:.4f}', flush=True)
            return old, old_go

        legacy.conditional_reports = summarize_shared
        source_axis = Path(tmp) / 'frozen_axis.tsv'
        paired.frozen_axis(task, None).to_csv(source_axis, sep='\t', index=False)
        legacy.evaluate(Namespace(task=task, run_dir=run_dir, project_root=opts.project_root,
                                  export_dir=opts.mzsgo_export_dir / task, per_go=source_axis,
                                  metadata_file=opts.metadata_file, cosmos_only=True,
                                  latence_step=None, work_dir=None, input_dir=None, output_dir=legacy_path))
        validation = json.loads((legacy_path / 'manifest.json').read_text())
        validation.update(graph_sha256=plan['graph_sha256'], checkpoint_sha256=plan['checkpoint_sha256'],
                          plan=str(run_dir / f'{task}_plan.json'))
        audit['predictions']['COSMOS'] = validation
        with (stage / 'Fig2_primary.tsv').open(newline='', encoding='utf-8') as stream:
            scope = [row for row in csv.DictReader(stream, delimiter='\t') if row['method'] == 'COSMOS']
        audit['eligible_go'] = {row['group']: int(row['n_eligible_go']) for row in scope}
        (stage / 'run.json').write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        stage.rename(target)
    print(f'{task.upper()}: {target}', flush=True)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    native.add_arguments(parser)
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    parser.add_argument('--candidate-mask', choices=MASKS, default='exclude_direct')
    parser.add_argument('--cosmos-run', action='append', metavar='TASK=PATH', default=[],
                        help='Directory containing the task plan JSON and full COSMOS score TSV')
    parser.add_argument('--out', type=Path, default=Path('outputs/fig2_cosmos_5methods_data'))
    args = parser.parse_args(argv)
    if len(set(args.tasks)) != len(args.tasks):
        parser.error('Tasks must be unique')
    for opt in ('aligned_npy', 'aligned_proteins', 'aligned_go'):
        if any(item.split('=', 1)[0] not in {f'LATENCE:{task}' for task in TASKS} for item in getattr(args, opt)):
            parser.error(f'--{opt.replace("_", "-")} supports LATENCE:TASK overrides in this comparison')
    failed = []
    for task in args.tasks:
        try:
            evaluate_task(args, task)
        except (OSError, EOFError, ValueError, KeyError) as error:
            failed.append(task.upper())
            print(f'{task.upper()}: {error}', file=sys.stderr, flush=True)
    if failed:
        parser.exit(2, f'Incomplete domains: {", ".join(failed)}\n')


if __name__ == '__main__':
    main()
