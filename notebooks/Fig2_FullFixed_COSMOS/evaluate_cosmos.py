#!/usr/bin/env python3
"""Scan COSMOS thresholds on the original v096 full independent test."""
from argparse import ArgumentParser, Namespace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from contract import DATA_ROOT, TASKS, rows
import cosmos_priority as paired
from recover_ap import full_ap
from reporting import ReportWriter, summarize
from strata import make_strata

native = paired.native
EXPORT_REL = Path('outputs/latence_nbs_eval/mzsgo_v096_exports')
SCHEMA = 'v096_cosmos_full_fixed_abstention_v1'


def frozen_export(args, task, run):
    roots = (run.parent / EXPORT_REL.name, args.project_root / EXPORT_REL, args.data_root / EXPORT_REL)
    if args.mzsgo_export_dir is not None:
        roots = (args.mzsgo_export_dir,)
    for root in roots:
        candidate = root / task
        if all((candidate / file).is_file() for file in ('manifest.json', 'protein_ids.txt', 'go_ids.txt')):
            return candidate.resolve()
    raise FileNotFoundError(f'{task}: missing the frozen COSMOS plan axes in {EXPORT_REL}/{task}; '
                            'pass --mzsgo-export-dir')


def full_scores(ref, plan, gi, terms, counts, mapped_gold, logits, mask, mapped_ap):
    protein_index = {protein: i for i, protein in enumerate(ref.proteins)}
    pi = [protein_index[protein] for _, protein, _ in plan['rows']]
    axis = np.ix_(pi, gi)
    if (list(terms) != [ref.go_ids[j] for j in gi]
            or not np.array_equal(ref.train_counts[gi], counts)
            or not np.array_equal(ref.labels[axis], mapped_gold)):
        raise ValueError('COSMOS and full v096 axes differ in labels, GO IDs or train supports')
    # Float64 grid anchors preserve strict logit > logit(t) even at exact ties.
    # For every t >= 0, pairs that abstain make no prediction.
    probabilities = np.zeros(ref.labels.shape, dtype=np.float64)
    probabilities[axis] = np.where(mask, paired.grid_scores(logits), 0)
    p = ref.labels.sum(axis=0)
    m, n = np.zeros(len(p), dtype=np.int64), np.zeros(len(p), dtype=np.int64)
    ap = np.full(len(p), np.nan)
    m[gi], n[gi], ap[gi] = (mapped_gold & mask).sum(axis=0), mask.sum(axis=0), mapped_ap
    recovered = full_ap(p, len(ref.labels), m, n, ap)
    return probabilities, recovered, m, n


def evaluate_task(args, task):
    run_override = native.override(args.cosmos_run, task)
    target = args.out.resolve() / task
    args_key = {
        key: str(value.resolve()) if value is not None else None
        for key, value in dict(project_root=args.project_root, data_root=args.data_root, cosmos_run=run_override,
                               metadata_file=args.metadata_file, reference_dir=args.reference_dir,
                               mzsgo_export_dir=args.mzsgo_export_dir,
                               protein_axis=native.override(args.protein_axis, task)).items()
    }
    if target.exists():
        existing = json.loads((target / 'run.json').read_text())
        if ((existing.get('schema'), existing.get('task'), existing.get('arguments')) != (SCHEMA, task, args_key)
                or not all((target / f).is_file()
                           for f in ('Fig2_primary.tsv', 'per_go.tsv.gz', 'fbeta_thresholds.tsv.gz'))):
            raise ValueError(f'{target}: existing result has a different input contract; choose a fresh --out')
        print(f'{task.upper()}: reusing {target}', flush=True)
        return
    run = paired.reader.run_dir_for(Namespace(task=task, run_dir=run_override,
                                              project_root=args.project_root, data_root=args.data_root))
    opts = Namespace(**vars(args))
    opts.metadata_file = native.locate(native.SOURCES[task]['metadata_file'], args, args.metadata_file)
    export = frozen_export(args, task, run)
    ref = native.load_reference(opts, task)
    plan = json.loads((run / f'{task}_plan.json').read_text())
    masks, strata = make_strata(ref.train_counts)
    legacy = paired.reader.load_legacy()
    old_report = legacy.conditional_reports
    legacy.load_fmax_kernels = lambda _project: (native.metrics, paired.reader.native_report)
    audit = dict(schema=SCHEMA, protocol='full_fixed', task=task, methods=['COSMOS'], beta=1,
                 arguments=args_key, reference=ref.provenance, rare_train_count_max=strata['q1'],
                 score_policy='Original finite COSMOS logits rank above abstentions in AP. '
                              'Pairs missing either endpoint or carrying a direct context edge abstain at score 0.')
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / 'report'
        validation = Path(tmp) / 'validation'

        def summarize_full(_task, gi, terms, counts, gold, models, third, query_only, direct, kernels):
            old, old_go = old_report(task, gi, terms, counts, gold, models, third, query_only, direct, kernels)
            conditional = old_go.loc[old_go.protocol == 'exclude_direct']
            if list(conditional.go_id) != list(terms):
                raise ValueError('COSMOS mapped AP order differs from mapped score columns')
            scores, ap, m, n = full_scores(ref, plan, gi, terms, counts, gold, models['COSMOS'], ~direct,
                                           conditional['COSMOS_ap_pct'].to_numpy())
            # AP comes from the untouched ranked logits plus the final abstention tie,
            # while the full axes and grid anchors count F1 calls at every threshold.
            with ReportWriter(stage, protocol='full_fixed') as writer:
                writer.add(*summarize(task, 'COSMOS', ref.labels, scores, scores, ref.train_counts,
                                      masks, [1.], [1], go_ids=ref.go_ids, ap_by_go=ap))
            audit['n_scored_pairs'] = int(n.sum())
            audit['n_scored_positive_pairs'] = int(m.sum())
            audit['n_all_pairs'] = ref.labels.size
            audit['n_all_positive_pairs'] = int(ref.labels.sum())
            return old, old_go

        legacy.conditional_reports = summarize_full
        axis_path = Path(tmp) / 'axis.tsv'
        paired.frozen_axis(task, None).to_csv(axis_path, sep='\t', index=False)
        legacy.evaluate(Namespace(task=task, run_dir=run, project_root=opts.project_root, export_dir=export,
                                  per_go=axis_path, metadata_file=opts.metadata_file, cosmos_only=True,
                                  latence_step=None, work_dir=None, input_dir=None, output_dir=validation))
        audit['cosmos_source'] = json.loads((validation / 'manifest.json').read_text())
        audit['cosmos_source'].update(graph_sha256=plan['graph_sha256'],
                                     checkpoint_sha256=plan['checkpoint_sha256'],
                                     plan=str(run / f'{task}_plan.json'))
        headline, = rows(stage / 'Fig2_headline.tsv')
        print(f'{task.upper()} full-axis COSMOS: Macro-AP {headline["macro_ap_pct"]}, '
              f'Macro-Fmax {headline["macro_fmax_pct"]}', flush=True)
        (stage / 'run.json').write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        stage.rename(target)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    parser.add_argument('--project-root', type=Path, default=Path.cwd())
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--metadata-file', type=Path)
    parser.add_argument('--reference-dir', type=Path)
    parser.add_argument('--mzsgo-export-dir', type=Path)
    parser.add_argument('--protein-axis', action='append', metavar='TASK=PATH', default=[])
    parser.add_argument('--cosmos-run', action='append', metavar='TASK=PATH', default=[])
    parser.add_argument('--out', type=Path, default=Path('outputs/fig2_cosmos_full_fixed_data'))
    args = parser.parse_args(argv)
    failed = []
    for task in dict.fromkeys(args.tasks):
        try:
            evaluate_task(args, task)
        except (OSError, EOFError, ValueError, KeyError) as error:
            print(f'{task.upper()}: {error}', file=sys.stderr, flush=True)
            failed.append(task.upper())
    if failed:
        parser.exit(2, f'Incomplete COSMOS threshold reports: {", ".join(failed)}\n')


if __name__ == '__main__':
    main()
