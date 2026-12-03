#!/usr/bin/env python3
"""Macro-priority evaluation on the paired v096 COSMOS conditional benchmark.

From the project root, append --supplementary to include masked ROC and trapezoidal PR areas:
python notebooks/Eval_v096_MacroPriority/cosmos_priority.py --task bp --run-dir PATH --supplementary
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import uuid

import numpy as np
import pandas as pd
from scipy.special import logit

from beta_metrics import GRID
from strata import make_strata

HERE = Path(__file__).resolve().parent
SIX = HERE / '_frozen_v096'
# The pinned exporter imports its adjacent coverage helper by module name.
sys.path.append(str(SIX / 'cosmos'))
spec = importlib.util.spec_from_file_location('paired_cosmos_reader_v096', SIX / 'cosmos/evaluate.py')
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
native = reader.native_inputs
AXIS_COLUMNS = ['task', 'go_idx', 'go_id', 'train_core_count', 'test_positive_count']


def frozen_axis(task, per_go):
    path = native.ARCHIVE / 'reference_go.tsv.gz'
    all_go = pd.read_csv(path, sep='\t', usecols=AXIS_COLUMNS)
    axis = all_go.loc[all_go.task == task, AXIS_COLUMNS].reset_index(drop=True)
    src = native.SOURCES[task]
    counts = axis.train_core_count.to_numpy()
    digest = hashlib.sha256(np.asarray(counts, dtype='<i8').tobytes()).hexdigest()
    if (len(axis) != src['num_GO_columns'] or not axis.go_id.is_unique
            or not np.array_equal(axis.go_idx, np.arange(len(axis)))
            or digest != src['core_frequency_sha256']
            or axis.test_positive_count.sum() != src['test_positive_pairs']):
        raise ValueError(f'{task}: full frozen reference axis or supports changed')
    if per_go is not None:
        supplied = pd.read_csv(per_go, sep='\t', usecols=AXIS_COLUMNS)
        if not supplied[AXIS_COLUMNS].equals(axis):
            raise ValueError(f'{per_go}: full GO axis, training counts or test supports differ from frozen {task} reference')
    return axis


def grid_scores(logits):
    """Preserve raw > logit(t) even for extreme logits and exact threshold ties."""
    logits = np.asarray(logits)
    if not np.isfinite(logits).all():
        raise ValueError('COSMOS logits must be finite')
    return GRID[np.searchsorted(logit(GRID), logits, side='left')]


def rank_supplement(task, method, protocol, gold, raw, masks, keep, gi, terms):
    """Trapezoid PR and AUROC on each GO's native conditional ranking."""
    from six_macro import _rank_areas

    if keep is None:
        _, roc, pr = _rank_areas(gold, raw, gold.sum(axis=0))
    else:
        positive = (gold & keep).sum(axis=0)
        roc, pr = (np.full(gold.shape[1], np.nan) for _ in range(2))
        for j in np.flatnonzero(positive):
            in_scope = keep[:, j]
            _, term_roc, term_pr = _rank_areas(gold[in_scope,j:j+1], raw[in_scope,j:j+1], positive[j:j+1])
            roc[j], pr[j] = term_roc[0], term_pr[0]
    records = []
    for group, mask in masks.items():
        valid_roc = mask & np.isfinite(roc)
        valid_pr = mask & np.isfinite(pr)
        records.append(dict(protocol='cosmos_fewshot_' + protocol, task=task, method=method, group=group,
            macro_auroc_pct=float(roc[valid_roc].mean()) if valid_roc.any() else None,
            macro_aupr_pct=float(pr[valid_pr].mean()) if valid_pr.any() else None,
            n_go_auroc=int(valid_roc.sum()), n_go_aupr=int(valid_pr.sum())))
    per_go = [dict(protocol='cosmos_fewshot_' + protocol, task=task, method=method, go_idx=int(idx),
                   go_id=term, auroc_pct=roc[j], aupr_pct=pr[j]) for j, (idx, term) in enumerate(zip(gi, terms))]
    return records, per_go


def check_legacy(rows, old, method, protocol):
    prev = old[(old.method == method) & (old.protocol == protocol)].set_index('group')
    groups = {'all': 'all', 'few_1_5': 'rare_le5'}
    for row in rows:
        if row['group'] not in groups or row['beta'] != 1 or row['min_test_positive'] != 1:
            continue
        reference = prev.loc[groups[row['group']]]
        for field, column in (('macro_ap_pct', 'macro_ap_pct'), ('macro_fbeta_max_pct', 'macro_fmax_pct'),
                              ('threshold', 'macro_fmax_threshold')):
            value = row[field] if row[field] is not None else np.nan
            if not np.isclose(value, reference[column], atol=1e-10, rtol=0, equal_nan=True):
                raise ValueError(f'{protocol}/{method}/{row["group"]}/{field} differs from pinned v096 result')


def run(args):
    from reporting import ReportWriter, summarize

    args = argparse.Namespace(**vars(args))
    axis = frozen_axis(args.task, args.per_go)
    masks, metadata = make_strata(axis.train_core_count.to_numpy())
    legacy = reader.load_legacy()
    prior_report = legacy.conditional_reports
    args.run_dir = reader.run_dir_for(args)
    args.metadata_file = args.metadata_file or args.data_root / 'unidata_with_exp_train_pseudo.pkl'
    args.latence_step = None if args.cosmos_only else reader.STEPS[args.task]
    supplementary = getattr(args, 'supplementary', False)
    export_dir = args.export_dir or args.run_dir.parent / 'mzsgo_v096_exports' / args.task
    with (export_dir / 'manifest.json').open() as stream:
        export = json.load(stream)
    if export['metadata_sha256'] != native.SOURCES[args.task]['metadata_sha256']:
        raise ValueError(f'{export_dir}: gold metadata differs from frozen {args.task} reference')
    parent = args.out or args.project_root / 'outputs/latence_nbs_eval/cosmos_rare_beta_v096'
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8]
    dest = parent / (args.task + '_' + stamp)
    legacy.load_fmax_kernels = lambda project: (native.metrics, reader.native_report)
    audit = dict(task=args.task, protocol='paired_cosmos_fewshot_conditional_v096',
                 betas=list(args.betas), min_test_positive=list(args.min_test_positive),
                 frozen_reference=str(native.ARCHIVE / 'reference_go.tsv.gz'),
                 core_frequency_sha256=native.SOURCES[args.task]['core_frequency_sha256'],
                 full_axis_strata=metadata, latence_step=args.latence_step,
                 evaluator_sha256=reader.common.digest(Path(__file__)),
                 loader_sha256=reader.LEGACY_SHA,
                 score_provenance='legacy/manifest.json',
                 primary_metrics=['macro_ap_pct','macro_fmax_pct','rare_macro_fmax_pct'],
                 primary_table='Fig2_headline.tsv', beta_table='rare_beta_thresholds.tsv',
                 focus_sha256=reader.common.digest(HERE / 'focus.py'), supplementary_ranking=supplementary,
                 ranking='native COSMOS logits; native LATENCE probabilities',
                 threshold_policy='strict > on 0:.001:1; compare COSMOS logits with logit(t)',
                 conditional_masks={})
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / 'report'
        stage.mkdir()
        if args.per_go is None:
            args.per_go = Path(tmp) / 'frozen_axis.tsv'
            axis.to_csv(args.per_go, sep='\t', index=False)
        args.output_dir = stage / 'legacy'

        def report(task, gi, terms, counts, gold, models, third, query_only, direct, kernels):
            mapped = axis.iloc[gi]
            if list(mapped.go_id) != list(terms) or not np.array_equal(mapped.train_core_count, counts):
                raise ValueError(f'{task}: COSMOS candidate GO axis differs from frozen subset')
            subset = {group: mask[gi] for group, mask in masks.items()}
            audit['n_mapped_proteins'], audit['n_mapped_go'] = map(int, gold.shape)
            audit['mapped_n_go_by_group'] = {group: int(v.sum()) for group,v in subset.items()}
            old, old_go = prior_report(task, gi, terms, counts, gold, models, third, query_only, direct, kernels)
            for protocol, keep in [('all_candidates', None), ('exclude_direct', ~direct)]:
                positive = gold if keep is None else gold & keep
                reference = old_go[old_go.protocol == protocol]
                candidates = np.full(len(gi), gold.shape[0]) if keep is None else keep.sum(axis=0)
                if (list(reference.go_id) != list(terms)
                        or not np.array_equal(reference.candidate_pairs, candidates)
                        or not np.array_equal(reference.positive_pairs, positive.sum(axis=0))):
                    raise ValueError(f'{protocol}: conditional pair coverage differs from pinned v096 evaluator')
                audit['conditional_masks'][protocol] = {
                    'candidate_pairs': int(candidates.sum()), 'positive_pairs': int(positive.sum())}
                target = stage / protocol
                target.mkdir()
                secondary, secondary_go = [], []
                with ReportWriter(target, protocol='cosmos_fewshot_' + protocol) as writer:
                    for original_name, raw in models.items():
                        method = 'LATENCE' if original_name == 'NBS_final' else original_name
                        scores = grid_scores(raw) if method == 'COSMOS' else raw
                        rows, curves, pergo = summarize(task, method, gold, raw, scores, counts, subset,
                            args.betas, args.min_test_positive, pair_mask=keep, go_ids=terms, go_indices=gi,
                            ap_by_go=reference[original_name + '_ap_pct'].to_numpy())
                        check_legacy(rows, old, original_name, protocol)
                        writer.add(rows, curves, pergo)
                        if supplementary:
                            group_rows, term_rows = rank_supplement(task, method, protocol, gold, raw,
                                                                    subset, keep, gi, terms)
                            secondary.extend(group_rows)
                            secondary_go.extend(term_rows)
                if supplementary:
                    pd.DataFrame(secondary).to_csv(target/'supplementary.tsv', sep='\t', index=False, na_rep='NA')
                    pd.DataFrame(secondary_go).to_csv(target/'per_go_supplementary.tsv.gz', sep='\t',
                                                      index=False, na_rep='NA')
            return old, old_go

        legacy.conditional_reports = report
        legacy.evaluate(args)
        reader.common.write_json(stage / 'run.json', audit)
        stage.rename(dest)
    print(f'Report: {dest.resolve()}')
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=tuple(reader.STEPS), required=True)
    parser.add_argument('--project-root', type=Path, default=Path.cwd())
    parser.add_argument('--data-root', type=Path, default=native.NATIVE_DATA)
    parser.add_argument('--run-dir', type=Path, help='Directory with <task>_plan.json and <task>_full.tsv')
    parser.add_argument('--metadata-file', type=Path)
    parser.add_argument('--export-dir', type=Path, help='Frozen MZSGO task export with manifest and both axes')
    parser.add_argument('--per-go', type=Path, help='Optional frozen task-only per-GO TSV')
    parser.add_argument('--cosmos-only', action='store_true', help='Evaluate only the COSMOS model')
    parser.add_argument('--work-dir', type=Path, help='Native paired LATENCE task experiment directory')
    parser.add_argument('--input-dir', type=Path, help='Native paired LATENCE input directory')
    parser.add_argument('--betas', type=float, nargs='+', default=[.5, 1., 2.])
    parser.add_argument('--min-test-positive', type=int, nargs='+', default=[1, 3, 5])
    parser.add_argument('--supplementary', action='store_true',
                        help='Also export per-GO and macro AUROC/trapezoidal AUPR for each candidate protocol')
    parser.add_argument('--out', type=Path, help='Parent directory for new reports')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
