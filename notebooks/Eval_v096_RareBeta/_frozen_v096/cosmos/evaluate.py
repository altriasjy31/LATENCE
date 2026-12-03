#!/usr/bin/env python3
"""Six metrics on the paired COSMOS conditional benchmark with freshly fitted train IA."""
import argparse
import csv
from datetime import datetime, timezone
import gzip
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import uuid

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from core.fit_train_ia import fit_for_task
from core.macro import GRID, native_report
from core.weighted import eval_common as common, native_inputs
from six_weighted import evaluate_weighted

LEGACY = HERE / 'export_cosmos_fewshot_v096.py'
LEGACY_SHA = 'cf288b6980bd8a70361f6735e3fe712713c31109bcec99de3cccf7fbcc4be40e'
STEPS = {'bp':9600, 'mf':9600, 'cc':5040}
WGRID = common.threshold_grid('si100')[0]
METRICS = ['macro_ap_pct','macro_auroc_pct','macro_aupr_pct','macro_fmax_pct','wfmax_pct','waupr_pct']


def load_legacy():
    if common.digest(LEGACY) != LEGACY_SHA:
        raise ValueError(f'Legacy COSMOS evaluator checksum mismatch: {LEGACY}')
    spec = importlib.util.spec_from_file_location('pinned_cosmos_evaluator', LEGACY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def weighted_anchors(raw):
    """Keep the original finite-logit >= logit(t) decision for every SI100 threshold."""
    return np.r_[0., WGRID][np.searchsorted(logit(WGRID), raw, side='right')]


def conditional(task, go_idx, go_ids, counts, gold, models, direct, summary, go_table, ia, ia_sha):
    weights, known = common.read_weights(go_ids, ia, 'report')
    groups = {g:common.group_mask(g, counts) for g in common.GROUPS}
    ranked, stats, curves = [], [], []
    for short, keep in [('all_candidates', np.ones_like(gold, dtype=bool)), ('exclude_direct', ~direct)]:
        protocol = 'cosmos_fewshot_' + short
        selected_gold = gold & keep
        positives, candidates = selected_gold.sum(axis=0), keep.sum(axis=0)
        old_go = go_table[go_table.protocol == short]
        if (list(old_go.go_id) != list(go_ids) or not np.array_equal(old_go.positive_pairs, positives)
                or not np.array_equal(old_go.candidate_pairs, candidates)):
            raise ValueError(f'{protocol}: candidate or gold misalignment')
        for native_id, raw_scores in models.items():
            raw = np.asarray(raw_scores)
            method = 'LATENCE' if native_id == 'NBS_final' else native_id
            ap = old_go[native_id + '_ap_pct'].to_numpy()
            roc, pr = np.full(len(go_ids), np.nan), np.full(len(go_ids), np.nan)
            for j in np.flatnonzero(positives):
                select = keep[:,j]
                y, s = gold[select,j], raw[select,j]
                precision, recall, _ = precision_recall_curve(y, s)
                pr[j] = 100. * auc(recall, precision)
                if positives[j] < candidates[j]:
                    roc[j] = 100. * roc_auc_score(y,s)
            # Strict v096 grid includes 0 and 1; an anchor of 0 abstains for removed pairs.
            if native_id == 'COSMOS':
                f_scores = GRID[np.searchsorted(logit(GRID), raw, side='left')]
                w_scores = weighted_anchors(raw)
            else:
                f_scores, w_scores = raw, raw
            if short == 'exclude_direct':
                f_scores = np.where(keep, f_scores, 0)
            peaks = native_report._macro_fmax_by_subset(selected_gold, f_scores, groups, GRID)
            weighted, weighted_curves = evaluate_weighted(gold, w_scores, counts, weights, known,
                    grid='si100', pair_mask=None if short == 'all_candidates' else keep)
            old = summary[(summary.protocol == short) & (summary.method == native_id)].set_index('group')
            for g, mask in groups.items():
                selected_ap = mask & (positives > 0)
                selected_roc = selected_ap & (positives < candidates)
                mf, mt = peaks[g]
                macro_ap = float(ap[selected_ap].mean()) if selected_ap.any() else None
                if g in ('all','1-5'):
                    previous = old.loc['all' if g == 'all' else 'rare_le5']
                    for col,new in [('macro_ap_pct',macro_ap),('macro_fmax_pct',mf),('macro_fmax_threshold',mt)]:
                        if not np.isclose(np.nan if new is None else new, previous[col], atol=1e-10,
                                          rtol=0, equal_nan=True):
                            raise ValueError(f'{protocol}/{method}/{g}/{col}: differs from pinned evaluator')
                key = dict(protocol=protocol, task=task, method=method, group=g)
                stats.append(dict(**key, macro_ap_pct=macro_ap,
                    macro_auroc_pct=float(roc[selected_roc].mean()) if selected_roc.any() else None,
                    macro_aupr_pct=float(pr[selected_ap].mean()) if selected_ap.any() else None,
                    macro_fmax_pct=mf, macro_fmax_threshold=mt, n_go_ap=int(selected_ap.sum()),
                    n_go_auroc=int(selected_roc.sum()), n_candidate_pairs=int(candidates[mask].sum()),
                    n_positive_pairs=int(positives[mask].sum()), n_mapped_proteins=len(gold),
                    ia_sha256=ia_sha, **weighted[g]))
                curves.extend({**key, **r} for r in weighted_curves[g])
            ranked.extend(dict(protocol=protocol, task=task, method=method, go_idx=int(go_idx[j]),
                    go_id=term, train_core_count=int(counts[j]), test_positive_count=int(positives[j]),
                    n_candidates=int(candidates[j]), ap_pct=ap[j], auroc_pct=roc[j], aupr_pct=pr[j],
                    effective_ia=weights[j], ia_known=known[j]) for j,term in enumerate(go_ids))
    return stats, curves, ranked


def run_dir_for(args):
    if args.run_dir is not None:
        return args.run_dir.resolve()
    hits = set()
    for root in (args.data_root, args.project_root):
        folder = root / 'outputs' / 'latence_nbs_eval'
        hits.update(p.parent.resolve() for p in folder.rglob(args.task + '_plan.json')
                    if (p.parent / (args.task + '_full.tsv')).is_file())
    if len(hits) != 1:
        raise ValueError(f'Pass --run-dir with {args.task}_plan.json and {args.task}_full.tsv; found {sorted(hits)}')
    return hits.pop()


def tabulate(path, rows):
    frame = pd.DataFrame.from_records(rows)
    frame.to_csv(path, sep='\t', index=False, na_rep='NA')


def run(args):
    legacy = load_legacy()
    args.run_dir = run_dir_for(args)
    args.latence_step = None if args.cosmos_only else STEPS[args.task]
    args.metadata_file = args.metadata_file or args.data_root / 'unidata_with_exp_train_pseudo.pkl'
    parent = args.out or args.project_root / 'outputs/latence_nbs_eval/cosmos_six_metrics'
    parent.mkdir(parents=True, exist_ok=True)
    suffix = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8]
    dest = parent / (args.task + '_' + suffix)
    capture = {}
    original = legacy.conditional_reports
    legacy.load_fmax_kernels = lambda project: (native_inputs.metrics, native_report)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / 'report'
        stage.mkdir()
        ia_file = fit_for_task(args.task, stage/'ia', args.project_root, args.data_root, manifest=args.manifest,
                              obo=args.obo, gg_manifest=args.gg_manifest, extra_train_annotations=args.extra_train_annotations)
        ia, ia_sha = common.read_ia(ia_file)

        ia_axis = pd.read_csv(ia_file.parent / 'ia_audit.tsv', sep='\t', usecols=['go_idx','go_id','raw_core_count'])
        def report(task, gi, terms, counts, gold, models, third, query_only, direct, kernels):
            fitted = ia_axis.iloc[gi]
            if (not np.array_equal(fitted.go_idx,gi) or fitted.go_id.tolist()!=list(terms)
                    or not np.array_equal(fitted.raw_core_count,counts)):
                raise ValueError(f'{task}: training IA axis/counts differ from the selected COSMOS benchmark')
            old, per_go = original(task, gi, terms, counts, gold, models, third, query_only, direct, kernels)
            capture['tables'] = conditional(task, gi, terms, counts, gold, models, direct, old, per_go, ia, ia_sha)
            return old, per_go

        legacy.conditional_reports = report
        args.output_dir = stage / 'legacy'
        if args.per_go is None:
            args.per_go = Path(tmp) / 'frozen_axis.tsv'
            with gzip.open(native_inputs.ARCHIVE / 'reference_go.tsv.gz', 'rt', newline='') as stream:
                reader = csv.DictReader(stream, delimiter='\t')
                common.write_tsv(args.per_go, reader.fieldnames, (r for r in reader if r['task']==args.task))
        legacy.evaluate(args)
        stats, curves, terms = capture['tables']
        df = pd.DataFrame(stats)
        first = ['protocol', 'task', 'method', 'group', *METRICS]
        df[first + [c for c in df.columns if c not in first]].to_csv(stage/'metrics.tsv', sep='\t',
                                                                     index=False, na_rep='NA')
        tabulate(stage/'weighted_curves.tsv.gz', curves)
        tabulate(stage/'per_go.tsv.gz', terms)
        audit = dict(task=args.task, protocol='paired_cosmos_fewshot_conditional_v096_train_IA',
            ia_source='ia/manifest.json', ia_sha256=ia_sha, metadata_file=str(args.metadata_file.resolve()),
            score_source='legacy/manifest.json', evaluator_sha256=common.digest(Path(__file__)),
            weighted_code_sha256=common.digest(HERE.parent/'six_weighted.py'),
            loader_sha256=LEGACY_SHA, rank_scores='native logits/probabilities on selected pairs',
            weighted_grid='si100; >=, 0.01 ... 1, applied to raw COSMOS logits in logit space',
            missing_ia='effective zero; coverage recorded', units='percent',
            conditional_masks=['all mapped candidates', 'direct context edges excluded for both methods'])
        common.write_json(stage / 'run.json',audit)
        stage.rename(dest)
    print(f'Report: {dest.resolve()}')
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=tuple(STEPS), required=True)
    parser.add_argument('--project-root', type=Path, default=Path.cwd())
    parser.add_argument('--data-root', type=Path, default=native_inputs.NATIVE_DATA)
    parser.add_argument('--run-dir', type=Path, help='Directory with <task>_plan.json and <task>_full.tsv')
    parser.add_argument('--metadata-file', type=Path)
    parser.add_argument('--export-dir', type=Path, help='Task frozen export with manifest and both axes')
    parser.add_argument('--per-go', type=Path, help='Optional frozen task-axis TSV with training and test supports')
    parser.add_argument('--cosmos-only', action='store_true', help='Skip the paired LATENCE scores')
    parser.add_argument('--work-dir', type=Path, help='Native LATENCE task experiment directory')
    parser.add_argument('--input-dir', type=Path, help='Native LATENCE independent-test input directory')
    parser.add_argument('--obo', type=Path)
    parser.add_argument('--manifest', type=Path, help='Frozen training-core unified manifest')
    parser.add_argument('--gg-manifest', type=Path)
    parser.add_argument('--extra-train-annotations', type=Path)
    parser.add_argument('--out', type=Path, help='Report parent; each run writes a fresh task directory')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
