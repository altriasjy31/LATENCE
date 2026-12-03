#!/usr/bin/env python3
"""Compare F-beta threshold rules by out-of-bag evaluation on development proteins."""
from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
TASKS = ('bp', 'mf', 'cc')
GRID = np.arange(1001, dtype=np.float64) / 1000
BETAS = (.1, .25, .5, 1., 2.)
FIELDS = ('threshold', 'macro_precision_pct', 'macro_recall_pct', 'macro_f1_pct',
          'delta_precision_vs_beta1_pp', 'delta_recall_vs_beta1_pp', 'delta_f1_vs_beta1_pp')


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_holdout(path, task, expected):
    with np.load(path, allow_pickle=False) as data:
        info = json.loads(data['provenance'].item())
        y, scores = data['labels'], data['scores']
        train, ids, go = data['train_counts'], data['protein_ids'], data['go_ids']
    if (info.get('schema') != 'v096_beta_holdout_v1' or info.get('scope') != 'stage2_core_holdout'
            or info.get('task') != task):
        raise ValueError(f'{path}: expected the exported development holdout, never the independent test')
    if info.get('checkpoint_sha256') != expected['checkpoint_sha256'] or info.get('checkpoint_step') != expected['checkpoint_step']:
        raise ValueError(f'{path}: frozen checkpoint identity differs')
    if (y.ndim != 2 or y.dtype != bool or scores.shape != y.shape or scores.dtype.kind != 'f'
            or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any()
            or train.shape != (y.shape[1],) or train.dtype.kind not in 'ui' or (train < 0).any()):
        raise ValueError(f'{path}: invalid labels, raw probabilities or training counts')
    if (len(train) != expected['num_GO_columns']
            or hashlib.sha256(train.astype('<i8').tobytes()).hexdigest() != expected['core_frequency_sha256']):
        raise ValueError(f'{path}: frozen GO frequency digest differs')
    if (ids.shape != (len(y),) or go.shape != train.shape or len(np.unique(ids)) != len(y)
            or len(np.unique(go)) != len(train) or ids.dtype.kind != 'U' or go.dtype.kind != 'U'
            or np.any(ids == '') or np.any(go == '')):
        raise ValueError(f'{path}: invalid or duplicated protein/GO IDs')
    if hashlib.sha256(('\n'.join(go)+'\n').encode()).hexdigest() != expected['ordered_go_sha256']:
        raise ValueError(f'{path}: frozen GO order differs')
    if not np.any(train > 0):
        raise ValueError(f'{path}: no training-positive GO')
    q1 = float(np.quantile(train[train > 0], .25))
    return y, scores, (train > 0) & (train <= q1), ids, q1, info


def groups_for(path, ids):
    if path is None:
        return np.arange(len(ids))
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    index = {r['protein_id']: r['cluster_id'] for r in rows}
    if len(index) != len(rows) or set(index) != set(ids) or not all(index.values()):
        raise ValueError(f'{path}: exactly one cluster_id is required per holdout protein_id')
    _, inverse = np.unique([index[i] for i in ids], return_inverse=True)
    return inverse


def curve_sums(y, bins, weights, rare, betas, minimum):
    """Accumulate per-GO F-beta curves for the in-bag draw on the frozen grid."""
    total = np.zeros((2, len(betas), len(GRID)))
    tune_unique = y[weights > 0].sum(axis=0)
    active = np.flatnonzero(tune_unique >= minimum)
    weighted_size = int(weights.sum())
    beta2 = np.square(np.asarray(betas))[:, None]
    tune_pos = weights @ y
    for j in active:
        ng = tune_pos[j]
        all_calls = weighted_size - np.cumsum(np.bincount(bins[:, j], weights, minlength=len(GRID)+1)[:-1])
        true_calls = ng - np.cumsum(np.bincount(bins[y[:, j], j], weights[y[:, j]], minlength=len(GRID)+1)[:-1])
        values = (1 + beta2) * true_calls / (all_calls + beta2 * ng)
        total[0] += values
        if rare[j]:
            total[1] += values
    return total, tune_unique


def evaluate_threshold(y, scores, include, threshold):
    y = y[:, include]
    called = scores[:, include].astype(np.float64) > threshold
    calls = called.sum(axis=0)
    positives = y.sum(axis=0)
    hits = (called & y).sum(axis=0)
    precision = np.divide(hits, calls, out=np.zeros(len(calls), dtype=float), where=calls>0)
    recall = hits / positives
    f1 = 2 * hits / (calls + positives)
    return tuple(float(x.mean()*100) for x in (precision, recall, f1))


def repeated_oob(y, scores, rare, groups, betas, repeats, seed, minimum):
    rng = np.random.default_rng(seed)
    n_groups = int(groups.max()) + 1
    if n_groups < 3:
        raise ValueError('At least three independent bootstrap units are required')
    available = y.any(axis=0)
    y, scores, rare = y[:, available], scores[:, available], rare[available]
    bins = np.searchsorted(GRID, scores, side='left').astype(np.int16)
    rows = []
    for draw in range(1, repeats+1):
        sample = rng.integers(n_groups, size=n_groups)
        weights = np.bincount(sample, minlength=n_groups)[groups]
        oob = weights == 0
        y_oob, s_oob = y[oob], scores[oob]
        oob_pos = y_oob.sum(axis=0)
        curves, tune_pos = curve_sums(y, bins, weights, rare, betas, minimum)
        for group, mask, sums in (('all', np.ones(len(rare), bool), curves[0]), ('rare', rare, curves[1])):
            tune = mask & (tune_pos >= minimum)
            evaluate = mask & (oob_pos >= minimum)
            n_tune, n_eval = int(tune.sum()), int(evaluate.sum())
            shared = int((tune & evaluate).sum())
            block = []
            for beta, curve in zip(betas, sums):
                t = float(GRID[np.argmax(curve)]) if n_tune else None
                scores_oob = evaluate_threshold(y_oob, s_oob, evaluate, t) if n_eval and n_tune else (None,)*3
                block.append(dict(replicate=draw, group=group, beta=beta, threshold=t,
                                  n_inbag_unique_proteins=int((~oob).sum()), n_oob_proteins=int(oob.sum()),
                                  n_tune_go=n_tune, n_oob_go=n_eval, n_shared_go=shared,
                                  macro_precision_pct=scores_oob[0], macro_recall_pct=scores_oob[1],
                                  macro_f1_pct=scores_oob[2]))
            reference = next(r for r in block if r['beta']==1.)
            for r in block:
                for short in ('precision','recall','f1'):
                    v = r[f'macro_{short}_pct']
                    r[f'delta_{short}_vs_beta1_pp'] = v - reference[f'macro_{short}_pct'] if v is not None else None
            rows.extend(block)
    return rows


def summarize(rows, floor):
    slabs = {}
    for r in rows:
        key = (r['task'],r['group'],r['beta'])
        slabs.setdefault(key, []).append(r)
    result = []
    for (task, group, beta), draws in slabs.items():
        valid = [r for r in draws if r['macro_f1_pct'] is not None]
        out = dict(task=task, group=group, beta=beta, n_draws=len(draws), n_valid=len(valid),
                   valid_pct=len(valid)*100/len(draws), median_oob_go=float(np.median([r['n_oob_go'] for r in draws])),
                   median_shared_go=float(np.median([r['n_shared_go'] for r in draws])))
        for field in FIELDS:
            use = [r[field] for r in valid]
            for label, fn in (('mean', np.mean), ('median', np.median), ('p02_5', lambda x:np.quantile(x,.025)),
                              ('p97_5',lambda x:np.quantile(x,.975))):
                out[f'{field}_{label}'] = float(fn(use)) if use else None
        passed = [r for r in valid if floor is not None and r['macro_precision_pct'] >= floor]
        out.update(precision_floor_pct=floor, floor_met_pct=100*len(passed)/len(draws) if floor is not None else None,
                   recall_within_precision_requirement_pct=sum(r['macro_recall_pct'] for r in passed)/len(draws)
                   if floor is not None else None)
        result.append(out)
    return result


def decide(summary, selected_group, floor, pass_rate):
    if floor is None:
        return dict(status='no_use_case_target_set', beta=None)
    parts = {}
    for row in summary:
        if row['group']==selected_group:
            parts.setdefault(row['beta'], []).append(row)
    candidates = []
    for beta, block in parts.items():
        if all(r['floor_met_pct']>=pass_rate for r in block):
            value = float(np.mean([r['recall_within_precision_requirement_pct'] for r in block]))
            candidates.append((beta,value))
    if not candidates:
        return dict(status='no_candidate_met_floor_reliably', beta=None)
    beta,utility = max(candidates, key=lambda x:(round(x[1],10),-abs(np.log(x[0])),-x[0]))
    return dict(status='exploratory_development_candidate', beta=beta, utility_pct=utility,
                scope=selected_group, eligible_betas=[b for b,_ in candidates])


def write(path, rows):
    with path.open('w', encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n'); w.writeheader()
        w.writerows({k:'NA' if v is None else v for k,v in r.items()} for r in rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--val-dir',type=Path,default=Path('outputs/latence_nbs_eval/beta_holdout_v096'))
    parser.add_argument('--out',type=Path,default=Path('outputs/latence_nbs_eval/beta_bootstrap_v096'))
    parser.add_argument('--task',choices=('all',*TASKS),default='all')
    parser.add_argument('--repeats',type=int,default=100)
    parser.add_argument('--seed',type=int,default=1096)
    parser.add_argument('--betas',type=float,nargs='+',default=list(BETAS))
    parser.add_argument('--minimum-positive',type=int,default=1)
    parser.add_argument('--clusters-dir',type=Path,help='Optional BP/MF/CC lowercase TSVs mapping protein_id to cluster_id')
    parser.add_argument('--precision-floor',type=float,help='Use-case macro precision floor, in percentage units, fixed before running')
    parser.add_argument('--floor-pass-rate',type=float,default=80.,help='Percentage of all draws that must meet the floor in each task')
    parser.add_argument('--decision-scope',choices=('rare','all'),default='rare')
    args=parser.parse_args()
    if args.repeats<1 or args.minimum_positive<1 or args.seed<0:
        parser.error('Require positive repeats/minimum-positive and nonnegative seed')
    if (1. not in args.betas or len(set(args.betas))!=len(args.betas)
            or any(not np.isfinite(b) or not 1e-8<=b<=1e8 for b in args.betas)):
        parser.error('Provide unique positive finite beta including 1')
    if args.precision_floor is not None and not 0<args.precision_floor<=100:
        parser.error('--precision-floor is in (0,100]')
    if not 0<args.floor_pass_rate<=100:
        parser.error('--floor-pass-rate is in (0,100]')
    if args.out.exists():
        parser.error(f'Choose a new output directory: {args.out}')
    tasks=TASKS if args.task=='all' else (args.task,)
    specs=json.loads((HERE/'frozen_checkpoints.json').read_text())
    rows, inputs, full_holdout = [], {}, []
    for task in tasks:
        path=args.val_dir/f'{task}.npz'
        y,s,rare,ids,q1,info=read_holdout(path,task,specs[task])
        if len(y)<3:
            raise ValueError(f'{task}: fewer than three proteins in holdout')
        cluster=None if args.clusters_dir is None else args.clusters_dir/f'{task}.tsv'
        groups=groups_for(cluster,ids)
        inputs[task]=dict(npz_sha256=checksum(path),q1=q1,n_holdout_proteins=len(y),
                          n_holdout_positive_go=int(y.any(axis=0).sum()),
                          n_holdout_rare_go=int((rare&y.any(axis=0)).sum()),
                          n_holdout_rare_singletons=int((rare&(y.sum(axis=0)==1)).sum()),
                          n_resampling_units=int(np.unique(groups).size),
                          cluster_sha256=checksum(cluster) if cluster else None, provenance=info)
        block=repeated_oob(y,s,rare,groups,args.betas,args.repeats,args.seed,args.minimum_positive)
        rows.extend(dict(task=task,**r) for r in block)
        active = y.any(axis=0)
        ys, ss, rr = y[:,active], s[:,active], rare[active]
        curves, positives = curve_sums(ys,np.searchsorted(GRID,ss,side='left'),
                                       np.ones(len(ys),dtype=int),rr,args.betas,args.minimum_positive)
        for group, mask, curve in (('all',np.ones(len(rr),bool),curves[0]),('rare',rr,curves[1])):
            count = int((mask & (positives>=args.minimum_positive)).sum())
            for beta, line in zip(args.betas,curve):
                full_holdout.append(dict(task=task,group=group,beta=beta,n_development_go=count,
                                         threshold=float(GRID[np.argmax(line)]) if count else None))
        print(f'{task}: {args.repeats} bootstrap draws, {inputs[task]["n_holdout_rare_go"]} eligible development Rare GO',flush=True)
    summary=summarize(rows,args.precision_floor)
    choice=decide(summary,args.decision_scope,args.precision_floor,args.floor_pass_rate)
    locked = [r for r in full_holdout if r['beta']==1 or r['beta']==choice['beta']]
    manifest=dict(schema='v096_beta_oob_v1', protocol='resample development units with replacement; tune in-bag, evaluate OOB',
                  tasks=tasks, betas=args.betas, repeats=args.repeats, seed=args.seed, minimum_positive=args.minimum_positive,
                  threshold_grid='stored probability > t, t=0:0.001:1; first maximum', inputs=inputs,
                  precision_floor_pct=args.precision_floor, floor_pass_rate_pct=args.floor_pass_rate,
                  decision_scope=args.decision_scope, recommendation=choice, locked_thresholds=locked,
                  intervals='2.5/97.5 percentiles across overlapping replicates; descriptive sensitivity')
    out=args.out.resolve()
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'report'
        stage.mkdir()
        write(stage/'bootstrap_draws.tsv', rows)
        write(stage/'beta_summary.tsv', summary)
        write(stage/'locked_thresholds.tsv', locked)
        (stage/'run.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
        stage.rename(out)
    print(f'{out} {choice}')


if __name__=='__main__':
    main()
