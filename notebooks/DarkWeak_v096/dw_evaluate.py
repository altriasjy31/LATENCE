"""Evaluate observed future direct evidence on the fixed 2022 GO axis."""
from __future__ import annotations

from collections import defaultdict
import csv

import numpy as np
from scipy.special import expit

from _metrics.beta_metrics import evaluate_beta
from _metrics.strata import make_strata
from dw_full_cohort import IPR_MATRICES, complete_proteins, ipr_labels, score_columns
from dw_io import (HERE, NS, PANELS, ROOT, check_sha, file_record, frozen_vocabulary, id_list, ids_valid,
                   jsonread, jsonwrite, load_input, norm_go, open_tsv, point_to, publish_dir, read_tsv,
                   score_info, sha, table_writer, trusted_pickle)


class Axis:
    def __init__(self, config, task, folder):
        self.raw, self.canon_by_raw, _, _ = frozen_vocabulary(config, task)
        self.go = id_list(folder / 'go_ids.txt', go=True)
        self.column = {g: j for j, g in enumerate(self.go)}
        self.inverse = np.array([self.column.get(g, -1) for g in self.canon_by_raw], dtype=int)
        self.aliases = {g: c for g, c in zip(self.raw, self.canon_by_raw)}
        self.aliases.update(load_obo_aliases(config.obo, self.column, self.aliases))

    def indices(self, values, place):
        if not len(values):
            return np.empty(0, dtype=int)
        ids = np.asarray(values)
        if ids.ndim != 1 or ids.dtype.kind not in 'iu' or ids.min() < 0 or ids.max() >= len(self.raw):
            raise ValueError(f'{place}: expected direct integer labels on the original GO columns')
        mapped = self.inverse[ids]
        return np.unique(mapped[mapped >= 0])


def load_obo_aliases(obo, allowed, existing):
    """Add T0 alt_id mappings only for GO with a known common target."""
    extra = {}
    main = None
    with obo.open(encoding='utf-8') as stream:
        for line in stream:
            if line.startswith('['):
                main = None
            elif line.startswith('id: GO:'):
                main = line[4:].strip()
            elif line.startswith('alt_id: GO:') and main in allowed:
                alias = line[8:].strip()
                previous = existing.get(alias, extra.get(alias))
                if previous is not None and previous != main:
                    raise ValueError(f'Conflicting frozen GO alias {alias}: {previous} and {main}')
                extra[alias] = main
    return extra


class ScoreRows:
    def __init__(self, config, task, method, axis):
        path = config.pred_dir(task, method)
        self.info = score_info(config, task, method, path)
        score_path = point_to(self.info['scores'], path)
        p = id_list(point_to(self.info['protein_ids'], path), allow_empty=True)
        g = id_list(point_to(self.info['go_ids'], path), go=True, allow_empty=True)
        self.raw = np.load(score_path, mmap_mode='r', allow_pickle=False)
        if self.raw.shape != (len(p), len(g)) or list(self.raw.shape) != self.info['shape']:
            raise ValueError(f'Misaligned score axes: {path}')
        self.order = {name: i for i, name in enumerate(p)}
        mapped = np.array([axis.column.get(axis.aliases.get(t, t), -1) for t in g], dtype=int)
        self.accept = mapped >= 0
        self.column = mapped[self.accept]
        self.width = len(axis.go)
        self.path = path / 'score_manifest.json'

    def row(self, p):
        value = np.full(self.width, np.nan, dtype=np.float64)
        if p not in self.order:
            return value
        scores = np.asarray(self.raw[self.order[p]][self.accept], dtype=np.float64)
        valid = np.isfinite(scores)
        if not valid.any():
            return value
        cols, scores = self.column[valid], scores[valid]
        counts = np.bincount(cols, minlength=self.width)
        means = np.bincount(cols, weights=scores, minlength=self.width)
        usable = counts > 0
        value[usable] = means[usable] / counts[usable]
        return value


def read_labels(config, task, folder, axis, manifest, metadata):
    """Use exactly the official source matrices' label view and union contract."""
    allowed_rows = set(id_list(folder / 'protein_ids.txt'))
    result, pairs = {}, {}
    for panel, (split, matrix) in PANELS.items():
        spec = manifest['splits'][split]
        if (spec.get('source_matrix'), spec.get('row_selection'), spec['label_semantics'].get('annotations')) != (
                matrix, 'direct', 'direct_model_go_indices'):
            raise ValueError(f'Wrong evidence view or label semantics: {split}')
        if spec.get('future_label_time_held_out') is not True:
            raise ValueError(f'{split}: invalid future snapshot label definition')
        block = metadata[split][NS[task]]
        p = ids_valid(list(map(str, block['proteins'])), split, allow_empty=True)
        annotations = block['annotations']
        unbound = set(p) - allowed_rows
        if unbound:
            raise ValueError(f'{task}/{split}: {len(unbound)} eligible proteins outside inference input: {sorted(unbound)[:8]}')
        counts = spec['counts'][task]
        raw_n = sum(map(len, annotations))
        if (len(p) != len(annotations) or len(p) != counts['proteins']
                or raw_n != counts['direct_model_columns']):
            raise ValueError(f'{task}/{split}: mask/positive counts disagree with eval metadata manifest')
        if config.scope == 'followup_ids':
            id_path = config.path(config.data['eval_split_ids']) / split / f'{task}_protein_ids.txt'
            if p != id_list(id_path, allow_empty=True):
                raise ValueError(f'{task}/{split}: gold ID order differs from frozen follow-up split IDs')
        labels = {p_i: axis.indices(labels_i, f'{split}/{p_i}') for p_i, labels_i in zip(p, annotations)}
        result[panel] = {p_i: lab for p_i, lab in labels.items() if len(lab)}
        pairs[panel] = {(p_i, axis.go[g]) for p_i, lab in result[panel].items() for g in lab}
    if pairs['future_exp'] | pairs['future_ipr'] != pairs['future_union']:
        raise ValueError(f'{task}: future union differs from union of source-positive GO pairs')
    return result, pairs


def full_pair_inventory(config, task, pairs, axis):
    """Count 2022-resolvable positives outside model vocabulary from the builder."""
    path = config.frozen / 'tables' / 'unified_direct_positive_pairs.tsv'
    if not path.is_file():
        return {panel: {'n_positive_outside_model_vocab': None, 'n_positive_proteins_any_t0_go': None}
                for panel in PANELS}
    source_flags = {
        'future_exp': 'experimental_crosssource_novel',
        'future_ipr': 'interpro2go_crosssource_novel',
        'future_union': 'evaluation_union_label',
    }
    raw = {panel: set() for panel in PANELS}
    with open_tsv(path) as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            if row['namespace'] != task or row['canonical_go_2022'] == ROOT[task]:
                continue
            key = row['protein_22'], norm_go(row['canonical_go_2022'])
            for panel, flag in source_flags.items():
                if row[flag].lower() in ('true', '1'):
                    raw[panel].add(key)
    counts = {}
    for panel in PANELS:
        projected = {k for k in raw[panel] if k[1] in axis.column}
        if projected != pairs[panel]:
            raise ValueError(f'{task}/{panel}: provenance pair table differs from frozen model-axis labels')
        counts[panel] = {
            'n_positive_outside_model_vocab': len(raw[panel] - projected),
            'n_positive_proteins_any_t0_go': len({p for p, _ in raw[panel]}),
        }
    return counts


def training_counts(config, task, axis):
    path = config.path(config.data['reference_go']) if config.data.get('reference_go') else (
        HERE / '_metrics' / 'reference_go.tsv.gz')
    rows = {int(r['go_idx']): r for r in read_tsv(path) if r['task'] == task}
    if (sorted(rows) != list(range(len(axis.raw)))
            or [norm_go(rows[i]['go_id']) for i in range(len(rows))] != axis.raw):
        raise ValueError(f'{task}: train frequency order differs from frozen raw GO axis: {path}')
    c = np.array([int(rows[i]['train_core_count']) for i in range(len(rows))], dtype=np.int64)
    _, meta = make_strata(c)
    canonical_counts = np.zeros(len(axis.go), dtype=np.int64)
    keep = axis.inverse >= 0
    np.maximum.at(canonical_counts, axis.inverse[keep], c[keep])
    mask = {
        'all': np.ones(len(axis.go), dtype=bool),
        'rare': (canonical_counts > 0) & (canonical_counts <= (meta['q1'] or 0)),
    }
    return canonical_counts, mask, dict(meta, reference=file_record(path),
                                        canonical_count_rule='maximum_raw_alias_support')


def score_ap(gold, value):
    """Non-interpolated AP. Missing observations contribute zero recall, with no tied credit."""
    valid = np.isfinite(value)
    called = value[valid]
    found_gold = gold[valid]
    total = int(gold.sum())
    if not len(called):
        return 0.
    order = np.argsort(-called, kind='stable')
    called, found_gold = called[order], found_gold[order]
    cuts = np.flatnonzero(np.r_[called[1:] != called[:-1], True])
    tp = np.cumsum(found_gold, dtype=np.int64)[cuts]
    return float(np.sum(np.diff(np.r_[0, tp]) * (tp / (cuts + 1))) / total)


def tie_bounds(scores, positives):
    """Stable order plus analytical best/worst rank. Missing scores never enter rank."""
    scored_cols = np.flatnonzero(np.isfinite(scores))
    order = scored_cols[np.argsort(-scores[scored_cols], kind='stable')]
    rank = np.zeros(len(scores), dtype=int)
    rank[order] = np.arange(1, len(order) + 1)
    sorted_scores = scores[order[::-1]]
    query = scores[positives]
    valid = np.isfinite(query)
    best = np.zeros(len(positives), dtype=int)
    worst = np.zeros(len(positives), dtype=int)
    best[valid] = len(order) + 1 - np.searchsorted(sorted_scores, query[valid], side='right')
    worst[valid] = len(order) - np.searchsorted(sorted_scores, query[valid], side='left')
    return rank[positives], best, worst, len(order)


def topk_hits(best, worst, k):
    """Return expected, minimum and maximum hits for a tied top-K."""
    scored = best > 0
    best, worst = best[scored], worst[scored]
    expected = np.clip((k - best + 1) / (worst - best + 1), 0, 1).sum()
    return np.array([expected, (worst <= k).sum(), (best <= k).sum()], dtype=np.float64)


def retrieval_rows(task, method, panel, labels, score_view, axis, ks, seqhash, writers,
                   probabilities=None, use_cols=None, shared=None):
    """One protein at a time, keeping the original protein and positive denominators."""
    protocol = 'end_to_end' if shared is None else 'common_scored'
    n_protein, n_positive, n_positive_scored, n_pairs_scored, n_nonempty_score_rows = (0,) * 5
    totals = np.zeros((len(ks), 3), dtype=np.float64)
    hits = np.zeros_like(totals)
    for i, (p, pos) in enumerate(labels.items()):
        scores = score_view.row(p)
        if shared is not None:
            on_shared = shared[i]
            scores[~on_shared] = np.nan
            pos = pos[on_shared[pos]]
            if not len(pos):
                continue
        if probabilities is not None:
            probabilities[i] = scores[use_cols]
        stable, best, worst, scored_count = tie_bounds(scores, pos)
        callable_gold = best > 0
        n_protein += 1
        n_positive += len(pos)
        n_positive_scored += int(callable_gold.sum())
        n_pairs_scored += scored_count
        n_nonempty_score_rows += int(scored_count > 0)
        prefix = dict(task=task, method=method, panel=panel, protocol=protocol, protein_id=p)
        for j, g in enumerate(pos):
            writers['positive_ranks'].writerow(dict(
                prefix, go_id=axis.go[g], score=float(scores[g]) if callable_gold[j] else None,
                rank=int(stable[j]) if callable_gold[j] else None,
                rank_best=int(best[j]) if callable_gold[j] else None,
                rank_worst=int(worst[j]) if callable_gold[j] else None, scored=int(callable_gold[j]),
                n_scored_candidate_go=scored_count))
        for j, k in enumerate(ks):
            values = topk_hits(best, worst, k)
            expected, lower, upper = values
            hits[j] += values
            totals[j] += values / len(pos)
            writers['per_protein'].writerow(dict(
                prefix, sequence_sha256=seqhash[p], k=k, n_observed_positives=len(pos),
                n_scored_positives=int(callable_gold.sum()), n_scored_candidate_go=scored_count,
                expected_hits=float(expected), recall=float(expected / len(pos)),
                recall_lower=float(lower / len(pos)), recall_upper=float(upper / len(pos))))
    for j, k in enumerate(ks):
        mean = totals[j] / n_protein * 100 if n_protein else [None] * 3
        micro = hits[j, 0] / n_positive * 100 if n_positive else None
        writers['retrieval'].writerow(dict(
            task=task, method=method, panel=panel, protocol=protocol, k=k,
            n_panel_proteins=len(labels), n_proteins=n_protein, n_proteins_with_scores=n_nonempty_score_rows,
            n_observed_positives=n_positive, n_scored_positives=n_positive_scored,
            n_scored_candidate_pairs=n_pairs_scored, n_fixed_candidate_go=len(axis.go),
            recall_at_k_pct=mean[0], recall_lower_pct=mean[1], recall_upper_pct=mean[2],
            micro_recall_at_k_pct=micro, time_status=score_view.info['time_status']))


def full_pool_rows(task, method, proteins, labels, view, axis, ks, writers):
    """For each future-positive GO, rank the complete frozen protein pool."""
    index = {p: i for i, p in enumerate(proteins)}
    positive = defaultdict(dict)
    n_go = {}
    for panel in PANELS:
        by_go = defaultdict(list)
        for p, gos in labels[panel].items():
            for go in gos:
                by_go[int(go)].append(index[p])
        n_go[panel] = len(by_go)
        for go, rows in by_go.items():
            positive[go][panel] = np.asarray(rows, dtype=int)

    recalls = {panel: np.zeros((len(ks), 3), dtype=np.float64) for panel in PANELS}
    hits = {panel: np.zeros(len(ks), dtype=np.float64) for panel in PANELS}
    coverage = {panel: np.zeros(3, dtype=np.int64) for panel in PANELS}
    tags = dict(task=task, method=method, n_candidate_proteins=len(proteins),
                time_status=view.info['time_status'])
    for go, scores in score_columns(view, proteins, sorted(positive)):
        for panel, observed in positive[go].items():
            _, best, worst, n_scored = tie_bounds(scores, observed)
            n_positives = len(observed)
            n_scored_positive = int((best > 0).sum())
            coverage[panel] += (n_positives, n_scored_positive, n_scored)
            for j, k in enumerate(ks):
                counts = topk_hits(best, worst, k)
                pct = counts * (100. / n_positives)
                recalls[panel][j] += pct
                hits[panel][j] += counts[0]
                writers['full_go'].writerow(dict(
                    tags, panel=panel, go_id=axis.go[go], k=k, n_scored_candidate_proteins=n_scored,
                    n_observed_positives=n_positives, n_scored_positives=n_scored_positive,
                    recall_at_k_pct=pct[0], recall_lower_pct=pct[1], recall_upper_pct=pct[2]))
    for panel in PANELS:
        terms = n_go[panel]
        n_positive, n_scored_positive, scored_sum = coverage[panel]
        for j, k in enumerate(ks):
            mean = recalls[panel][j] / terms if terms else [None] * 3
            writers['full_pool'].writerow(dict(
                tags, panel=panel, k=k, n_eligible_go=terms, n_observed_positives=n_positive,
                n_scored_positives=n_scored_positive,
                mean_scored_candidate_proteins=scored_sum / terms if terms else None,
                go_macro_recall_at_k_pct=mean[0], recall_lower_pct=mean[1], recall_upper_pct=mean[2],
                micro_recall_at_k_pct=hits[panel][j] * 100. / n_positive if n_positive else None,
                uniform_random_recall_at_k_pct=100. * min(k, len(proteins)) / len(proteins)))


def macro_rows(task, method, panel, axis, counts, masks, columns, gold, p, logit, support, writers):
    tags = dict(task=task, method=method, panel=panel, reference='observed_direct_annotation')
    if not len(columns):
        for group in masks:
            for threshold in support:
                writers['macro_metrics'].writerow(dict(tags, group=group, min_test_positive=threshold,
                                                       n_eligible_go=0))
        return
    npos = gold.sum(axis=0, dtype=np.int64)
    aps = np.array([score_ap(gold[:, j], p[:, j]) * 100 for j in range(len(columns))])
    # The existing Fig. 2 kernel uses score > t on [0,1]. A missing pair filled
    # with zero makes no call at any grid point and keeps observed gold in the denominator.
    for_f = expit(p) if logit else p.copy()
    np.nan_to_num(for_f, nan=0, copy=False)
    by_group = {group: mask[columns] for group, mask in masks.items()}
    summary, curves, terms = evaluate_beta(gold, for_f, by_group, betas=(1.,), min_support=support)
    for row in summary:
        eligible = by_group[row['group']] & (npos >= row['min_test_positive'])
        writers['macro_metrics'].writerow(dict(
            tags, group=row['group'], min_test_positive=row['min_test_positive'],
            n_eligible_go=row['n_eligible_go'], n_observed_positive_pairs=int(npos[eligible].sum()),
            macro_ap_pct=float(aps[eligible].mean()) if eligible.any() else None,
            macro_fmax_pct=row['macro_fbeta_max_pct'], fmax_threshold=row['threshold']))
    for (group, _), curve in curves.items():
        if not by_group[group].any():
            continue
        for t, f, precision, recall in zip(curve['threshold'], curve['macro_fbeta_pct'],
                                          curve['macro_precision_pct'], curve['macro_recall_pct']):
            writers['thresholds'].writerow(dict(tags, group=group, threshold=float(t), macro_f1_pct=float(f),
                                               macro_precision_pct=float(precision), macro_recall_pct=float(recall)))
    coverage = (gold & np.isfinite(p)).sum(0)
    for j, col in enumerate(columns):
        writers['per_go'].writerow(dict(tags, go_id=axis.go[col], train_core_count=int(counts[col]),
                                        rare=int(masks['rare'][col]), n_test_positive=int(npos[j]),
                                        n_scored_positives=int(coverage[j]), ap_pct=float(aps[j]),
                                        f1_at_global_peak_pct=float(terms['all'][j]),
                                        f1_at_rare_peak_pct=float(terms['rare'][j]) if masks['rare'][col] else None))


def panel_arrays(labels, has_macro, max_cells):
    columns = np.unique(np.concatenate(list(labels.values()))) if labels else np.empty(0, dtype=int)
    if not has_macro:
        return columns, None
    cells = len(labels) * len(columns)
    if cells > max_cells:
        raise ValueError(f'Macro evaluation requires {cells:,} protein x observed-GO cells. '
                         'Use --retrieval-only or increase --max-macro-cells.')
    gold = np.zeros((len(labels), len(columns)), dtype=bool)
    for i, positive in enumerate(labels.values()):
        gold[i, np.searchsorted(columns, positive)] = True
    return columns, gold


def run(config, tasks, methods, out, ks, support, retrieval_only, allow_partial, common_scored, max_cells,
        full_cohort=False):
    from contextlib import ExitStack

    if full_cohort and config.scope != 'historical_all':
        raise ValueError('--full-cohort requires a separate historical_all prediction run')
    if 1 not in support or min(support) < 1:
        raise ValueError('--min-test-positive requires positive cutoffs including 1')
    if not ks or min(ks) < 1:
        raise ValueError('--ks requires positive values')
    if max_cells < 1:
        raise ValueError('--max-macro-cells requires a positive integer')
    meta_path = config.path(config.data['eval_metadata'])
    meta_manifest = config.path(config.data['eval_metadata_manifest'])
    manifest = jsonread(meta_manifest)
    check_sha(meta_path, manifest['output_sha256'])
    check_sha(config.obo, manifest['2022_ontology_sha256'])
    check_sha(config.frozen / 'unified_manifest.json', manifest['unified_manifest_sha256'])
    metadata = trusted_pickle(meta_path)
    table_layout = {
        'retrieval': ('retrieval.tsv', 'task method panel protocol k n_panel_proteins n_proteins n_proteins_with_scores n_observed_positives n_scored_positives n_scored_candidate_pairs n_fixed_candidate_go recall_at_k_pct recall_lower_pct recall_upper_pct micro_recall_at_k_pct time_status'),
        'per_protein': ('per_protein.tsv.gz', 'task method panel protocol protein_id sequence_sha256 k n_observed_positives n_scored_positives n_scored_candidate_go expected_hits recall recall_lower recall_upper'),
        'positive_ranks': ('positive_ranks.tsv.gz', 'task method panel protocol protein_id go_id score rank rank_best rank_worst scored n_scored_candidate_go'),
        'macro_metrics': ('macro_metrics.tsv', 'task method panel reference group min_test_positive n_eligible_go n_observed_positive_pairs macro_ap_pct macro_fmax_pct fmax_threshold'),
        'per_go': ('per_go.tsv.gz', 'task method panel reference go_id train_core_count rare n_test_positive n_scored_positives ap_pct f1_at_global_peak_pct f1_at_rare_peak_pct'),
        'thresholds': ('macro_f1_thresholds.tsv.gz', 'task method panel reference group threshold macro_f1_pct macro_precision_pct macro_recall_pct'),
        'panels': ('panel_inventory.tsv', 'task panel split n_positive_proteins n_distinct_positive_sequences n_positive_go n_positive_pairs n_positive_outside_model_vocab n_positive_proteins_any_t0_go'),
        'status': ('method_status.tsv', 'task method status time_status n_prediction_rows n_prediction_go detail'),
    }
    if full_cohort:
        table_layout['panels'] = (table_layout['panels'][0], table_layout['panels'][1] + ' reference_status')
        table_layout['full_pool'] = ('full_cohort_retrieval.tsv',
            'task method panel k n_candidate_proteins n_eligible_go n_observed_positives n_scored_positives mean_scored_candidate_proteins go_macro_recall_at_k_pct recall_lower_pct recall_upper_pct micro_recall_at_k_pct uniform_random_recall_at_k_pct time_status')
        table_layout['full_go'] = ('full_cohort_per_go.tsv.gz',
            'task method panel go_id k n_candidate_proteins n_scored_candidate_proteins n_observed_positives n_scored_positives recall_at_k_pct recall_lower_pct recall_upper_pct time_status')
    audit = {}
    with publish_dir(out) as stage, ExitStack() as stack:
        writers = {key: table_writer(stack.enter_context(open_tsv(stage / name, 'wt')), fields.split())
                   for key, (name, fields) in table_layout.items()}
        for task in tasks:
            info = load_input(config, task)
            folder = config.input_dir(task)
            frozen_selection = info['followup_selection_ids']
            for panel, (split, _) in PANELS.items():
                if panel in frozen_selection:
                    check_sha(config.path(config.data['eval_split_ids']) / split / f'{task}_protein_ids.txt',
                              frozen_selection[panel]['sha256'])
            hashes = {r['protein_id']: r['sequence_sha256'] for r in read_tsv(folder / 'sequence_sha256.tsv')}
            axis = Axis(config, task, folder)
            proteins = complete_proteins(config, task, folder, info) if full_cohort else None
            labels, pairs = read_labels(config, task, folder, axis, manifest, metadata)
            outside = full_pair_inventory(config, task, pairs, axis)
            order = {p: i for i, p in enumerate(hashes)}
            labels = {panel: {p: group[p] for p in sorted(group, key=order.__getitem__)}
                      for panel, group in labels.items()}
            if full_cohort:
                supplemental, ipr_sources = ipr_labels(config, task, proteins, hashes, axis)
                labels.update(supplemental)
                for panel in IPR_MATRICES:
                    if panel in supplemental:
                        continue
                    writers['panels'].writerow(dict(
                        task=task, panel=panel, split=IPR_MATRICES[panel],
                        reference_status=ipr_sources[panel]['status']))
            views, checked = {}, {}
            for method in methods:
                path = config.pred_dir(task, method)
                if not path.exists():
                    if not allow_partial:
                        raise FileNotFoundError(f'{task}/{method}: missing prediction export {path}')
                    writers['status'].writerow(dict(task=task, method=method, status='missing_export',
                                                    detail=str(path)))
                    continue
                view = ScoreRows(config, task, method, axis)
                extra = set(view.order) - set(hashes)
                if extra:
                    raise ValueError(f'{task}/{method}: unexpected protein ID: {sorted(extra)[:5]}')
                views[method] = view
                checked[method] = file_record(view.path)
                writers['status'].writerow(dict(task=task, method=method, status='evaluated',
                                                time_status=view.info['time_status'],
                                                n_prediction_rows=view.raw.shape[0], n_prediction_go=view.raw.shape[1]))
            audit[task] = {'input': file_record(folder / 'input_manifest.json'), 'predictions': checked}
            if full_cohort:
                audit[task].update(full_candidate_proteins=len(proteins), ipr_references=ipr_sources)
                for method, view in views.items():
                    full_pool_rows(task, method, proteins, labels, view, axis, ks, writers)
            if not retrieval_only:
                counts, masks, audit[task]['training_support'] = training_counts(config, task, axis)
            for panel, group in labels.items():
                prospective = panel in PANELS
                split = PANELS[panel][0] if prospective else IPR_MATRICES[panel]
                status = {'reference_status': 'available'} if full_cohort else {}
                writers['panels'].writerow(dict(
                    task=task, panel=panel, split=split, n_positive_proteins=len(group),
                    n_distinct_positive_sequences=len({hashes[p] for p in group}),
                    n_positive_go=len({g for pos in group.values() for g in pos}),
                    n_positive_pairs=sum(map(len, group.values())), **outside.get(panel, {}), **status))
                columns, gold = panel_arrays(group, prospective and not retrieval_only, max_cells)
                shared = None
                if prospective and common_scored and len(views) == len(methods) and len(views) > 1:
                    if len(group) * len(axis.go) > max_cells:
                        raise ValueError('Common scored-pair mask exceeds --max-macro-cells')
                    shared = np.empty((len(group), len(axis.go)), dtype=bool)
                    for i, p in enumerate(group):
                        shared[i] = np.logical_and.reduce([np.isfinite(v.row(p)) for v in views.values()])
                for method, view in views.items():
                    p = None if gold is None else np.full(gold.shape, np.nan, dtype=np.float64)
                    retrieval_rows(task, method, panel, group, view, axis, ks, hashes, writers, p, columns)
                    if shared is not None:
                        retrieval_rows(task, method, panel, group, view, axis, ks, hashes, writers, shared=shared)
                    if gold is not None:
                        macro_rows(task, method, panel, axis, counts, masks, columns, gold, p,
                                   view.info['score_space'] == 'logit', support, writers)
            audit[task]['n_future_source_overlap_pairs'] = len(pairs['future_exp'] & pairs['future_ipr'])
            print(f'{task}: evaluated {len(views)}/{len(methods)} requested methods', flush=True)
        jsonwrite(stage / 'evaluation_manifest.json', {
            'schema': 'latence-v096-dark-weak-evaluation-v1', 'scope': config.scope,
            'label_field': 'annotations', 'primary': 'future_exp protein-equal Recall@10' if 10 in ks else None,
            'unobserved_pairs_are_verified_negatives': False,
            'tie_policy': 'uniform expected hits in the tied block, with lower and upper bounds',
            'canonical_score': 'mean of finite alias scores in native score space, roots excluded',
            'macro_protocol': 'observed-label AP; GO-equal F1 max at one shared score > t threshold, beta=1',
            'methods': list(methods), 'tasks': list(tasks), 'ks': list(ks), 'min_test_positive': list(support),
            'retrieval_only': retrieval_only, 'common_scored_requested': common_scored, 'by_task': audit,
            **({'full_cohort_retrieval': 'rank all frozen T0 proteins for each GO with observed future positives'}
               if full_cohort else {}),
            'truth': file_record(meta_path), 'truth_manifest': file_record(meta_manifest),
        })
    print(out)
