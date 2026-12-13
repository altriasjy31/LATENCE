#!/usr/bin/env python3
"""Export conditional COSMOS few-shot logits on the LATENCE v096 ind_test axes.

prepare uses the pandas environment and check_cosmos_bp_coverage.py. score uses
CPU DGL, the official COSMOS source and smoke_cosmos_bp.py. Neither step reads
benchmark truth, official test triples or another predictor's scores. Mapped row
and GO indices in plans and TSVs are zero-based. --limit is a pilot spread over
both axes. Without it, every candidate in the selected mapped rows is scored.
evaluate aligns the full TSV, frozen benchmark gold and optionally native
LATENCE probabilities, and computes paired macro/micro AP and macro/protein Fmax.
--reuse-root-only shares the logit only for provably identical query-only
graphs within the same loaded checkpoint. The exported rows are unchanged.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
from contextlib import contextmanager


# SHA-256 of decompressed files in the authors' data.zip and checkpoints.zip.
# A relation ID must also match the mapping inside the corresponding checkpoint.
ASSETS = {
    'bp': ('involved_in', '2a33f8373c6fb62f8a2eeb01cbc88745308660521b26d3a64cc7eae73357d2ce',
           'a788776ec7858a19dac9f659c2592dcf4a3a74226e79284be722c00851f6b174'),
    'mf': ('enables', '8f47675f9c3e628a5fc9ea47325a5ae34caa0e24be980542d2af01d9099c501e',
           '8b2aa5368bedcb1240f9ca2ca3a062ab150fbb88aed57367d7927d31daa021ef'),
    'cc': ('part_of', '870ebd7451d9407c2eb07ec1b7f2ac7a54d70e5c0b96ede0ceb189f2af121405',
           '18ef4ca76dce0fee14d2d08839fadb7d413801abfbb6019034a091c94edb0827'),
}
HOP, CAP = 3, 256  # inference.py defaults, applied to every candidate
FORMAT = 'cosmos-fewshot-v096-v1'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f'SHA-256 mismatch: {path}')
    return path


@contextmanager
def output_file(path):
    """Publish only complete output, atomically, without overwriting an existing run."""
    if path.exists():
        raise FileExistsError(f'Output already exists: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                     prefix=f'.{path.name}.', suffix='.partial',
                                     dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            yield f
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def prepare(args):
    from check_cosmos_bp_coverage import GO_ID, protein_candidates, read_axis

    task = args.task
    relation, train_hash, model_hash = ASSETS[task]
    graph_path = args.graph / 'train.txt'
    verify(graph_path, train_hash)
    manifest = json.loads((args.export_dir / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('complete') is not True or (manifest['task'], manifest['cohort']) != (task, 'ind_test'):
        raise ValueError('Expected the completed v096 ind_test export for this task')
    axis_hashes = {name: manifest['sha256'][name] for name in ('protein_ids.txt', 'go_ids.txt')}
    for name, digest in axis_hashes.items():
        verify(args.export_dir / name, digest)
    proteins = read_axis(args.export_dir / 'protein_ids.txt')
    terms = read_axis(args.export_dir / 'go_ids.txt')
    if manifest.get('shape') != [len(proteins), len(terms)]:
        raise ValueError('Manifest shape disagrees with the two ID axes')
    if not all(GO_ID.fullmatch(term) for term in terms):
        raise ValueError('Malformed GO axis')
    source = manifest.get('feature_sources', {}).get('protein_table', {})
    table = args.protein_table or source.get('path')
    if not table:
        raise ValueError('Pass --protein-table with the frozen Swiss-Prot accession table')
    if source.get('sha256'):
        verify(Path(table), source['sha256'])
    candidates, missing_table = protein_candidates(proteins, Path(table))
    endpoints = set()
    with graph_path.open(encoding='utf-8') as f:
        for line in f:
            head, _, tail = line.split()
            endpoints.update((head, tail))
    rows = []
    for idx, protein in enumerate(proteins):
        hits = candidates[protein] & endpoints
        if len(hits) == 1:
            rows.append([idx, protein, hits.pop()])
    columns = [[idx, term] for idx, term in enumerate(terms) if term in endpoints]
    if not rows or not columns:
        raise ValueError('The graph and frozen benchmark have an empty joint endpoint space')
    plan = dict(format=FORMAT, cohort='ind_test', split='fewshot', task=task,
                relation=relation, hop=HOP, max_nodes_per_hop=CAP, enclosing_subgraph=True,
                graph_sha256=train_hash, checkpoint_sha256=model_hash, axis_sha256=axis_hashes,
                protein_table=str(Path(table).resolve()), full_shape=[len(proteins), len(terms)],
                missing_protein_table_entries=missing_table,
                row_fields=['protein_idx', 'protein', 'accession'], rows=rows,
                column_fields=['go_idx', 'go_id'], columns=columns)
    with output_file(args.out) as f:
        json.dump(plan, f, indent=1, ensure_ascii=False)
        f.write('\n')
    print(f'Prepared {len(rows)} mapped proteins x {len(columns)} GO = {len(rows) * len(columns):,} pairs -> {args.out}')


def positions(n, limit, seed):
    if limit is None or limit >= n:
        return range(n)
    # One draw per interval in flattened row-major order. Jitter avoids sampling
    # a recurring GO column whenever the interval width divides the GO axis.
    rng = random.Random(seed)
    return (rng.randrange(i * n // limit, (i + 1) * n // limit) for i in range(limit))


class QueryOnlyCertificate:
    """Prove a subset of pairs have two roots and only the added query edge."""

    def __init__(self, adjacency):
        from utils.graph_utils import incidence_matrix

        # Same undirected graph and storage format as the original sampler.
        graph = incidence_matrix(adjacency)
        graph += graph.T
        self.graph = graph
        self.rows = graph.tocsr()
        self.self_loops = set(graph.diagonal().nonzero()[0])

    def possible_context(self, head, seed):
        from subgraph_extraction.graph_sampler import get_neighbor_nodes

        # Every candidate starts from this seed, with the head sampled first.
        # All non-root vertices in the enclosing graph belong to head_neighbors.
        # DRNL measures distance to the tail with the head removed. If the
        # tail touches none of these vertices, its component then has no
        # third vertex, so every non-root is pruned regardless of tail sampling.
        random.seed(seed)
        head_neighbors = get_neighbor_nodes({head}, self.graph, HOP, CAP)
        # Include the head itself so even a reversed, negative or differently
        # typed edge directly between the roots forces normal model execution.
        return set(self.rows[list(head_neighbors | {head})].indices) | {head}


def score(args):
    from smoke_cosmos_bp import load_context, prepare_graph

    plan_digest = sha256(args.plan)
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    task = plan['task']
    relation, train_hash, model_hash = ASSETS[task]
    expected = {'format': FORMAT, 'cohort': 'ind_test', 'split': 'fewshot', 'relation': relation,
                'hop': HOP, 'max_nodes_per_hop': CAP, 'enclosing_subgraph': True,
                'graph_sha256': train_hash, 'checkpoint_sha256': model_hash}
    if any(plan.get(k) != value for k, value in expected.items()):
        raise ValueError('Plan does not match the selected few-shot protocol')
    rows, columns = plan['rows'], plan['columns']
    start, stop = args.start_row, len(rows) if args.rows is None else args.start_row + args.rows
    if not (0 <= start < stop <= len(rows)) or not columns:
        raise ValueError(f'Invalid mapped row range [{start}, {stop}) or empty GO axis; {len(rows)} rows available')
    if args.limit is not None and args.limit < 1:
        raise ValueError('--limit must be positive')
    if args.out.exists():
        raise FileExistsError(f'Output already exists: {args.out}')
    graph_path = (args.graph / 'train.txt').resolve()
    verify(graph_path, train_hash)
    verify(args.checkpoint, model_hash)
    repo = args.repo.resolve()
    if not (repo / 'inference.py').is_file():
        raise ValueError(f'Expected root of official COSMOS inference source: {repo}')
    sys.path.insert(0, str(repo))
    os.environ.setdefault('DGLBACKEND', 'pytorch')
    import numpy as np
    import torch
    from subgraph_extraction.graph_sampler import subgraph_extraction_labeling

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = torch.load(args.checkpoint, map_location='cpu', weights_only=False).eval()
    rels = json.loads((args.graph / 'relation2id.json').read_text(encoding='utf-8'))
    if model.relation2id != rels or model.params.add_traspose_rels or model.params.use_kge_embeddings:
        raise ValueError('Incompatible relation mapping or checkpoint feature settings')
    query_id = rels[relation]
    rel_tensor = torch.tensor([query_id], dtype=torch.long)
    maxima = np.asarray(model.gnn.max_label_value, dtype=int)
    adjacency, ids = load_context(graph_path, rels)
    certificate = QueryOnlyCertificate(adjacency) if args.reuse_root_only else None
    # Record only observed directions, before the inference adapter adds a query edge.
    accessions = {acc for _, _, acc in rows[start:stop]}
    terms = {go for _, go in columns}
    seen_edges = set()
    with graph_path.open(encoding='utf-8') as f:
        for line in f:
            head, rel, tail = line.split()
            if head in accessions and tail in terms and not rel.startswith('NOT|'):
                seen_edges.add((head, tail))
    width = len(columns)
    total = (stop - start) * width
    count = total if args.limit is None else min(total, args.limit)
    scope = 'pilot' if args.limit is not None else ('full' if start == 0 and stop == len(rows) else 'shard')
    print(f'{task} fewshot: {scope}, mapped rows [{start}, {stop}), {width} GO, {count:,} scores. '
          f'Query {relation} ({query_id}), hop={HOP}, cap={CAP}, seed={args.seed}.')
    def score_one(head, tail):
        # A fresh per-pair seed preserves predictions across independent shards.
        random.seed(args.seed)
        nodes, labels, _, _, _ = subgraph_extraction_labeling(
            (head, tail), query_id, adjacency, h=HOP, enclosing_sub_graph=True,
            max_nodes_per_hop=CAP, max_node_label_value=maxima)
        graph, has_query = prepare_graph(adjacency, nodes, labels, query_id, maxima)
        score_tensor = model((graph, rel_tensor))
        if not isinstance(score_tensor, torch.Tensor) or score_tensor.shape != (1, 1):
            raise ValueError('Expected the official single-output graph classifier')
        logit = score_tensor.item()
        if not math.isfinite(logit):
            raise ValueError(f'Non-finite score for graph entity IDs {head}, {tail}')
        return logit, len(nodes), graph.num_edges(), has_query

    root_only = reused = 0
    previous_head, possible_context, query_only_result = None, set(), None
    with output_file(args.out) as f, torch.inference_mode():
        writer = csv.writer(f, delimiter='\t', lineterminator='\n')
        writer.writerow(['task', 'scope', 'plan_sha256', 'seed', 'mapped_row', 'protein_idx', 'protein', 'accession',
                         'go_idx', 'go_id', 'query_relation', 'logit', 'n_nodes', 'n_edges', 'root_only',
                         'query_in_context', 'any_nonneg_direct'])
        for num, flat in enumerate(positions(total, args.limit, args.seed), 1):
            local_row, col = divmod(flat, width)
            row = start + local_row
            pi, protein, acc = rows[row]
            gi, term = columns[col]
            head, tail = ids[acc], ids[term]
            certified = False
            if certificate is not None:
                if head != previous_head:
                    possible_context = certificate.possible_context(head, args.seed)
                    previous_head = head
                certified = (tail not in possible_context and head not in certificate.self_loops
                             and tail not in certificate.self_loops)
            if certified and query_only_result is not None:
                result = query_only_result
                reused += 1
            else:
                result = score_one(head, tail)
                if certified:
                    if result[1:] != (2, 1, False):
                        raise RuntimeError('Query-only certificate disagrees with the official extraction')
                    query_only_result = result  # Real forward on this machine with this checkpoint.
            logit, n_nodes, n_edges, has_query = result
            only = n_nodes == 2
            root_only += int(only)
            writer.writerow([task, scope, plan_digest, args.seed, row, pi, protein, acc, gi, term, relation,
                             logit, n_nodes, n_edges, int(only), int(has_query), int((acc, term) in seen_edges)])
            if num % 1000 == 0:
                print(f'Scored {num:,}/{count:,}', flush=True)
    print(f'Finished {scope}: {count:,} finite logits, {root_only:,} two-root subgraphs -> {args.out}')
    if certificate is not None:
        print(f'Exact query-only reuse: {reused:,} rows; {count - reused:,} model forwards.')


def load_latence_scores(project_root, task, export_manifest, proteins, go_ids, plan, *,
                        step=None, work_dir=None, input_dir=None):
    """Read NBS_final from its native export, reordering rows by ID; never retrain or infer."""
    import numpy as np

    project = Path(project_root).resolve()
    contract = export_manifest['task_contract']
    default_work = (project / 'outputs/latence_nbs_experiments/v096' /
                    (('' if task == 'bp' else task + '_') + 'esm_penultimate_single12800_scratch'))
    if work_dir is None:
        recorded_config = contract.get('resolved_config')
        recorded_work = (project / recorded_config).parent if recorded_config else default_work
        work = default_work if default_work.is_dir() else recorded_work
    else:
        work = project / work_dir
    name = 'nbs_full_task_prediction_manifest.json'
    if step is None:
        steps = [int(p.parents[1].name[9:]) for p in work.glob(f'eval_step*/full/{name}')
                 if re.fullmatch(r'eval_step\d+', p.parents[1].name)]
        if not steps:
            raise FileNotFoundError(f'{work}: no exported eval_step*/full/{name}; specify the v096 work directory')
        step = max(steps)
    folder = work / f'eval_step{step}/full'
    path = folder / name
    pred = json.loads(path.read_text())
    if (pred.get('schema') != 'nbs-v096-unified-prediction-v1' or pred.get('complete') is not True
            or pred.get('task') != task or pred.get('step') != step or pred.get('num_task_go') != len(go_ids)
            or not re.fullmatch('[0-9a-f]{64}', str(pred.get('checkpoint_sha256', '')))):
        raise ValueError(f'{path}: invalid NBS_final prediction identity, task or GO count')
    native_contract = pred['contract']['data']
    if native_contract['v094_unified_dataset']['manifest_sha256'] != contract['unified_dataset_manifest_sha256']:
        raise ValueError(f'{path}: GO column contract differs from the validated v096 axes')
    # The MZSGO exporter took go_ids.txt in this unified dataset's original task-column order.
    registry_digest = contract['go_registry_sha256']
    if native_contract.get('go_registry_sha256') not in (None, registry_digest):
        raise ValueError(f'{path}: incompatible GO registry')
    axis_ref = export_manifest.get('protein_axis', {}).get('input_manifest') or {}
    if axis_ref.get('sha256') and axis_ref['sha256'] != pred['input_manifest_sha256']:
        raise ValueError(f'{path}: selected checkpoint used a different frozen input cache')
    if input_dir is not None:
        inputs = project / input_dir
    elif axis_ref.get('path') and (project / axis_ref['path']).is_file():
        inputs = (project / axis_ref['path']).parent
    else:
        settings_file = work / 'resolved_config.json'
        settings = json.loads(settings_file.read_text()) if settings_file.is_file() else {}
        configured = settings.get('v096_aspect_training', {}).get('evaluation', {}).get('input_dir')
        fallback = ('bp_shared_full_task_top512_v071_v2' if task == 'bp'
                    else f'{task}_shared_full_task_top512_v096')
        inputs = project / (configured or Path('outputs/latence_nbs_eval') / fallback)
    input_path = verify(inputs / 'ind_test_input_manifest.json', pred['input_manifest_sha256'])
    info = json.loads(input_path.read_text())
    signature = info.get('cache_signature') or {}
    if (info.get('task') != task or info.get('mode', 'ind_test') != 'ind_test'
            or info.get('num_proteins') != len(proteins)
            or signature.get('go_registry_sha256') not in (None, registry_digest)):
        raise ValueError(f'{input_path}: incompatible native test input')
    row_file = verify(inputs / 'protein_ids.txt', info['protein_ids_file_sha256'])
    native_ids = row_file.read_text().splitlines()
    row_index = {protein: i for i, protein in enumerate(native_ids)}
    if len(native_ids) != len(proteins) or set(row_index) != set(proteins):
        raise ValueError(f'{row_file}: native and benchmark protein ID sets differ')
    score_path = verify(folder / 'nbs_ind_test_prob.f32.npy', pred['output_probability_sha256'])
    matrix = np.load(score_path, mmap_mode='r', allow_pickle=False)
    if matrix.shape != (len(proteins), len(go_ids)) or matrix.dtype != np.float32:
        raise ValueError(f'{score_path}: wrong native v096 prediction shape or dtype')
    row_indices = [row_index[protein] for _, protein, _ in plan['rows']]
    col_indices = [j for j, term in plan['columns']]
    subset = matrix[np.ix_(row_indices, col_indices)]
    if not np.isfinite(subset).all() or np.any((subset < 0) | (subset > 1)):
        raise ValueError(f'{score_path}: invalid native probability on evaluated pairs')
    provenance = dict(method='NBS_final', epoch=pred['epoch'], step=pred['step'],
                      checkpoint_sha256=pred['checkpoint_sha256'],
                      prediction_manifest=str(path), score_path=str(score_path),
                      probability_sha256=pred['output_probability_sha256'],
                      input_manifest=str(input_path), input_manifest_sha256=pred['input_manifest_sha256'],
                      protein_ids_file_sha256=info['protein_ids_file_sha256'],
                      unified_dataset_manifest_sha256=contract['unified_dataset_manifest_sha256'],
                      go_registry_sha256=registry_digest)
    return subset, provenance


def load_fmax_kernels(project):
    directory = project / 'nbs_models/nbs_protein_go/nbs_pg'
    modules = []
    for name in ('full_task_metrics_v085', 'evaluation_report_v096'):
        path = directory / f'{name}.py'
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    if not hasattr(modules[1], '_macro_fmax_by_subset'):
        raise ValueError(f'{modules[1].__file__}: install the v096 report used for Macro-Fmax')
    return tuple(modules)


def conditional_reports(task, go_indices, go_ids, train_counts, gold, scores,
                        has_third_node, query_only, any_nonneg_direct, fmax_kernels):
    """Compute paired, percent AP and v096 grid Fmax after the same candidate mask."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score

    gold = np.asarray(gold)
    counts = np.asarray(train_counts)
    if gold.ndim != 2 or not np.isin(gold, (0, 1)).all():
        raise ValueError('Expected a binary protein-by-GO gold matrix')
    gold = gold.astype(bool, copy=False)
    width = gold.shape[1]
    if (counts.shape != (width,) or counts.dtype.kind not in 'iu' or (counts < 0).any()
            or len(go_indices) != width or len(go_ids) != width):
        raise ValueError('Invalid GO indices, IDs, or training-count axis')
    third, query, direct = map(np.asarray, (has_third_node, query_only, any_nonneg_direct))
    if any(a.shape != gold.shape or a.dtype != np.bool_ for a in (third, query, direct)):
        raise ValueError('Structural flags must be boolean matrices aligned with gold')
    if (query & (third | direct)).any():
        raise ValueError('Query-edge-only graphs cannot have third nodes or direct context annotations')
    methods = {k: np.asarray(v) for k, v in scores.items()}
    if not methods or any(a.shape != gold.shape or not np.isfinite(a).all() for a in methods.values()):
        raise ValueError('Expected finite, aligned scores for every method')

    groups = {
        'all': np.ones(width, dtype=bool), 'zero': counts == 0,
        'rare_le5': (counts >= 1) & (counts <= 5), 'rare': (counts >= 1) & (counts <= 9),
        'medium': (counts >= 10) & (counts <= 99), 'high': (counts >= 100) & (counts <= 999),
        'very_high': counts >= 1000,
    }
    kernel, reporter = fmax_kernels
    thresholds = kernel._thresholds(.001)
    # Comparing logits with logit(t) implements sigmoid(logit) > t even for
    # extremely large or small finite logits. Use grid anchors only for Fmax:
    # an anchor at index b exceeds exactly the first b probability thresholds.
    from scipy.special import logit
    grid_scores = {}
    for method, values in methods.items():
        if method == 'COSMOS':
            grid_scores[method] = thresholds[np.searchsorted(logit(thresholds), values, side='left')]
        else:
            if np.any((values < 0) | (values > 1)):
                raise ValueError(f'{method}: expected native probabilities for v096 Fmax')
            grid_scores[method] = values
    summaries, terms = [], []
    for protocol, keep in (('all_candidates', np.ones_like(gold)), ('exclude_direct', ~direct)):
        positive = keep & gold
        candidates = keep.sum(axis=0)
        n_pos = positive.sum(axis=0)
        per_go = pd.DataFrame({
            'task': task, 'protocol': protocol, 'go_idx': go_indices, 'go_id': go_ids,
            'train_core_count': counts, 'candidate_pairs': candidates, 'positive_pairs': n_pos,
            'third_node_pairs': (keep & third).sum(axis=0),
            'third_node_positive_pairs': (positive & third).sum(axis=0),
            'query_only_pairs': (keep & query).sum(axis=0),
            'query_only_positive_pairs': (positive & query).sum(axis=0),
            'direct_pairs': (keep & direct).sum(axis=0),
            'direct_positive_pairs': (positive & direct).sum(axis=0),
        })
        prevalence = np.divide(100.0 * n_pos, candidates, out=np.full(width, np.nan), where=candidates > 0)
        per_go['positive_prevalence_pct'] = prevalence
        for method, score_matrix in methods.items():
            # Excluded pairs contribute neither gold nor predictions. With a
            # strict > rule and grid minimum zero, score zero always abstains.
            prob = grid_scores[method] if protocol == 'all_candidates' else np.where(keep, grid_scores[method], 0)
            macro_fmax = reporter._macro_fmax_by_subset(positive, prob, groups, thresholds)
            ap = np.full(width, np.nan)
            for j in np.flatnonzero(n_pos):
                active_rows = keep[:, j]
                ap[j] = 100.0 * average_precision_score(gold[active_rows, j], score_matrix[active_rows, j])
            col_name = f'{method}_ap_pct'
            per_go[col_name] = ap
            for group, selected in groups.items():
                eligible = selected & (n_pos > 0)
                # Micro includes every retained pair, also in columns without positives.
                eligible_pairs = keep & selected[None, :]
                n = int(candidates[selected].sum())
                n_positive = int(n_pos[selected].sum())
                macro_f, macro_t = macro_fmax[group]
                protein_f = protein_t = None
                if n_positive:
                    curve, _, _, _ = kernel._protein_curve(positive[:, selected], prob[:, selected], thresholds)
                    best = int(np.argmax(curve))
                    protein_f, protein_t = float(100 * curve[best]), float(thresholds[best])
                row = {
                    'task': task, 'protocol': protocol, 'group': group, 'method': method,
                    'go_columns': int(selected.sum()),
                    'go_with_candidates': int((selected & (candidates > 0)).sum()),
                    'go_with_positive': int(eligible.sum()),
                    'candidate_pairs': n, 'positive_pairs': n_positive,
                    'macro_ap_pct': float(ap[eligible].mean()) if n_positive else np.nan,
                    'micro_ap_pct': (100.0 * average_precision_score(gold[eligible_pairs], score_matrix[eligible_pairs])
                                     if n_positive else np.nan),
                    'macro_fmax_pct': macro_f, 'macro_fmax_threshold': macro_t,
                    'protein_fmax_pct': protein_f, 'protein_fmax_threshold': protein_t,
                    'macro_constant_score_ap_pct': float(prevalence[eligible].mean()) if n_positive else np.nan,
                    'micro_constant_score_ap_pct': 100.0 * n_positive / n if n_positive else np.nan,
                }
                for col in ('third_node_pairs', 'third_node_positive_pairs', 'query_only_pairs',
                            'query_only_positive_pairs', 'direct_pairs', 'direct_positive_pairs'):
                    row[col] = int(per_go.loc[selected, col].sum())
                summaries.append(row)
        terms.append(per_go)
    return pd.DataFrame(summaries), pd.concat(terms, ignore_index=True)


def read_full_scores(tsv_path, plan, plan_hash):
    """Validate the entire ordered rectangle during one chunked read."""
    import numpy as np
    import pandas as pd

    pidx, proteins, accs = map(np.asarray, zip(*plan['rows']))
    gidx, terms = map(np.asarray, zip(*plan['columns']))
    n, m = len(proteins), len(terms)
    scores = np.empty(n * m, dtype=np.float64)
    third, query_only, direct = (np.empty(n * m, dtype=bool) for _ in range(3))
    ints = ('seed', 'mapped_row', 'protein_idx', 'go_idx', 'n_nodes', 'n_edges',
            'root_only', 'query_in_context', 'any_nonneg_direct')
    strings = ('task', 'scope', 'plan_sha256', 'protein', 'accession', 'go_id', 'query_relation')
    dtypes = {**dict.fromkeys(ints, 'int64'), **dict.fromkeys(strings, str), 'logit': 'float64'}
    start = 0
    seed = None
    for chunk in pd.read_csv(tsv_path, sep='\t', chunksize=50_000, usecols=list(dtypes), dtype=dtypes,
                             float_precision='round_trip', keep_default_na=False):
        stop = start + len(chunk)
        if stop > n * m:
            raise ValueError(f'{tsv_path}: more rows than expected')
        if chunk.empty:
            continue
        if seed is None:
            seed = int(chunk.seed.iloc[0])
        rows, cols = np.divmod(np.arange(start, stop), m)
        exact = {'mapped_row': rows, 'protein_idx': pidx[rows], 'protein': proteins[rows],
                 'accession': accs[rows], 'go_idx': gidx[cols], 'go_id': terms[cols]}
        constant = {'task': plan['task'], 'query_relation': plan['relation'], 'scope': 'full',
                    'seed': seed, 'plan_sha256': plan_hash}
        for field, expected in {**constant, **exact}.items():
            if not (chunk[field].to_numpy() == expected).all():
                raise ValueError(f'{tsv_path}: {field} mismatch at rows {start}..{stop-1}')
        nodes, edges = chunk.n_nodes.to_numpy(), chunk.n_edges.to_numpy()
        known, added_before, two_roots = (chunk[k].to_numpy() for k in (
            'any_nonneg_direct', 'query_in_context', 'root_only'))
        logits = chunk.logit.to_numpy()
        if not (np.isfinite(logits).all() and (nodes >= 2).all() and (edges >= 1).all()
                and np.isin(known, [0, 1]).all() and np.isin(added_before, [0, 1]).all()
                and (added_before <= known).all() and np.array_equal(two_roots, nodes == 2)):
            raise ValueError(f'{tsv_path}: invalid scores or structural flags in rows {start}..{stop-1}')
        scores[start:stop] = logits
        third[start:stop] = nodes > 2
        query_only[start:stop] = (nodes == 2) & (edges == 1) & (added_before == 0) & (known == 0)
        direct[start:stop] = known.astype(bool)
        start = stop
    if start != n * m:
        raise ValueError(f'{tsv_path}: expected {n*m:,} scores, got {start:,}')
    return tuple(a.reshape(n, m) for a in (scores, third, query_only, direct)), seed


def evaluate(args):
    import numpy as np
    import pandas as pd
    from check_cosmos_bp_coverage import load_gold, read_axis

    task = args.task
    run = args.run_dir.resolve()
    project = args.project_root.resolve()
    folder = args.export_dir or run.parent / 'mzsgo_v096_exports' / task
    per_go_file = args.per_go or run.parent / 'mzsgo_macro_v096' / task / 'per_go_ap.tsv'
    plan_path = run / f'{task}_plan.json'
    full_path = run / f'{task}_full.tsv'
    plan = json.loads(plan_path.read_text())
    manifest = json.loads((folder / 'manifest.json').read_text())
    relation, graph_hash, checkpoint_hash = ASSETS[task]
    plan_fields = {'format': FORMAT, 'cohort': 'ind_test', 'split': 'fewshot', 'task': task,
                   'relation': relation, 'hop': HOP, 'max_nodes_per_hop': CAP, 'enclosing_subgraph': True,
                   'graph_sha256': graph_hash, 'checkpoint_sha256': checkpoint_hash}
    if any(plan.get(k) != v for k, v in plan_fields.items()):
        raise ValueError(f'{plan_path}: incompatible task or few-shot graph/model protocol')
    if (manifest['task'], manifest['cohort'], manifest['complete']) != (task, 'ind_test', True):
        raise ValueError(f'{folder}: expected a completed task-specific ind_test manifest')
    for name in ('protein_ids.txt', 'go_ids.txt'):
        verify(folder / name, manifest['sha256'][name])
        if manifest['sha256'][name] != plan['axis_sha256'][name]:
            raise ValueError(f'{plan_path}: {name} SHA-256 disagrees with the frozen export')
    proteins, terms = read_axis(folder / 'protein_ids.txt'), read_axis(folder / 'go_ids.txt')
    if [len(proteins), len(terms)] != plan['full_shape'] or plan['full_shape'] != manifest['shape']:
        raise ValueError('Frozen axis dimensions and manifests disagree')
    for selection, axis in ((plan['rows'], proteins), (plan['columns'], terms)):
        indices = [item[0] for item in selection]
        if (not indices or indices != sorted(set(indices)) or not all(type(i) is int and 0 <= i < len(axis) for i in indices)
                or any(axis[i] != label for i, label, *_ in selection)):
            raise ValueError(f'{plan_path}: invalid selected indices or IDs')
    pi = np.asarray([x[0] for x in plan['rows']])
    gi = np.asarray([x[0] for x in plan['columns']])
    ref = pd.read_csv(per_go_file, sep='\t', usecols=['task', 'go_idx', 'go_id', 'train_core_count', 'test_positive_count'])
    if (not ref.task.eq(task).all() or ref.go_id.tolist() != terms
            or ref.go_idx.tolist() != list(range(len(terms)))):
        raise ValueError(f'{per_go_file}: GO order or task mismatch')
    counts, supports = ref.train_core_count.to_numpy(), ref.test_positive_count.to_numpy()
    if (counts.dtype.kind not in 'iu' or supports.dtype.kind not in 'iu' or (counts < 0).any()
            or (supports < 0).any() or (supports > len(proteins)).any()):
        raise ValueError(f'{per_go_file}: invalid training counts or test supports')
    freq_digest = hashlib.sha256(np.asarray(counts, dtype='<i8').tobytes()).hexdigest()
    if freq_digest != manifest['task_contract']['core_frequency_sha256']:
        raise ValueError(f'{per_go_file}: training counts differ from the v096 task contract')
    metadata_path = args.metadata_file.resolve()
    gold = load_gold(metadata_path, project, proteins, terms, manifest['metadata_sha256'], supports, task)
    gold = gold[np.ix_(pi, gi)]
    provenance = None
    if args.cosmos_only and (args.latence_step is not None or args.work_dir or args.input_dir):
        raise ValueError('LATENCE inputs require paired evaluation; remove --cosmos-only')
    if not args.cosmos_only:
        latence, provenance = load_latence_scores(project, task, manifest, proteins, terms, plan,
                                                  step=args.latence_step, work_dir=args.work_dir, input_dir=args.input_dir)
    plan_hash = sha256(plan_path)
    (logits, third, query_only, direct), seed = read_full_scores(full_path, plan, plan_hash)
    methods = {'COSMOS': logits}
    if provenance is not None:
        methods['NBS_final'] = latence
    kernels = load_fmax_kernels(project)
    summary, per_go = conditional_reports(task, gi, [terms[j] for j in gi], counts[gi], gold, methods,
                                          third, query_only, direct, kernels)
    selection = 'cosmos_only' if provenance is None else f"eval_step{provenance['step']}"
    dst = args.output_dir or run / 'evaluation_fmax' / task / selection
    if dst.exists():
        raise FileExistsError(f'{dst}: report already exists; use a fresh --output-dir to repeat')
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as temp:
        stage = Path(temp) / 'report'
        stage.mkdir()
        summary.to_csv(stage / 'metrics.tsv', sep='\t', index=False, na_rep='NA')
        per_go.to_csv(stage / 'per_go_ap.tsv', sep='\t', index=False, na_rep='NA')
        unique, counts_by_logit = np.unique(logits, return_counts=True)
        mode = int(counts_by_logit.argmax())
        audit = dict(task=task, schema='cosmos-fewshot-v096-paired-ap-fmax-v2', seed=seed,
                     pair_count=int(logits.size), positive_pairs=int(gold.sum()), third_node_pairs=int(third.sum()),
                     query_only_pairs=int(query_only.sum()), distinct_logits=len(unique),
                     most_frequent_logit=float(unique[mode]), most_frequent_logit_count=int(counts_by_logit[mode]),
                     source_tsv=str(full_path), source_tsv_sha256=sha256(full_path), plan_sha256=plan_hash,
                     metadata_sha256=manifest['metadata_sha256'], axis_sha256=plan['axis_sha256'],
                     core_frequency_sha256=freq_digest, latence=provenance,
                     average_precision_units='percent; equal scores enter at the same threshold',
                     fmax_units='percent; thresholds in probability units; first maximum on strict > grid 0:.001:1',
                     macro_fmax_definition=kernels[1].MACRO_FMAX_DEFINITION,
                     protein_fmax_definition='positive-gold proteins only; precision over predicting eligible rows, recall over all eligible rows',
                     cosmos_score_policy='AP on untransformed logits; Fmax compares logits with logit(grid threshold), equivalent to sigmoid on the probability grid. Finite logits pass t=0 and fail t=1.',
                     native_score_policy='NBS_final evaluated on saved probabilities',
                     fmax_kernel_sha256={Path(k.__file__).name: sha256(Path(k.__file__)) for k in kernels},
                     candidate_universe='full uniquely mapped protein x graph-present GO rectangle',
                     exclude_direct='drop every candidate with a directed non-NOT protein-to-GO context edge before computing either method')
        (stage / 'manifest.json').write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n')
        stage.rename(dst)
    shown = summary[summary.group.isin(['all', 'rare_le5'])]
    print(shown[['protocol', 'group', 'method', 'positive_pairs', 'go_with_positive',
                 'macro_ap_pct', 'micro_ap_pct', 'macro_fmax_pct', 'macro_fmax_threshold',
                 'protein_fmax_pct', 'protein_fmax_threshold']].to_string(index=False))
    print(f'Evaluated {logits.size:,} pairs, {len(unique):,} distinct COSMOS logits -> {dst}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest='step', required=True)
    a = subs.add_parser('prepare', help='Resolve graph endpoints on the frozen v096 test axes (pandas environment)')
    a.add_argument('--task', required=True, choices=tuple(ASSETS))
    a.add_argument('--graph', required=True, type=Path, help='Published data/<task>_fewshot directory')
    a.add_argument('--export-dir', required=True, type=Path, help='Completed MZSGO v096 task export (manifest and ID axes)')
    a.add_argument('--protein-table', type=Path, help='Override frozen accession table path stored in the manifest')
    a.add_argument('--out', required=True, type=Path, help='New endpoint plan JSON file')
    b = subs.add_parser('score', help='Score all planned pairs, a shard, or a label-blind pilot (DGL environment)')
    b.add_argument('--plan', required=True, type=Path)
    b.add_argument('--repo', required=True, type=Path, help='COSMOS directory containing official inference.py')
    b.add_argument('--graph', required=True, type=Path)
    b.add_argument('--checkpoint', required=True, type=Path)
    b.add_argument('--out', required=True, type=Path, help='New TSV file; a pilot is labeled in the scope column')
    b.add_argument('--start-row', type=int, default=0, help='0-based position on the mapped protein axis')
    b.add_argument('--rows', type=int, help='Number of mapped proteins, default through the final one')
    b.add_argument('--limit', type=int, help='Pilot only: maximum pairs, spaced over the selected rectangle')
    b.add_argument('--reuse-root-only', action='store_true',
                   help='Reuse a measured logit for structurally certified query-edge-only graphs')
    b.add_argument('--seed', type=int, default=42)
    e = subs.add_parser('evaluate', help='Evaluate the complete paired candidate rectangle on CPU')
    e.add_argument('--task', required=True, choices=tuple(ASSETS))
    e.add_argument('--run-dir', type=Path, required=True, help='Directory with <task>_plan.json and <task>_full.tsv')
    e.add_argument('--project-root', type=Path, required=True, help='LATENCE project with native decoder and outputs')
    e.add_argument('--metadata-file', required=True, type=Path, help='Original LATENCE independent test metadata pickle')
    e.add_argument('--export-dir', type=Path, help='Frozen task export, default sibling mzsgo_v096_exports/<task>')
    e.add_argument('--per-go', type=Path, help='Validated v096 per_go_ap.tsv for the task')
    e.add_argument('--cosmos-only', action='store_true', help='Evaluate COSMOS without native LATENCE probabilities')
    e.add_argument('--latence-step', type=int, help='Explicit exported v096 checkpoint step, default largest numeric export')
    e.add_argument('--work-dir', type=Path, help='Native v096 task experiment directory to search for the selected step')
    e.add_argument('--input-dir', type=Path, help='Native ind_test directory containing its manifest and protein IDs')
    e.add_argument('--output-dir', type=Path, help='New report folder, defaults to run-dir/evaluation_fmax/<task>/<selection>')
    args = p.parse_args()
    {'prepare': prepare, 'score': score, 'evaluate': evaluate}[args.step](args)


if __name__ == '__main__':
    main()
