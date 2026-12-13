"""Use the archived Fig. 2 COSMOS graph classifier on historical query endpoints."""
from __future__ import annotations

from collections import Counter, defaultdict
import os
import random
import sys

import numpy as np

from dw_io import check_sha, file_record, frozen_vocabulary, id_list, jsonread, read_tsv


ASSETS = {
    'bp': ('involved_in', '2a33f8373c6fb62f8a2eeb01cbc88745308660521b26d3a64cc7eae73357d2ce',
           'a788776ec7858a19dac9f659c2592dcf4a3a74226e79284be722c00851f6b174'),
    'mf': ('enables', '8f47675f9c3e628a5fc9ea47325a5ae34caa0e24be980542d2af01d9099c501e',
           '8b2aa5368bedcb1240f9ca2ca3a062ab150fbb88aed57367d7927d31daa021ef'),
    'cc': ('part_of', '870ebd7451d9407c2eb07ec1b7f2ac7a54d70e5c0b96ede0ceb189f2af121405',
           '18ef4ca76dce0fee14d2d08839fadb7d413801abfbb6019034a091c94edb0827'),
}
HOP, CAP = 3, 256


def context(train_file, relations):
    """Read train only. Preserve the Fig. 2 adapter's train-file endpoint order."""
    from scipy.sparse import csc_matrix

    if sorted(relations.values()) != list(range(len(relations))):
        raise ValueError('COSMOS relation IDs must be contiguous starting at zero')
    entities, heads, tails = {}, [[] for _ in relations], [[] for _ in relations]
    with train_file.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream, 1):
            values = line.split()
            if len(values) != 3:
                raise ValueError(f'{train_file}:{i}: expected a triple')
            head, relation, tail = values
            a = entities.setdefault(head, len(entities))
            b = entities.setdefault(tail, len(entities))
            if relation in relations:
                j = relations[relation]
                heads[j].append(a)
                tails[j].append(b)
    size = len(entities)
    adjacency = [csc_matrix((np.ones(len(a), dtype=np.uint8), (a, b)), shape=(size, size))
                 for a, b in zip(heads, tails)]
    return adjacency, entities


def map_endpoints(config, task, folder, accession_file, entities):
    matches = defaultdict(set)
    for row in read_tsv(accession_file):
        acc = row['accession'].strip()
        if acc in entities:
            matches[row['protein_id']].add(acc)
    proteins = id_list(folder / 'protein_ids.txt')
    terms = id_list(folder / 'go_ids.txt', go=True)
    mapped = {p: next(iter(matches[p])) for p in proteins if len(matches.get(p, ())) == 1}
    multiple_entries = Counter(mapped.values())
    rows = [(p, entities[a]) for p, a in mapped.items() if multiple_entries[a] == 1]
    raw, canonical, _, _ = frozen_vocabulary(config, task)
    aliases = defaultdict(list)
    for original, main in zip(raw, canonical):
        if original != main and original in entities:
            aliases[main].append(original)
    cols = []
    for go in terms:
        if go in entities:
            cols.append((go, entities[go]))
        elif len(aliases[go]) == 1:
            cols.append((go, entities[aliases[go][0]]))
    return rows, cols, {
        'n_query_proteins': len(proteins), 'n_query_go': len(terms), 'n_mapped_proteins': len(rows),
        'n_mapped_go': len(cols), 'n_ambiguous_protein_endpoints': sum(len(matches[p]) > 1 for p in proteins),
        'n_accession_collisions': sum(count > 1 for count in multiple_entries.values()),
        'n_ambiguous_alias_go_endpoints': sum(g not in entities and len(aliases[g]) > 1 for g in terms)}


def known_positive_edges(train_file, entities, heads, tails):
    result = defaultdict(set)
    with train_file.open(encoding='utf-8') as stream:
        for line in stream:
            head, relation, tail = line.split()
            a, b = entities[head], entities[tail]
            if a in heads and b in tails and not relation.startswith('NOT|'):
                result[a].add(b)
    return result


def make_graph(adjacency, nodes, labels, relation, max_labels, dgl, torch):
    """Materialize the archived sampler's induced subgraph and typed query edge."""
    heads, tails, types = [], [], []
    for r, matrix in enumerate(adjacency):
        sub = matrix[nodes, :][:, nodes].tocoo()
        heads.extend(sub.row.tolist())
        tails.extend(sub.col.tolist())
        types.extend([r] * len(sub.row))
    if not any(i == 0 and j == 1 and r == relation for i, j, r in zip(heads, tails, types)):
        heads.append(0)
        tails.append(1)
        types.append(relation)
    if hasattr(dgl, 'graph'):
        graph = dgl.graph((heads, tails), num_nodes=len(nodes))
    else:
        graph = dgl.DGLGraph(multigraph=True)
        graph.add_nodes(len(nodes))
        graph.add_edges(heads, tails)
    graph.edata['type'] = torch.tensor(types, dtype=torch.long)
    graph.edata['label'] = torch.full((len(types),), relation, dtype=torch.long)
    max0, max1 = map(int, max_labels)
    features = np.zeros((len(labels), max0 + max1 + 2), dtype=np.float32)
    features[np.arange(len(labels)), labels[:, 0]] = 1
    features[np.arange(len(labels)), max0 + 1 + labels[:, 1]] = 1
    graph.ndata['feat'] = torch.from_numpy(features)
    root = np.zeros(len(labels), dtype=np.float32)
    root[np.all(labels == [0, 1], axis=1)] = 1
    root[np.all(labels == [1, 0], axis=1)] = 2
    if np.count_nonzero(root == 1) != 1 or np.count_nonzero(root == 2) != 1:
        raise ValueError('COSMOS induced subgraph must contain exactly two query roots')
    graph.ndata['id'] = torch.from_numpy(root)
    return graph


def extract_pair(head, tail, adjacency, head_neighbors, tail_neighbors, maximum, incidence_matrix, node_label):
    """Official enclosing-subgraph logic with the shared train incidence cached."""
    localized = [head, tail] + list(head_neighbors.intersection(tail_neighbors))
    sub = [adj[localized, :][:, localized] for adj in adjacency]
    labels, keep = node_label(incidence_matrix(sub), max_distance=HOP)
    return np.asarray(localized)[keep].tolist(), np.minimum(labels[keep], maximum)


def score(config, task, record, folder, stage):
    from native_models import torch_load

    repo = config.path(record['repo'])
    graph_dir = config.path(record['graph_dir'])
    train = graph_dir / 'train.txt'
    relations_file = graph_dir / 'relation2id.json'
    checkpoint = config.path(record['checkpoint'])
    relation, graph_sha, weight_sha = ASSETS[task]
    if record.get('asset_contract', 'published_fewshot') == 'compatible_frozen_graph':
        relation = record['relation']
        graph_sha = record['train_sha256']
        weight_sha = record['checkpoint_sha256']
    elif record.get('asset_contract', 'published_fewshot') != 'published_fewshot':
        raise ValueError('Unknown COSMOS asset contract')
    check_sha(train, graph_sha)
    check_sha(checkpoint, weight_sha)
    relations = jsonread(relations_file)
    query_id = relations[relation]
    adjacency, entities = context(train, relations)
    accessions = config.path(record['accessions'])
    rows, cols, audit = map_endpoints(config, task, folder, accessions, entities)
    audit.update(graph=file_record(train), relation_map=file_record(relations_file),
                 checkpoint=file_record(checkpoint), accessions=file_record(accessions), relation=relation,
                 hop=HOP, max_nodes_per_hop=CAP, context_splits=['train'],
                 graph_sampler=file_record(repo / 'subgraph_extraction' / 'graph_sampler.py'))
    shape = (len(rows), len(cols))
    values = np.lib.format.open_memmap(stage / 'scores.npy', 'w+', np.float32, shape)
    values[:] = np.nan
    print(f'COSMOS {task}: {shape[0]:,} mapped proteins x {shape[1]:,} GO = {shape[0]*shape[1]:,} possible pairs', flush=True)
    if not all(shape):
        values.flush()
        return [p for p, _ in rows], [g for g, _ in cols], dict(audit, n_scored_pairs=0)

    os.environ.setdefault('DGLBACKEND', 'pytorch')
    sys.path.insert(0, str(repo))
    import dgl
    import torch
    from subgraph_extraction.graph_sampler import get_neighbor_nodes, node_label
    from utils.graph_utils import incidence_matrix

    seed = int(record.get('seed', 42))
    torch.set_num_threads(int(record.get('threads', 1)))
    torch.manual_seed(seed)
    device = torch.device(record.get('device', 'cpu'))
    model = torch_load(torch, checkpoint, device, True).to(device).eval()
    if model.relation2id != relations or model.params.add_traspose_rels or model.params.use_kge_embeddings:
        raise ValueError('Checkpoint disagrees with graph relations or uses unsupported extra graph features')
    max_labels = np.asarray(model.gnn.max_label_value, dtype=int)
    relation_tensor = torch.tensor([query_id], dtype=torch.long, device=device)
    incidence = incidence_matrix(adjacency)
    incidence += incidence.T
    adjacency_rows = incidence.tocsr()
    self_loops = set(incidence.diagonal().nonzero()[0])
    known = known_positive_edges(train, entities, {h for _, h in rows}, {t for _, t in cols})
    n_scored, n_masked, n_cached = 0, 0, 0
    two_root_logit = None
    with torch.no_grad():
        for i, (_, head) in enumerate(rows):
            random.seed(seed)
            hn = get_neighbor_nodes({head}, incidence, HOP, CAP)
            state = random.getstate()
            possible = set(adjacency_rows[list(hn | {head})].indices) | {head}
            for j, (_, tail) in enumerate(cols):
                if tail in known[head]:
                    n_masked += 1
                    continue
                # Same two-root certificate as the Fig. 2 pair exporter. Check a real
                # forward before sharing the logit for identical single-edge graphs.
                certified = tail not in possible and head not in self_loops and tail not in self_loops
                if certified and two_root_logit is not None:
                    values[i, j] = two_root_logit
                    n_cached += 1
                    n_scored += 1
                    continue
                random.setstate(state)
                tn = get_neighbor_nodes({tail}, incidence, HOP, CAP)
                nodes, labels = extract_pair(head, tail, adjacency, hn, tn, max_labels,
                                             incidence_matrix, node_label)
                graph = make_graph(adjacency, nodes, labels, query_id, max_labels, dgl, torch)
                if str(device) != 'cpu':
                    graph = graph.to(device)
                output = model((graph, relation_tensor))
                if not isinstance(output, torch.Tensor) or output.shape != (1, 1) or not torch.isfinite(output).all():
                    raise ValueError('Expected the published COSMOS classifier to return one finite logit')
                v = float(output.item())
                if certified:
                    if nodes != [head, tail] or graph.number_of_edges() != 1:
                        raise ValueError('COSMOS two-root reuse condition disagrees with actual graph')
                    two_root_logit = v
                values[i, j] = v
                n_scored += 1
            if (i + 1) % 25 == 0:
                print(f'COSMOS {task}: {i+1}/{len(rows)} mapped protein rows', flush=True)
    values.flush()
    del values
    return [p for p, _ in rows], [g for g, _ in cols], dict(
        audit, n_scored_pairs=n_scored, n_direct_context_pairs_masked=n_masked,
        n_two_root_cached=n_cached, seed=seed, score_stage='raw_graph_logit')
