"""Read the frozen complete candidate pool and its additional IPR references."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import sparse

from dw_io import check_sha, file_record, id_list, read_tsv


IPR_MATRICES = {
    'historical_ipr': 'historical_ipr2go_direct',
    'followup_ipr_observed': 'future_ipr2go_all_direct',
}


def complete_proteins(config, task, folder, info):
    frozen = config.frozen / 'protein_ids.txt'
    check_sha(frozen, info['sources']['historical_protein_ids']['sha256'])
    names = id_list(frozen)
    if id_list(folder / 'protein_ids.txt') != names or info['protein_count'] != len(names):
        raise ValueError(f'{task}: the prepared protein axis differs from the complete frozen T0 axis')
    return names


def ipr_labels(config, task, proteins, hashes, axis):
    """Reuse the original sparse reference matrices, with exact row and GO alignment."""
    folder = config.frozen / 'labels' / task
    row_path = folder / 'row_metadata.tsv'
    labels, sources = {}, {}
    if row_path.is_file():
        by_row = read_tsv(row_path)
        if ([r['protein_22'] for r in by_row] != proteins
                or [int(r['matrix_row']) for r in by_row] != list(range(len(proteins)))
                or any(r['sequence_sha256'] != hashes[r['protein_22']] for r in by_row)):
            raise ValueError(f'{task}: IPR reference matrix rows differ from the frozen query identities')
        valid_future = np.array([r['valid_future'].strip().lower() in ('true', '1') for r in by_row])
        sources['row_metadata'] = file_record(row_path)
    for panel, source in IPR_MATRICES.items():
        path = folder / f'{source}.npz'
        if not path.is_file() or not row_path.is_file():
            missing = path if not path.is_file() else row_path
            sources[panel] = {'status': 'missing_reference', 'path': str(missing)}
            print(f'{task}/{panel}: missing reference {missing}', flush=True)
            continue
        matrix = sparse.load_npz(path).tocsr()
        if matrix.shape != (len(proteins), len(axis.raw)):
            raise ValueError(f'{task}/{panel}: unexpected matrix shape {matrix.shape}')
        if not np.all(matrix.data == 1):
            raise ValueError(f'{task}/{panel}: expected binary, nonzero stored positives')
        positive_rows = np.flatnonzero(np.diff(matrix.indptr))
        if panel == 'followup_ipr_observed' and not valid_future[positive_rows].all():
            raise ValueError(f'{task}/{panel}: a positive row lacks a valid exact-sequence follow-up')
        calls = {}
        for j in positive_rows:
            p = proteins[j]
            columns = matrix.indices[matrix.indptr[j]:matrix.indptr[j + 1]]
            mapped = axis.indices(columns, f'{panel}/{p}')
            if len(mapped):
                calls[p] = mapped
        labels[panel] = calls
        sources[panel] = dict(file_record(path), status='available')
    return labels, sources


def score_columns(view, proteins, columns, go_block=64, row_block=512):
    """Read selected GO scores in bounded blocks, using ScoreRows' alias-mean rule."""
    raw_by_go = defaultdict(list)
    wanted = set(columns)
    for canonical, source in zip(view.column, np.flatnonzero(view.accept)):
        if canonical in wanted:
            raw_by_go[canonical].append(source)
    target_rows = np.array([i for i, p in enumerate(proteins) if p in view.order], dtype=int)
    raw_rows = np.array([view.order[proteins[i]] for i in target_rows], dtype=int)
    for start in range(0, len(columns), go_block):
        selected = columns[start:start + go_block]
        by_go = [raw_by_go.get(g, []) for g in selected]
        indices = [source for group in by_go for source in group]
        edges = np.cumsum([0, *map(len, by_go)])
        output = np.full((len(selected), len(proteins)), np.nan, dtype=np.float64)
        for i in range(0, len(raw_rows), row_block):
            if not indices:
                break
            block_rows = raw_rows[i:i + row_block]
            target = target_rows[i:i + row_block]
            block = np.asarray(view.raw[np.ix_(block_rows, indices)], dtype=np.float64)
            for j, group in enumerate(by_go):
                if len(group) == 1:
                    output[j, target] = block[:, edges[j]]
                elif group:
                    values = block[:, edges[j]:edges[j + 1]]
                    finite = np.isfinite(values)
                    count = finite.sum(axis=1)
                    scores = np.divide(np.where(finite, values, 0).sum(axis=1), count,
                                       where=count > 0, out=np.full(len(target), np.nan))
                    output[j, target] = scores
        yield from zip(selected, output)
