"""Only the two helpers needed by the archived COSMOS evaluate() path.

Uses the verified LATENCE v096 decoder, metadata file fingerprint, GO registry
and protein-ID alignment. The COSMOS prepare/score paths do not use this shim.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from core.weighted import native_inputs


def read_axis(path):
    ids = Path(path).read_text(encoding='utf-8-sig').splitlines()
    if not ids or any(not v or v != v.strip() for v in ids) or len(set(ids)) != len(ids):
        raise ValueError(f'{path}: empty, whitespace-padded or duplicate benchmark ID')
    return ids


def load_gold(metadata_path, project, proteins, terms, expected_sha, supports, task):
    src = native_inputs.SOURCES[task]
    if expected_sha != src['metadata_sha256']:
        raise ValueError(f'{task}: COSMOS metadata digest differs from the frozen LATENCE reference')
    opts = SimpleNamespace(project_root=Path(project), data_root=Path(metadata_path).parent,
                           metadata_file=Path(metadata_path), reference_dir=None, protein_axis=[])
    ref = native_inputs.load_reference(opts, task)
    if list(terms) != ref.go_ids:
        raise ValueError(f'{task}: COSMOS task GO IDs or order differ from the frozen reference')
    if len(set(proteins)) != len(proteins):
        raise ValueError(f'{task}: duplicate COSMOS protein IDs')
    order = native_inputs.ordered_indices(proteins, ref.proteins, task + ' COSMOS benchmark protein')
    y = ref.labels if list(proteins) == ref.proteins else ref.labels[order]
    supports = np.asarray(supports)
    if supports.dtype.kind not in 'iu' or not np.array_equal(supports, y.sum(axis=0, dtype=np.int64)):
        raise ValueError(f'{task}: COSMOS test-positive counts differ from the frozen reference')
    return y
