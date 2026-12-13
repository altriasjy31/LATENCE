"""Frozen v096 macro metric kernel and per-GO F1 at its shared threshold."""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REPORT_PATH = HERE / 'archived' / 'evaluation_report_v096.py'
REPORT_SHA = 'b81508641d102a58e039be1a978ee58641a9f5deee2afed90f6f8d82ad2a23b8'
if hashlib.sha256(REPORT_PATH.read_bytes()).hexdigest() != REPORT_SHA:
    raise ValueError(f'Native v096 metric module checksum mismatch: {REPORT_PATH}')
spec = importlib.util.spec_from_file_location('fig2_macro_archived_report_v096', REPORT_PATH)
native_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native_report)
GRID = np.arange(1001, dtype=np.float64) / 1000


def f1_at_threshold(labels, scores, mask, positives, threshold, block_columns=128):
    """Reconstruct each eligible GO's F1 at a shared threshold under strict float64 >."""
    per_go = np.full(len(positives), np.nan)
    if threshold is None:
        return per_go
    indices = np.flatnonzero(mask & (positives > 0))
    for start in range(0, len(indices), block_columns):
        cols = indices[start:start + block_columns]
        called = np.asarray(scores[:, cols], dtype=np.float64) > threshold
        tp = (called & labels[:, cols]).sum(axis=0, dtype=np.int64)
        per_go[cols] = 200. * tp / (positives[cols] + called.sum(axis=0, dtype=np.int64))
    return per_go


