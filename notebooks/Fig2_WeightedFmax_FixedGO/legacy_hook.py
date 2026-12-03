"""Optional hook for the four archived v096 evaluation notebooks."""
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import uuid

import numpy as np

from .eval_common import (CURVE_KEYS, IA_KEYS, STAT_KEYS, evaluate, ia_axis_rows, read_ia,
                          read_weights, write_json, write_tsv)


def write_weighted_report(args, task, method, labels, scores, go_ids, counts, provenance):
    if provenance.get('label_field') != 'prop_annotations' or provenance.get('cohort') != 'ind_test':
        raise ValueError('Expected v096 ind_test / prop_annotations for legacy wFmax')
    ia, ia_sha = read_ia(args.wfmax_ia)
    weights, known = read_weights(go_ids, ia, 'report')
    stats, curve = evaluate(task,method,labels,scores,go_ids,counts,weights,known,'si100')
    parent = Path(args.wfmax_dir)/task/method
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / (datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8])
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp)/'report'
        stage.mkdir()
        write_tsv(stage/'wfmax.tsv',STAT_KEYS,stats)
        write_tsv(stage/'threshold_curves.tsv',CURVE_KEYS,curve)
        write_tsv(stage/'ia_axis.tsv',IA_KEYS,ia_axis_rows(go_ids,weights,known,counts,labels.sum(0,dtype=np.int64)))
        write_json(stage/'run.json',dict(protocol='v096_full_fixed_IA_protein_wFmax',threshold_grid='si100',
                   threshold_comparator='>=',propagation='as_exported',task=task,method=method,
                   missing_ia='report',ia_sha256=ia_sha,ia_file=str(Path(args.wfmax_ia).resolve()),inputs=provenance))
        stage.rename(dest)
    print(f'{task} {method} weighted Fmax: {[(r["group"],r["wfmax_pct"]) for r in stats]} -> {dest}')
