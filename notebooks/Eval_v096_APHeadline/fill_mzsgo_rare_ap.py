#!/usr/bin/env python3
"""Fill the two missing MZSGO Rare AP cells from the frozen v096 predictions."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import tempfile

import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / '_frozen_v096'))
from core.macro import native_report
from core.weighted import native_inputs
from strata import make_strata


def write_tsv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def quantify(args, task, expected, row):
    ref = native_inputs.load_reference(args, task)
    for field, checksum in expected['reference'].items():
        if ref.provenance.get(field) != checksum:
            raise ValueError(f'{task}: {field} differs from the frozen Rare operating-point run')
    masks, strata = make_strata(ref.train_counts)
    eligible = masks['rare'] & ref.labels.any(axis=0)
    if strata['q1'] != expected['q1'] or eligible.sum() != int(row['n_rare']):
        raise ValueError(f'{task}: Rare Q25 or eligible GO count changed')
    scores, provenance = native_inputs.load_method(args, task, 'MZSGO', ref)
    if provenance['prediction_sha256'] != expected['predictions']['MZSGO']:
        raise ValueError(f'{task}: MZSGO predictions differ from the frozen Rare operating-point run')
    idx = np.flatnonzero(eligible)
    gold = ref.labels[:, idx]
    ap = native_report.per_go_average_precision(gold, scores[:, idx])
    if not np.isfinite(ap).all() or np.any((ap < 0) | (ap > 100 + 1e-10)):
        raise ValueError(f'{task}: invalid AP on eligible GO')
    details = [
        dict(task=task, method='MZSGO', go_id=ref.go_ids[j], go_idx=int(j),
             train_core_count=int(ref.train_counts[j]), test_positive_count=int(n_pos), ap_pct=float(value))
        for j, n_pos, value in zip(idx, gold.sum(axis=0), ap)
    ]
    row['rare_macro_ap_pct'] = float(ap.mean())
    row['rare_macro_ap_source'] = 'mzsgo_rare_per_go_ap.tsv'
    return details, provenance


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('outputs/latence_nbs_eval/fig2_ap_headline'),
                        help='New directory for the completed table and GO-level AP')
    native_inputs.add_arguments(parser)
    args = parser.parse_args()
    args.project_root = args.project_root.resolve()
    args.data_root = args.data_root.resolve()
    out = args.out.resolve()
    if out.exists():
        parser.error(f'Choose a new output directory: {out}')
    with (HERE/'Fig2_AP_headline.tsv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream, delimiter='\t'))
    meta = json.loads((HERE/'sources.json').read_text(encoding='utf-8'))
    mz_root = args.mzsgo_export_dir
    missing = [row for row in rows if row['rare_macro_ap_pct']=='NA']
    if {(r['task'],r['method']) for r in missing}!={('mf','MZSGO'),('cc','MZSGO')} or len(missing)!=2:
        raise ValueError('Expected exactly two open cells in the bundled table')
    details = []
    provenance = {}
    for row in missing:
        task = row['task']
        if mz_root is None:
            rel = Path('outputs/latence_nbs_eval/mzsgo_v096_exports')
            roots = (args.project_root/rel, args.data_root/rel)
            args.mzsgo_export_dir = next((p for p in roots if (p/task/'manifest.json').is_file()), roots[0])
        terms, provenance[task] = quantify(args, task, meta['expected_server_inputs'][task], row)
        details.extend(terms)
        print(task, 'MZSGO Rare Macro-AP (%)', row['rare_macro_ap_pct'], 'eligible GO', len(terms), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'report'
        stage.mkdir()
        write_tsv(stage/'Fig2_AP_headline.tsv', rows)
        write_tsv(stage/'mzsgo_rare_per_go_ap.tsv', details)
        meta['recomputed_predictions'] = provenance
        (stage/'sources.json').write_text(json.dumps(meta, indent=2)+'\n', encoding='utf-8')
        stage.rename(out)
    print(f'Report: {out}')


if __name__ == '__main__':
    main()
