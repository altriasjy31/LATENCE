#!/usr/bin/env python3
"""Evaluate newer CC LATENCE probabilities on the frozen v096 independent test."""
from argparse import ArgumentParser
import csv
import gzip
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'_frozen_v096'))
from core.macro import GRID, native_report
from core.weighted import native_inputs as native
from strata import make_strata


def read_headline():
    path = HERE/'data/Fig2_AP_headline.tsv'
    with path.open(encoding='utf-8', newline='') as stream:
        return next(r for r in csv.DictReader(stream,delimiter='\t')
                    if (r['task'],r['method'])==('cc','LATENCE'))


def write_tsv(stream, rows):
    w = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
    w.writeheader()
    w.writerows(rows)


def score_update(ref, scores):
    if (scores.shape != ref.labels.shape or scores.dtype.kind != 'f'
            or not np.isfinite(scores).all() or (scores<0).any() or (scores>1).any()):
        raise ValueError('Expected aligned unthresholded CC probabilities in [0,1]')
    groups, strata = make_strata(ref.train_counts)
    n_pos = ref.labels.sum(axis=0)
    all_go = n_pos > 0
    rare = all_go & groups['rare']
    expected = read_headline()
    counts = dict(n_all=int(all_go.sum()), n_rare=int(rare.sum()), rare_train_count_max=int(strata['q1']))
    if any(v!=int(expected[k]) for k,v in counts.items()):
        raise ValueError('Updated CC does not match the fixed headline GO denominator')
    ap = native_report.per_go_average_precision(ref.labels,scores)
    fmax, threshold = native_report._macro_fmax_by_subset(ref.labels,scores,{'all':groups['all']},GRID)['all']
    return ap, rare, n_pos, counts, fmax, threshold


def run(args):
    p = lambda x: x.expanduser().resolve(strict=True)
    probability, proteins, terms = map(p, (args.predictions,args.protein_ids,args.go_ids))
    prediction_sha = native.engine.sha256(probability)
    manifest_path = p(args.prediction_manifest) if args.prediction_manifest else None
    manifest = json.loads(manifest_path.read_text()) if manifest_path else {}
    if manifest_path:
        if manifest.get('complete') is not True or str(manifest.get('task','')).lower()!='cc':
            raise ValueError('Expected a complete CC prediction export manifest')
        if manifest.get('output_probability_sha256') != prediction_sha:
            raise ValueError('Prediction matrix and manifest hashes differ')
        expected_proteins = manifest.get('inference_esm_identity',{}).get('protein_ids_sha256')
        if expected_proteins is not None and native.engine.sha256(proteins) != expected_proteins:
            raise ValueError('Protein ID axis differs from the native export manifest')
        if args.step is not None and args.step != manifest.get('step'):
            raise ValueError('Declared step differs from the native export manifest')
    step = manifest.get('step',args.step)
    if type(step) is not int or step<1:
        raise ValueError('Specify --step or give a CC prediction manifest containing step')
    args.project_root = args.project_root.resolve()
    args.data_root = args.data_root.resolve()
    args.aligned_npy = [f'CC-update:cc={probability}']
    args.aligned_proteins = [f'CC-update:cc={proteins}']
    args.aligned_go = [f'CC-update:cc={terms}']
    ref = native.load_reference(args,'cc')
    scores, source = native.extra_method(args,'cc','CC-update',ref)
    ap, rare, n_pos, counts, fmax, threshold = score_update(ref,scores)
    tag = f'LATENCE_v096_CC_step{step}'
    key = dict(protocol='full_fixed',task='cc',method='LATENCE')
    row = dict(**key,macro_ap_pct=float(ap[n_pos>0].mean()),macro_fmax_pct=fmax,
               rare_macro_ap_pct=float(ap[rare].mean()),**counts,
               macro_ap_source=tag,macro_fmax_source=tag,rare_macro_ap_source=tag)
    go_rows = [dict(**key,go_idx=int(i),go_id=ref.go_ids[i],train_core_count=int(ref.train_counts[i]),
                    test_positive_count=int(n_pos[i]),ap_pct=float(ap[i]),source=tag)
               for i in np.flatnonzero(rare)]
    info = dict(schema='v096_fig2_cc_update_v1', protocol='full_fixed',cohort='ind_test',
                label_field='prop_annotations',checkpoint_step=step,
                checkpoint_sha256=manifest.get('checkpoint_sha256'),native_manifest_sha256=(
                    native.engine.sha256(manifest_path) if manifest_path else None),
                prediction_sha256=prediction_sha,native_score_sources=source['sources'],
                reference=ref.provenance,all_f1_peak_threshold=threshold,
                all_f1_grid='0:0.001:1; score > t; first maximum',**counts)
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f'Choose a new update directory: {out}')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'cc_update'
        stage.mkdir()
        with (stage/'Fig2_AP_headline.tsv').open('w',encoding='utf-8',newline='') as stream:
            write_tsv(stream,[row])
        with gzip.open(stage/'rare_per_go_ap.tsv.gz','wt',encoding='utf-8',newline='') as stream:
            write_tsv(stream,go_rows)
        (stage/'sources.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        stage.rename(out)
    print(f'{tag}: Macro-AP {row["macro_ap_pct"]:.6f}, Macro-Fmax {fmax:.6f}, Rare Macro-AP {row["rare_macro_ap_pct"]:.6f}')
    print(f'Report: {out}')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--predictions',type=Path,required=True,help='Full-precision protein-by-GO .npy')
    parser.add_argument('--protein-ids',type=Path,required=True,help='One protein ID per line, matrix row order')
    parser.add_argument('--go-ids',type=Path,required=True,help='One GO ID per line, matrix column order')
    parser.add_argument('--prediction-manifest',type=Path,help='Native nbs_full_task_prediction_manifest.json')
    parser.add_argument('--step',type=int,help='Required if no native manifest is supplied')
    parser.add_argument('--out',type=Path,required=True,help='New CC update directory')
    parser.add_argument('--project-root',type=Path,default=Path.cwd())
    parser.add_argument('--data-root',type=Path,default=native.NATIVE_DATA)
    parser.add_argument('--metadata-file',type=Path)
    parser.add_argument('--reference-dir',type=Path)
    parser.add_argument('--protein-axis',action='append',default=[],metavar='TASK=PATH',
                        help='Optional frozen reference protein axis override')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
