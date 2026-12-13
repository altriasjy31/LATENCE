#!/usr/bin/env python3
"""Re-evaluate a native v096 CC LATENCE export on the original full test."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from contract import DATA, DATA_ROOT, rows
from reporting import ReportWriter, summarize
from core.weighted import native_inputs as native
from strata import make_strata


SCHEMA = 'v096_fig2_full_fixed_latence_cc_v1'


def run(args):
    task = 'cc'
    source = native.SOURCES[task]
    directory = args.prediction_dir.expanduser().resolve()
    manifest_path = directory / 'nbs_full_task_prediction_manifest.json'
    probability_path = directory / 'nbs_ind_test_prob.f32.npy'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (manifest.get('schema'), manifest.get('complete'), manifest.get('task')) != (
            'nbs-v096-unified-prediction-v1', True, task):
        raise ValueError(f'{manifest_path}: expected a completed native v096 CC full-task export')
    step = manifest['step']
    if type(step) is not int or step < 1:
        raise ValueError(f'{manifest_path}: missing valid checkpoint step')

    input_dir = args.input_dir or native.protein_path(args, task, source).parent
    axis_path = input_dir / 'protein_ids.txt'
    native.checked(input_dir / 'ind_test_input_manifest.json', manifest['input_manifest_sha256'])
    native.checked(axis_path, manifest['inference_esm_identity']['protein_ids_sha256'])
    native.checked(probability_path, manifest['output_probability_sha256'])
    data_hash = manifest['contract']['data']['v094_unified_dataset']['manifest_sha256']
    if data_hash != source['unified_dataset_manifest_sha256']:
        raise ValueError('The export uses a different CC training/GO registry contract')

    ref = native.load_reference(args, task)
    if manifest['num_task_go'] != len(ref.go_ids):
        raise ValueError('Prediction manifest and frozen CC GO column counts differ')
    model_ids = native.read_ids(axis_path)
    order = native.ordered_indices(ref.proteins, model_ids, 'CC prediction protein')
    probabilities = np.load(probability_path, mmap_mode='r', allow_pickle=False)
    native.metrics._validate(ref.labels, probabilities)
    if model_ids != ref.proteins:
        probabilities = probabilities[order]
    masks, strata = make_strata(ref.train_counts)
    positives = ref.labels.any(axis=0)
    expected = next(row for row in rows(DATA / 'Fig2_AP_headline.tsv')
                    if (row['task'], row['method']) == (task, 'LATENCE'))
    if (int(positives.sum()), int((positives & masks['rare']).sum()), int(strata['q1'])) != tuple(
            int(expected[key]) for key in ('n_all', 'n_rare', 'rare_train_count_max')):
        raise ValueError('Full/Rare GO eligibility differs from the original Fig. 2 CC report')

    output = args.out.resolve()
    if output.exists():
        raise FileExistsError(f'Choose a new --out directory: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        report = Path(tmp) / 'report'
        with ReportWriter(report, protocol='full_fixed') as writer:
            writer.add(*summarize(task, 'LATENCE', ref.labels, probabilities, probabilities,
                                  ref.train_counts, masks, [1.], [1], go_ids=ref.go_ids))
        meta = dict(schema=SCHEMA, protocol='full_fixed', task=task, method='LATENCE', beta=1,
                    checkpoint_step=step, checkpoint_epoch=manifest.get('epoch'),
                    checkpoint_sha256=manifest['checkpoint_sha256'],
                    probability_sha256=manifest['output_probability_sha256'],
                    prediction_manifest=str(manifest_path),
                    input_manifest_sha256=manifest['input_manifest_sha256'],
                    rare_train_count_max=int(strata['q1']), reference=ref.provenance)
        (report / 'run.json').write_text(json.dumps(meta, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        report.rename(output)
    main_stats, rare_stats = (next(row for row in rows(output / 'Fig2_primary.tsv') if row['group'] == g)
                              for g in ('all', 'rare'))
    print(f'CC LATENCE step {step}: Macro-AP {float(main_stats["macro_ap_pct"]):.4f}%, '
          f'Macro-Fmax {float(main_stats["macro_fmax_pct"]):.4f}% at t={main_stats["threshold"]}, '
          f'Rare Macro-AP {float(rare_stats["macro_ap_pct"]):.4f}%')
    print(f'Report: {output}')


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prediction-dir', type=Path, required=True,
                        help='eval_step*/full, containing the native NPY and manifest')
    parser.add_argument('--input-dir', type=Path, help='Input directory used to generate that prediction')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--project-root', type=Path, default=Path.cwd())
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--reference-dir', type=Path)
    parser.add_argument('--metadata-file', type=Path)
    parser.add_argument('--protein-axis', action='append', metavar='TASK=PATH', default=[])
    try:
        run(parser.parse_args(argv))
    except (OSError, KeyError, ValueError) as error:
        parser.exit(2, f'CC LATENCE: {error}\n')


if __name__ == '__main__':
    main()
