#!/usr/bin/env python3
"""Export frozen Ind GO22 reference matrices from the v004 handoff and server metadata."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import pickle
import re
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np


ORIGINAL_ROOT = Path('/home/dataset-assist-0/datafile/latence-dataset')
EVIDENCE = 'evidence/v096_latence_engine_interlabelgo_metrics_results.zip'
DECODER = 'latence-project/scripts/nbs/eval_nbs_ind_test_predictions.py'
STEPS = {'mf': 8160, 'bp': 9600, 'cc': 4080}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def verified(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f'Missing frozen input: {path}')
    if digest(path) != expected:
        raise ValueError(f'Frozen input SHA-256 mismatch: {path}')
    return path


def read_tsv(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8')), delimiter='\t'))


def archived_reports(evidence, task):
    reports = {}
    for method in ('latence', 'engine', 'interlabelgo_preprop'):
        name = f'v096_{method}_{task}_eval_step{STEPS[task]}_summary.json'
        report = json.loads(evidence.read(name))
        if (report['complete'] is not True or report['task'] != task or report['cohort'] != 'ind_test'
                or report['label_field'] != 'prop_annotations'):
            raise ValueError(f'Unexpected archived reference: {name}')
        reports[name] = report
    latence = next(iter(reports.values()))
    fields = ('metadata_sha256', 'task_vocabulary_sha256', 'go_registry_sha256',
              'num_proteins', 'num_GO_columns', 'test_positive_pairs')
    for name, report in reports.items():
        if any(report[k] != latence[k] for k in fields):
            raise ValueError(f'{name} does not match the LATENCE reference')
    return latence, list(reports)


def normalize_go(value):
    match = re.fullmatch(r'GO[:_](\d{7})', value.strip(), re.I)
    if not match:
        raise ValueError(f'Invalid GO ID: {value!r}')
    return 'GO:' + match[1]


def export_task(task, output_root, evidence, reference, reports, paths, metadata, decoder, decoder_hash):
    proteins = [p.strip() for p in paths['protein_id_axis'].read_text().splitlines() if p.strip()]
    registry = read_tsv(paths['go_registry'].read_bytes())
    go_ids = [normalize_go(row.get('input_go_id') or row['go_id']) for row in registry]
    vocab = [normalize_go(x) for x in paths['vocabulary'].read_text().split()]
    if (len(go_ids) != reference['num_GO_columns'] or len(set(go_ids)) != len(go_ids)
            or go_ids != vocab or any(int(r['go_idx']) != i for i, r in enumerate(registry))):
        raise ValueError(f'{task}: ordered vocabulary differs from the frozen registry')
    block = decoder._task_dict(metadata, 'ind_test', task)
    original_ids = [str(x) for x in block['proteins']]
    if (len(proteins) != reference['num_proteins'] or len(original_ids) != len(proteins)
            or len(set(proteins)) != len(proteins) or set(proteins) != set(original_ids)):
        raise ValueError(f'{task}: metadata proteins and frozen export axis differ')
    indices = {protein: i for i, protein in enumerate(original_ids)}
    labels = decoder._dense_labels(block['prop_annotations'], len(go_ids), len(proteins))
    labels = labels[[indices[p] for p in proteins]]
    positives = labels.sum(axis=0, dtype=np.int64)
    ap_file = f'v096_latence_{task}_eval_step{STEPS[task]}_per_go_ap.tsv'
    data = evidence.read(ap_file)
    if hashlib.sha256(data).hexdigest() != reference['paired_go_ap']['sha256']:
        raise ValueError(f'{task}: archived per-GO table hash mismatch')
    rows = read_tsv(data)
    if (len(rows) != len(go_ids) or int(positives.sum()) != reference['test_positive_pairs']
            or any(int(r['go_idx']) != i or r['go_id'] != go_ids[i]
                   or int(r['test_positive_count']) != positives[i] for i, r in enumerate(rows))):
        raise ValueError(f'{task}: reconstructed labels differ from the archived per-GO results')
    with tempfile.TemporaryDirectory(dir=output_root) as tmp:
        stage = Path(tmp) / task
        stage.mkdir()
        np.save(stage / 'labels.npy', labels, allow_pickle=False)
        (stage / 'protein_ids.txt').write_bytes(paths['protein_id_axis'].read_bytes())
        (stage / 'go_ids.txt').write_text('\n'.join(go_ids) + '\n', encoding='utf-8')
        inputs = {role: {'path': str(paths[role]), 'sha256': reference[hash_key]}
                  for role, hash_key in HASH_KEYS.items()}
        manifest = {'task': task, 'cohort': 'ind_test', 'label_field': 'prop_annotations',
                    'num_proteins': len(proteins), 'num_GO_columns': len(go_ids),
                    'test_positive_pairs': int(positives.sum()), 'verified_reports': reports,
                    'per_go_source': ap_file, 'per_go_source_sha256': reference['paired_go_ap']['sha256'],
                    'decoder_source': DECODER, 'decoder_sha256': decoder_hash, 'inputs': inputs,
                    'hashes': {p.name: digest(p) for p in sorted(stage.iterdir())}}
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        target = output_root / task
        if target.exists():
            saved = target / 'manifest.json'
            if (saved.is_file() and json.loads(saved.read_text()) == manifest
                    and all((target / name).is_file() and digest(target / name) == expected
                            for name, expected in manifest['hashes'].items())):
                print(f'Already verified: {target}')
                return
            raise FileExistsError(f'Existing reference differs: {target}. Choose a new --output-dir.')
        stage.rename(target)
        print(f'{target}: {labels.shape}, {int(positives.sum())} positives')


HASH_KEYS = {'labels': 'metadata_sha256', 'protein_id_axis': 'protein_ids_file_sha256',
             'go_registry': 'go_registry_sha256', 'vocabulary': 'task_vocabulary_sha256'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--handoff-zip', type=Path, required=True, help='Original trusted v004 code handoff ZIP')
    parser.add_argument('--task', choices=['all', *STEPS], default='all')
    parser.add_argument('--data-root', type=Path, default=ORIGINAL_ROOT,
                        help='Server latence-dataset root, optionally relocated')
    parser.add_argument('--output-dir', type=Path, required=True, help='Output root, with one subdirectory per task')
    args = parser.parse_args()
    tasks = list(STEPS) if args.task == 'all' else [args.task]
    with ZipFile(args.handoff_zip) as handoff, tempfile.TemporaryDirectory() as tmp:
        inventory = read_tsv(handoff.read('experiments/ind_go22_server_inputs.tsv'))
        with ZipFile(io.BytesIO(handoff.read('source/latence_nbs_v096_mysrc.zip'))) as source:
            path = Path(tmp) / 'label_decoder.py'
            path.write_bytes(source.read(DECODER))
        spec = importlib.util.spec_from_file_location('v096_reference_decoder', path)
        decoder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(decoder)
        decoder_hash = digest(path)
        metadata = None
        previous_metadata = None
        with ZipFile(io.BytesIO(handoff.read(EVIDENCE))) as evidence:
            for task in tasks:
                reference, reports = archived_reports(evidence, task)
                paths = {}
                for row in inventory:
                    role = row['role']
                    if row['task'] == task and row['method'] == 'LATENCE' and role in HASH_KEYS:
                        if role in paths or row['archived_sha256'] != reference[HASH_KEYS[role]]:
                            raise ValueError(f'{task}: inconsistent input inventory for {role}')
                        paths[role] = args.data_root / Path(row['server_path']).relative_to(ORIGINAL_ROOT)
                paths['vocabulary'] = paths['labels'].parent / f'go_terms_{task}.txt'
                for role, key in HASH_KEYS.items():
                    if role == 'labels' and previous_metadata == (paths[role], reference[key]):
                        continue
                    verified(paths[role], reference[key])
                identity = (paths['labels'], reference['metadata_sha256'])
                if previous_metadata != identity:
                    with paths['labels'].open('rb') as stream:
                        metadata = pickle.load(stream)
                    previous_metadata = identity
                args.output_dir.mkdir(parents=True, exist_ok=True)
                export_task(task, args.output_dir, evidence, reference, reports, paths, metadata, decoder, decoder_hash)


if __name__ == '__main__':
    main()
