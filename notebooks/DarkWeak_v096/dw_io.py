"""Frozen historical input and prediction contracts for Dark–Weak."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import pickle
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np


NS = {'mf': 'molecular_function', 'bp': 'biological_process', 'cc': 'cellular_component'}
ROOT = {'mf': 'GO:0003674', 'bp': 'GO:0008150', 'cc': 'GO:0005575'}
ASPECT = {'mf': 'MFO', 'bp': 'BPO', 'cc': 'CCO'}
STEP = {'mf': 8160, 'bp': 9600, 'cc': 7200}
METHODS = ('LATENCE', 'InterLabelGO', 'MZSGO', 'ENGINE', 'COSMOS')
PANELS = {
    'future_exp': ('dark_weak_test_exp_direct', 'future_experimental_crosssource_novel_direct'),
    'future_ipr': ('dark_weak_test_ipr2go_direct', 'future_ipr2go_novel_direct'),
    'future_union': ('dark_weak_test_direct', 'future_union_novel_direct'),
}
HERE = Path(__file__).resolve().parent
BUNDLE = 'latence-v096-dark-weak-input-v1'
PREDICTION = 'latence-v096-dark-weak-score-v1'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def jsonread(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def jsonwrite(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                          encoding='utf-8')


def trusted_pickle(path):
    with Path(path).open('rb') as stream:
        return pickle.load(stream)


def check_sha(path, expected):
    if not isinstance(expected, str) or not re.fullmatch(r'[0-9a-f]{64}', expected):
        raise ValueError(f'Missing or malformed SHA-256 for {path}')
    if sha(path) != expected:
        raise ValueError(f'SHA-256 mismatch: {path}')
    return path


def file_record(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def point_to(record, base):
    return check_sha(base / record['path'], record['sha256'])


@contextmanager
def publish_dir(destination):
    """Write a new directory atomically. Concurrent completions cannot replace each other."""
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=destination.name + '.partial-', dir=destination.parent))
    try:
        yield stage
        os.rename(stage, destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def open_tsv(path, mode='rt'):
    opener = gzip.open if str(path).endswith('.gz') else open
    return opener(path, mode, encoding='utf-8-sig' if mode == 'rt' else 'utf-8', newline='')


def read_tsv(path):
    with open_tsv(path) as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def table_writer(stream, fields):
    writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t', lineterminator='\n')
    writer.writeheader()
    return writer


def ids_valid(values, source, allow_empty=False):
    if (not values and not allow_empty) or len(values) != len(set(values)):
        raise ValueError(f'Empty or duplicated ID axis: {source}')
    for value in values:
        if (not value or any(c.isspace() or c in '/\\\0' for c in value) or value in {'.', '..'}):
            raise ValueError(f'Invalid identifier {value!r} in {source}')
    return values


def norm_go(raw):
    match = re.fullmatch(r'GO[:_](\d{7})', str(raw).strip(), re.I)
    if not match:
        raise ValueError(f'Invalid GO ID: {raw!r}')
    return 'GO:' + match[1]


def id_list(path, go=False, allow_empty=False):
    if Path(path).suffix == '.npy':
        a = np.load(path, allow_pickle=False)
        if a.ndim != 1 or a.dtype.kind not in 'US':
            raise ValueError(f'Expected a 1D text ID array: {path}')
        values = [x.decode() if isinstance(x, bytes) else str(x) for x in a]
    else:
        values = Path(path).read_text(encoding='utf-8').splitlines()
    if go:
        values = [norm_go(g) for g in values]
    return ids_valid(values, path, allow_empty)


def write_ids(path, ids):
    path.write_text(''.join(f'{item}\n' for item in ids), encoding='utf-8')


def sequence_hash(seq):
    return hashlib.sha256(seq.encode('ascii')).hexdigest()


def read_sequences(path):
    """Load exact T0 Entry names from FASTA or original trusted pandas pickle."""
    if path.suffix in {'.pkl', '.pickle'}:
        data = trusted_pickle(path)
        keys = ids_valid(list(map(str, data['proteins'])), path)
        seqs = [str(x).strip().upper() for x in data['sequences']]
        if len(keys) != len(seqs):
            raise ValueError(f'Sequence/ID lengths differ: {path}')
        return dict(zip(keys, seqs))
    opener = gzip.open if path.suffix == '.gz' else open
    sequences, name, chunks = {}, None, []
    with opener(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            line = line.strip()
            if line.startswith('>'):
                if name is not None:
                    sequences[name] = ''.join(chunks).upper()
                parts = line[1:].split()
                if not parts or parts[0] in sequences:
                    raise ValueError(f'Empty or duplicate FASTA ID: {line!r}')
                name, chunks = parts[0], []
            elif line:
                if name is None:
                    raise ValueError(f'Sequence precedes FASTA header: {path}')
                chunks.append(line)
    if name is not None:
        sequences[name] = ''.join(chunks).upper()
    ids_valid(list(sequences), path)
    return sequences


class Settings:
    def __init__(self, path):
        self.data = jsonread(path)
        self.project = (path.absolute().parent / self.data['project']).resolve()
        self.run = self.path(self.data['run_dir'])
        self.frozen = self.path(self.data['unified'])
        self.obo = self.path(self.data['go_obo'])
        self.scope = self.data.get('scope', 'historical_all')
        if self.scope not in ('historical_all', 'followup_ids'):
            raise ValueError('scope must be historical_all or followup_ids')

    def path(self, path):
        return (self.project / path).resolve()

    def asset(self, record, key):
        value = record.get(key)
        if not value:
            raise ValueError(f'Missing config field {key}')
        path = self.path(value)
        if not path.exists():
            raise FileNotFoundError(f'{key}: {path}')
        return path

    def method(self, method, task):
        group = self.data.get('methods', {}).get(method, {})
        return dict(group.get('common', {}), **group.get(task, {}))

    def input_dir(self, task):
        return self.run / 'inputs' / task

    def pred_dir(self, task, method):
        return self.run / 'predictions' / task / method

    def effective(self, method, task):
        return dict(self.method(method, task), _package_config_task=task)


def frozen_vocabulary(config, task):
    folder = config.frozen / 'labels' / task
    vocab_path = folder / 'go_ids.txt'
    mapping_path = folder / 'vocabulary_mapping.tsv'
    go = id_list(vocab_path, go=True)
    rows = read_tsv(mapping_path)
    columns = {int(r['model_column']): (norm_go(r['model_go_id']), norm_go(r['canonical_go_id_2022']))
               for r in rows}
    if (len(rows) != len(go) or sorted(columns) != list(range(len(go)))
            or [columns[i][0] for i in range(len(go))] != go):
        raise ValueError(f'{task}: archived GO mapping disagrees with model-column order')
    return go, [columns[i][1] for i in range(len(go))], vocab_path, mapping_path


def prepare(config, tasks):
    historical_path = config.asset(config.data, 'historical_sequences')
    cohort = config.frozen / 'tables' / 'full_dark_weak_cohort.tsv'
    frozen_ids = config.frozen / 'protein_ids.txt'
    source = config.frozen / 'unified_manifest.json'
    unified = jsonread(source)
    obo_sha = sha(config.obo)
    expected_obo = [v for k, v in unified['file_hashes'].items()
                    if Path(k).name == Path(unified['ontology_2022']).name]
    if obo_sha not in expected_obo:
        raise ValueError('GO OBO differs from the frozen 2022 ontology in unified_manifest.json')
    cohort_ids = id_list(frozen_ids)
    rows = read_tsv(cohort)
    if [r['protein_22'] for r in rows] != cohort_ids:
        raise ValueError('2022 cohort table differs from the original protein row order')
    hashes = {r['protein_22']: r['sequence_sha256'] for r in rows}
    sequences = read_sequences(historical_path)
    sources = {key: file_record(path) for key, path in
               [('unified', source), ('historical_sequences', historical_path), ('full_cohort', cohort),
                ('historical_protein_ids', frozen_ids), ('obo', config.obo)]}
    for task in tasks:
        selected, panels = set(cohort_ids), {}
        if config.scope == 'followup_ids':
            id_dir = config.path(config.data['eval_split_ids'])
            selected = set()
            for panel, (split, _) in PANELS.items():
                path = id_dir / split / f'{task}_protein_ids.txt'
                selected.update(id_list(path, allow_empty=True))
                panels[panel] = file_record(path)
            absent = selected - set(cohort_ids)
            if absent:
                raise ValueError(f'{task}: follow-up ID outside historical cohort: {sorted(absent)[:5]}')
        proteins = ids_valid([p for p in cohort_ids if p in selected], f'{task}/{config.scope}')
        bad = [p for p in proteins if not re.fullmatch('[A-Z]+', sequences.get(p, ''))
               or sequence_hash(sequences[p]) != hashes[p]]
        if bad:
            raise ValueError(f'{task}: {len(bad)} missing or non-T0 sequences: {bad[:8]}')
        raw_go, canonical, vocab_path, mapping_path = frozen_vocabulary(config, task)
        canonical_order = list(dict.fromkeys(g for g in canonical if g != ROOT[task]))
        destination = config.input_dir(task)
        if destination.exists():
            previous = load_input(config, task)
            if (previous['sources'] != sources or previous['followup_selection_ids'] != panels
                    or previous['protein_count'] != len(proteins)
                    or previous['vocabulary'] != file_record(vocab_path)
                    or previous['vocabulary_mapping'] != file_record(mapping_path)):
                raise FileExistsError(f'Existing input has a different freeze: {destination}')
            print(f'{task}: reusing {destination}')
            continue
        with publish_dir(destination) as out:
            write_ids(out / 'protein_ids.txt', proteins)
            write_ids(out / 'go_ids.txt', canonical_order)
            write_ids(out / 'model_go_ids.txt', raw_go)
            with (out / 'sequences.fasta').open('w', encoding='utf-8') as stream:
                for p in proteins:
                    stream.write(f'>{p}\n{sequences[p]}\n')
            with (out / 'sequence_sha256.tsv').open('w', encoding='utf-8') as stream:
                writer = table_writer(stream, ('protein_id', 'sequence_sha256'))
                writer.writerows({'protein_id': p, 'sequence_sha256': hashes[p]} for p in proteins)
            files = {path.name: sha(path) for path in out.iterdir()}
            jsonwrite(out / 'input_manifest.json', {
                'schema': BUNDLE, 'complete': True, 'task': task, 'scope': config.scope,
                'protein_count': len(proteins), 'go_count': len(canonical_order),
                'go_axis': 'frozen_T0_canonical_nonroot', 'truth_consumed': False,
                'sources': sources, 'followup_selection_ids': panels, 'files': files,
                'vocabulary': file_record(vocab_path), 'vocabulary_mapping': file_record(mapping_path),
            })
        print(f'{task}: {len(proteins):,} proteins x {len(canonical_order):,} GO -> {destination}')


def load_input(config, task):
    folder = config.input_dir(task)
    info = jsonread(folder / 'input_manifest.json')
    if (info.get('schema'), info.get('complete'), info.get('task'), info.get('scope')) != (
            BUNDLE, True, task, config.scope):
        raise ValueError(f'Unexpected input bundle: {folder}')
    for name in ('protein_ids.txt', 'sequences.fasta', 'go_ids.txt', 'model_go_ids.txt',
                 'sequence_sha256.tsv'):
        check_sha(folder / name, info['files'][name])
    check_sha(config.obo, info['sources']['obo']['sha256'])
    check_sha(config.frozen / 'unified_manifest.json', info['sources']['unified']['sha256'])
    check_sha(config.frozen / 'labels' / task / 'go_ids.txt', info['vocabulary']['sha256'])
    check_sha(config.frozen / 'labels' / task / 'vocabulary_mapping.tsv',
              info['vocabulary_mapping']['sha256'])
    return info


def qualify_ids(fasta, folder, requested=None):
    """Bind the documented source query sequences to the historical bundle."""
    expected = {r['protein_id']: r['sequence_sha256'] for r in read_tsv(folder / 'sequence_sha256.tsv')}
    actual = read_sequences(fasta)
    ids = list(actual) if requested is None else list(requested)
    failures = [p for p in ids if p not in actual or p not in expected
                or sequence_hash(actual[p]) != expected[p]]
    if failures:
        raise ValueError(f'{fasta}: {len(failures)} IDs not bound to exact historical sequences: {failures[:6]}')
    return ids


def score_info(config, task, method, base):
    folder = config.input_dir(task)
    info = jsonread(base / 'score_manifest.json')
    record = config.effective(method, task)
    if ((info.get('schema'), info.get('complete'), info.get('task'), info.get('method'))
            != (PREDICTION, True, task, method)
            or info.get('input_manifest_sha256') != sha(folder / 'input_manifest.json')
            or info.get('configuration') != record):
        raise ValueError(f'Prediction does not match the current config/input: {base}')
    return info


def validate_score_matrix(matrix, space, nan_allowed):
    if matrix.ndim != 2 or matrix.dtype.kind not in 'fiu':
        raise ValueError('Prediction matrix must be 2D real numerical')
    for start in range(0, len(matrix), 128):
        block = matrix[start:start + 128]
        if np.isinf(block).any() or (not nan_allowed and np.isnan(block).any()):
            raise ValueError('Prediction matrix contains non-finite score(s)')
        if space == 'probability' and ((block < 0).any() or (block > 1).any()):
            raise ValueError('Probability must lie in [0,1]')
