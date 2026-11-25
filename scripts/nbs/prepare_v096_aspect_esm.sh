#!/usr/bin/env bash
# Prepare MF/CC node features only. No training process is started.
set -euo pipefail
script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=$(CDPATH= cd -- "$script_dir/../.." && pwd)
exec "${PYTHON:-python}" - "$project_root" "$@" <<'PY'
from __future__ import annotations
import argparse
from collections.abc import Mapping
import fcntl
import hashlib
import importlib.util
import json
import os
import pickle
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(sys.argv[1]).resolve()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda: stream.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def resolve(path, base=ROOT):
    path = Path(path)
    return (path if path.is_absolute() else base / path).resolve()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def run(command, env):
    print('+ ' + shlex.join([str(x) for x in command]), flush=True)
    subprocess.run([str(x) for x in command], cwd=ROOT, env=env, check=True)


def resolve_registry(config):
    data = config['data']
    if data.get('unified_dataset_manifest'):
        manifest_path = resolve(data['unified_dataset_manifest'])
        manifest = read_json(manifest_path)
        if manifest.get('task') not in (None, args.task):
            raise ValueError('Unified dataset manifest belongs to another task')
        record = manifest.get('sources', {}).get('protein_registry')
        if not record or not record.get('path') or not record.get('sha256'):
            raise ValueError('Unified dataset requires a hash-bound protein_registry source')
        path = resolve(record['path'], manifest_path.parent)
        if sha(path) != record['sha256']:
            raise ValueError('Unified dataset registry hash mismatch')
        return path
    data_root = resolve(data['root'])
    path = data_root / 'features/protein_registry.csv'
    if not path.is_file():
        raise FileNotFoundError(path)
    weak_spec = data.get('weak_graph_predictions_manifest')
    if weak_spec:
        weak = read_json(resolve(weak_spec, data_root))
        if weak.get('task') not in (None, args.task):
            raise ValueError('Weak feature manifest belongs to another task')
        expected = weak.get('protein_registry', {}).get('sha256')
        if expected and sha(path) != expected:
            raise ValueError('Registry differs from weak graph feature manifest')
    return path


def source_settings(folder):
    path = folder / 'settings.py'
    if not path.is_file():
        return {}
    spec = importlib.util.spec_from_file_location('_v096_esm_local_settings', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.settings_dict)


def valid_existing_export(path, ids_path, checkpoints, source_dir, dtype, aspect):
    """Reuse only the same frozen representation and exact requested row order."""
    import numpy as np
    manifest = read_json(path / 'manifest.json')
    expected_identity = {
        'checkpoints_sha256': [sha(p) for p in checkpoints],
        'repr_layers': [34, 35, 36],
        'ensemble': 'concat' if len(checkpoints) > 1 else 'single',
        'feature_layer': 'output_layer.0.input',
        'model_source_sha256': sha(source_dir / 'model.py'),
    }
    if manifest.get('schema') != 'latence-esm-penultimate-v096-v1' or manifest.get('complete') is not True:
        raise ValueError('Existing ESM cache is incomplete or has an unsupported schema')
    identity = manifest.get('representation_identity', {})
    if any(identity.get(k) != v for k, v in expected_identity.items()):
        raise ValueError('Existing ESM cache uses different checkpoints/layers/source; choose --output-dir anew')
    if manifest.get('dtype') != dtype:
        raise ValueError('Existing ESM cache dtype differs; choose --output-dir anew')
    aliases = {'MF': 'MFO', 'CC': 'CCO'}
    segments = manifest.get('segments', [])
    if len(segments) != len(checkpoints) or any(aliases.get(str(s.get('aspect')).upper(), str(s.get('aspect')).upper()) != aspect for s in segments):
        raise ValueError('Existing hidden-feature cache is not the requested aspect')
    for record in manifest.get('files', {}).values():
        artifact = resolve(record['path'], path)
        if artifact.parent != path.resolve() or sha(artifact) != record['sha256']:
            raise ValueError('Existing ESM cache file hash/path mismatch')
    if set(manifest.get('files', {})) != {'features', 'protein_ids'}:
        raise ValueError('Existing ESM cache lacks required file records')
    ids = np.load(path / 'protein_ids.npy', allow_pickle=False)
    expected_ids = ids_path.read_text(encoding='utf-8').splitlines()
    if ids.ndim != 1 or ids.tolist() != expected_ids:
        raise ValueError('Existing ESM cache row IDs differ; use a new --output-dir')
    features = np.load(path / 'features.npy', mmap_mode='r', allow_pickle=False)
    if list(features.shape) != manifest.get('shape') or features.shape[0] != len(ids) or features.dtype != np.dtype(dtype):
        raise ValueError('Existing ESM cache shape mismatch')
    return manifest


parser = argparse.ArgumentParser(prog='prepare_v096_aspect_esm.sh', description='Prepare MF/CC ESM2ResNet pre-Linear features from task source config; never starts training.')
parser.add_argument('--task', '--aspect', dest='task', choices=['mf', 'cc'], required=True)
parser.add_argument('--source-config', '--config', dest='source_config', type=Path,
                    help='Default: outputs/latence_nbs_experiments/v096/<task>_source/resolved_config.json')
parser.add_argument('--input-dir', action='append', type=Path,
                    help='Repeat inference feature dirs. Default: outputs/latence_nbs_eval/<task>_shared_full_task_top512_v096')
parser.add_argument('--evaluation-metadata', type=Path, help='Shared project pickle; use target ind_test IDs if inference inputs are pending and sequences if raw embeddings are missing')
parser.add_argument('--no-inference', action='store_true', help='Explicitly prepare registry nodes only; do not include external evaluation IDs')
parser.add_argument('--esm-source-dir', type=Path, help='Default: BP export source_model_path parent if usable, otherwise ./esm_models')
selection = parser.add_mutually_exclusive_group()
selection.add_argument('--checkpoint', type=Path, action='append', help='Explicit aspect head; repeat for concat in this exact order')
selection.add_argument('--head-dir', type=Path, help='MFO or CCO directory. Default: BP checkpoint sibling, then local esm_models settings.py')
parser.add_argument('--features-dir', type=Path, action='append', help='Existing raw ESM caches; repeat. Default: raw dirs recorded in BP manifest')
parser.add_argument('--bp-manifest', type=Path, default=Path('outputs/latence_esm_v096/bp_penultimate/manifest.json'),
                    help='Optional hints for raw caches/source/checkpoint parent; BP hidden vectors are NEVER reused')
parser.add_argument('--fasta', action='append', type=Path, default=[], help='Sequence source(s) to fill missing raw ESM embeddings')
parser.add_argument('--esm-model-path', type=Path, help='ESM2-3B weights for missing raw features; default local settings esm3b_path')
parser.add_argument('--raw-output-dir', type=Path, default=Path('outputs/latence_esm_v096/shared_raw'))
parser.add_argument('--output-dir', type=Path, help='Default: outputs/latence_esm_v096/<task>_penultimate')
parser.add_argument('--gpu', default='0', help='One physical CUDA ordinal or GPU UUID; child processes always use logical cuda:0')
parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
parser.add_argument('--batch-size', type=int, default=512, help='Classifier proteins per batch')
parser.add_argument('--esm-token-batch', type=int, default=4096, help='Original PLM extractor token batch for missing sequences')
parser.add_argument('--dtype', choices=['float16', 'float32'], help='Default: BP hidden-feature export dtype')
parser.add_argument('--trust-checkpoint', action='store_true')
parser.add_argument('--provenance-json', type=Path)
args = parser.parse_args(sys.argv[2:])

if args.input_dir and args.no_inference:
    parser.error('--input-dir and --no-inference cannot be combined')
if args.batch_size <= 0 or args.esm_token_batch <= 0:
    parser.error('batch sizes must be positive')
if args.device == 'cuda' and not re.fullmatch(r'(?:[0-9]+|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/-]+)', args.gpu):
    parser.error('--gpu must identify exactly one physical GPU, not a comma-separated mask')

source_path = resolve(args.source_config or Path(f'outputs/latence_nbs_experiments/v096/{args.task}_source/resolved_config.json'))
source_config = read_json(source_path)
if source_config.get('task') != args.task:
    raise ValueError(f'--task {args.task} differs from source config task {source_config.get("task")!r}')
registry = resolve_registry(source_config)
metadata = resolve(args.evaluation_metadata) if args.evaluation_metadata else None
default_input = ROOT / f'outputs/latence_nbs_eval/{args.task}_shared_full_task_top512_v096'
inputs = [resolve(p) for p in (args.input_dir or [])]
if not inputs and not args.no_inference and not metadata:
    inputs = [default_input]
for inp in inputs:
    if not (inp / 'protein_ids.txt').is_file():
        raise FileNotFoundError(f'Inference IDs missing: {inp}/protein_ids.txt; pass --evaluation-metadata without --input-dir to derive them')
if metadata and not metadata.is_file():
    raise FileNotFoundError(metadata)

bp_path = resolve(args.bp_manifest)
bp = read_json(bp_path) if bp_path.is_file() else {}
args.dtype = args.dtype or bp.get('dtype') or 'float16'
if args.dtype not in ('float16', 'float32'):
    raise ValueError(f"Unsupported BP hidden export dtype: {args.dtype}")
bp_source = resolve(bp['source_model_path']).parent if bp.get('source_model_path') else ROOT / 'esm_models'
source_dir = resolve(args.esm_source_dir) if args.esm_source_dir else (bp_source.resolve() if (bp_source / 'model.py').is_file() else ROOT / 'esm_models')
if not (source_dir / 'model.py').is_file():
    raise FileNotFoundError(f'ESM model.py missing: {source_dir}; pass --esm-source-dir')
settings = source_settings(source_dir)
aspect = {'mf': 'MFO', 'cc': 'CCO'}[args.task]
if args.checkpoint:
    checkpoints = [resolve(p) for p in args.checkpoint]
else:
    sibling = None
    bp_parents = {resolve(x['checkpoint']).parent for x in bp.get('segments', []) if x.get('checkpoint')}
    if len(bp_parents) == 1:
        parent = next(iter(bp_parents))
        if parent.name == 'BPO' and (parent.parent / aspect).is_dir():
            sibling = parent.parent / aspect
    head_dir = resolve(args.head_dir) if args.head_dir else sibling
    if head_dir is None:
        if not settings.get('MODEL_CHECKPOINT_DIR'):
            raise ValueError('Cannot locate aspect classifier heads; pass --head-dir or --checkpoint')
        head_dir = resolve(settings['MODEL_CHECKPOINT_DIR']) / aspect
    checkpoints = sorted(head_dir.glob('*.pt'))
    # A BP run may have explicitly used a subset, or a non-lexical concat order.
    # Some task heads embed the ontology abbreviation in their basename.
    bp_names = [Path(s['checkpoint']).name for s in bp.get('segments', []) if s.get('checkpoint')]
    mapped = []
    def replace_aspect(match):
        target = aspect if len(match[0]) == 3 else args.task.upper()
        return target if match[0].isupper() else target.lower()

    for name in bp_names:
        sibling_name = re.sub(r'(?i)(?<![a-z0-9])(?:bpo|bp)(?![a-z0-9])', replace_aspect, name)
        corresponding = head_dir / sibling_name
        if corresponding.is_file():
            mapped.append(corresponding)
            continue
        # Fold/seed names can include an aspect-specific score suffix.
        seed = re.search(r'(?i)seed[_-]?(\d+)(?!\d)', name)
        if seed:
            candidates = [p for p in checkpoints if re.search(r'(?i)seed[_-]?' + seed[1] + r'(?!\d)', p.name)]
            if len(candidates) == 1:
                mapped.append(candidates[0])
    bp_head_count = len(bp.get('segments', []))
    if mapped and len(mapped) != bp_head_count:
        raise ValueError(f'{aspect} has only some matching head names; BP export used {bp_head_count}. '
                         'Select the equivalent members explicitly with repeated --checkpoint.')
    if mapped:
        checkpoints = mapped
    elif bp_names and all(re.search(r'(?i)seed[_-]?\d+', n) for n in bp_names):
        raise ValueError(f'{aspect} has no corresponding seed names; BP export used {bp_head_count}. '
                         'Select the equivalent members explicitly with repeated --checkpoint.')
if not checkpoints or any(not p.is_file() for p in checkpoints):
    raise FileNotFoundError(f'No complete {aspect} classifier checkpoint selection; pass --head-dir or --checkpoint')
if len(set(checkpoints)) != len(checkpoints):
    raise ValueError('Duplicate classifier checkpoint paths')
bp_head_count = len(bp.get('segments', []))
if not args.checkpoint and bp_head_count:
    if len(checkpoints) != bp_head_count:
        raise ValueError(f'{aspect} head directory contains {len(checkpoints)} checkpoint(s), but the BP export used {bp_head_count}. '
                         'Select the equivalent members explicitly with repeated --checkpoint.')
    head_count_policy = 'bp_segment_order' if mapped else 'directory_count_matches_bp'
    print(f'{aspect}: selected {len(checkpoints)} classifier heads ({head_count_policy}).', flush=True)
elif args.checkpoint:
    head_count_policy = 'explicit_checkpoint_selection'
    print(f'{aspect}: explicitly selected {len(checkpoints)} classifier head(s); BP ensemble size is not imposed.', flush=True)
else:
    head_count_policy = 'no_bp_reference_actual_directory_count'
    print(f'{aspect}: no BP ensemble reference; using all {len(checkpoints)} classifier head(s) in the selected directory.', flush=True)

raw = [resolve(p) for p in args.features_dir] if args.features_dir else [resolve(p) for p in bp.get('plm_cache_dirs', [])]
missing_dirs = [str(p) for p in raw if not p.is_dir()]
if missing_dirs and args.features_dir:
    raise FileNotFoundError(f'Explicit raw cache directories are unavailable: {missing_dirs}')
if missing_dirs:
    print(f'Ignoring unavailable raw-cache path hints from BP manifest: {missing_dirs}; pass current --features-dir paths if needed.', file=sys.stderr)
    raw = [p for p in raw if p.is_dir()]
raw_output = resolve(args.raw_output_dir)
raw_output.mkdir(parents=True, exist_ok=True)
if raw_output not in raw:
    raw.append(raw_output)
raw = list(dict.fromkeys(raw))
out = resolve(args.output_dir or Path(f'outputs/latence_esm_v096/{args.task}_penultimate'))
out.parent.mkdir(parents=True, exist_ok=True)
env = os.environ.copy()
env['CUDA_VISIBLE_DEVICES'] = args.gpu if args.device == 'cuda' else ''
for stale in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'):
    env.pop(stale, None)
print(f'Task={args.task}; heads={aspect}; physical GPU={args.gpu if args.device == "cuda" else "none"}; worker device={"cuda:0" if args.device == "cuda" else "cpu"}', flush=True)
print('Reusing raw ESM mean layers 34/35/36; extracting independent ' + aspect + ' classifier pre-Linear vectors.', flush=True)

# Use the project's independent-test field selection and normalization without
# loading its prediction model. Open the shared pickle lazily and only once.
sys.path.insert(0, str(ROOT / 'scripts/nbs'))
metadata_payload = None


def metadata_block(mode):
    global metadata_payload
    from prepare_nbs_ind_test_inputs import _task_block
    if metadata_payload is None:
        with metadata.open('rb') as stream:
            metadata_payload = pickle.load(stream)
    block = _task_block(metadata_payload, mode, args.task)
    return block if isinstance(block, Mapping) and any(k in block for k in ('proteins', 'protein_ids', 'ids')) else None


def block_ids(block):
    return next(block[k] for k in ('proteins', 'protein_ids', 'ids') if k in block)


def fill_missing_sequences(request_dir, fasta_hints, request):
    from prepare_esm_ids_v096 import fasta_records
    wanted_ids = (request_dir / 'missing_embedding_ids.txt').read_text().splitlines()
    wanted, sequences = set(wanted_ids), {}

    def keep(protein, sequence):
        if protein not in wanted or sequence is None:
            return
        if not isinstance(sequence, (str, bytes)):
            raise ValueError(f'Invalid sequence for protein {protein!r}')
        if isinstance(sequence, bytes):
            sequence = sequence.decode('ascii')
        value = ''.join(sequence.split()).upper()
        if not value or not value.isascii() or not value.isprintable():
            raise ValueError(f'Invalid sequence for protein {protein!r}')
        if protein in sequences and sequences[protein] != value:
            raise ValueError(f'Conflicting sequences for protein {protein!r}')
        sequences[protein] = value

    fasta_sources = []
    for path in dict.fromkeys(fasta_hints):
        for protein, sequence in fasta_records(path):
            keep(protein, sequence)
        fasta_sources.append(dict(path=str(path), sha256=sha(path)))
    if metadata and len(sequences) < len(wanted):
        for mode in ('train', 'exp_train', 'ind_test'):
            block = metadata_block(mode)
            if block is None:
                continue
            data = next((block[k] for k in ('sequences', 'seqs', 'protein_sequences', 'sequence') if k in block), None)
            if data is not None:
                rows = block_ids(block)
                if len(data) != len(rows):
                    raise ValueError(f'Protein and sequence counts differ in {mode}/{args.task} metadata')
                for protein, sequence in zip(rows, data):
                    keep(str(protein), sequence)
    absent = [pid for pid in wanted_ids if pid not in sequences]
    if absent:
        path = request_dir / 'missing_sequence_ids.txt'
        path.write_text(''.join(pid + '\n' for pid in absent))
        raise RuntimeError(f'{len(absent)} proteins still need sequences. Supply --fasta source.fa; missing IDs: {path}')
    with (request_dir / 'missing_embeddings.fasta').open('w', encoding='utf-8') as stream:
        for pid in wanted_ids:
            stream.write(f'>{pid}\n{sequences[pid]}\n')
    request['fasta_sources'] = fasta_sources
    request['sequence_fallback_metadata'] = str(metadata) if metadata_payload is not None else None
    (request_dir / 'request_manifest.json').write_text(json.dumps(request, indent=2) + '\n')


lock_path = out.parent / ('.' + out.name + '.prepare.lock')
with lock_path.open('a+') as lock:
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError(f'Another process is preparing this exact ESM cache: {out}')
    temporary = Path(tempfile.mkdtemp(prefix='.' + args.task + '_esm_request-', dir=out.parent))
    request_dir = temporary / 'required_ids'
    prepare = [sys.executable, ROOT / 'scripts/nbs/prepare_esm_ids_v096.py', '--registry', registry, '--output-dir', request_dir]
    success = False
    try:
        inference_metadata = metadata and not inputs and not args.no_inference
        if inference_metadata:
            block = metadata_block('ind_test')
            if block is None:
                print(f'No {args.task} ind_test IDs in {metadata}; the ESM cache will cover registry proteins only.', file=sys.stderr)
            else:
                from prepare_esm_ids_v096 import checked_ids
                inferred = temporary / 'metadata_ind_test'
                inferred.mkdir()
                test_ids = checked_ids([str(v) for v in block_ids(block)], metadata)
                (inferred / 'protein_ids.txt').write_text(''.join(pid + '\n' for pid in test_ids))
                inputs.append(inferred)
                del test_ids
            del block
        for inp in inputs:
            prepare += ['--input-dir', inp]
        for folder in raw:
            prepare += ['--features-dir', folder]
        run(prepare, env)
        request = read_json(request_dir / 'request_manifest.json')
        if inference_metadata and inputs:
            # The staging directory is deleted after export; retain the real input
            # and the ordered ID digest in the persistent preparation record.
            record = request['sources'][-1]
            record.update(kind='ind_test_metadata_ids', path=str(metadata), task=args.task,
                          ordered_ids_sha256=record.pop('sha256'))
        ids_path = request_dir / 'protein_ids.txt'
        # A frozen complete cache can be reused even if raw files were archived.
        # Explicit nonexistent raw directories still fail above to catch stale paths.
        if out.exists():
            valid_existing_export(out, ids_path, checkpoints, source_dir, args.dtype, aspect)
            print(f'Existing {aspect} cache validated; no re-extraction required: {out / "manifest.json"}')
            success = True
        else:
            missing = request['num_missing_embeddings']
            if missing:
                fasta_hints = [resolve(p) for p in args.fasta]
                fasta_hints.extend(inp / 'normalized_sequences.fasta' for inp in inputs if (inp / 'normalized_sequences.fasta').is_file())
                if not args.fasta:
                    bp_ids = bp_path.parent.parent / 'required_ids'
                    bp_request = bp_ids / 'request_manifest.json'
                    if bp_request.is_file():
                        for rec in read_json(bp_request).get('fasta_sources', []):
                            if rec.get('path') and resolve(rec['path']).is_file():
                                fasta_hints.append(resolve(rec['path']))
                    if (bp_ids / 'missing_embeddings.fasta').is_file():
                        fasta_hints.append(bp_ids / 'missing_embeddings.fasta')
                    # These shared filenames are published in the LATENCE data inventory.
                    data_dirs = [metadata.parent] if metadata else []
                    for data_dir in dict.fromkeys([*data_dirs, ROOT / 'data']):
                        for name in ('swissprot_2022_04_anno.fa', 'swissprot_2022_04_no_anno.fa', 'ind_test_data.fa'):
                            if (data_dir / name).is_file():
                                fasta_hints.append(data_dir / name)
                fill_missing_sequences(request_dir, fasta_hints, request)
                metadata_payload = None
                model_path = resolve(args.esm_model_path or settings.get('esm3b_path', ''))
                if not model_path.is_file():
                    raise FileNotFoundError('ESM2-3B weights missing; supply --esm-model-path. No automatic model download is attempted.')
                if not (source_dir / 'plm.py').is_file():
                    raise FileNotFoundError(source_dir / 'plm.py')
                command = [sys.executable, source_dir / 'plm.py', request_dir / 'missing_embeddings.fasta', temporary / 'plm_work',
                           '--model_name', 'esm2_t36_3B_UR50D', '--model_path', model_path,
                           '--cache_dir', raw_output, '--repr_layers', '34', '35', '36', '--include', 'mean',
                           '--batch_size', args.esm_token_batch, '--save_dtype', 'float32']
                if args.device == 'cuda':
                    command += ['--use_gpu']
                # MF and CC may start on separate GPUs; serialize shared raw cache writes.
                # plm.py skips files created by an earlier worker unless --overwrite is used.
                with (raw_output.parent / ('.' + raw_output.name + '.lock')).open('a+') as raw_lock:
                    fcntl.flock(raw_lock.fileno(), fcntl.LOCK_EX)
                    run(command, env)
            metadata_payload = None
            command = [sys.executable, ROOT / 'scripts/nbs/export_esm_penultimate_v096.py',
                       '--esm-source-dir', source_dir, '--aspect', aspect,
                       '--checkpoint', *checkpoints, '--ensemble', 'concat' if len(checkpoints) > 1 else 'single',
                       '--ids', ids_path, '--output-dir', out,
                       '--device', 'cuda:0' if args.device == 'cuda' else 'cpu',
                       '--batch-size', args.batch_size, '--dtype', args.dtype]
            for folder in raw:
                command += ['--features-dir', folder]
            if args.trust_checkpoint:
                command += ['--trust-checkpoint']
            if args.provenance_json:
                command += ['--provenance-json', resolve(args.provenance_json)]
            run(command, env)
            valid_existing_export(out, ids_path, checkpoints, source_dir, args.dtype, aspect)
            preparation = {
                'schema': 'v096-aspect-esm-preparation-v1', 'task': args.task, 'head_aspect': aspect,
                'source_config': str(source_path), 'source_config_sha256': sha(source_path),
                'registry': str(registry), 'registry_sha256': sha(registry),
                'request': request, 'bp_manifest_used_as_path_hints_only': str(bp_path) if bp else None,
                'raw_cache_reused_across_tasks': True, 'bp_penultimate_features_reused': False,
                'training_started': False, 'head_count_policy': head_count_policy,
                'head_count': len(checkpoints), 'bp_reference_head_count': bp_head_count or None,
            }
            (out / 'preparation.json').write_text(json.dumps(preparation, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            print(f'Prepared {aspect} feature manifest: {out / "manifest.json"}')
            success = True
    finally:
        if success:
            shutil.rmtree(temporary)
        else:
            print(f'Preparation failed; request files retained for diagnosis: {temporary}', file=sys.stderr)
PY
