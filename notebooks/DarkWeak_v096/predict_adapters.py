"""Run native prediction entry points or register same-cohort predictions."""
from __future__ import annotations

import csv
import fcntl
import json
import os
import pickle
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from dw_io import (ASPECT, NS, STEP, PREDICTION, check_sha, file_record, id_list, ids_valid,
                   jsonread, jsonwrite, norm_go, open_tsv, point_to, publish_dir, qualify_ids,
                   sha, trusted_pickle, validate_score_matrix, write_ids)

HERE = Path(__file__).resolve().parent
PROJECT_SCRIPTS = {
    'latence_inputs': 'scripts/nbs/prepare_nbs_ind_test_inputs.py',
    'latence_export': 'scripts/nbs/train_nbs_full_task_v096.py',
    'esm_export': 'scripts/nbs/export_esm_penultimate_v096.py',
    'mzsgo': 'scripts/nbs/export_mzsgo_unseen_scores.py',
}
NATIVE = {
    'LATENCE': 'latence',
    'InterLabelGO': 'interlabel_esm2resnet',
    'MZSGO': 'mzsgo',
    'ENGINE': 'engine',
    'COSMOS': 'cosmos',
}
IMPORTS = {'npy', 'interlabel_tsv', 'engine_pickle'}


def source_type(record, method):
    kind = record.get('kind', NATIVE[method])
    allowed_imports = {'npy'}
    allowed_imports.update({'InterLabelGO': {'interlabel_tsv'}, 'ENGINE': {'engine_pickle'}}.get(method, ()))
    if kind not in allowed_imports | {NATIVE[method]}:
        raise ValueError(f'{method}: invalid adapter {kind!r}')
    return kind


def val_path(config, record, field, directory=False):
    path = config.asset(record, field)
    if not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f'{field}: expected ' + ('directory' if directory else 'file') + f': {path}')
    return path


def local_script(config, route):
    path = config.project / PROJECT_SCRIPTS[route]
    if not path.is_file():
        raise FileNotFoundError(f'Native LATENCE script: {path}')
    return path


def latence_checkpoint(config, task, record, verify=False):
    if record.get('checkpoint'):
        return val_path(config, record, 'checkpoint')
    manifest = val_path(config, record, 'checkpoint_reference')
    info = jsonread(manifest)
    if (info.get('schema'), info.get('complete'), info.get('task'), info.get('step')) != (
            'nbs-v096-unified-prediction-v1', True, task, int(record.get('step', STEP[task]))):
        raise ValueError(f'{manifest}: does not identify the selected LATENCE task and step')
    path = config.path(info['checkpoint_path'])
    if not path.is_file():
        path = manifest.parents[2] / path.name
    if not path.is_file():
        raise FileNotFoundError(f'Checkpoint for {task} step {info["step"]}: {path}')
    if verify:
        check_sha(path, info['checkpoint_sha256'])
    return path


def python_for(config, record):
    name = record.get('python') or sys.executable
    path = config.path(name) if '/' in name else shutil.which(name)
    if not path or not (Path(path).is_file() and os.access(path, os.X_OK)):
        raise FileNotFoundError(f'Python executable: {name}')
    return str(path)


def checkpoint_list(config, record):
    entries = record.get('checkpoints', [])
    if not isinstance(entries, list) or not entries or len(entries) != len(set(entries)):
        raise ValueError('checkpoints must be a nonempty list in native fold order')
    return [val_path(config, {'checkpoint': item}, 'checkpoint') for item in entries]


def feature_dirs(config, record):
    folders = record.get('features_dirs', [])
    if not isinstance(folders, list):
        raise ValueError('features_dirs must be a list of raw PLM cache directories')
    return [val_path(config, {'cache': item}, 'cache', directory=True) for item in folders]


def preflight(config, task, method):
    record = config.method(method, task)
    try:
        kind = source_type(record, method)
    except ValueError as exc:
        return 'invalid', [str(exc)]
    invalid, missing, notes = [], [], []

    def check(f, *args, **kwargs):
        try:
            return f(*args, **kwargs)
        except (OSError, ValueError, KeyError) as exc:
            missing.append(str(exc))
            return None

    def files(keys, directory=False):
        for key in keys:
            check(val_path, config, record, key, directory)

    if kind in IMPORTS:
        files(('source_fasta', 'scores'))
        if kind == 'npy':
            files(('protein_ids', 'go_ids'))
        if kind == 'engine_pickle':
            files(('go_ids',))
        if record.get('id_map'):
            files(('id_map',))
        if not record.get('origin'):
            missing.append('origin: original model, export command and score stage')
        if kind == 'interlabel_tsv' and record.get('reported_score_floor') is None:
            notes.append('TSV score floor/top-N is undocumented; unreported pairs count as abstentions')
    else:
        check(python_for, config, record)
        if kind in ('mzsgo', 'engine', 'cosmos'):
            files(('checkpoint',))
        if kind == 'latence':
            if record.get('export_manifest'):
                files(('export_manifest',))
                files(('input_dir',), directory=True)
                notes.append('Native export reuse checked against input manifest and model GO registry')
            else:
                check(local_script, config, 'latence_export')
                check(latence_checkpoint, config, task, record)
                files(('config',))
                if record.get('input_dir'):
                    files(('input_dir',), directory=True)
                else:
                    check(local_script, config, 'latence_inputs')
                    files(('stage1_checkpoint', 'msa_index'))
                    files(('data_root',), directory=True)
                    for key in ('representation_manifest', 'weak_graph_manifest', 'stage1_model_config', 'go_registry'):
                        if record.get(key):
                            files((key,))
                    if record.get('train_args_json') not in (None, '', 'auto'):
                        files(('train_args_json',))
                if record.get('esm_penultimate'):
                    files(('esm_penultimate',), directory=True)
                elif isinstance(record.get('esm'), dict):
                    check(preflight_esm, config, record['esm'], 'LATENCE penultimate', False)
                else:
                    notes.append('Will first try native training ESM cache / query input supplement')
            if record.get('input_dir'):
                native = check(val_path, config, record, 'input_dir', directory=True)
                if native and not (native / 'ind_test_input_manifest.json').is_file():
                    missing.append(str(native / 'ind_test_input_manifest.json'))
            if record.get('source_fasta'):
                files(('source_fasta',))
            if record.get('msa_index') and record.get('input_dir'):
                files(('msa_index',))
            if record.get('input_dir') and not (record.get('source_fasta') or record.get('msa_index')):
                missing.append('For native reuse supply msa_index or the documented T0 source_fasta')
        elif kind == 'mzsgo':
            check(local_script, config, 'mzsgo')
            repo = check(val_path, config, record, 'repo', directory=True)
            if repo and not (repo / 'model.py').is_file():
                missing.append(str(repo / 'model.py'))
            files(('domain_tsv', 'domain_embeddings'))
            for key in ('esm_checkpoint', 'training_go_ids', 'training_protein_ids'):
                if record.get(key):
                    files((key,))
            nlp = record.get('nlp_model')
            if nlp and (nlp.startswith(('/', '.')) or config.path(nlp).exists()):
                files(('nlp_model',), directory=True)
            if not nlp or not config.path(nlp).is_dir():
                notes.append('Local Qwen3-Embedding-4B cache or server access to the pinned model revision is needed')
        elif kind == 'interlabel_esm2resnet':
            check(preflight_esm, config, record, 'InterLabelGO', True)
        elif kind == 'engine':
            repo = check(val_path, config, record, 'repo', directory=True)
            if repo:
                for name in ('model.py', 'utils.py', f'src/Egnnconfig/egnn_{task}.yaml'):
                    if name == 'utils.py' and (repo / 'utils' / '__init__.py').is_file():
                        continue
                    if not (repo / name).is_file():
                        missing.append(str(repo / name))
            files(('go_ids', 'feature_fasta'))
            files(('feature_dir',), directory=True)
            if not record.get('dataset'):
                missing.append('dataset: original PFresGODatasets module:Class or path/to/factory.py:function')
            else:
                factory = record['dataset'].split(':', 1)[0]
                if factory.endswith('.py') and repo and not (repo / factory).is_file():
                    missing.append(str(repo / factory))
            notes.append('Feature directory and loader must correspond to the original ENGINE variant')
        elif kind == 'cosmos':
            repo = check(val_path, config, record, 'repo', directory=True)
            graph = check(val_path, config, record, 'graph_dir', directory=True)
            for root, names in ((repo, ('inference.py', 'subgraph_extraction/graph_sampler.py')),
                                (graph, ('train.txt', 'relation2id.json'))):
                if root:
                    missing.extend(str(root / name) for name in names if not (root / name).is_file())
            files(('accessions',))
            if record.get('time_status', 'unverified') == 'unverified':
                notes.append('Confirm train graph and checkpoint label cutoff before a strictly temporal comparison')
    if record.get('time_status', 'unverified') not in ('t0_verified', 'post_t0', 'unverified'):
        invalid.append('time_status must be t0_verified, post_t0 or unverified')
    if record.get('time_status') in ('t0_verified', 'post_t0') and not record.get('origin'):
        invalid.append('time_status requires origin with dated checkpoint and feature provenance')
    if invalid:
        return 'invalid', invalid + missing + notes
    return ('missing_assets' if missing else 'paths_present'), missing + notes


def preflight_esm(config, record, role, classifier):
    source = val_path(config, record, 'esm_source_dir', directory=True)
    if not (source / 'model.py').is_file():
        raise FileNotFoundError(source / 'model.py')
    ckpts = checkpoint_list(config, record)
    if classifier and len(ckpts) > 1 and record.get('fold_reduction') not in ('probability_mean', 'logit_mean'):
        raise ValueError(f'{role}: specify original fold_reduction for all checkpoint scores')
    folders = feature_dirs(config, record)
    if record.get('esm_checkpoint'):
        val_path(config, record, 'esm_checkpoint')
        if not (source / 'plm.py').is_file():
            raise FileNotFoundError(source / 'plm.py')
    elif not folders:
        raise ValueError(f'{role}: supply features_dirs or esm_checkpoint + original plm.py')


def execute(command, cwd):
    argv = [str(x) for x in command]
    print(shlex.join(argv), flush=True)
    subprocess.run(argv, cwd=cwd, check=True)


def import_module(script, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, script)
    if spec is None or spec.loader is None:
        raise ImportError(script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def optional_args(config, record, keys):
    result = []
    for key in keys:
        if record.get(key):
            result.extend(('--' + key.replace('_', '-'), config.path(record[key])))
    return result


def produce_plm_cache(config, record, task, native, folder, executable):
    cache = feature_dirs(config, record)
    covered = {p for p in id_list(folder / 'protein_ids.txt') if any((d / f'{p}.npy').is_file() for d in cache)}
    if len(covered) == len(id_list(folder / 'protein_ids.txt')):
        return cache
    if not record.get('esm_checkpoint'):
        absent = [p for p in id_list(folder / 'protein_ids.txt') if p not in covered]
        raise FileNotFoundError(f'Missing {len(absent)} historical ESM caches. Set esm_checkpoint or provide rows: {absent[:6]}')
    from dw_io import read_sequences
    source = val_path(config, record, 'esm_source_dir', True)
    work = native / 'plm'
    work.mkdir(parents=True, exist_ok=True)
    query = work / 'missing.fasta'
    sequences = read_sequences(folder / 'sequences.fasta')
    query.write_text(''.join(f'>{p}\n{seq}\n' for p, seq in sequences.items() if p not in covered),
                     encoding='utf-8')
    fresh = work / 'features'
    fresh.mkdir(exist_ok=True)
    command = [executable, source / 'plm.py', query, work / 'work',
               '--model_name', 'esm2_t36_3B_UR50D', '--model_path', config.path(record['esm_checkpoint']),
               '--cache_dir', fresh, '--repr_layers', '34', '35', '36', '--include', 'mean',
               '--batch_size', str(record.get('esm_token_batch', 4096)), '--save_dtype', 'float32']
    if record.get('device', 'cuda:0').startswith('cuda'):
        command += ['--use_gpu']
    execute(command, source)
    return [*cache, fresh]


def verify_binary_msa(index_path, folder):
    """Check all stored query rows against encoded historical FASTA."""
    from contextlib import ExitStack
    from dw_io import read_sequences

    index = trusted_pickle(index_path)
    if index.get('format') != 'raw_uint8_row_major_msa_shards':
        view_path = index_path.with_suffix('.manifest.json')
        view = jsonread(view_path)
        if view.get('schema') != 'latence_msa_index_view_v1':
            raise ValueError(f'{index_path}: unsupported MSA index format')
        check_sha(index_path, view['view_sha256'])
        params = set()
        for item in view['source_indices']:
            original = trusted_pickle(check_sha(item['index_path'], item['index_sha256']))
            if original.get('format') != 'raw_uint8_row_major_msa_shards':
                raise ValueError(f'Unsupported source MSA index: {item["index_path"]}')
            params.add((original.get('alphabet'), int(original.get('store_max_len') or -1)))
        if len(params) != 1:
            raise ValueError(f'{view_path}: MSA source indices must use the same alphabet and stored length policy')
        index['alphabet'], index['store_max_len'] = params.pop()
    if not index.get('alphabet'):
        raise ValueError(f'{index_path}: missing raw MSA encoding alphabet')
    positions = {str(p): i for i, p in enumerate(index['proteins'])}
    if len(positions) != len(index['proteins']):
        raise ValueError(f'{index_path}: duplicated protein IDs')
    mapping = {c: i for i, c in enumerate(index['alphabet'])}
    sequences = read_sequences(folder / 'sequences.fasta')
    bad = []
    with ExitStack() as stack:
        shards = {}
        for pid, seq in sequences.items():
            i = positions.get(pid)
            if i is None:
                bad.append(pid)
                continue
            sid, offset, length = (int(index[key][i]) for key in ('shard_ids', 'offsets', 'seqlens'))
            if sid < 0 or sid >= len(index['shards']) or offset < 0:
                raise ValueError(f'{index_path}: invalid MSA pointer for {pid}')
            if sid not in shards:
                path = index_path.parent / index['shards'][sid]
                shards[sid] = stack.enter_context(path.open('rb'))
            fp = shards[sid]
            fp.seek(offset)
            q = fp.read(length)
            limit = int(index.get('store_max_len') or -1)
            raw = seq[:limit] if limit > 0 else seq
            if len(raw) != length or q != bytes(mapping.get(c, 0) for c in raw):
                bad.append(pid)
    if bad:
        raise ValueError(f'T0 MSA query missing/mismatched for {len(bad)} proteins: {bad[:8]}')


def native_latence(config, task, record, folder, work, exe):
    step = int(record.get('step', STEP[task]))
    das = config.path(record['input_dir']) if record.get('input_dir') else work / 'nbs_inputs'
    in_manifest = das / 'ind_test_input_manifest.json'
    prepared_here = not in_manifest.is_file()
    if prepared_here:
        ids = id_list(folder / 'protein_ids.txt')
        msa_index = config.path(record['msa_index'])
        verify_binary_msa(msa_index, folder)
        label_free = work / 'query_metadata.pkl'
        with label_free.open('wb') as stream:
            pickle.dump({'dark_weak_inference': {NS[task]: {'proteins': ids,
                         'annotations': [[] for _ in ids], 'prop_annotations': [[] for _ in ids]}}},
                        stream, protocol=pickle.HIGHEST_PROTOCOL)
        command = [exe, local_script(config, 'latence_inputs'), '--project-root', config.project,
                   '--task', task, '--mode', 'dark_weak_inference', '--metadata-file', label_free,
                   '--stage1-checkpoint', config.path(record['stage1_checkpoint']),
                   '--msa-index', msa_index, '--data-root', config.path(record['data_root']),
                   '--output-dir', das, '--device', record.get('device', 'cuda:0')]
        command += optional_args(config, record, ('representation_manifest', 'weak_graph_manifest',
                                                    'stage1_model_config', 'go_registry'))
        if record.get('train_args_json') not in (None, '', 'auto'):
            command += ['--train-args-json', config.path(record['train_args_json'])]
        execute(command, config.project)
    info = jsonread(in_manifest)
    if (info.get('task'), info.get('mode'), info.get('sequence_encoding', {}).get('labels_consumed')) != (
            task, 'dark_weak_inference', False):
        raise ValueError(f'Invalid native Dark–Weak input: {in_manifest}')
    native_ids = check_sha(das / 'protein_ids.txt', info['protein_ids_file_sha256'])
    rows = id_list(native_ids)
    if info.get('num_proteins') != len(rows):
        raise ValueError(f'Native row count mismatch: {in_manifest}')
    historical_ids = set(id_list(folder / 'protein_ids.txt'))
    if set(rows) != historical_ids:
        raise ValueError(f'{task}: native LATENCE protein set differs from requested historical set')
    if info['sequence_encoding'].get('input_mode') != 'metadata_msa_binary':
        raise ValueError(f'{task}: configured full LATENCE comparison expects native binary MSA input')
    msa = info.get('cache_signature', {}).get('msa_index_sha256')
    msa_path = config.path(record['msa_index']) if record.get('msa_index') else None
    if msa_path is not None:
        check_sha(msa_path, msa)
        if not prepared_here:
            verify_binary_msa(msa_path, folder)
    elif record.get('source_fasta'):
        qualify_ids(config.path(record['source_fasta']), folder, rows)
    else:
        raise ValueError('Reuse native LATENCE cache with its original msa_index or documented source_fasta')

    default_manifest = work / f'eval_step{step}' / 'full' / 'nbs_full_task_prediction_manifest.json'
    export = config.path(record['export_manifest']) if record.get('export_manifest') else default_manifest
    if not export.is_file():
        supl = das / 'esm_penultimate'
        if not supl.exists() and record.get('esm_penultimate'):
            try:
                supl.symlink_to(config.path(record['esm_penultimate']), target_is_directory=True)
            except FileExistsError:
                if supl.resolve() != config.path(record['esm_penultimate']):
                    raise
        if not supl.exists() and record.get('esm'):
            es = record['esm']
            cache = produce_plm_cache(config, es, task, work, folder, exe)
            checkpoints = checkpoint_list(config, es)
            command = [exe, local_script(config, 'esm_export'), '--esm-source-dir',
                       config.path(es['esm_source_dir']), '--checkpoint', *checkpoints,
                       '--ensemble', 'concat' if len(checkpoints) > 1 else 'single',
                       '--aspect', ASPECT[task], '--ids', native_ids, '--output-dir', supl,
                       '--device', record.get('device', 'cuda:0'), '--dtype', es.get('dtype', 'float16')]
            for d in cache:
                command += ['--features-dir', d]
            if es.get('trust_checkpoints'):
                command += ['--trust-checkpoint']
            execute(command, config.project)
        execute([exe, local_script(config, 'latence_export'), '--stage', 'export', '--config',
                 config.path(record['config']), '--checkpoint', latence_checkpoint(config, task, record, verify=True),
                 '--input-dir', das, '--work-dir', work, '--device', record.get('device', 'cuda:0')],
                config.project)
    result = jsonread(export)
    go = id_list(folder / 'model_go_ids.txt', go=True)
    expected = ('nbs-v096-unified-prediction-v1', True, task, step, len(go), sha(in_manifest))
    observed = tuple(result.get(k) for k in ('schema', 'complete', 'task', 'step',
                                              'num_task_go', 'input_manifest_sha256'))
    if observed != expected:
        raise ValueError(f'{export}: unexpected schema, step, task, GO axis or frozen input')
    if record.get('checkpoint'):
        check_sha(config.path(record['checkpoint']), result['checkpoint_sha256'])
    registry = info['registries']
    path = check_sha(config.path(registry['go_registry']), registry['go_registry_sha256'])
    if result['contract']['data'].get('go_registry_sha256') not in (None, sha(path)):
        raise ValueError('LATENCE checkpoint registry digest mismatch')
    import dw_io
    ordered = dw_io.read_tsv(path)
    if ([int(r['go_idx']) for r in ordered] != list(range(len(go)))
            or [norm_go(r.get('input_go_id') or r['go_id']) for r in ordered] != go):
        raise ValueError('Native LATENCE registry does not match Dark–Weak model columns')
    probability = check_sha(export.parent / 'nbs_ind_test_prob.f32.npy', result['output_probability_sha256'])
    return probability, rows, go, {'native_manifest': file_record(export),
                                  'input_msa_query_verification': 'token_check' if msa_path else 'source_fasta_only'}


def native_mzsgo(config, task, record, folder, work, exe):
    local_input = work / 'external_inputs'
    result = work / 'native_scores'
    axis_files = ('protein_ids.txt', 'go_ids.txt', 'sequences.fasta', 'metadata.pkl')
    if not local_input.is_dir():
        with publish_dir(local_input) as stage:
            for name in axis_files[:3]:
                shutil.copyfile(folder / name, stage / name)
            with (stage / 'metadata.pkl').open('wb') as stream:
                pickle.dump({'proteins': id_list(folder / 'protein_ids.txt')}, stream)
            jsonwrite(stage / 'external_input_manifest.json', {
                'schema': 'external-unseen-go-input-v1', 'complete': True, 'namespace': task,
                'cohort': 'dark_weak', 'test_manifest_sha256': sha(folder / 'input_manifest.json'),
                'go_obo_sha256': sha(config.obo),
                'files': {name: {'sha256': sha(stage / name)} for name in axis_files},
            })
    input_manifest = local_input / 'external_input_manifest.json'
    input_info = jsonread(input_manifest)
    if input_info['test_manifest_sha256'] != sha(folder / 'input_manifest.json'):
        raise ValueError('Stale MZSGO input manifest')
    for name in axis_files:
        check_sha(local_input / name, input_info['files'][name]['sha256'])
    manifest = result / 'external_prediction_manifest.json'
    if not manifest.is_file():
        args = [exe, local_script(config, 'mzsgo'), '--repo-dir', config.path(record['repo']),
                '--checkpoint', config.path(record['checkpoint']), '--input-dir', local_input,
                '--go-obo', config.obo, '--namespace', task, '--output-dir', result, '--domain-mode', 'tsv',
                '--domain-tsv', config.path(record['domain_tsv']),
                '--domain-embeddings', config.path(record['domain_embeddings']),
                '--device', record.get('device', 'cuda'),
                '--text-encoding', record.get('text_encoding', 'source-test'),
                '--batch-size', str(record.get('batch_size', 16))]
        args += optional_args(config, record, ('esm_checkpoint', 'training_go_ids', 'training_protein_ids'))
        for key in ('nlp_model', 'nlp_revision', 'go_batch_size', 'max_seq_length'):
            if record.get(key) is not None:
                val = record[key]
                if key == 'nlp_model' and config.path(val).is_dir():
                    val = config.path(val)
                args += ['--' + key.replace('_', '-'), str(val)]
        execute(args, config.project)
    out = jsonread(manifest)
    if (out.get('schema'), out.get('complete'), out.get('namespace'), out.get('cohort'),
            out.get('hierarchy_propagated'), out.get('thresholded'), out.get('model'),
            out.get('input_manifest_sha256'), out.get('score_space')) != (
            'external-unseen-go-prediction-v1', True, task, 'dark_weak', False, False, 'MZSGO',
            sha(input_manifest), 'raw_sigmoid_probability'):
        raise ValueError(f'Invalid MZSGO output: {manifest}')
    check_sha(config.path(record['checkpoint']), out['checkpoint']['sha256'])
    check_sha(config.path(record['domain_tsv']), out['domain_features']['sha256'])
    check_sha(config.path(record['domain_embeddings']), out['domain_features']['cache_sha256'])
    values, rows, go = [check_sha(result / out[key], out['sha256'][out[key]])
                        for key in ('probability_file', 'protein_ids_file', 'go_ids_file')]
    if id_list(rows) != id_list(folder / 'protein_ids.txt'):
        raise ValueError('MZSGO output covers a different protein axis')
    return values, id_list(rows), id_list(go, go=True, allow_empty=True), {
        'native_manifest': file_record(manifest), 'feature_coverage': file_record(result / 'feature_coverage.tsv')}


def remap_proteins(config, record):
    if not record.get('id_map'):
        return lambda p: p
    from dw_io import read_tsv
    path = config.path(record['id_map'])
    rows = read_tsv(path)
    targets = ids_valid([r['protein_id'] for r in rows], path)
    names = ids_valid([r['source_id'] for r in rows], path)
    mapping = dict(zip(names, targets))

    def lookup(p):
        if p not in mapping:
            raise ValueError(f'{path}: cannot map prediction ID {p}')
        return mapping[p]
    return lookup


def read_interlabel_tsv(path, folder, remap, stage):
    expected_rows = id_list(folder / 'protein_ids.txt')
    expected_go = id_list(folder / 'model_go_ids.txt', go=True)
    native_go = set(expected_go)
    expected_go.extend(go for go in id_list(folder / 'go_ids.txt', go=True) if go not in native_go)
    row_lookup = {p: i for i, p in enumerate(expected_rows)}
    col_lookup = {g: j for j, g in enumerate(expected_go)}
    collected, present = 0, set()
    path_out = stage / 'scores.npy'
    mat = np.lib.format.open_memmap(path_out, 'w+', np.float32, (len(expected_rows), len(expected_go)))
    mat[:] = np.nan
    aliases = [('EntryID', 'term', 'score'), ('protein_id', 'go_id', 'score'), ('protein', 'go_id', 'score')]
    with open_tsv(path) as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        fields = next((fields for fields in aliases if set(fields).issubset(reader.fieldnames or ())), None)
        if fields is None:
            raise ValueError(f'{path}: expected EntryID/term/score or protein_id/go_id/score TSV fields')
        for line in reader:
            p, g, score = remap(line[fields[0]]), norm_go(line[fields[1]]), float(line[fields[2]])
            if p not in row_lookup or not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f'{path}:{reader.line_num}: unexpected ID or probability')
            present.add(p)
            if g not in col_lookup:
                collected += 1
                continue
            i, j = row_lookup[p], col_lookup[g]
            if not np.isnan(mat[i, j]) and mat[i, j] != np.float32(score):
                raise ValueError(f'{path}:{reader.line_num}: conflicting repeated score for {p}/{g}')
            mat[i, j] = score
    mat.flush()
    del mat
    return path_out, expected_rows, expected_go, {'source_proteins': sorted(present), 'off_axis_tsv_rows': collected}


def imports(config, task, method, kind, record, folder, stage):
    path = config.path(record['scores'])
    fasta = config.path(record['source_fasta'])
    remap = remap_proteins(config, record)
    source = {'prediction': file_record(path), 'historical_source_fasta': file_record(fasta)}
    if record.get('id_map'):
        source['id_map'] = file_record(config.path(record['id_map']))
    qualify_ids(fasta, folder)
    if kind == 'interlabel_tsv':
        values, rows, go, stats = read_interlabel_tsv(path, folder, remap, stage)
        qualify_ids(fasta, folder, stats.pop('source_proteins'))
        return values, rows, go, source | stats
    goes = config.path(record['go_ids'])
    source['source_go_ids'] = file_record(goes)
    go = id_list(goes, go=True)
    if kind == 'npy':
        axis = config.path(record['protein_ids'])
        source['source_protein_ids'] = file_record(axis)
        rows = ids_valid([remap(x) for x in id_list(axis, allow_empty=True)], axis, allow_empty=True)
        qualify_ids(fasta, folder, rows)
        return path, rows, go, source
    data = trusted_pickle(path)
    raw = [(remap(str(row[0])), np.asarray(row[1])) for row in data]
    rows = ids_valid([p for p, _ in raw], path, allow_empty=True)
    qualify_ids(fasta, folder, rows)
    dest = stage / 'scores.npy'
    mat = np.lib.format.open_memmap(dest, 'w+', np.float32, (len(rows), len(go)))
    for i, (p, scores) in enumerate(raw):
        if scores.shape != (len(go),) or scores.dtype.kind not in 'fiu':
            raise ValueError(f'{p}: ENGINE prediction width/dtype mismatch')
        mat[i] = scores
    mat.flush()
    del mat
    return dest, rows, go, source | {'embedded_gold_ignored': True}


def run_worker(config_path, config, task, method, record, folder, work, exe):
    worker = work / 'worker_scores'
    manifest = worker / 'worker_manifest.json'
    args = [exe, HERE / 'native_models.py', '--config', config_path, '--task', task,
            '--method', method, '--output', worker]
    if method == 'InterLabelGO' and not manifest.exists():
        cache = produce_plm_cache(config, record, task, work, folder, exe)
        for obj in cache:
            args += ['--features-dir', obj]
    if not manifest.exists():
        execute(args, config.project)
    meta = jsonread(manifest)
    if (meta.get('configuration') != config.effective(method, task)
            or meta.get('input_manifest_sha256') != sha(folder / 'input_manifest.json')):
        raise ValueError(f'Stale native worker output: {manifest}')
    scores = point_to(meta['scores'], worker)
    row_path = point_to(meta['protein_ids'], worker)
    go_path = point_to(meta['go_ids'], worker)
    return scores, id_list(row_path, allow_empty=True), id_list(go_path, go=True, allow_empty=True), {
        'native_manifest': file_record(manifest), 'native_summary': meta['audit']}


def predict(config_path, config, task, method):
    work = config.run / 'native' / task / method
    work.mkdir(parents=True, exist_ok=True)
    with (work / 'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'A prediction run is already active: {work}') from None
        predict_locked(config_path, config, task, method, work)


def predict_locked(config_path, config, task, method, native_root):
    from dw_io import load_input, score_info
    info = load_input(config, task)
    folder = config.input_dir(task)
    record = config.method(method, task)
    kind = source_type(record, method)
    destination = config.pred_dir(task, method)
    if destination.exists():
        previous = score_info(config, task, method, destination)
        for name in ('scores', 'protein_ids', 'go_ids'):
            point_to(previous[name], destination)
        print(f'{task}/{method}: reusing {destination}')
        return
    status, messages = preflight(config, task, method)
    if status != 'paths_present':
        raise ValueError('; '.join(messages))
    request = native_root / 'request.json'
    request_content = {'configuration': config.effective(method, task),
                       'input_manifest_sha256': sha(folder / 'input_manifest.json')}
    try:
        with request.open('x', encoding='utf-8') as stream:
            json.dump(request_content, stream)
    except FileExistsError:
        if jsonread(request) != request_content:
            raise ValueError(f'Native run uses another configuration: {native_root}; choose a new run_dir')
    with publish_dir(destination) as out:
        if kind in IMPORTS:
            objects = imports(config, task, method, kind, record, folder, out)
        else:
            exe = python_for(config, record)
            if kind == 'latence':
                objects = native_latence(config, task, record, folder, native_root, exe)
            elif kind == 'mzsgo':
                objects = native_mzsgo(config, task, record, folder, native_root, exe)
            else:
                objects = run_worker(config_path, config, task, method, record, folder, native_root, exe)
        prob, ids, go, origins = objects
        extra = set(ids) - set(id_list(folder / 'protein_ids.txt'))
        if extra:
            raise ValueError(f'Unexpected target protein IDs: {sorted(extra)[:8]}')
        vals = np.load(prob, mmap_mode='r', allow_pickle=False)
        if vals.shape != (len(ids), len(go)):
            raise ValueError(f'{prob}: matrix dimensions disagree with prediction axes')
        space = record.get('score_space', 'logit' if kind == 'cosmos' else 'probability')
        if space not in ('probability', 'logit') or (kind not in IMPORTS and space != ('logit' if kind == 'cosmos' else 'probability')):
            raise ValueError(f'Invalid score space for {kind}: {space}')
        nan_allowed = (kind in ('interlabel_tsv', 'cosmos') or
                       kind == 'npy' and bool(record.get('allow_unscored_pairs')))
        validate_score_matrix(vals, space, nan_allowed)
        del vals
        write_ids(out / 'protein_ids.txt', ids)
        write_ids(out / 'go_ids.txt', go)
        integrity = {key: {'path': name, 'sha256': sha(out / name)} for key, name in
                     [('protein_ids', 'protein_ids.txt'), ('go_ids', 'go_ids.txt')]}
        if prob.parent == out:
            integrity['scores'] = {'path': prob.name, 'sha256': sha(prob)}
        else:
            integrity['scores'] = file_record(prob)
        jsonwrite(out / 'score_manifest.json', {
            'schema': PREDICTION, 'complete': True, 'task': task, 'method': method,
            'input_manifest_sha256': sha(folder / 'input_manifest.json'), 'scope': info['scope'],
            'configuration': config.effective(method, task), 'kind': kind, 'score_space': space,
            'missing_pair_policy': 'abstain', 'shape': [len(ids), len(go)],
            'time_status': record.get('time_status', 'unverified'),
            'origin': record.get('origin', 'native model and features; historical training cutoff pending'),
            'source': origins, **integrity,
        })
    print(f'{task}/{method}: {len(ids):,} rows x {len(go):,} GO -> {destination}')
