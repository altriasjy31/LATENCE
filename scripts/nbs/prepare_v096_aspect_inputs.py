#!/usr/bin/env python3
"""Prepare real MF/CC Stage1-derived graph inputs without a previous Stage2 run.

`template` writes an editable raw-input recipe. `plan` is read-only. `check`
reports missing assets. `build` executes the repository's existing exporters
and graph builders, then writes an all_seen bootstrap configuration. This is
configuration/data preparation, never a fictional v094/v095 checkpoint.

Paths in recipes and source configs are relative to --project-root. The
physical --gpu is exposed as CUDA device 0 in every child process.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'nbs-v096-aspect-input-recipe-v1'
TASKS = {'mf': ('molecular_function', 7038), 'cc': ('cellular_component', 2903)}
TEMPLATE = 'nbs_models/nbs_protein_go/configs/bp_full_task_v092_geometry_single12800.json'
STEPS = ('representations', 'go_registry', 'weak_predictions', 'pp_neighbors',
         'pp_edges', 'full_ontology', 'ontology_relations', 'task_box_alignment',
         'gold', 'inverted_index', 'pp_sampling', 'external_inputs')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def resolve(root, path):
    value = Path(path).expanduser()
    return value.resolve() if value.is_absolute() else (Path(root) / value).resolve()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read_json(path) != payload:
            raise FileExistsError('Existing configuration/receipt differs; use another output path: ' + str(path))
        return
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def recipe_template(task):
    return {'schema': SCHEMA, 'task': task,
        'graph_root': None,
        'output_root': f'outputs/latence_nbs/v096_inputs/{task}',
        'source_config': f'outputs/latence_nbs_experiments/v096/{task}_source/resolved_config.json',
        'external_input_dir': f'outputs/latence_nbs_eval/{task}_shared_full_task_top512_v096',
        'inputs': {
            'stage1_checkpoint': None,
            'stage1_train_args_json': 'auto',
            'stage1_model_config': f'data/msa_models/configs/model_opts/{task}_msa_model_config.pkl',
            'metadata_file': 'data/unidata_with_exp_train_pseudo.pkl',
            'train_msa_index': 'data/sprot_2204_MSA_bin/index.pkl',
            'ind_msa_index': 'data/ind_MSA_bin/index.pkl',
            'weak_external_prob': f'data/external_probs/esm2_3b_exp_train/{task}_exp_train_predictions.prop.float16.npy',
            'go_terms': f'data/go_edges/go_terms_{task}.txt',
            'go_obo': 'esm_models/go-basic.obo',
            'ppi_tsv': 'data/swiss_filtered_ppi_2204.mapped.tsv',
            'boxsqel_manifest': 'outputs/go_emb/go_boxsqel_manifest_512.json',
            'boxsqel_parser_report': 'outputs/go_emb/go_boxsqel_parser_report_512.json'},
        'num_classes': TASKS[task][1], 'go_terms_key': None,
        'allow_pickle_go_terms': False, 'ontology_version': '2022',
        'artifact_selection': 'best', 'batch_size': 8, 'num_workers': 4,
        'msa_top_k': 64, 'msa_max_len': 2048, 'permute_dims': [0, 3, 2, 1],
        'knn_backend': 'faiss', 'knn_kmax': 200,
        'notes': ['Set stage1_checkpoint to the actual MF/CC trained decoder checkpoint.',
                  'go_terms is its exact ordered classifier vocabulary, never the ESM model vocabulary.',
                  'weak_external_prob must already match metadata exp_train rows and the Stage1 GO columns.',
                  'graph_root, when supplied, means an existing complete graph with this task; no exports are rerun.',
                  'This release fixes num_classes to MF=7038 / CC=2903, matching the existing prediction/evaluation scripts.']}


def load_recipe(path, task):
    recipe = read_json(path)
    if recipe.get('schema') != SCHEMA or recipe.get('task') != task:
        raise ValueError('Recipe schema/task does not match --task')
    if recipe.get('num_classes') != TASKS[task][1]:
        raise ValueError(f'This release requires {task} num_classes={TASKS[task][1]}; existing evaluation has a fixed GO axis')
    if recipe.get('artifact_selection', 'best') not in ('best', 'final', 'selected'):
        raise ValueError('artifact_selection must be best/final/selected')
    for key in ('batch_size', 'num_workers', 'knn_kmax', 'msa_top_k', 'msa_max_len'):
        value = recipe.get(key, {'batch_size': 8, 'num_workers': 4, 'knn_kmax': 200,
                                 'msa_top_k': 64, 'msa_max_len': 2048}[key])
        if type(value) is not int or value < (0 if key == 'num_workers' else 1):
            raise ValueError('Invalid recipe integer: ' + key)
    if recipe.get('knn_backend', 'faiss') not in ('faiss', 'numpy'):
        raise ValueError('knn_backend must be faiss/numpy')
    if sorted(recipe.get('permute_dims', [0, 3, 2, 1])) != [0, 1, 2, 3]:
        raise ValueError('permute_dims must be a permutation of four input axes')
    return recipe


def locations(recipe, root):
    task = recipe['task']
    graph = resolve(root, recipe.get('graph_root') or recipe.get('output_root') or f'outputs/latence_nbs/v096_inputs/{task}')
    return {'graph_root': graph,
        'source_config': resolve(root, recipe.get('source_config') or f'outputs/latence_nbs_experiments/v096/{task}_source/resolved_config.json'),
        'external_input_dir': resolve(root, recipe.get('external_input_dir') or f'outputs/latence_nbs_eval/{task}_shared_full_task_top512_v096')}


def input_paths(recipe, root):
    values = {}
    for key, value in recipe.get('inputs', {}).items():
        values[key] = 'auto' if key == 'stage1_train_args_json' and value == 'auto' else str(resolve(root, value)) if value else f'<set:{key}>'
    for key in recipe_template(recipe['task'])['inputs']:
        values.setdefault(key, 'auto' if key == 'stage1_train_args_json' else f'<set:{key}>')
    if values['stage1_train_args_json'] == 'auto' and Path(values['stage1_checkpoint']).is_file():
        checkpoint = Path(values['stage1_checkpoint'])
        for candidate in (checkpoint.parent / 'args.json', checkpoint.parent.parent / 'args.json'):
            if candidate.is_file():
                values['stage1_train_args_json'] = str(candidate)
                break
    manifest = values['boxsqel_manifest']
    if Path(manifest).is_file():
        payload = read_json(manifest)
        selection = recipe.get('artifact_selection', 'best')
        if selection == 'selected': selection = 'best'
        checkpoint = payload.get('artifacts', {}).get(selection + '_checkpoint')
        normalized = payload.get('config', {}).get('data_file')
        values['boxsqel_checkpoint'] = str(resolve(root, checkpoint)) if checkpoint else '<missing:BoxSquaredEL selected checkpoint>'
        values['normalized_go'] = str(resolve(root, normalized)) if normalized else '<missing:BoxSquaredEL normalized GO>'
    else:
        values['boxsqel_checkpoint'] = '<derive:boxsqel_manifest.artifacts>'
        values['normalized_go'] = '<derive:boxsqel_manifest.config.data_file>'
    return values


def plan_commands(recipe, root, python=sys.executable):
    root = Path(root).resolve()
    paths = locations(recipe, root)
    graph, external = paths['graph_root'], paths['external_input_dir']
    inputs = input_paths(recipe, root)
    task, count = recipe['task'], recipe['num_classes']
    feature = graph / 'features'; gg = graph / 'gg_relations'
    weak = graph / 'weak_graph_predictions_full_task_top512'
    full = graph / 'ontology'
    index = graph / 'nbs_indices'
    train_args = inputs['stage1_train_args_json']
    runtime = ['--batch-size', str(recipe.get('batch_size', 8)), '--device', 'cuda:0']
    stage1 = ['--project-root', str(root), '--checkpoint', inputs['stage1_checkpoint'],
              '--train-args-json', train_args, '--task', task, '--num-classes', str(count),
              '--model-config', inputs['stage1_model_config'], '--file-address', inputs['metadata_file'],
              '--working-address', inputs['train_msa_index'], '--roles', 'core,weak',
              '--top-k', str(recipe.get('msa_top_k', 64)), '--max-len', str(recipe.get('msa_max_len', 2048)),
              '--permute-dims', *map(str, recipe.get('permute_dims', [0, 3, 2, 1])),
              '--dataloader-num-workers', str(recipe.get('num_workers', 4)),
              '--persistent-workers', str(recipe.get('num_workers', 4) > 0).lower(), '--gpu-ids', '0', *runtime]
    # Preserve the two existing launcher protocols: representations use seed
    # 3407, weak-graph prediction uses 1. These are distinct frozen exports.
    stage1 += ['--msa-read-mode', 'full',
               '--msa-shuffle-rows-at-getitem', 'false']
    raw_train = [inputs[key] for key in ('stage1_checkpoint', 'stage1_model_config', 'metadata_file', 'train_msa_index')]
    if train_args != 'auto': raw_train.append(train_args)
    result = []
    def add(name, script, args, requires, outputs):
        result.append({'name': name, 'command': [python, str(root / script), *map(str, args)],
                       'requires': list(map(str, requires)), 'outputs': list(map(str, outputs))})
    add('representations', 'scripts/export_protein_universe_repr.py',
        [*stage1, '--sample-seed', '3407', '--sampler-seed', '3407', '--output-dir', feature], raw_train,
        [feature / 'representation_manifest.json', feature / 'protein_registry.csv'])
    vocab = ['--obo', inputs['go_obo'], '--go-terms', inputs['go_terms'], '--task', task,
             '--output-dir', gg, '--expected-num-terms', count, '--duplicate-policy', 'replicate', '--include-part-of']
    if recipe.get('go_terms_key'): vocab += ['--go-terms-key', recipe['go_terms_key']]
    if recipe.get('allow_pickle_go_terms'): vocab += ['--allow-pickle-input']
    add('go_registry', 'scripts/build_gg_relations.py', vocab,
        [inputs['go_obo'], inputs['go_terms']], [gg / 'gg_relations_manifest.json', gg / 'go_registry.tsv'])
    add('weak_predictions', 'scripts/export_weak_graph_predictions.py',
        [*stage1, '--sample-seed', '1', '--sampler-seed', '1', '--diagnostic-eval-script', root / 'experiments/eval_weak_ind_test_detr_diagnostics.py',
         '--output-dir', weak, '--feature-dir', feature, '--go-registry', gg / 'go_registry.tsv',
         '--weak-external-prob-path', inputs['weak_external_prob'], '--rare-selector-scope', 'full_task',
         '--rare-go-topk', 512, '--rare-min-backbone-prob', 0,
         '--modelout-role', 'weak', '--modelout-decoder-prob-source', 'expert',
         '--modelout-topk-source', 'external_topk', '--modelout-external-prob-blend-alpha', 1.,
         '--pseudo-threshold', .5, '--save-dense-backbone', 'true', '--save-dense-modelout', 'true',
         '--require-anchor-modelout', 'true'],
        [*raw_train, inputs['weak_external_prob'], feature / 'representation_manifest.json',
         feature / 'protein_registry.csv', gg / 'go_registry.tsv'], [weak / 'weak_graph_predictions_manifest.json'])
    add('pp_neighbors', 'scripts/build_pp_relations_faiss.py',
        ['--feature-dir', feature, '--output-dir', graph / 'pp_relations', '--relation', 'all',
         '--kmax', recipe.get('knn_kmax', 200), '--backend', recipe.get('knn_backend', 'faiss')],
        [feature / 'representation_manifest.json'], [graph / 'pp_relations/pp_relations_manifest.json'])
    add('pp_edges', 'scripts/build_pp_edge_types.py',
        ['--feature-dir', feature, '--pp-relations-dir', graph / 'pp_relations', '--ppi-tsv', inputs['ppi_tsv'],
         '--output-dir', graph / 'pp_edge_types', '--similar-k', 100, '--weak-k', 100,
         '--similar-message-direction', 'neighbor-to-query', '--weak-message-direction', 'weak-to-core'],
        [inputs['ppi_tsv'], feature / 'protein_registry.csv', graph / 'pp_relations/pp_relations_manifest.json'],
        [graph / 'pp_edge_types/pp_edge_types_manifest.json'])
    # These manifests cover the full ontology and can point directly to BP's outputs.
    if not recipe.get('full_go_box_manifest'):
        add('full_ontology', 'scripts/nbs/prepare_boxsqel_full_ontology_for_nbs.py',
            ['--project-root', root, '--manifest', inputs['boxsqel_manifest'], '--parser-report', inputs['boxsqel_parser_report'],
             '--output-dir', full, '--artifact-selection', recipe.get('artifact_selection', 'best'),
             '--ontology-version', recipe.get('ontology_version', '2022')],
            [inputs['boxsqel_manifest'], inputs['boxsqel_parser_report'], inputs['boxsqel_checkpoint']],
            [full / 'boxsqel_full_ontology_manifest.json'])
    if not recipe.get('boxsqel_gg_relations_manifest'):
        add('ontology_relations', 'scripts/nbs/build_boxsqel_gg_relations.py',
            ['--project-root', root, '--normalized-go', inputs['normalized_go'], '--boxsqel-checkpoint', inputs['boxsqel_checkpoint'],
             '--parser-report', inputs['boxsqel_parser_report'], '--output-dir', full,
             '--ontology-version', recipe.get('ontology_version', '2022')],
            [inputs['normalized_go'], inputs['boxsqel_checkpoint'], inputs['boxsqel_parser_report']],
            [full / 'gg_boxsqel_relations_manifest.json'])
    add('task_box_alignment', 'scripts/nbs/prepare_go_boxsqel_for_nbs.py',
        ['--project-root', root, '--manifest', inputs['boxsqel_manifest'], '--parser-report', inputs['boxsqel_parser_report'],
         '--go-registry', gg / 'go_registry.tsv', '--output-dir', index / 'go_boxsqel_512',
         '--artifact-selection', recipe.get('artifact_selection', 'best')],
        [inputs['boxsqel_manifest'], inputs['boxsqel_checkpoint'], inputs['boxsqel_parser_report'], gg / 'go_registry.tsv'],
        [index / 'go_boxsqel_512/go_box_alignment_manifest.json'])
    add('gold', 'scripts/nbs/export_gold_protein_go_edges.py',
        ['--metadata-file', inputs['metadata_file'], '--protein-registry', feature / 'protein_registry.csv',
         '--go-registry', gg / 'go_registry.tsv', '--output-dir', graph / 'gold_annotations',
         '--task', task, '--mode', 'train', '--role', 'core', '--label-key', 'prop_annotations'],
        [inputs['metadata_file'], feature / 'protein_registry.csv', gg / 'go_registry.tsv'],
        [graph / 'gold_annotations/gold_annotations_manifest.json', graph / 'gold_annotations/gold_protein_go_edge_index.i32.npy'])
    add('inverted_index', 'scripts/nbs/build_go_protein_inverted_index.py',
        ['--project-root', root, '--weak-graph-manifest', weak / 'weak_graph_predictions_manifest.json',
         '--protein-registry', feature / 'protein_registry.csv', '--output-dir', index / 'go_protein_full_task_top512',
         '--gold-edge-index', graph / 'gold_annotations/gold_protein_go_edge_index.i32.npy'],
        [weak / 'weak_graph_predictions_manifest.json', feature / 'protein_registry.csv', graph / 'gold_annotations/gold_protein_go_edge_index.i32.npy'],
        [index / 'go_protein_full_task_top512/go_protein_inverted_index_manifest.json'])
    add('pp_sampling', 'scripts/nbs/build_pp_sampling_indices.py',
        ['--project-root', root, '--pp-manifest', graph / 'pp_edge_types/pp_edge_types_manifest.json',
         '--output-dir', index / 'pp_sampling'], [graph / 'pp_edge_types/pp_edge_types_manifest.json'],
        [index / 'pp_sampling/pp_sampling_indices_manifest.json'])
    add('external_inputs', 'scripts/nbs/prepare_nbs_ind_test_inputs.py',
        ['--project-root', root, '--task', task, '--mode', 'ind_test', '--metadata-file', inputs['metadata_file'],
         '--stage1-checkpoint', inputs['stage1_checkpoint'], '--stage1-model-config', inputs['stage1_model_config'],
         '--msa-index', inputs['ind_msa_index'], '--train-args-json', train_args, '--data-root', graph,
         '--representation-manifest', feature / 'representation_manifest.json',
         '--weak-graph-manifest', weak / 'weak_graph_predictions_manifest.json', '--go-registry', gg / 'go_registry.tsv',
         '--candidate-topk', 512, '--output-dir', external, '--cache-policy', 'reuse',
         '--faiss-backend', recipe.get('knn_backend', 'faiss'), *runtime],
        [inputs['stage1_checkpoint'], inputs['stage1_model_config'], inputs['metadata_file'], inputs['ind_msa_index'],
         feature / 'representation_manifest.json', weak / 'weak_graph_predictions_manifest.json', gg / 'go_registry.tsv'],
        [external / 'ind_test_input_manifest.json', external / 'protein_ids.txt'])
    return result


def bootstrap_config(recipe, root):
    template = resolve(root, TEMPLATE)
    config = deepcopy(read_json(template))
    paths = locations(recipe, root); graph = paths['graph_root']; inputs = input_paths(recipe, root)
    config['task'] = recipe['task']
    config.pop('v092_experiment', None)
    config.pop('runtime', None)
    config['data'] = dict(root=str(graph),
        representation_manifest='features/representation_manifest.json',
        weak_graph_predictions_manifest='weak_graph_predictions_full_task_top512/weak_graph_predictions_manifest.json',
        go_protein_inverted_index_manifest='nbs_indices/go_protein_full_task_top512/go_protein_inverted_index_manifest.json',
        pp_sampling_indices_manifest='nbs_indices/pp_sampling/pp_sampling_indices_manifest.json',
        full_go_box_manifest=str(graph / 'ontology/boxsqel_full_ontology_manifest.json'),
        boxsqel_gg_relations_manifest=str(graph / 'ontology/gg_boxsqel_relations_manifest.json'))
    # Existing graphs can point to their already prepared shared ontology;
    # absent overrides use the new task-local outputs produced above.
    for key in ('full_go_box_manifest', 'boxsqel_gg_relations_manifest'):
        if recipe.get(key): config['data'][key] = str(resolve(root, recipe[key]))
    config['go_boxsqel'].update(manifest=inputs['boxsqel_manifest'], parser_report=inputs['boxsqel_parser_report'],
        artifact_selection=recipe.get('artifact_selection', 'best'),
        alignment_manifest=str(graph / 'nbs_indices/go_boxsqel_512/go_box_alignment_manifest.json'))
    ft = config['full_task']
    ft['label_split'] = 'all_seen'
    for field in ('holdout_core_count', 'holdout_seed'):
        if field in recipe:
            if type(recipe[field]) is not int or recipe[field] < 0:
                raise ValueError('Invalid BP core split setting: ' + field)
            ft[field] = recipe[field]
    ft['neighbor_cache'] = str(paths['source_config'].parent / 'core_neighbors')
    ft['sampler']['cache_dir'] = str(paths['source_config'].parent / 'sampling_pools')
    ft.pop('v092_preset', None)
    ft['experiment_revision'] = 'v096-aspect-bootstrap-inputs-v1'
    ft['experiment_preset'] = 'bootstrap_configuration_only'
    config['bootstrap_provenance'] = {'schema': 'nbs-v096-aspect-bootstrap-v1',
        'kind': 'configuration_only_no_stage2_training_or_checkpoint',
        'task': recipe['task'], 'raw_recipe': deepcopy(recipe),
        'external_input_dir': str(paths['external_input_dir'])}
    return config


def check_source(config_path, task, root, *, deep=False, config=None):
    config_path = resolve(root, config_path)
    config = read_json(config_path) if config is None else config
    if config.get('task') != task:
        raise ValueError('Source config belongs to another task; refusing to relabel BP files as MF/CC')
    if config.get('full_task', {}).get('label_split', 'all_seen') not in (None, 'all_seen'):
        raise ValueError('Upstream preparation/calibration requires an original all_seen bootstrap config')
    data = config['data']; graph = resolve(root, data['root'])
    required = {'protein_registry': graph / 'features/protein_registry.csv',
                'go_registry': graph / 'gg_relations/go_registry.tsv'}
    for key in ('representation_manifest', 'weak_graph_predictions_manifest', 'go_protein_inverted_index_manifest', 'pp_sampling_indices_manifest'):
        required[key] = resolve(graph, data[key])
    for key in ('full_go_box_manifest', 'boxsqel_gg_relations_manifest'):
        required[key] = resolve(root, data[key])
    # Calibration and Stage2 load the task-to-ontology row mapping, not
    # the original BoxSquaredEL training checkpoint or parser inputs.
    required['go_boxsqel.alignment_manifest'] = resolve(root, config['go_boxsqel']['alignment_manifest'])
    missing = [{'asset': key, 'path': str(path)} for key, path in required.items() if not path.is_file()]
    issues = []
    for key in ('representation_manifest', 'weak_graph_predictions_manifest'):
        if required[key].is_file():
            content = read_json(required[key])
            actual = content.get('task')
            if actual != task: issues.append(f'{key} task={actual!r}, requested={task!r}')
            if key == 'weak_graph_predictions_manifest' and content.get('go_registry', {}).get('num_terms') != TASKS[task][1]:
                issues.append('Weak prediction GO width differs from this release fixed classifier axis')
    if required['go_registry'].is_file():
        with required['go_registry'].open(encoding='utf-8', newline='') as stream:
            records = list(csv.DictReader(stream, delimiter='\t'))
        if not records or 'namespace' not in records[0]:
            issues.append('GO registry must declare namespaces')
        elif any(row['namespace'] not in ('', TASKS[task][0]) for row in records):
            issues.append('GO registry contains another aspect namespace')
        if len(records) != TASKS[task][1]:
            issues.append('GO registry row count differs from this release fixed classifier axis')
        if records and ('go_idx' not in records[0] or any(row.get('go_idx') != str(index) for index, row in enumerate(records))):
            issues.append('GO registry go_idx must preserve contiguous classifier column order')
    report = {'task': task, 'source_config': str(config_path), 'missing': missing,
              'issues': issues, 'complete': not missing and not issues, 'deep_validated': False}
    if deep and report['complete']:
        old = Path.cwd()
        sys.path[:0] = [str(root), str(Path(root) / 'nbs_models/nbs_protein_go')]
        try:
            os.chdir(root)
            from nbs_pg.local_loader_v090 import build_latence_nbs_stores
            from nbs_pg.full_task_data_v090 import FullTaskDataV090
            reader = FullTaskDataV090(config, stores=build_latence_nbs_stores(config))
            report.update(deep_validated=True, num_proteins=reader.registry.num_proteins,
                          num_task_go=reader.num_task_go, feature_dim=reader.feature_dim)
        finally:
            os.chdir(old)
    return report


def check_external(input_dir, task, *, config=None, root=ROOT):
    """Audit the existing fixed-axis external cache without requiring raw data."""
    directory = Path(input_dir).resolve()
    names = ('ind_test_input_manifest.json', 'protein_ids.txt', 'ind_test_repr.f16.npy',
             'backbone_ind_test_prob.f16.npy', 'candidate_go_index.i32.npy',
             'candidate_edge_attr.f32.npy', 'test_core_neighbors.i32.npy', 'test_core_edge_attr.f32.npy')
    missing = [str(directory / name) for name in names if not (directory / name).is_file()]
    report = {'input_dir': str(directory), 'task': task, 'missing': missing,
              'issues': [], 'complete': False}
    if missing: return report
    manifest = read_json(directory / names[0]); issues = report['issues']
    if manifest.get('task') != task: issues.append('External cache belongs to another task')
    evidence = manifest.get('candidate_evidence', {})
    if evidence.get('selector_scope') != 'full_task' or evidence.get('expert_probability_used') is not False or evidence.get('label_hint_used') is not False:
        issues.append('External candidate evidence must be full_task without expert probabilities or label hints')
    expected = {
        'protein_ids.txt': manifest.get('protein_ids_file_sha256'),
        'ind_test_repr.f16.npy': manifest.get('representation', {}).get('sha256'),
        'backbone_ind_test_prob.f16.npy': manifest.get('base_probability', {}).get('sha256'),
        'candidate_go_index.i32.npy': evidence.get('go_index_sha256'),
        'candidate_edge_attr.f32.npy': evidence.get('edge_attr_sha256'),
        'test_core_neighbors.i32.npy': manifest.get('external_pp', {}).get('neighbor_index_sha256'),
        'test_core_edge_attr.f32.npy': manifest.get('external_pp', {}).get('edge_attr_sha256')}
    for filename, expected_hash in expected.items():
        if not expected_hash or digest(directory / filename) != expected_hash:
            issues.append('Missing/incorrect external file hash: ' + filename)
    ids = (directory / 'protein_ids.txt').read_text(encoding='utf-8').splitlines()
    if not ids or any(not name or name != name.strip() for name in ids) or len(set(ids)) != len(ids):
        issues.append('External protein IDs must be nonempty and unique')
    import numpy as np
    probability = np.load(directory / 'backbone_ind_test_prob.f16.npy', mmap_mode='r', allow_pickle=False)
    if probability.shape != (len(ids), TASKS[task][1]):
        issues.append('External probabilities have the wrong protein count or classifier width')
    if manifest.get('num_proteins') != len(ids): issues.append('External protein count differs from manifest')
    if config is not None:
        graph = resolve(root, config['data']['root'])
        representation = resolve(graph, config['data'].get('representation_manifest', 'features/representation_manifest.json'))
        signature = manifest.get('cache_signature', {})
        if representation.is_file() and signature.get('representation_manifest_sha256') != digest(representation):
            issues.append('External Stage1 representation provenance differs from the selected graph')
        go_registry = graph / 'gg_relations/go_registry.tsv'
        if go_registry.is_file() and signature.get('go_registry_sha256') != digest(go_registry):
            issues.append('External GO classifier order differs from the selected graph registry')
        weak_manifest = resolve(graph, config['data']['weak_graph_predictions_manifest'])
        if weak_manifest.is_file() and signature.get('weak_graph_manifest_sha256') != digest(weak_manifest):
            issues.append('External weak-graph candidate provenance differs from the selected graph')
    report['complete'] = not issues
    report['num_proteins'] = len(ids)
    return report


def recipe_report(recipe, root, python=sys.executable, *, training_only=False):
    steps = plan_commands(recipe, root, python)
    if training_only:
        steps = [step for step in steps if step['name'] != 'external_inputs']
    if recipe.get('graph_root'):
        config = bootstrap_config(recipe, root)
        paths = locations(recipe, root)
        report = check_source(paths['source_config'], recipe['task'], root, config=config)
        report['mode'] = 'existing_graph'
        if not training_only:
            report.update(external=check_external(paths['external_input_dir'], recipe['task'], config=config, root=root),
                external_build_command=next(step['command'] for step in steps if step['name'] == 'external_inputs'))
        return report
    generated = {path for step in steps for path in step['outputs']}
    external = {path for step in steps for path in step['requires'] if path not in generated}
    for key in ('full_go_box_manifest', 'boxsqel_gg_relations_manifest'):
        if recipe.get(key):
            external.add(str(resolve(root, recipe[key])))
    external = sorted(external)
    missing = [path for path in external if not Path(path).is_file()]
    return {'task': recipe['task'], 'mode': 'existing_graph' if recipe.get('graph_root') else 'raw_inputs',
        'source_config': str(locations(recipe, root)['source_config']),
        'missing_raw_assets': missing, 'complete_raw_assets': not missing,
        'steps': [{**step, 'missing_now': [p for p in step['requires'] if not Path(p).is_file()],
                   'outputs_exist': all(Path(p).is_file() for p in step['outputs']),
                   'shell_command': shlex.join(step['command'])} for step in steps]}


def execute_recipe(recipe, root, *, gpu, python, selected_steps=None, deep=False, training_only=False):
    paths = locations(recipe, root)
    if recipe.get('graph_root'):
        config = bootstrap_config(recipe, root)
        report = check_source(paths['source_config'], recipe['task'], root, deep=deep, config=config)
        if not report['complete']:
            raise ValueError('Existing graph is incomplete: ' + json.dumps(report, ensure_ascii=False))
        if training_only:
            atomic_json(paths['source_config'], config)
            return report
        if selected_steps is not None and set(selected_steps) != {'external_inputs'}:
            raise ValueError('Existing graph mode supports only --steps external_inputs; graph files are reused')
        external = check_external(paths['external_input_dir'], recipe['task'], config=config, root=root)
        if external['complete']:
            atomic_json(paths['source_config'], config)
            report['external'] = external
            return report
        if any((paths['external_input_dir'] / name).exists() for name in
               ('ind_test_input_manifest.json', 'protein_ids.txt', 'ind_test_repr.f16.npy', 'backbone_ind_test_prob.f16.npy')):
            raise ValueError('Existing external inputs are incomplete or differ; use a new external_input_dir: ' + json.dumps(external))
        # Complete the missing external cache before freezing raw_recipe in
        # bootstrap provenance. A failed preflight/build writes no source config.
        selected_steps = ['external_inputs']
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = gpu
    for key in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE'):
        env.pop(key, None)
    steps = plan_commands(recipe, root, python)
    chosen = {step['name'] for step in steps} if selected_steps is None else set(selected_steps)
    if training_only:
        chosen.discard('external_inputs')
    selected = [step for step in steps if step['name'] in chosen]
    produced = {path for step in selected for path in step['outputs']}
    needed = {path for step in selected for path in step['requires'] if path not in produced}
    if selected_steps is None:
        for key in ('full_go_box_manifest', 'boxsqel_gg_relations_manifest'):
            if recipe.get(key):
                needed.add(str(resolve(root, recipe[key])))
    missing_raw = sorted(path for path in needed if not Path(path).is_file())
    missing_scripts = [step['command'][1] for step in selected if not Path(step['command'][1]).is_file()]
    if missing_raw or missing_scripts:
        raise FileNotFoundError('Preflight failed before any GPU/export work: ' + json.dumps(
            {'missing_raw_assets': missing_raw, 'missing_scripts': missing_scripts}, ensure_ascii=False))
    hash_cache = {}
    def file_hash(path):
        path = str(path)
        if path not in hash_cache: hash_cache[path] = digest(path)
        return hash_cache[path]
    for step in steps:
        if step['name'] not in chosen: continue
        missing = [path for path in step['requires'] if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(f"{step['name']} requires actual assets: " + json.dumps(missing, ensure_ascii=False))
        command = step['command']
        if not Path(command[1]).is_file(): raise FileNotFoundError(command[1])
        identity = {'command': command, 'script_sha256': file_hash(command[1]),
                    'inputs': {path: file_hash(path) for path in step['requires']}}
        receipt = paths['source_config'].parent / 'upstream_receipts' / (step['name'] + '.json')
        if receipt.exists():
            previous = read_json(receipt)
            if previous.get('identity') != identity:
                raise ValueError('Existing upstream step has different inputs: ' + step['name'])
            if any(not Path(p).is_file() or digest(p) != previous.get('outputs', {}).get(p) for p in step['outputs']):
                raise ValueError('Existing upstream output changed or is incomplete: ' + step['name'])
            print('[reuse verified] ' + step['name'], flush=True)
            continue
        if any(Path(p).exists() for p in step['outputs']):
            raise FileExistsError('Existing output without this recipe receipt: ' + step['name'] +
                                  '; use graph_root for an audited complete existing graph or a new output_root')
        print('[build ' + step['name'] + '] ' + shlex.join(command), flush=True)
        subprocess.run(command, cwd=root, env=env, check=True)
        if any(not Path(p).is_file() for p in step['outputs']):
            raise RuntimeError('Builder did not produce all promised outputs: ' + step['name'])
        atomic_json(receipt, {'identity': identity, 'outputs': {p: digest(p) for p in step['outputs']}})
    if selected_steps is not None:
        if recipe.get('graph_root'):
            config = bootstrap_config(recipe, root)
            external = check_external(paths['external_input_dir'], recipe['task'], config=config, root=root)
            if not external['complete']:
                raise ValueError('External inputs failed validation; source config was not frozen: ' + json.dumps(external))
            atomic_json(paths['source_config'], config)
            return {'task': recipe['task'], 'source_config': str(paths['source_config']),
                    'complete': True, 'external': external}
        return {'task': recipe['task'], 'completed_steps': [s for s in STEPS if s in chosen],
                'source_config_created': False}
    config = bootstrap_config(recipe, root)
    report = check_source(paths['source_config'], recipe['task'], root, deep=deep, config=config)
    if not report['complete']: raise ValueError('Built graph failed input checks: ' + json.dumps(report))
    if not training_only:
        report['external_input_dir'] = str(paths['external_input_dir'])
        report['external'] = check_external(paths['external_input_dir'], recipe['task'], config=config, root=root)
        if not report['external']['complete']:
            raise ValueError('Built external inputs failed validation: ' + json.dumps(report['external']))
    atomic_json(paths['source_config'], config)
    return report


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('action', choices=('template', 'plan', 'check', 'build'))
    result.add_argument('--task', required=True, choices=sorted(TASKS))
    source = result.add_mutually_exclusive_group(required=True)
    source.add_argument('--recipe', type=Path)
    source.add_argument('--source-config', type=Path, help='Existing actual target-aspect all_seen configuration; check/plan only')
    result.add_argument('--project-root', type=Path, default=ROOT)
    result.add_argument('--python', default=sys.executable)
    result.add_argument('--gpu', default='0', help='One physical GPU/UUID; children see it as cuda:0')
    result.add_argument('--steps', nargs='+', choices=STEPS, help='Optional subset in dependency order; bootstrap emitted only after a complete build')
    result.add_argument('--stage1-checkpoint', type=Path, help='template only: actual task-specific Stage1 checkpoint')
    result.add_argument('--graph-root', type=Path, help='template only: reuse a complete target-aspect standard graph')
    result.add_argument('--external-input-dir', type=Path, help='template only: existing or intended external inference input directory')
    result.add_argument('--input-dir', type=Path, help='check/plan with --source-config: also audit this external inference cache')
    result.add_argument('--training-only', action='store_true', help='Prepare or verify all training inputs without building the separate ind_test evaluation cache')
    result.add_argument('--deep', action='store_true', help='Load/audit actual graph arrays and consumer contracts after shallow checks')
    result.add_argument('--report', type=Path, help='Optional JSON result; refusing conflicting existing reports')
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    root = args.project_root.resolve(strict=True)
    if not re.fullmatch(r'[^,\s]+', args.gpu) or args.gpu == '-1':
        raise ValueError('--gpu must identify one physical GPU or UUID')
    if args.action != 'template' and any(getattr(args, field) is not None for field in ('stage1_checkpoint', 'graph_root', 'external_input_dir')):
        raise ValueError('--stage1-checkpoint/--graph-root/--external-input-dir are template options; later actions read the frozen recipe')
    if args.training_only and (args.steps or args.action == 'template' or args.input_dir):
        raise ValueError('--training-only is a complete training-input operation; omit --steps and --input-dir')
    if args.source_config:
        if args.action not in ('check', 'plan') or args.steps:
            raise ValueError('--source-config supports check/plan only')
        report = check_source(args.source_config, args.task, root, deep=args.deep)
        config = read_json(resolve(root, args.source_config))
        external = args.input_dir or config.get('bootstrap_provenance', {}).get('external_input_dir')
        if not args.training_only and external is not None:
            report['external'] = check_external(resolve(root, external), args.task, config=config, root=root)
    elif args.action == 'template':
        recipe = recipe_template(args.task)
        if args.stage1_checkpoint:
            recipe['inputs']['stage1_checkpoint'] = str(resolve(root, args.stage1_checkpoint))
        if args.graph_root:
            recipe['graph_root'] = str(resolve(root, args.graph_root))
            graph = Path(recipe['graph_root'])
            shared = root / 'outputs/latence_nbs/ontology/go_2022/boxsqel_full'
            for key, name in [('full_go_box_manifest', 'boxsqel_full_ontology_manifest.json'),
                              ('boxsqel_gg_relations_manifest', 'gg_boxsqel_relations_manifest.json')]:
                if not (graph / 'ontology' / name).is_file() and (shared / name).is_file():
                    recipe[key] = str(shared / name)
        if args.external_input_dir:
            recipe['external_input_dir'] = str(resolve(root, args.external_input_dir))
        atomic_json(args.recipe, recipe)
        print(str(args.recipe.resolve()))
        return 0
    else:
        recipe = load_recipe(args.recipe, args.task)
        if args.action == 'build':
            report = execute_recipe(recipe, root, gpu=args.gpu, python=args.python,
                                    selected_steps=args.steps, deep=args.deep, training_only=args.training_only)
        else:
            report = recipe_report(recipe, root, args.python, training_only=args.training_only)
            if recipe.get('graph_root') and args.deep and report.get('complete'):
                report.update(check_source(locations(recipe, root)['source_config'], args.task, root,
                    deep=True, config=bootstrap_config(recipe, root)))
    if args.report: atomic_json(args.report, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.action == 'check':
        if report.get('complete') is False or report.get('complete_raw_assets') is False or report.get('external', {}).get('complete') is False:
            return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
