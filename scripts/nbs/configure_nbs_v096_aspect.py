#!/usr/bin/env python3
"""Assemble MF/CC scratch training from task data and an actual BP v096 config.

No checkpoint is read. The complete BP full_task block is copied, including
fanouts, dropout and optimizer settings. Only ESM width and task-local cache
paths are replaced; all trainable Stage2 parameters start from scratch.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.nbs.run_nbs_v094 import atomic_json

REVISION = '0.9.6-esm-penultimate-r1'
SCHEMA = 'nbs-v096-aspect-config-v1'
ASPECTS = {'mf': 'MFO', 'cc': 'CCO'}
DEFAULT_REFERENCE = ROOT / 'outputs/latence_nbs_experiments/v096/esm_penultimate_single12800_scratch/resolved_config.json'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def resolve(path, root=ROOT):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (Path(root) / path).resolve()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def normalized_protocol(ft):
    """Only task-dependent file locations and ESM width may vary from BP."""
    value = deepcopy(ft)
    value.pop('neighbor_cache', None)
    value.get('sampler', {}).pop('cache_dir', None)
    value.get('model', {}).pop('esm_dim', None)
    return value


def validate_reference(config):
    if config.get('task') != 'bp' or config.get('release_version') != '0.9.6' or config.get('model_version') != '0.9.6':
        raise ValueError('Reference must be the actual BP v096 resolved_config.json')
    ft = config.get('full_task', {})
    if ft.get('experiment_revision') != REVISION or ft.get('initialization') != {'mode': 'fresh'}:
        raise ValueError('Reference must be the v096 r1 computational implementation trained from scratch')
    if (ft.get('expected_world_size') != 1 or ft.get('weak_batch', 0) + ft.get('core_batch', 0) != 12800
            or ft.get('accumulation_steps') != 2):
        raise ValueError('Reference must use the single-GPU effective batch 12800 protocol')
    if ft.get('model', {}).get('output_strategy') != 'shared_direct' or ft['model'].get('encoder_variant') != 'hetero_tuned':
        raise ValueError('Reference must use the v096 shared scorer and hetero_tuned encoder')
    if ft['model'].get('esm_gate_init') != 0.:
        raise ValueError('The installed v096 worker requires esm_gate_init=0')
    for field in ('scheduler', 'optimizer', 'loss', 'sampler', 'learning_rate', 'epochs', 'precision'):
        if field not in ft:
            raise ValueError('BP reference is incomplete: full_task.' + field)
    return ft


def validate_esm_manifest(manifest, task):
    if manifest.get('schema') != 'latence-esm-penultimate-v096-v1' or manifest.get('complete') is not True:
        raise ValueError('A complete v096 ESM penultimate manifest is required')
    dim, segments = manifest.get('feature_dim'), manifest.get('segments')
    if type(dim) is not int or dim < 1 or not isinstance(segments, list) or not segments:
        raise ValueError('ESM cache needs a positive feature_dim and explicit classifier segments')
    width = 0
    for segment in segments:
        observed = str(segment.get('aspect', '')).upper()
        observed = {'MF': 'MFO', 'CC': 'CCO', 'BP': 'BPO'}.get(observed, observed)
        if observed != ASPECTS[task]:
            raise ValueError(f'ESM classifier aspect {observed!r} does not match {task}')
        if type(segment.get('dim')) is not int or segment['dim'] < 1:
            raise ValueError('Every ESM segment needs its real hidden width')
        width += segment['dim']
    if width != dim:
        raise ValueError('ESM segment widths do not match feature_dim')
    return dim


def configure(task, source_config_path, dataset_manifest_path, esm_manifest_path, work_dir,
              *, reference_config_path=DEFAULT_REFERENCE, project_root=ROOT,
              evaluation_input_dir=None, metadata_file=None):
    task = str(task).lower()
    if task not in ASPECTS:
        raise ValueError('This additive training entrypoint supports mf or cc')
    root = Path(project_root).resolve()
    source_path = resolve(source_config_path, root)
    dataset_path = resolve(dataset_manifest_path, root)
    esm_path = resolve(esm_manifest_path, root)
    reference_path = resolve(reference_config_path, root)
    work = resolve(work_dir, root)
    source, dataset, esm, reference = [read_json(p) for p in (source_path, dataset_path, esm_path, reference_path)]
    reference_ft = validate_reference(reference)
    if source.get('task') != task or dataset.get('task') != task:
        raise ValueError('Source configuration, unified dataset and requested task must agree')
    if dataset.get('schema') != 'nbs-weak-dataset-v094-r1' or dataset.get('complete') is not True:
        raise ValueError('Use a complete same-task v094 unified dataset')
    source_sha = digest(source_path)
    bootstrap = dataset.get('source_config', {})
    # A real existing task run can supply data paths too; its immutable unified
    # dataset must match. Never fabricate a previous v094/v095 training history.
    old_manifest = source.get('data', {}).get('unified_dataset_manifest')
    if old_manifest:
        if digest(resolve(old_manifest, root)) != digest(dataset_path):
            raise ValueError('Existing task source points to a different unified dataset')
    elif bootstrap.get('sha256') != source_sha:
        raise ValueError('Unified dataset was not built from this bootstrap source configuration')
    for field, default in (('holdout_core_count', 0), ('holdout_seed', 8080)):
        if source.get('full_task', {}).get(field, default) != reference_ft.get(field, default):
            raise ValueError('Task dataset core split differs from BP reference: ' + field)
    dim = validate_esm_manifest(esm, task)
    config = deepcopy(source)
    config.pop('runtime', None)
    for key in list(config):
        if key.startswith('v0') and key.endswith('_experiment'):
            config.pop(key)
    config['task'] = task
    config['release_version'] = config['model_version'] = '0.9.6'
    config.setdefault('data', {}).update(unified_dataset_manifest=str(dataset_path),
        esm_features_manifest=str(esm_path), esm_features_manifest_sha256=digest(esm_path))
    config.setdefault('stage', {}).update(name='nbs_v096_esm_penultimate', freeze_first_stage_backbone=True,
        freeze_esm_classifier=True, use_expert_probability_in_forward=False, effective_candidate_topk=16)
    # Copy the actual v096 training contract, not an approximation using only
    # the public profile's partial fields. This retains all BP fanouts/dropout.
    ft = deepcopy(reference_ft)
    if ft.get('label_split') != 'unified_dataset':
        raise ValueError('BP reference must use the same unified_dataset supervision split')
    if ft.get('development'):
        raise ValueError('BP reference contains a task-specific development manifest; explicit target adaptation is required')
    cache_root = root / 'outputs/latence_nbs_experiments/v096' / (task + '_graph_cache')
    ft['neighbor_cache'] = str(cache_root / 'core_neighbors')
    ft['sampler']['cache_dir'] = str(cache_root / 'sampled_pools')
    ft['model']['esm_dim'] = dim
    if normalized_protocol(ft) != normalized_protocol(reference_ft):
        raise AssertionError('Unexpected difference from BP optimization protocol')
    config['full_task'] = ft
    config['supervision_contract'] = deepcopy(reference.get('supervision_contract', source.get('supervision_contract', {})))
    config['v096_experiment'] = dict(revision=REVISION, source_config_sha256=source_sha,
        unified_dataset_manifest_sha256=digest(dataset_path), esm_manifest_sha256=digest(esm_path),
        reused_dataset_version='0.9.4', strict_pipeline_zero_shot=False,
        feature_source='ESM2ResNet.output_layer[0] input, frozen eval')
    config['v096_aspect_training'] = dict(schema=SCHEMA, task=task, initialization='fresh_no_checkpoint',
        reference_config=str(reference_path), reference_config_sha256=digest(reference_path),
        reference_task='bp', normalized_protocol_sha256=hashlib.sha256(json.dumps(
            normalized_protocol(ft), sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
        permitted_differences=['full_task.neighbor_cache', 'full_task.sampler.cache_dir', 'full_task.model.esm_dim'],
        source_config=str(source_path), source_kind=source.get('source_kind',
            source.get('bootstrap_provenance', {}).get('kind', 'configuration_only')),
        source_checkpoint_loaded=False)
    if evaluation_input_dir is not None:
        config['v096_aspect_training']['evaluation'] = dict(
            input_dir=str(resolve(evaluation_input_dir, root)),
            metadata_file=str(resolve(metadata_file, root)) if metadata_file is not None else None)
    destination = work.with_name(work.name + '_config') / 'training_config.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if read_json(destination) != config:
            raise ValueError('Existing MF/CC training configuration differs; choose a new work directory')
    else:
        atomic_json(destination, config)
    return destination


def validate_frozen(config, task):
    if config.get('task') != task or config.get('release_version') != '0.9.6' or config.get('model_version') != '0.9.6':
        raise ValueError('The requested task and saved v096 run differ')
    ft = config.get('full_task', {})
    metadata = config.get('v096_aspect_training', {})
    if ft.get('initialization') != {'mode': 'fresh'} or metadata.get('schema') != SCHEMA or metadata.get('task') != task:
        raise ValueError('Use this task entrypoint\'s own scratch run configuration')
    actual = hashlib.sha256(json.dumps(normalized_protocol(ft), sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if actual != metadata.get('normalized_protocol_sha256'):
        raise ValueError('Frozen MF/CC training protocol changed')
    return config
