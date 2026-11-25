#!/usr/bin/env python3
"""MF/CC v096 scratch training with the complete actual BP training protocol.

Task data and GO axes are independent. New runs copy configuration only; no
BP/v094/v095 checkpoint is loaded. Same-run resume restores its own checkpoint.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.nbs import run_nbs_v096 as base
from scripts.nbs.configure_nbs_v096_aspect import (DEFAULT_REFERENCE, configure,
    read_json, resolve, validate_frozen, validate_reference)

_ORIGINAL_PARSER = base.parser
DEFAULT_METADATA = _ORIGINAL_PARSER().get_default('metadata_file')
NEW_ACTIONS = {'build', 'prepare', 'smoke', 'train'}
OLD_ACTIONS = {'resume', 'evaluate', 'predict-go'}


def parser():
    p = _ORIGINAL_PARSER()
    p.description = __doc__
    p.add_argument('--task', required=True, choices=('mf', 'cc'))
    p.add_argument('--source-config', type=Path, help='Same-task bootstrap or existing task configuration; no weights')
    p.add_argument('--reference-config', type=Path, default=DEFAULT_REFERENCE,
                   help='Actual BP v096 scratch resolved_config.json; entire training protocol is inherited')
    p.set_defaults(source_work_dir=None, work_dir=None, dataset_dir=None, esm_manifest=None,
                   input_dir=None, metadata_file=None, epochs=None)
    replacements = {
        'init_from': argparse.SUPPRESS,
        'source_work_dir': argparse.SUPPRESS,
        'learning_rate': 'Optional assertion of BP reference peak LR; cannot change it',
        'precision': 'Optional assertion of BP reference precision; cannot change it',
        'epochs': 'Optional assertion of BP reference fixed horizon; use --stop-epoch for an earlier stop',
        'work_dir': 'Independent task run directory; default v096/{task}_esm_penultimate_single12800_scratch',
        'dataset_dir': 'Task v094 unified dataset directory; default v096/{task}_dataset',
        'esm_manifest': 'Frozen task ESM cache; fresh default latence_esm_v096/{task}_penultimate/manifest.json',
        'input_dir': 'Task evaluation input; fresh default {task}_shared_full_task_top512_v096; saved path reused later',
        'metadata_file': 'Evaluation metadata; fresh path is saved and reused by evaluation',
    }
    for action in p._actions:
        if action.dest in replacements:
            action.help = replacements[action.dest]
    return p


def fill_paths(args):
    task = args.task
    defaults = {
        'source_config': ROOT / f'outputs/latence_nbs_experiments/v096/{task}_source/resolved_config.json',
        'dataset_dir': ROOT / f'outputs/latence_nbs_experiments/v096/{task}_dataset',
        'esm_manifest': ROOT / f'outputs/latence_esm_v096/{task}_penultimate/manifest.json',
        'work_dir': ROOT / f'outputs/latence_nbs_experiments/v096/{task}_esm_penultimate_single12800_scratch',
        'input_dir': ROOT / f'outputs/latence_nbs_eval/{task}_shared_full_task_top512_v096',
    }
    for name, default in defaults.items():
        value = getattr(args, name)
        # Frozen-run commands must not send a replacement ESM manifest through
        # the inherited CLI; their saved config already binds the cache.
        if name == 'esm_manifest' and args.action in OLD_ACTIONS:
            if value is not None:
                raise ValueError('Resume/evaluation use the saved ESM manifest; omit --esm-manifest')
            continue
        setattr(args, name, resolve(value) if value is not None else default)
    args.reference_config = resolve(args.reference_config)
    args.metadata_file = resolve(args.metadata_file if args.metadata_file is not None else DEFAULT_METADATA)
    for name in ('go_ids_file', 'ontology_file', 'output_dir'):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, resolve(value))
    return args


def _argv(args):
    result = [args.action]
    for name, value in vars(args).items():
        if name != 'action' and value is not None:
            result.extend(['--' + name.replace('_', '-'), str(value)])
    return result


def main(argv=None):
    args = parser().parse_args(sys.argv[1:] if argv is None else argv)
    if args.init_from is not None or args.source_work_dir is not None:
        raise ValueError('Task scratch runs accept --source-config only and never --init-from/--source-work-dir')
    explicit_input, explicit_metadata = args.input_dir is not None, args.metadata_file is not None
    args = fill_paths(args)
    if args.action in NEW_ACTIONS:
        ft = validate_reference(read_json(args.reference_config))
        if args.epochs is not None and args.epochs != ft['epochs']:
            raise ValueError('epochs differs from BP reference; use --stop-epoch to stop earlier')
        args.epochs = ft['epochs']
        for field in ('learning_rate', 'precision'):
            value = getattr(args, field)
            if value is not None and value != ft[field]:
                raise ValueError(field + ' differs from BP reference')
    elif args.action in OLD_ACTIONS:
        if args.learning_rate is not None or args.precision is not None:
            raise ValueError('Resume/evaluation restore the saved learning rate and precision')
        config = validate_frozen(read_json(args.work_dir / 'resolved_config.json'), args.task)
        saved_evaluation = config['v096_aspect_training'].get('evaluation', {})
        if not explicit_input and saved_evaluation.get('input_dir'):
            args.input_dir = resolve(saved_evaluation['input_dir'])
        if not explicit_metadata and saved_evaluation.get('metadata_file'):
            args.metadata_file = resolve(saved_evaluation['metadata_file'])
        if args.epochs is not None and args.epochs != config['full_task']['epochs']:
            raise ValueError('epochs differs from the frozen task run')
        args.epochs = config['full_task']['epochs']
    else:
        # check/help need neither production input data nor a BP run directory.
        args.epochs = args.epochs or 200
    if args.action in ('evaluate', 'predict-go'):
        manifest = read_json(args.input_dir / 'ind_test_input_manifest.json')
        if manifest.get('task') != args.task:
            raise ValueError('Evaluation input manifest belongs to another task: ' + str(args.input_dir))

    def configure_aspect(parsed):
        return configure(parsed.task, parsed.source_config,
            parsed.dataset_dir / 'unified_dataset_manifest.json', parsed.esm_manifest, parsed.work_dir,
            reference_config_path=parsed.reference_config,
            evaluation_input_dir=parsed.input_dir, metadata_file=parsed.metadata_file)

    # All changes are process-local. Computational worker identity, BP files
    # and hashes remain intact, so existing BP checkpoints can still resume.
    original_parser, original_configure = base.parser, base.configure
    try:
        base.parser = parser
        base.configure = configure_aspect
        # Preserve the original resource lock: different runs may share the
        # same external-input cache even when their work directories differ.
        return base.main(_argv(args))
    finally:
        base.parser, base.configure = original_parser, original_configure


if __name__ == '__main__':
    main()
