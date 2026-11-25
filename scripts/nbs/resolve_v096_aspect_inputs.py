#!/usr/bin/env python3
"""Derive the target input recipe using the active BP run and Stage1 producers."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

try:
    from .prepare_v096_aspect_inputs import ROOT, atomic_json, read_json, recipe_template
except ImportError:
    from prepare_v096_aspect_inputs import ROOT, atomic_json, read_json, recipe_template


def local(root, value):
    """Keep the recorded mount when available, otherwise recognize checkout-relative assets."""
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        return root / path
    if not path.exists():
        for i, part in enumerate(path.parts):
            if part in {'outputs', 'data', 'esm_models'}:
                rebased = root.joinpath(*path.parts[i:])
                if rebased.exists():
                    return rebased
    return path


def map_names(tail, task):
    def replace(match):
        token = match.group()
        mapped = {'bp': task, 'bpo': task + 'o',
                  'biological_process': {'mf': 'molecular_function', 'cc': 'cellular_component'}[task]}[token.lower()]
        return mapped.upper() if token.isupper() else mapped
    mapped = re.sub(r'(?<![A-Za-z0-9])(?:biological_process|bpo|bp)(?![A-Za-z0-9])',
                    replace, tail, flags=re.I)
    return mapped


def counterpart(root, path, task):
    if not path:
        return None
    path = Path(path)
    base = root if path.is_relative_to(root) else Path(path.anchor)
    tail = str(path.relative_to(base))
    mapped = map_names(tail, task)
    if mapped == tail:
        return None
    full = local(root, base / mapped)
    if full.exists():
        return full
    # A BP-named archive may contain all three task files. Prefer the analogous
    # complete path, then try changing only the nearest task-specific components.
    parts = list(Path(tail).parts)
    for i in reversed(range(len(parts))):
        replacement = map_names(parts[i], task)
        if replacement != parts[i]:
            parts[i] = replacement
            candidate = local(root, base.joinpath(*parts))
            if candidate.exists():
                return candidate
    return full


def first_file(*paths):
    return next((p for p in paths if p and p.is_file()), None)


def json_if(path):
    return read_json(path) if path and path.is_file() else {}


def named_manifest(path, task):
    data = json_if(path)
    if data and data.get('task') != task:
        raise ValueError(f'Expected {task} in {path}, found {data.get("task")!r}')
    return data


def snapshot(root, dataset):
    if not dataset:
        return None
    data = json_if(dataset)
    value = data.get('files', {}).get('source_config_snapshot') or data.get('source_config', {}).get('path')
    if not value:
        return None
    path = Path(value)
    return first_file(local(root, dataset.parent / path), local(root, path))


def source_and_dataset(root, task, ref):
    base = root / 'outputs/latence_nbs_experiments/v096'
    dataset_default = base / f'{task}_dataset'
    dataset_env = os.getenv('V096_DATASET_DIR')
    source_env = os.getenv('V096_SOURCE_CONFIG')
    source_default = base / f'{task}_source/resolved_config.json'
    bp_dataset = local(root, ref['data'].get('unified_dataset_manifest'))
    mapped_dataset = counterpart(root, bp_dataset, task)
    dataset = first_file(local(root, dataset_env) / 'unified_dataset_manifest.json' if dataset_env else None,
                         mapped_dataset, dataset_default / 'unified_dataset_manifest.json')
    if dataset_env:
        dataset = local(root, dataset_env) / 'unified_dataset_manifest.json'
    bp_snapshot = snapshot(root, bp_dataset)
    # The public scratch profiles do not put "bp" in every work directory name.
    # Reuse an unlabelled directory only through an explicit config or a task manifest.
    source = local(root, source_env) if source_env else first_file(
        source_default, counterpart(root, bp_snapshot, task), snapshot(root, dataset))
    if source_env and not source.is_file():
        raise FileNotFoundError(f'V096_SOURCE_CONFIG={source}')
    if source and source.is_file():
        config = named_manifest(source, task)
        if not dataset_env and config.get('data', {}).get('unified_dataset_manifest'):
            dataset = local(root, config['data']['unified_dataset_manifest'])
    if dataset and dataset.is_file():
        named_manifest(dataset, task)
    return source or source_default, dataset.parent if dataset else dataset_default, bp_snapshot


def matching_decoder_variant(task, candidate, bp_args):
    args = json_if(candidate.parent / 'args.json')
    if args.get('task') != task:
        return False
    keys = {key for key in bp_args if key.startswith(('query_decoder_', 'selector_', 'lambda_', 'anchor_', 'true_asl_'))}
    mandatory = {'query_decoder_logit_base_mode', 'query_decoder_topk_source', 'query_decoder_mode', 'selector_static_source'}
    if not mandatory <= keys or any(args.get(k) != bp_args[k] for k in keys):
        return False
    # Compare the actual exp_train teacher, along with the decoder/selector args.
    teacher = str(bp_args.get('pseudo_prob_path') or '')
    return bool(teacher and map_names(teacher, task) != teacher and str(args.get('pseudo_prob_path')) == map_names(teacher, task))


def checkpoint(root, task, bp_graph, bp_checkpoint, target_checkpoint, graph_ready, bp_args):
    variable = task.upper() + '_STAGE1'
    explicit = os.getenv(variable)
    if explicit:
        selected = local(root, explicit)
        if not selected.is_file():
            raise FileNotFoundError(f'{variable}={selected}')
        if target_checkpoint and target_checkpoint.is_file() and not selected.samefile(target_checkpoint):
            raise ValueError(f'{variable} differs from the checkpoint recorded by the existing {task} graph: {target_checkpoint}')
        return selected
    # A target graph's own producer is authoritative: external_inputs checks its checkpoint hash.
    if target_checkpoint:
        return target_checkpoint
    exact = counterpart(root, bp_checkpoint, task)
    run_store = root / 'outputs/weak_exp_train_detr'
    if bp_graph.parent.name.startswith('epoch'):
        epoch = re.fullmatch(r'epoch(\d+)', bp_graph.parent.name)
        graph_tag = counterpart(root, bp_graph.parent.parent, task)
    else:
        epoch = graph_tag = None
    if bp_checkpoint is None and epoch is None:
        if graph_ready:
            return None
        raise ValueError(f'BP records no Stage1 checkpoint or epoch for {bp_graph}; specify only {variable}.')
    name = bp_checkpoint.name if bp_checkpoint else f'weak_detr_decoder_epoch{epoch[1]}.pt'
    standard_tag = task + '_weak_detr_v3_expert_prob'
    tag = graph_tag.name if graph_tag else standard_tag + '_warmstart340_to400'
    canonical = run_store / tag / name
    matched = first_file(exact, canonical)
    if matched:
        return matched
    # Check the same filename/epoch, never "latest"; only the documented Stage1
    # expert family has a second standard run tag (without the warmstart suffix).
    expected = exact or canonical
    if re.fullmatch(r'weak_detr_decoder_epoch\d+\.pt', name) and (
            expected.parent.name == standard_tag or expected.parent.name.startswith(standard_tag + '_')):
        candidates = set()
        for folder in (run_store, expected.parent.parent):
            if folder.is_dir():
                candidates.update(p.resolve() for p in folder.glob(standard_tag + '*/' + name)
                                  if p.is_file() and (p.parent.name == standard_tag or p.parent.name.startswith(standard_tag + '_')))
        if len(candidates) == 1:
            only = next(iter(candidates))
            suffix = only.parent.name[len(standard_tag):]
            neutral_tag = re.fullmatch(r'_(?:run|seed|replicate)?[-_]?\d+(?:[-_]\d+)*', suffix)
            if not suffix or (neutral_tag and matching_decoder_variant(task, only, bp_args)):
                print(f'{task.upper()} Stage1: using {only} (same expert family and saved epoch).', file=sys.stderr)
                return only
        if candidates and not graph_ready:
            options = '\n  '.join(map(str, sorted(candidates)))
            raise ValueError(f'No exact {task} Stage1 counterpart at {expected}. Select the intended {variable} from:\n  {options}')
    return expected


def stage_args(root, representation, weak, ckpt):
    if not ckpt:
        return None, {}
    sources = [representation.get('train_args_source')]
    sources.extend(weak.get('checkpoint', {}).get('training_config_sources', [])
                   if isinstance(weak.get('checkpoint'), dict) else [])
    paths = [local(root, p) for p in sources if isinstance(p, str) and p.endswith('.json')]
    path = first_file(*paths, ckpt.parent / 'args.json', ckpt.parent.parent / 'args.json')
    return path, json_if(path)


def get_checkpoint(root, representation, weak):
    a = representation.get('checkpoint')
    b = weak.get('checkpoint')
    if isinstance(a, dict):
        a = a.get('path')
    if isinstance(b, dict):
        b = b.get('path')
    return local(root, a or b)


def derive(task, root, reference):
    ref = named_manifest(reference, 'bp')
    source, dataset_dir, original = source_and_dataset(root, task, ref)
    bp = named_manifest(original, 'bp') if original else ref
    data = bp['data']
    graph = local(root, data['root'])
    target = named_manifest(source, task)
    target_data = target.get('data', {})
    recipe = recipe_template(task)
    recipe.pop('notes', None)
    inputs = recipe['inputs']
    recipe.update(source_config=str(source), dataset_dir=str(dataset_dir),
                  holdout_core_count=ref.get('full_task', {}).get('holdout_core_count', 0),
                  holdout_seed=ref.get('full_task', {}).get('holdout_seed', 8080))
    target_graph = local(root, target_data.get('root')) or counterpart(root, graph, task)
    def graph_read(directory, spec, key, default, aspect=None):
        if not directory:
            return {}
        path = local(root, directory / spec.get(key, default))
        return named_manifest(path, aspect) if aspect else json_if(path)
    def graph_sources(directory, spec, aspect):
        return (graph_read(directory, spec, 'representation_manifest', 'features/representation_manifest.json', aspect),
                graph_read(directory, spec, 'weak_graph_predictions_manifest',
                           'weak_graph_predictions_full_task_top512/weak_graph_predictions_manifest.json', aspect))
    bp_rep, bp_weak = graph_sources(graph, data, 'bp')
    target_rep, target_weak = graph_sources(target_graph, target_data, task)
    def complete_graph(directory, representation, weak):
        return directory and representation and weak and all((directory / name).is_file() for name in (
            'nbs_indices/go_protein_full_task_top512/go_protein_inverted_index_manifest.json',
            'nbs_indices/pp_sampling/pp_sampling_indices_manifest.json',
            'nbs_indices/go_boxsqel_512/go_box_alignment_manifest.json'))
    ready = bool(target or complete_graph(target_graph, target_rep, target_weak))
    bp_ckpt = get_checkpoint(root, bp_rep, bp_weak)
    target_ckpt = get_checkpoint(root, target_rep, target_weak)
    bp_args_path, bp_args = stage_args(root, bp_rep, bp_weak, bp_ckpt)
    selected = checkpoint(root, task, graph, bp_ckpt, target_ckpt, ready, bp_args)
    if not ready and selected and selected.is_file():
        epoch = re.fullmatch(r'weak_detr_decoder_epoch(\d+)\.pt', selected.name)
        if epoch:
            alternative = root / 'outputs/latence_nbs' / selected.parent.name / ('epoch' + epoch[1]) / task
            if alternative != target_graph:
                rep, weak = graph_sources(alternative, {}, task)
                origin = get_checkpoint(root, rep, weak)
                if complete_graph(alternative, rep, weak) and origin and origin.is_file() and selected.samefile(origin):
                    target_graph, target_rep, target_weak, ready = alternative, rep, weak, True
    if ready and target_graph:
        recipe['graph_root'] = str(target_graph)
    inputs['stage1_checkpoint'] = str(selected) if selected else None
    args_path, model_args = stage_args(root, target_rep, target_weak, selected)
    if not args_path and bp_args_path and not os.getenv(task.upper() + '_STAGE1'):
        args_path = first_file(counterpart(root, bp_args_path, task))
        model_args = json_if(args_path)
    if args_path:
        declared = model_args.get('task')
        if declared in ('bp', 'mf', 'cc') and declared != task:
            raise ValueError(f'{args_path} declares {declared}, expected {task}; check {task.upper()}_STAGE1.')
        inputs['stage1_train_args_json'] = str(args_path)

    # Determine actual external directory from the BP ESM export when available.
    eval_ref = ref.get('v096_aspect_training', {}).get('evaluation', {})
    esm_manifest = local(root, ref['data'].get('esm_features_manifest'))
    bp_external = local(root, eval_ref.get('input_dir'))
    if not bp_external and esm_manifest:
        req = json_if(esm_manifest.parent.parent / 'required_ids/request_manifest.json')
        bp_esm = json_if(esm_manifest)
        if req.get('protein_ids_sha256') != bp_esm.get('input_ids_sha256'):
            req = {}
        for item in req.get('sources', []):
            if item.get('kind') == 'inference' and item.get('path'):
                bp_external = local(root, item['path']).parent
                break
    if not bp_external:
        bp_external = root / 'outputs/latence_nbs_eval/bp_shared_full_task_top512_v071_v2'
    target_external = local(root, os.getenv('V096_INPUT_DIR') or target.get(
        'bootstrap_provenance', {}).get('external_input_dir'))
    mapped_external = counterpart(root, bp_external, task)
    if not target_external and mapped_external and (mapped_external / 'ind_test_input_manifest.json').is_file():
        target_external = mapped_external
    recipe['external_input_dir'] = str(target_external or local(root, recipe['external_input_dir']))
    ext = json_if(bp_external / 'ind_test_input_manifest.json')
    encoding = ext.get('sequence_encoding', {}).get('mode') or ext.get('cache_signature', {}).get('sequence_encoding')
    if isinstance(encoding, str):
        recipe['evaluation_sequence_encoding'] = encoding
    gold = json_if(graph / 'gold_annotations/gold_annotations_manifest.json')
    gg = json_if(graph / 'gg_relations/gg_relations_manifest.json')
    pp = json_if(graph / 'pp_edge_types/pp_edge_types_manifest.json')
    box = bp.get('go_boxsqel', {})
    contract = json_if(root / 'BASELINE_CONTRACT_v088.json')
    archived_eval_args = contract.get('stage1_reference_generation', {}).get('manifest', {}).get('resolved_model_args', {})
    data_parent = local(root, contract.get('metadata_provenance', {}).get('path'))
    # The LATENCE data mount is sometimes separate from the checkout's data/ symlink.
    # Only use these historical locations when the active BP/default paths are absent.
    def live_path(value):
        return first_file(local(root, value))
    historical = {
        'metadata_file': first_file(data_parent),
        'ind_msa_index': live_path(archived_eval_args.get('working_address')),
        'train_msa_index': first_file(data_parent.parent / 'sprot_2204_MSA_bin/index.pkl') if data_parent else None,
    }
    # Unlabelled paths here really are shared. In particular full-GO geometry
    # stays in BP's recorded directory even if that directory is called "bp".
    for key, value in {
        'metadata_file': os.getenv('V096_METADATA_FILE') or gold.get('source', {}).get('metadata_file')
            or bp_args.get('file_address') or ext.get('input', {}).get('metadata_file') or eval_ref.get('metadata_file')
            or model_args.get('file_address'),
        'train_msa_index': bp_args.get('working_address') or model_args.get('working_address'),
        'ind_msa_index': ext.get('msa_index') or ext.get('input', {}).get('msa_index'),
        'ppi_tsv': pp.get('source_details', {}).get('ppi', {}).get('input', {}).get('path'),
        'go_obo': gg.get('ontology_source'),
        'boxsqel_manifest': box.get('manifest'),
        'boxsqel_parser_report': box.get('parser_report'),
    }.items():
        recorded = local(root, value)
        default = local(root, inputs[key])
        inputs[key] = str(first_file(recorded, default, historical.get(key)) or recorded or default)
    if os.getenv('V096_METADATA_FILE'):
        inputs['metadata_file'] = str(local(root, os.environ['V096_METADATA_FILE']))
    for key in ('full_go_box_manifest', 'boxsqel_gg_relations_manifest'):
        path = local(root, data.get(key))
        if path and path.is_file():
            recipe[key] = str(path)
    recipe['artifact_selection'] = box.get('artifact_selection', 'best')
    recipe['ontology_version'] = bp.get('ontology', {}).get('version', '2022')

    def mapped(value):
        return counterpart(root, local(root, value), task)
    def target_arg(value):
        path = local(root, value)
        if path and path.is_absolute() and path.is_relative_to(root):
            tag_path = str(path.relative_to(root))
        else:
            tag_path = str(path or '')
        other = 'cc' if task == 'mf' else 'mf'
        if re.search(rf'(?<![A-Za-z0-9]){other}o?(?![A-Za-z0-9])', tag_path, flags=re.I):
            return None
        if path and path.is_file() and re.search(rf'(?<![A-Za-z0-9]){task}o?(?![A-Za-z0-9])', path.name, flags=re.I):
            return path
        return counterpart(root, path, task) or path

    def from_source(key, sourced, mapped_path, fallbacks=()):
        default = local(root, inputs[key])
        inputs[key] = str(first_file(sourced, mapped_path, default, *fallbacks) or sourced or mapped_path or default)
    from_source('stage1_model_config', target_arg(model_args.get('model_config')), mapped(bp_args.get('model_config')),
                [mapped(archived_eval_args.get('model_config'))])
    # BP Stage1 may use a different pseudo teacher than its downstream weak-graph
    # export. Only accept a Stage1 pseudo path recorded as the ESM expert.
    def expert(args):
        explicit = args.get('weak_external_prob_path')
        pseudo = args.get('pseudo_prob_path', '')
        if explicit:
            return explicit
        if pseudo and ('esm2_3b_exp_train' in str(pseudo) or args.get('pseudo_prob_source') == 'expert'):
            return pseudo
        return None
    suffixes = ('_exp_train_predictions.prop.float16.npy', '_exp_train_predictions.float16.npy',
                '_exp_train_probs.float16.npy', '_predictions.float16.npy')
    native_dir = local(root, inputs['weak_external_prob']).parent
    raw_inputs = bp.get('bootstrap_provenance', {}).get('raw_recipe', {}).get('inputs', {})
    # The original weak exporter did not save its expert's path in its manifest.
    # Its native priority is deterministic. If the BP variant is known, preserve
    # propagation consistently even when the target folder contains other arrays.
    bp_expert = (local(root, raw_inputs.get('weak_external_prob') or bp_args.get('weak_external_prob_path'))
                 or first_file(*(native_dir / ('bp' + s) for s in suffixes))
                 or local(root, expert(bp_args)))
    expert_path = counterpart(root, bp_expert, task)
    if bp_expert and expert_path:
        propagated = '.prop.' in bp_expert.name
        target_expert = target_arg(expert(model_args))
        variants = [native_dir / (task + s) for s in suffixes if ('.prop.' in s) == propagated]
        if target_expert and ('.prop.' in target_expert.name) == propagated:
            variants.append(target_expert)
        inputs['weak_external_prob'] = str(first_file(expert_path, *variants) or expert_path)
    else:
        from_source('weak_external_prob', target_arg(expert(model_args)), expert_path,
                    [native_dir / (task + s) for s in suffixes])

    src = gg.get('vocabulary_source')
    loader, _, subkey = gg.get('vocabulary_loader', '').partition(':')
    if subkey == '$':
        subkey = ''
    elif subkey.startswith('$.'):
        subkey = subkey[2:]
    task_key = map_names(subkey, task)
    # A multi-task serialized vocabulary can keep a shared *file* if its explicit
    # dotted classifier key distinguishes GO aspects. Never reuse a BP-only list.
    shared_vocab = local(root, src) if task_key != subkey and not mapped(src) else None
    stems = [f'data/go_edges/go_terms_{task}', f'data/go_edges/{task}_go_terms',
             f'data/go_terms/go_terms_{task}', f'data/go_terms/{task}', f'data/go_terms_{task}']
    from_source('go_terms', shared_vocab, mapped(src),
                [root / (s + ext) for s in stems for ext in ('.txt', '.tsv', '.csv', '.json', '.npy')])
    if task_key and task_key != '<root>' and (shared_vocab or mapped(src) == Path(inputs['go_terms'])):
        recipe['go_terms_key'] = task_key
    recipe['allow_pickle_go_terms'] = loader in ('pickle', 'torch') and Path(inputs['go_terms']).suffix in ('.pt', '.pth', '.pkl', '.pickle')
    return recipe


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=('mf', 'cc'))
    parser.add_argument('--project-root', type=Path, default=ROOT)
    parser.add_argument('--reference-config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    root = args.project_root.resolve()
    try:
        recipe = derive(args.task, root, local(root, args.reference_config))
        atomic_json(args.output, recipe)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, str(exc) + '\n')
    ckpt = recipe['inputs']['stage1_checkpoint']
    if not recipe['graph_root'] and ckpt and not Path(ckpt).is_file():
        print(f'Expected {args.task} Stage1 checkpoint: {ckpt} (override: {args.task.upper()}_STAGE1)', file=sys.stderr)
    print(f"{args.task.upper()} inputs: " + str(args.output))


if __name__ == '__main__':
    main()
