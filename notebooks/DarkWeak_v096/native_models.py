#!/usr/bin/env python3
"""Model workers. Each runs in its own original dependency environment."""
from __future__ import annotations

import argparse
import importlib
import inspect
import os
import sys
from pathlib import Path

import numpy as np

from dw_io import (ASPECT, NS, Settings, file_record, id_list, ids_valid, jsonwrite, load_input,
                   norm_go, publish_dir, qualify_ids, sha, write_ids)
from predict_adapters import checkpoint_list, import_module, local_script


def interlabel(config, task, record, folder, out, feature_dirs):
    """Reuse the original ESM2ResNet checkpoint loader and layer-34/35/36 cache."""
    import hashlib

    import torch

    original = import_module(local_script(config, 'esm_export'), '_latence_esm_loader')
    source = config.path(record['esm_source_dir'])
    sys.path.insert(0, str(source))
    model_type, native_source = original.import_source(source)
    model_paths = checkpoint_list(config, record)
    proteins = id_list(folder / 'protein_ids.txt')
    reduction = record.get('fold_reduction', 'probability_mean')
    if reduction not in ('probability_mean', 'logit_mean'):
        raise ValueError(f'Unsupported fold reduction: {reduction}')
    device = record.get('device', 'cuda:0')
    step = int(record.get('batch_size', 256))
    if step <= 0:
        raise ValueError('batch_size must be positive')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    go, values, identical_cache_hash = None, None, None
    fold_audit = []
    with torch.inference_mode():
        for path in model_paths:
            digest = hashlib.sha256()
            fold_audit.append(file_record(path))
            model = original.load_model(model_type, path, ASPECT[task], record.get('trust_checkpoints', False))
            terms = ids_valid([norm_go(g) for g in model.go_term_list], path)
            if go is None:
                go = terms
                values = np.lib.format.open_memmap(out / 'scores.npy', 'w+', np.float32,
                                                   (len(proteins), len(go)))
                values[:] = 0
            elif go != terms:
                raise ValueError(f'Fold GO axis differs: {path}')
            model = model.to(device).eval()
            for start in range(0, len(proteins), step):
                ids = proteins[start:start + step]
                batch = original.load_plm_batch(feature_dirs, ids, [34, 35, 36],
                                                model.embed_dim, digest=digest)
                scores = model(torch.from_numpy(batch).to(device))
                if not isinstance(scores, torch.Tensor) or scores.shape != (len(ids), len(go)):
                    raise ValueError('Expected native ESM2ResNet raw logits')
                if not torch.isfinite(scores).all():
                    raise ValueError(f'Non-finite InterLabelGO scores: {ids[:3]}')
                if reduction == 'probability_mean':
                    scores = scores.sigmoid()
                values[start:start + len(ids)] += scores.float().cpu().numpy() / len(model_paths)
            cache_hash = digest.hexdigest()
            if identical_cache_hash is None:
                identical_cache_hash = cache_hash
            elif cache_hash != identical_cache_hash:
                raise ValueError('PLM cache changed or differs between folds')
            del model
            print(f'InterLabelGO {task}: finished fold {len(fold_audit)}/{len(model_paths)} for {len(proteins)} proteins', flush=True)
    if reduction == 'logit_mean':
        from scipy.special import expit
        for start in range(0, len(proteins), step):
            block = values[start:start + step]
            expit(block, out=block)
    values.flush()
    del values
    return proteins, go, {'model_source': file_record(native_source),
                         'checkpoint_folds': fold_audit, 'fold_reduction': reduction,
                         'plm_file_axis_sha256': identical_cache_hash, 'repr_layers': [34, 35, 36],
                         'score_stage': 'ESM2ResNet sigmoid, before optional hierarchy or alignment'}


def torch_load(torch, path, device, unsafe):
    supports_weights_only = 'weights_only' in inspect.signature(torch.load).parameters
    if supports_weights_only:
        return torch.load(path, map_location=device, weights_only=not unsafe)
    return torch.load(path, map_location=device)


def engine(config, task, record, folder, out):
    """Run the lab's GNN_model_EGNN_DSSP_ESM3 through its original loader."""
    import torch
    import yaml
    from torch_geometric.loader import DataLoader

    repo = config.path(record['repo'])
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    module = importlib.import_module('model')
    parser_module = importlib.import_module('utils')
    dataset_module, symbol = record['dataset'].rsplit(':', 1)
    if dataset_module.endswith('.py'):
        ds_module = import_module(repo / dataset_module, '_engine_original_dataset')
    else:
        ds_module = importlib.import_module(dataset_module)
    loader_type = getattr(ds_module, symbol)
    real_args = sys.argv
    try:
        sys.argv = ['ENGINE'] + record.get('engine_args', [])
        args = parser_module.create_parser()
    finally:
        sys.argv = real_args
    yaml_path = repo / f'src/Egnnconfig/egnn_{task}.yaml'
    with yaml_path.open() as stream:
        gnn_cfg = yaml.load(stream, Loader=yaml.FullLoader)['egnn']
    args.input_dim = 13
    device = record.get('device', 'cuda')
    ckpt = config.path(record['checkpoint'])
    checkpoint = torch_load(torch, ckpt, device, record.get('trust_checkpoints', False))
    model = module.GNN_model_EGNN_DSSP_ESM3(gnn_cfg, args).to(device)
    model.load_state_dict(checkpoint, strict=True)
    model.eval()
    del checkpoint

    go_path = config.path(record['go_ids'])
    go = id_list(go_path, go=True)
    allowed = set(id_list(folder / 'protein_ids.txt'))
    fasta = config.path(record['feature_fasta'])
    checked = set(qualify_ids(fasta, folder))  # T0 FASTA used to create the supplied structures and tokens
    directory = config.path(record['feature_dir'])
    dataset = loader_type(str(directory), task)
    loader = DataLoader(dataset, batch_size=int(record.get('batch_size', 8)), shuffle=False,
                        num_workers=int(record.get('workers', 0)))
    seen, order = set(), []
    shape = (len(dataset), len(go))
    values = np.lib.format.open_memmap(out / 'scores.npy', 'w+', np.float32, shape)
    with torch.inference_mode():
        for esm, structure, tokens, ids in loader:
            proteins = [str(x) for x in ids]
            if (len(set(proteins)) != len(proteins) or seen.intersection(proteins)
                    or not set(proteins) <= checked & allowed):
                raise ValueError(f'ENGINE loader returned duplicates or non-T0 query IDs: {proteins[:8]}')
            prediction, _ = model(esm.to(device), structure.to(device), tokens.to(device))
            if prediction.shape != (len(proteins), len(go)) or not torch.isfinite(prediction).all():
                raise ValueError(f'ENGINE checkpoint output/GO vocabulary mismatch: {prediction.shape}')
            values[len(order):len(order) + len(proteins)] = prediction.sigmoid().float().cpu().numpy()
            order.extend(proteins)
            seen.update(proteins)
    if len(order) != len(dataset):
        raise ValueError('ENGINE loader size differs from reported rows')
    values.flush()
    del values
    return order, go, {'model_source': file_record(module.__file__), 'dataset_source': file_record(ds_module.__file__),
                      'engine_config': file_record(yaml_path), 'checkpoint': file_record(ckpt),
                      'feature_fasta': file_record(fasta), 'go_axis': file_record(go_path),
                      'n_prepared_feature_proteins': len(checked), 'n_observed_predictions': len(order)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--task', choices=tuple(NS), required=True)
    parser.add_argument('--method', choices=('InterLabelGO', 'ENGINE', 'COSMOS'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--features-dir', type=Path, action='append', default=[])
    args = parser.parse_args()
    args.output = args.output.resolve()
    config = Settings(args.config)
    task, method = args.task, args.method
    load_input(config, task)
    folder = config.input_dir(task)
    record = config.method(method, task)
    with publish_dir(args.output) as stage:
        if method == 'InterLabelGO':
            ids, go, audit = interlabel(config, task, record, folder, stage, args.features_dir)
        elif method == 'ENGINE':
            ids, go, audit = engine(config, task, record, folder, stage)
        else:
            from cosmos_inference import score
            ids, go, audit = score(config, task, record, folder, stage)
        write_ids(stage / 'protein_ids.txt', ids)
        write_ids(stage / 'go_ids.txt', go)
        result = {key: {'path': name, 'sha256': sha(stage / name)} for key, name in
                  [('protein_ids', 'protein_ids.txt'), ('go_ids', 'go_ids.txt'), ('scores', 'scores.npy')]}
        jsonwrite(stage / 'worker_manifest.json', dict(
            result, configuration=config.effective(method, task),
            input_manifest_sha256=sha(folder / 'input_manifest.json'), audit=audit))


if __name__ == '__main__':
    main()
