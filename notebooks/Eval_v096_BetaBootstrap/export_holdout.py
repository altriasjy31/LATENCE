#!/usr/bin/env python3
"""Export unthresholded v096 scores on the native Stage 2 core holdout."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
TASKS = ('bp', 'mf', 'cc')
DATA = Path('/home/dataset-assist-0/datafile/latence-dataset')
WORK = Path('outputs/latence_nbs_experiments/v096')


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_npz(path, **arrays):
    if path.exists():
        raise FileExistsError(f'Choose a new output file: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp)/path.name
        np.savez_compressed(stage, **arrays)
        stage.rename(path)


def frozen_split(path):
    m = json.loads(path.read_text())
    if m.get('complete') is not True:
        raise ValueError(f'Incomplete unified dataset manifest: {path}')
    out = {}
    for key in ('validation_ids', 'training_core_ids', 'training_weak_ids'):
        p = path.parent / m['files'][key]
        hashes = m['hashes']
        expected = hashes.get(p.name) or hashes.get(m['files'][key])
        if not expected or checksum(p) != expected:
            raise ValueError(f'Split digest differs: {p}')
        ids = np.load(p, allow_pickle=False)
        if ids.ndim != 1 or ids.dtype.kind not in 'ui' or np.any(ids < 0) or len(np.unique(ids)) != len(ids):
            raise ValueError(f'Invalid split IDs: {p}')
        out[key] = ids
    if np.isin(out['validation_ids'], np.r_[out['training_core_ids'], out['training_weak_ids']]).any():
        raise ValueError('Validation intersects Stage 2 training rows')
    return out


def export(args):
    spec = json.loads((HERE/'frozen_checkpoints.json').read_text())[args.task]
    project = args.project_root.resolve()
    name = 'esm_penultimate_single12800_scratch'
    if args.task != 'bp':
        name = f'{args.task}_{name}'
    dirs = (project/WORK/name, DATA/WORK/name)
    work = (args.work_dir or next((p for p in dirs if (p/'resolved_config.json').is_file()), dirs[0])).resolve()
    cfg_path = (args.config or work/'resolved_config.json').resolve(strict=True)
    cfg = json.loads(cfg_path.read_text())
    if cfg['task'] != args.task:
        raise ValueError('Configuration task differs from --task')
    manifest = Path(cfg['data']['unified_dataset_manifest']).resolve(strict=True)
    splits = frozen_split(manifest)
    val = splits['validation_ids']
    filename = f"nbs_epoch{spec['epoch']}.pt"
    checkpoint = (args.checkpoint or next((p/filename for p in (work,*dirs) if (p/filename).is_file()), work/filename)).resolve()
    print(f'{args.task}: {len(val)} Stage 2 holdout rows, checkpoint {checkpoint} ({checkpoint.is_file()})', flush=True)
    if args.inventory:
        return
    if not len(val):
        raise ValueError('Frozen holdout is empty; provide a new development split or independently prepared out-of-fold predictions')
    ck_sha = checksum(checkpoint)
    if ck_sha != spec['checkpoint_sha256']:
        raise ValueError('Checkpoint differs from the frozen Fig. 2 checkpoint')
    out = (args.out_dir / f'{args.task}.npz').resolve()
    if out.exists():
        raise FileExistsError(f'Choose a new output path or reuse the verified export: {out}')
    sys.path[:0] = [str(project), str(project/'nbs_models/nbs_protein_go')]
    import torch
    from scripts.nbs.train_nbs_full_task_v096 import install, validate_experiment
    from scripts.nbs.predict_nbs_go_v096 import load_validated_model
    from nbs_pg.evaluation_report_v092 import core_counts
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    torch.manual_seed(cfg['full_task']['seed'])
    base = install()
    cfg = validate_experiment(cfg)
    data = base.FullTaskData(cfg, stores=base.build_latence_nbs_stores(cfg))
    args.checkpoint = checkpoint
    loaded = load_validated_model(base, args, cfg, data, device)
    if (loaded['saved']['step'] != spec['checkpoint_step']
            or not np.array_equal(data.validation_ids, val)
            or not np.array_equal(data.core_ids, splits['training_core_ids'])
            or not np.array_equal(data.weak_ids, splits['training_weak_ids'])):
        raise ValueError('Runtime data or checkpoint differs from the verified split')
    counts = np.asarray(core_counts(data), dtype='<i8')
    if hashlib.sha256(counts.tobytes()).hexdigest() != spec['core_frequency_sha256']:
        raise ValueError('Training-core counts differ from the frozen Fig. 2 counts')
    go_ids = np.asarray(data.stores.go_registry_v090.task_go_ids, dtype=str)
    go_hash = hashlib.sha256(('\n'.join(go_ids)+'\n').encode()).hexdigest()
    if len(go_ids) != len(counts) or go_hash != spec['ordered_go_sha256']:
        raise ValueError('GO registry differs from the frozen Fig. 2 GO axis')
    gold = data.stores.gold_messages
    scores = np.empty((len(val), len(counts)), dtype=np.float32)
    labels = np.zeros(scores.shape, dtype=bool)
    for i, protein in enumerate(val):
        a,b = int(gold.indptr[protein]), int(gold.indptr[protein+1])
        cols = np.asarray(gold.go_idx[a:b])
        if np.any((cols < 0) | (cols >= len(counts))):
            raise ValueError('Holdout gold has an invalid GO column')
        labels[i,cols] = True
    model = loaded['model']
    batch_size = args.batch_size or int(cfg['full_task'].get('eval_batch', 16))
    data.set_sampling_context(0, 0, False)
    model.eval()
    with torch.no_grad():
        encoded = model.encode_go()
        for start in range(0, len(val), batch_size):
            stop = min(start+batch_size, len(val))
            batch = data.batch(val[start:stop], device)
            scores[start:stop] = model(batch, go_encoding=encoded).sigmoid().cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite validation predictions')
    provenance = dict(schema='v096_beta_holdout_v1',task=args.task,scope='stage2_core_holdout',
                      checkpoint_sha256=ck_sha, checkpoint_step=spec['checkpoint_step'],
                      config_sha256=checksum(cfg_path), dataset_manifest_sha256=checksum(manifest),
                      holdout_registry_ids_sha256=hashlib.sha256(val.astype('<i8').tobytes()).hexdigest(),
                      labels='holdout gold CSR on original GO columns',
                      upstream_exposure='Stage1/ESM exposure not excluded by Stage2 split')
    write_npz(out, scores=scores, labels=labels, train_counts=counts, go_ids=go_ids,
              protein_ids=np.asarray(data.registry_protein_ids, dtype=str)[val],
              provenance=np.asarray(json.dumps(provenance)))
    print(out)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--project-root', type=Path, default=Path.cwd())
    parser.add_argument('--work-dir', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--out-dir', type=Path, default=Path('outputs/latence_nbs_eval/beta_holdout_v096'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--inventory', action='store_true', help='Check split sizes and whether the fixed checkpoint is present; CPU only')
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error('--batch-size must be positive')
    export(args)
