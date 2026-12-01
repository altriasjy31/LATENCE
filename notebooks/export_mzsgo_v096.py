#!/usr/bin/env python3
"""Export pretrained MZSGO sigmoid probabilities on one v096 ind_test task.

Run from the LATENCE project. The input metadata and optional protein table must
be trusted laboratory pickles. Use the frozen GO/InterPro release selected for
the benchmark. Run with --check-inputs to audit the axes before GPU inference.
"""
import argparse
import csv
import fcntl
import hashlib
import pickle
import re
import tempfile
from pathlib import Path

import numpy as np

import evaluate_engine_v096 as common
from deploy_mzsgo import esm_load_context


def read_proteins(args, helpers, block):
    ids = list(block['proteins'])
    if (not ids or any(not isinstance(x, str) or not x or x.split() != [x] for x in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('Expected unique, nonempty ind_test protein IDs without whitespace')

    table = None
    if args.protein_table:
        import pandas as pd
        df = pd.read_pickle(args.protein_table)
        df = df.loc[df['proteins'].isin(set(ids))]
        if df['proteins'].duplicated().any() or set(df['proteins']) != set(ids):
            raise ValueError('Frozen protein table needs exactly one matching row per test ID')
        table = df.set_index('proteins').loc[ids]

    def values(source, field):
        rows = source[field]
        if isinstance(rows, dict):
            if set(rows) != set(ids):
                raise ValueError(f'{field}: keyed values differ from the test protein set')
            return [rows[p] for p in ids]
        if isinstance(rows, (str, bytes)) or len(rows) != len(ids):
            raise ValueError(f'{field}: values differ in length from the test protein axis')
        return list(rows)

    sequence_inputs = []
    for source in (block, table):
        if source is not None:
            for field in ('sequences', 'sequence'):
                if field in source:
                    sequence_inputs.append(values(source, field))
    if args.fasta:
        sequence_inputs.append(helpers.read_fasta(args.fasta, ids))
    if not sequence_inputs:
        raise ValueError(f'Missing sequences; supply --protein-table or --fasta. Metadata fields: {list(block)}')
    sequences = None
    for raw in sequence_inputs:
        normalized = [''.join(s.split()).upper().rstrip('*') if isinstance(s, str) else '' for s in raw]
        for pid, sequence in zip(ids, normalized):
            if not re.fullmatch(r'[ACDEFGHIKLMNPQRSTVWYBXZJUO]+', sequence):
                raise ValueError(f'Invalid sequence for {pid}')
        if sequences is not None and normalized != sequences:
            raise ValueError('Frozen sequence sources disagree after aligning by protein ID')
        sequences = normalized

    if args.domain_tsv:
        args.domain_mode = 'tsv'
        domains, _ = helpers.load_domains(args, ids)
        domain_source = 'domain_tsv'
    else:
        if table is not None and args.interpro_field in table:
            source, domain_source = table, 'protein_table'
        elif args.interpro_field in block:
            source, domain_source = block, 'metadata'
        else:
            raise ValueError(f'Missing frozen InterPro IDs. Supply --domain-tsv (benchmark IDs), '
                             f'--protein-table, or --interpro-field. Metadata fields: {list(block)}')
        domains = []
        for pid, raw in zip(ids, values(source, args.interpro_field)):
            if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                raise ValueError(f'Unknown IPR record for {pid}; use an explicit empty list for an observed no-hit')
            domains.append(helpers.parse_domains(raw))
    return ids, sequences, domains, domain_source


def ontology_inputs(helpers, path, ids, task):
    terms = helpers.read_obo(path)
    aliases, canonical, version = {}, None, None
    # In upstream Graph, an active alt_id inherits its main term's text.
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            line = line.strip()
            if line.startswith('data-version: '):
                version = line.split(': ', 1)[1]
            elif line.startswith('['):
                canonical = None
            elif line.startswith('id: '):
                canonical = line.split(': ', 1)[1]
            elif line.startswith('alt_id: ') and canonical in terms and terms[canonical].get('is_obsolete') != 'true':
                alias = line.split(': ', 1)[1]
                if alias in terms or aliases.setdefault(alias, canonical) != canonical:
                    raise ValueError(f'Ambiguous GO alias {alias}')
    mapped = [aliases.get(g, g) for g in ids]
    _, texts, statuses = helpers.choose_terms(terms, mapped, task, 'all')
    support = np.array([reason == 'supported' for _, reason in statuses], dtype=bool)
    if not support.any():
        raise ValueError('Frozen OBO has no scorable GO terms on the requested axis')
    coverage = [(go, canonical_id, 'supported_alt_id' if ok and go != canonical_id else reason)
                for go, (canonical_id, reason), ok in zip(ids, statuses, support)]
    return texts, support, coverage, version


def verify_protein_axis(args, helpers, ids, project, work, contract):
    config = common.read_json(work / 'resolved_config.json')
    configured = config.get('v096_aspect_training', {}).get('evaluation', {}).get('input_dir')
    fallback = 'bp_shared_full_task_top512_v071_v2' if args.task == 'bp' else f'{args.task}_shared_full_task_top512_v096'
    folder = common.resolve(project, args.input_dir or configured or project / 'outputs/latence_nbs_eval' / fallback)
    manifest_path = folder / 'ind_test_input_manifest.json'
    if not manifest_path.is_file() and args.input_dir is None:
        print('提醒: 未在默认位置找到 v096 独测输入清单。此次使用 ind_test 元数据的蛋白轴；可用 --input-dir 复核。')
        return {'status': 'metadata_only'}
    reference = common.read_json(manifest_path)
    if reference.get('task') != args.task or reference.get('mode', 'ind_test') != 'ind_test':
        raise ValueError(f'Wrong input cohort: {manifest_path}')
    axis = common.checked_file(folder / 'protein_ids.txt', reference['protein_ids_file_sha256'])
    if set(helpers.read_axis(axis)) != set(ids):
        raise ValueError('v096 independent test protein IDs differ from metadata')
    if contract['reference_summary_status'] == 'verified':
        summary = common.read_json(contract['reference_summary'])
        digest = common.sha256(manifest_path)
        if summary['num_proteins'] != len(ids) or summary.get('input_manifest_sha256', digest) != digest:
            raise ValueError('Frozen test IDs or export identity differs from native v096 report')
    return {'status': 'identical_set', 'ordered_as': 'ind_test metadata', 'input_manifest': file_info(manifest_path)}


def file_info(path):
    return {'path': str(path.resolve()), 'sha256': common.sha256(path)}


MZSGO_RELEASE = 'c3184146614c917982e4f50a9b2226d680d2c8ec'
CLASSIFIER_BLOBS = {
    'bp': '6ee49b77f58a7fc59b29addf53e92e86a6db9d09',
    'mf': 'e0726454f5ee83496b567b2a0f33478a4bfda728',
    'cc': '185a217b616cfe11ea4a921e826d674ee2a4a034',
}


def identify_classifier(path, task):
    # git hash-object prefixes the byte count of the uncompressed file.
    blob = hashlib.sha1(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            blob.update(chunk)
    actual = blob.hexdigest()
    installed_task = next((key for key, value in CLASSIFIER_BLOBS.items() if value == actual), None)
    if installed_task is not None and installed_task != task:
        raise ValueError(f'{path}: official {installed_task} classifier selected for {task}')
    if installed_task is None:
        print(f'提醒: checkpoint 与发布版本 {MZSGO_RELEASE[:12]} 的 {task} 权重字节不同。'
              '如为重新封装的 state_dict，需要单独核验其来源。')
    else:
        print(f'Published {task} checkpoint verified: {actual}')
    return {'release_commit': MZSGO_RELEASE, 'expected_git_blob_sha1': CLASSIFIER_BLOBS[task],
            'actual_git_blob_sha1': actual, 'verified_published_bytes': installed_task == task}


def checked_asset(path):
    common.checked_file(path)
    with path.open('rb') as stream:
        prefix = stream.read(128)
    if not prefix or prefix.startswith(b'version https://git-lfs.github.com/spec/'):
        raise ValueError(f'{path}: empty file or Git LFS pointer, actual asset bytes are required')
    return path


def write_outputs(stage, helpers, args, inputs, model, dims, cache, go_prov, esm_prov, domain_vectors):
    import torch

    ids, sequences, requested, texts, support, coverage = inputs
    # Supported columns follow the immutable vocabulary order.
    encoded_go = helpers.text_embeddings(args, texts, dims['nlp_dim'], cache, go_prov)
    with esm_load_context(torch):
        encoded_seq = helpers.sequence_embeddings(args, sequences, dims['esm_dim'], cache, esm_prov)
    partial = stage / 'supported.npy'
    raw = np.lib.format.open_memmap(partial, 'w+', np.float32, (len(ids), len(texts)))
    raw[:] = np.nan
    helpers.score_blocks(model.to(args.device).eval(), encoded_seq, domain_vectors, encoded_go,
                         args.batch_size, args.go_batch_size, raw, args.device)
    full = np.lib.format.open_memmap(stage / 'probabilities.npy', 'w+', np.float32, (len(ids), len(requested)))
    for start in range(0, len(ids), 64):
        block = raw[start:start + 64]
        if not np.isfinite(block).all() or (block < 0).any() or (block > 1).any():
            raise ValueError(f'Incomplete or invalid prediction block starting at row {start}')
        full[start:start + len(block)] = 0.
        full[start:start + len(block), support] = block
    full.flush()
    del raw, full
    partial.unlink()
    (stage / 'protein_ids.txt').write_text('\n'.join(ids) + '\n', encoding='utf-8')
    (stage / 'go_ids.txt').write_text('\n'.join(requested) + '\n', encoding='utf-8')
    np.save(stage / 'go_supported.npy', support)
    with (stage / 'go_coverage.tsv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['go_id', 'obo_main_id', 'support'])
        writer.writerows(coverage)


def run(args):
    project = args.project_root.resolve()
    helpers_path = project / 'scripts/nbs/export_mzsgo_unseen_scores.py'
    helpers = common.load_module(helpers_path, '_mzsgo_feature_kernels')
    native_path = project / 'scripts/nbs/eval_nbs_ind_test_predictions.py'
    legacy = common.load_module(native_path, '_mzsgo_ind_test')
    if not (args.repo_dir / 'model.py').is_file() and (args.repo_dir / 'code/model.py').is_file():
        args.repo_dir = args.repo_dir / 'code'
    model_path = checked_asset(args.repo_dir / 'model.py')
    branch_names = {f'{name}.pt': task for task, name in helpers.NAMESPACES.items()}
    if branch_names.get(args.checkpoint.name, args.task) != args.task:
        raise ValueError(f'Checkpoint name {args.checkpoint.name} identifies a different ontology from {args.task}')
    for path in (args.checkpoint, args.domain_embeddings, args.esm_checkpoint):
        checked_asset(path)
    classifier_identity = identify_classifier(args.checkpoint, args.task)
    if not Path(args.nlp_model).is_dir():
        raise ValueError('--nlp-model must be a local Qwen3-Embedding-4B snapshot directory')
    args.nlp_model = str(Path(args.nlp_model).resolve())
    for filename in ('config.json', 'tokenizer_config.json'):
        checked_asset(Path(args.nlp_model) / filename)
    language_config = common.read_json(Path(args.nlp_model) / 'config.json')
    if language_config.get('hidden_size') != 2560:
        raise ValueError('Expected the 2560-dimensional Qwen3-Embedding-4B encoder')
    if args.esm_checkpoint.name != 'esm2_t33_650M_UR50D.pt':
        raise ValueError('Expected official fair-esm asset esm2_t33_650M_UR50D.pt')
    regression = checked_asset(args.esm_checkpoint.with_name('esm2_t33_650M_UR50D-contact-regression.pt'))
    work = args.work_dir or project / 'outputs/latence_nbs_experiments/v096' / (
        ('' if args.task == 'bp' else args.task + '_') + 'esm_penultimate_single12800_scratch')
    go_ids, _, _, contract = common.load_task_contract(
        project, args.task, work, args.go_dir or args.metadata_file.parent,
        project / 'nbs_models/nbs_protein_go/nbs_pg/full_task_metrics_v085.py')
    if len(go_ids) != len(set(go_ids)):
        raise ValueError('Duplicate GO ID in frozen task vocabulary')
    with common.checked_file(args.metadata_file).open('rb') as stream:
        metadata = pickle.load(stream)
    block = legacy._task_dict(metadata, 'ind_test', args.task)
    ids, sequences, domains, domain_source = read_proteins(args, helpers, block)
    del metadata, block
    test_axis = verify_protein_axis(args, helpers, ids, project, work, contract)
    texts, support, coverage, version = ontology_inputs(helpers, args.go_obo, go_ids, args.task)
    # CUDA is unnecessary for checking axes, dictionary coverage, and asset presence.
    domain_vectors, hit_counts = helpers.domain_features(domains, args.domain_embeddings, 2560)
    if not any(hit_counts):
        raise ValueError('No test protein has an IPR represented in the dictionary; verify domain identifiers and cache')
    qwen_weights = list(Path(args.nlp_model).glob('*.safetensors')) or list(Path(args.nlp_model).glob('*.bin'))
    if not qwen_weights:
        raise FileNotFoundError(f'{args.nlp_model}: missing Qwen weights')
    for path in qwen_weights:
        checked_asset(path)
    print(f'{args.task}: proteins={len(ids)}; GO supported={support.sum()}/{len(go_ids)}; '
          f'IPR vector available for {sum(n > 0 for n in hit_counts)}/{len(ids)} proteins; OBO={version}', flush=True)
    if args.check_inputs:
        print('Input audit complete. Encoder and classifier forward passes require a separate export run.')
        return

    import torch
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA device unavailable. Specify --device cpu for CPU inference.')
    model, dims = helpers.load_custom_model(args.repo_dir, args.checkpoint, 'cpu')
    if (dims['esm_dim'], dims['nlp_dim'], dims['domain_size']) != (1280, 2560, 2560):
        raise ValueError(f'Unexpected input projection dimensions for the published MZSGO model: {dims}')
    output_root = (args.output_dir or project / 'outputs/latence_nbs_eval/mzsgo_v096_exports').resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / args.task
    args.nlp_revision = None
    args.text_encoding = 'source-test'
    args.max_seq_length = 2048
    obo_info = file_info(args.go_obo)
    kernel_hash = common.sha256(helpers_path)
    go_prov = dict(encoder=helpers.nlp_asset_identity(args.nlp_model, None),
                   descriptions=helpers.digest_json(texts), obo_sha256=obo_info['sha256'],
                   protocol=args.text_encoding, kernel_sha256=kernel_hash)
    esm_prov = dict(model=file_info(args.esm_checkpoint), regression=file_info(regression),
                    inputs=helpers.digest_json(list(zip(ids, sequences))), max_seq_length=2048,
                    pooling='residue mean', kernel_sha256=kernel_hash)
    # Keep expensive feature caches across interrupted exports. A Linux file lock
    # prevents two processes from modifying the same task's partial arrays.
    with (output_root / f'.{args.task}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if destination.exists():
            raise FileExistsError(f'{destination} exists; use that completed export or choose a new --output-dir')
        cache = output_root / '.feature_cache' / args.task
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output_root, prefix=f'.{args.task}.') as temp:
            stage = Path(temp) / args.task
            stage.mkdir()
            inputs = (ids, sequences, go_ids, texts, support, coverage)
            write_outputs(stage, helpers, args, inputs, model, dims, cache, go_prov, esm_prov, domain_vectors)
            with (stage / 'feature_coverage.tsv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream, delimiter='\t')
                writer.writerow(['protein_id', 'sequence_length', 'encoded_length', 'n_ipr', 'n_encoded_ipr'])
                writer.writerows((p, len(s), min(len(s), 2048), len(d), n)
                                 for p, s, d, n in zip(ids, sequences, domains, hit_counts))
            hashes = {p.name: common.sha256(p) for p in stage.iterdir()}
            feature_files = {name: file_info(path) for name, path in (
                ('protein_table', args.protein_table), ('fasta', args.fasta), ('domain_tsv', args.domain_tsv))
                             if path is not None}
            manifest = dict(schema='mzsgo-v096-closed-export-v1', complete=True, task=args.task, cohort='ind_test',
                            method='MZSGO', shape=[len(ids), len(go_ids)], sha256=hashes,
                            checkpoint=file_info(args.checkpoint), classifier_identity=classifier_identity,
                            model_source=file_info(model_path),
                            export_code_sha256=common.sha256(__file__), metadata_sha256=common.sha256(args.metadata_file),
                            task_contract=contract, protein_axis=test_axis, obo=obo_info, obo_data_version=version, feature_sources=feature_files,
                            go_features=go_prov, esm_features=esm_prov, domain_source=domain_source,
                            domain_embeddings=file_info(args.domain_embeddings), interpro_field=args.interpro_field,
                            score_space='raw_sigmoid_probability', hierarchy_propagated=False, thresholded=False,
                            unsupported_policy='zero-filled for fixed-axis comparison; see go_supported.npy',
                            num_supported_go=int(support.sum()), training_overlap_status='not_checked',
                            torch_version=str(torch.__version__), numpy_version=np.__version__)
            helpers.write_json(stage / 'manifest.json', manifest)
            stage.rename(destination)
    print(f'Exported {destination}/manifest.json')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=common.TASKS, required=True)
    p.add_argument('--repo-dir', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--go-obo', required=True, type=Path, help='Frozen benchmark OBO with the chosen as-of date')
    p.add_argument('--domain-embeddings', type=Path, required=True)
    p.add_argument('--nlp-model', type=Path, required=True, help='Local Qwen3-Embedding-4B snapshot')
    p.add_argument('--esm-checkpoint', type=Path, required=True, help='Local fair-esm 650M checkpoint')
    p.add_argument('--project-root', type=Path, default=common.DEFAULT_PROJECT)
    p.add_argument('--metadata-file', type=Path, default=common.DATA_ROOT / 'latence-dataset/unidata_with_exp_train_pseudo.pkl')
    p.add_argument('--go-dir', type=Path, help='Directory containing go_terms_<task>.txt')
    p.add_argument('--input-dir', type=Path, help='v096 test input directory with ind_test_input_manifest.json')
    p.add_argument('--work-dir', type=Path, help='v096 experiment directory for this task')
    p.add_argument('--fasta', type=Path, help='FASTA with exactly this task’s test IDs, one record per ID')
    p.add_argument('--domain-tsv', type=Path, help='Frozen protein<TAB>IPR... table keyed by the benchmark IDs')
    p.add_argument('--protein-table', type=Path, help='Frozen DataFrame keyed by proteins, with sequences and/or interpros')
    p.add_argument('--interpro-field', default='interpros', help='Name of the frozen IPR column')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--go-batch-size', type=int, default=128)
    p.add_argument('--device', default='cuda')
    p.add_argument('--output-dir', type=Path, help='Root for per-task exports and resumable feature caches')
    p.add_argument('--check-inputs', action='store_true', help='Verify vocabulary, IDs, frozen IPR coverage and local files')
    args = p.parse_args()
    if min(args.batch_size, args.go_batch_size) < 1:
        p.error('Batch sizes must be positive')
    run(args)


if __name__ == '__main__':
    main()
