#!/usr/bin/env python3
"""Inspect a local MZSGO install and test its published cellular-component predictor.

python notebooks/deploy_mzsgo.py check --repo /path/to/MZSGO
python notebooks/deploy_mzsgo.py smoke --repo /path/to/MZSGO --output smoke_cc.json

--repo accepts the upstream repository or the extracted MZSGO_ai_bundle.
--cache-dir is embeddings_cache itself. --model-dir contains the three .pt files.
The check action uses only the Python standard library. The smoke action needs
the original CUDA environment, the published example and pretrained encoders.
Choose a new JSON output path on each run to protect the original reference.
"""
import argparse
from contextlib import contextmanager, nullcontext
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


NAMES = ('biological_process', 'molecular_function', 'cellular_component')
QWEN = 'Qwen/Qwen3-Embedding-4B'
ESM = 'esm2_t33_650M_UR50D'
EXAMPLE = 'Q8TBH0'
TERM = '0005737'


def esm_load_context(torch):
    """Allow fair-esm's argparse config when Torch has its restricted loader."""
    safe_globals = getattr(getattr(torch, 'serialization', None), 'safe_globals', None)
    return safe_globals([argparse.Namespace]) if safe_globals else nullcontext()


def available(path):
    if not path.is_file() or not path.stat().st_size:
        return False
    with path.open('rb') as stream:
        return not stream.read(140).startswith(b'version https://git-lfs.github.com/spec/')


def locations(args):
    root = args.repo.expanduser().resolve()
    src = root if (root / 'predict.py').is_file() else root / 'code'
    base = root.parent if root.name == 'code' and src == root else root
    data = (args.data_dir or base / 'data').expanduser().resolve()
    cache = (args.cache_dir or data / 'embeddings_cache').expanduser().resolve()
    examples = base / 'predict_example'
    if not examples.is_dir():
        examples = base / 'examples'
    examples = (args.example_dir or examples).expanduser().resolve()
    models = (args.model_dir or base / 'ckpt/cafa5/MZSGO').expanduser().resolve()
    return src, data, cache, examples, models


def inspect(args, src, data, cache, examples, models):
    ok = True

    def show(path, required):
        nonlocal ok
        present = available(path)
        kind = 'OK' if present else ('NEEDED' if required else 'OPTIONAL / not local')
        print(f'[{kind}] {path}')
        if required and not present:
            ok = False

    for name in ('predict.py', 'model.py', 'utils/config.py', 'utils/predict_util.py',
                 'utils/graph.py', 'utils/myparser.py', 'utils/esm_embed.py',
                 'utils/go_embed.py', 'utils/domain_embed.py'):
        show(src / name, True)
    show(data / 'go_2023_01_01.obo', True)
    show(cache / 'domain/domain_embeddings_qwen_4b.pkl', True)
    show(examples / 'example.fasta', True)
    show(examples / (EXAMPLE + '.tsv'), True)
    for ns in NAMES:
        show(models / (ns + '.pt'), args.action == 'check' or ns == 'cellular_component')

    if args.action == 'check':
        print('Additional files used by the authors’ CAFA5 evaluation:')
        for name in ('go_2025_10_10.obo', 'IA.txt', 'entry.list', 'swissprot_domains.txt',
                     'sequence/cafa5_train_in_swissprot.txt', 'sequence/cafa5_test_in_swissprot.txt',
                     'sequence/zero_shot_below30.txt'):
            show(data / name, False)
        for name in ('train_esm_embeddings_mean.pkl', 'test_esm_embeddings_mean.pkl',
                     'test_esm_embeddings_zero.pkl'):
            show(cache / 'esm' / ESM / name, False)

    if args.qwen_dir:
        folder = args.qwen_dir
        show(folder / 'config.json', True)
        show(folder / 'tokenizer.json', True)
        indices = [p for p in (folder / 'model.safetensors.index.json',
                               folder / 'pytorch_model.bin.index.json') if p.exists()]
        if indices:
            index = indices[0]
            show(index, True)
            if available(index):
                shards = sorted(set(json.loads(index.read_text())['weight_map'].values()))
                if not shards:
                    raise ValueError(f'Empty Qwen shard index: {index}')
                for name in shards:
                    show(folder / name, True)
        else:
            name = 'pytorch_model.bin' if (folder / 'pytorch_model.bin').exists() else 'model.safetensors'
            show(folder / name, True)
    else:
        print(f'[AUTO] Qwen: Transformers cache or download of {QWEN}. For a frozen local snapshot, set --qwen-dir.')

    if args.esm_checkpoint:
        if args.esm_checkpoint.name != ESM + '.pt':
            raise ValueError(f'Expected --esm-checkpoint to name {ESM}.pt')
        weights = args.esm_checkpoint
    else:
        cache_home = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache'))
        torch_home = Path(os.environ.get('TORCH_HOME', cache_home / 'torch'))
        weights = torch_home / 'hub/checkpoints' / (ESM + '.pt')
        print('[AUTO] fair-esm can download missing default Torch Hub weights on a networked server.')
    show(weights, bool(args.esm_checkpoint))
    show(weights.with_name(ESM + '-contact-regression.pt'), bool(args.esm_checkpoint))
    return ok


def verify_result(path):
    rows = json.loads(path.read_text())
    if set(rows) != {EXAMPLE}:
        raise ValueError(f'Expected exactly the published example {EXAMPLE}, got {list(rows)}')
    row = rows[EXAMPLE]
    predictions = row.get('predictions', [])
    if row.get('error') or len(predictions) != 1:
        raise ValueError(f'Incomplete native prediction: {row}')
    item = predictions[0]
    score = float(item['probability'])
    if (str(item['go_term']).removeprefix('GO:') != TERM or not math.isfinite(score)
            or not 0 <= score <= 1 or not item.get('description')
            or item['description'].startswith('GO term ')):
        raise ValueError(f'Invalid GO ID, description or probability in {item}')
    return score


def reference_probability(path):
    if path.is_file():
        try:
            items = json.loads(path.read_text())[EXAMPLE]['predictions']
            for item in items:
                if str(item['go_term']).removeprefix('GO:') == TERM:
                    score = float(item['probability'])
                    if math.isfinite(score) and 0 <= score <= 1:
                        return score
        except (OSError, ValueError, TypeError, KeyError):
            pass
    return None


@contextmanager
def working_directory(folder):
    original = Path.cwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(original)


def smoke(args, src, data, cache, examples, models):
    output = args.output.expanduser().absolute()
    if output.suffix.lower() != '.json' or output.exists() or output.is_symlink():
        raise ValueError(f'Select a new .json output path: {output}')
    import torch
    import esm
    if not torch.cuda.is_available():
        raise RuntimeError('Native predict.py calls .cuda(); run this smoke test on a CUDA node.')
    if not hasattr(getattr(esm, 'pretrained', None), ESM):
        raise RuntimeError('Install fair-esm==2.0.0 in the active environment and check the imported esm package.')
    output.parent.mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(src), str(src / 'utils')]
    if args.esm_checkpoint:
        def load_local_esm():
            return esm.pretrained.load_model_and_alphabet_local(str(args.esm_checkpoint))
        setattr(esm.pretrained, ESM, load_local_esm)
    with TemporaryDirectory(dir=output.parent) as temporary, working_directory(temporary):
        import predict
        import domain_embed

        # Keep upstream cache writes in the temporary cwd. Route read-only assets
        # to the user's selected install without changing the upstream source.
        upstream_config = predict.get_config
        def get_config():
            config = upstream_config()
            config['domain_text_path'] = str(cache / 'domain/domain_embeddings_qwen_4b.pkl')
            config['nlp_path'] = str(args.qwen_dir) if args.qwen_dir else None
            return config
        predict.get_config = get_config

        fasta = examples / 'example.fasta'
        headers = [line[1:].split()[0] for line in fasta.read_text().splitlines() if line.startswith('>')]
        if headers != [EXAMPLE]:
            raise ValueError(f'Expected original {EXAMPLE} FASTA to use its local domain file; found {headers}')
        config = get_config()
        iprs = predict.parse_domain_file(examples / (EXAMPLE + '.tsv'))
        domain = domain_embed.encode_domain_features_by_list(iprs, config)
        if (domain.shape != (2560,) or not torch.isfinite(domain).all().item()
                or not torch.count_nonzero(domain).item()):
            raise ValueError(f'The published {EXAMPLE} IPR file and domain cache did not yield a valid 2560-D feature.')
        terms = Path(temporary) / 'single_cc.txt'
        terms.write_text(TERM + '\n')
        staged = Path(temporary) / 'result.json'
        sys.argv = ['predict.py', '--fasta', str(fasta), '--go_terms', str(terms),
                    '--domain_dir', str(examples), '--model_dir', str(models),
                    '--obo_file', str(data / 'go_2023_01_01.obo'),
                    '--threshold_cc', '0', '--output', str(staged)]
        with esm_load_context(torch):
            predict.main()
        probability = verify_result(staged)
        os.link(staged, output)  # Publish the checked JSON without replacing an existing file.
    reference = reference_probability(examples / 'predictions.json')
    if reference is None:
        print(f"[REFERENCE] Published probability unavailable in {examples / 'predictions.json'} for {EXAMPLE} GO:{TERM}.")
    else:
        print(f'[REFERENCE] published={reference:.10g} observed={probability:.10g} delta={probability-reference:+.8g} (diagnostic only)')
    print(f'[SMOKE PASS] {EXAMPLE} GO:{TERM} p={probability:.8g} -> {output}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action', choices=('check', 'smoke'))
    p.add_argument('--repo', type=Path, required=True)
    for key in ('data-dir', 'cache-dir', 'model-dir', 'example-dir', 'qwen-dir', 'esm-checkpoint'):
        p.add_argument('--' + key, type=Path)
    p.add_argument('--output', type=Path, default=Path('mzsgo_smoke_cc.json'))
    args = p.parse_args()
    for key in ('esm_checkpoint', 'qwen_dir'):
        if getattr(args, key):
            setattr(args, key, getattr(args, key).expanduser().resolve())
    paths = locations(args)
    if not inspect(args, *paths):
        p.exit(2, 'Missing, empty or Git LFS pointer at a NEEDED path. Place the original assets there or set a path override.\n')
    if args.action == 'smoke':
        smoke(args, *paths)
    else:
        print('[CHECK PASS] Required local files present. Run smoke to verify CUDA, encoders, cache and real CC scoring.')


if __name__ == '__main__':
    main()
