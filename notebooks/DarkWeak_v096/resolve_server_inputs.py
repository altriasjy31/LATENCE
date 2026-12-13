#!/usr/bin/env python3
"""Fill recoverable Dark–Weak paths from the original server manifests."""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from dw_full_cohort import IPR_MATRICES
from dw_io import (METHODS, NS, PANELS, Settings, id_list, jsonread, jsonwrite, load_input, prepare,
                   publish_dir, sha, table_writer)
from predict_adapters import preflight, source_type, verify_binary_msa


def candidates(values, *bases):
    seen = set()
    for value in values:
        if not isinstance(value, (str, Path)) or not value or 'FILL_' in str(value):
            continue
        path = Path(value).expanduser()
        for base in (Path('/'),) if path.is_absolute() else bases:
            p = (base / path).resolve()
            if p not in seen:
                seen.add(p)
                yield p


def files(values, *bases):
    return [p for p in candidates(values, *bases) if p.is_file()]


def read_json(path):
    if path and path.is_file():
        value = jsonread(path)
        if not isinstance(value, dict):
            raise ValueError(f'Expected a JSON object: {path}')
        return value
    return {}


def recorded_path(record, key):
    value = record.get(key)
    return value.get('path') if isinstance(value, dict) else value


class Resolver:
    def __init__(self, source, new_config, extra_msa, historical_all=False):
        self.source = Settings(source)
        self.path = new_config
        self.data = copy.deepcopy(self.source.data)
        self.project = self.source.project
        self.data['project'] = str(self.project)
        if historical_all and self.source.scope != 'historical_all':
            self.data['scope'] = 'historical_all'
            self.data['run_dir'] = str(self.source.run.with_name('historical_all_v1'))
            for task in NS:
                record = self.source.method('LATENCE', task)
                if record.get('kind', 'latence') != 'latence':
                    continue
                reset = {key: None for key in ('input_dir', 'export_manifest', 'source_fasta', 'esm_penultimate')
                         if record.get(key)}
                if reset:
                    self.data.setdefault('methods', {}).setdefault('LATENCE', {}).setdefault(task, {}).update(reset)
        self.data_root = self.source.frozen.parent.parent
        self.extra_msa = extra_msa
        self.rows = []
        self._hashes = {}

    def add(self, task, field, status, path=None, detail=''):
        self.rows.append(dict(task=task, field=field, status=status, path=str(path or ''), detail=detail))

    def digest(self, path):
        if path not in self._hashes:
            self._hashes[path] = sha(path)
        return self._hashes[path]

    def matching(self, paths, expected):
        if isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected):
            return next((p for p in paths if self.digest(p) == expected), None)
        return None

    def current_value(self, key):
        p = self.data.get(key)
        return self.source.path(p) if p else None

    def shared(self, tasks):
        """Locate the original benchmark and historical table before preparing any rows."""
        roots = [self.source.frozen, self.project / 'data/dark_weak_test/unified']
        excluded = set()
        meta_paths = files([self.data.get('eval_metadata_manifest'),
                           *(root.parent / 'eval_metadata_manifest.json' for root in roots)], self.project)
        eval_manifest = read_json(meta_paths[0]) if meta_paths else {}
        expected_unified = eval_manifest.get('unified_manifest_sha256')
        for root in dict.fromkeys(roots):
            manifest = root / 'unified_manifest.json'
            if not manifest.is_file():
                continue
            if expected_unified and self.digest(manifest) != expected_unified:
                excluded.add(root)
                self.add('all', 'unified', 'sha_mismatch', root, 'Does not match the evaluation manifest')
                continue
            self.data['unified'] = str(root)
            break
        root = self.current_value('unified')
        manifest_path = root / 'unified_manifest.json'
        if root in excluded or not manifest_path.is_file():
            self.add('all', 'unified_manifest', 'missing_compatible', manifest_path)
            return False
        self.add('all', 'unified_manifest', 'found', manifest_path)
        unified = read_json(manifest_path)
        for sub in ('protein_ids.txt', 'tables/full_dark_weak_cohort.tsv'):
            path = root / sub
            self.add('all', sub, 'found' if path.is_file() else 'missing', path)

        cohort_source = unified.get('input_2022_cohort')
        relocated = self.data_root / Path(cohort_source).name if cohort_source else None
        historical = files([self.data.get('historical_sequences'), cohort_source, relocated],
                           self.project, self.data_root, root.parent, self.project / 'data')
        if historical:
            self.data['historical_sequences'] = str(historical[0])
        self.add('all', 'historical_sequences', 'found' if historical else 'missing',
                 historical[0] if historical else self.current_value('historical_sequences'),
                 'Recorded T0 source; prepare verifies each selected sequence')

        obo = unified.get('ontology_2022', '')
        obo_paths = files([self.data.get('go_obo'), obo], self.project, self.data_root,
                          self.project / 'data', root.parent)
        hashes = {v for k, v in unified.get('file_hashes', {}).items()
                  if Path(k).name == Path(obo).name}
        chosen = next((p for p in obo_paths if self.digest(p) in hashes), None)
        if chosen:
            self.data['go_obo'] = str(chosen)
        self.add('all', 'go_obo', 'verified' if chosen else 'missing_compatible', chosen,
                 'SHA-256 compared with unified_manifest.json')

        if meta_paths:
            self.data['eval_metadata_manifest'] = str(meta_paths[0])
            self.add('all', 'eval_metadata_manifest', 'found', meta_paths[0])
        else:
            self.add('all', 'eval_metadata_manifest', 'missing', self.current_value('eval_metadata_manifest'))
        label_paths = files([self.data.get('eval_metadata'), eval_manifest.get('output_metadata')],
                            self.project, self.data_root, root.parent, self.project / 'data')
        if label_paths:
            self.data['eval_metadata'] = str(label_paths[0])
        self.add('all', 'eval_metadata', 'found' if label_paths else 'missing',
                 label_paths[0] if label_paths else self.current_value('eval_metadata'),
                 'evaluate verifies the pickle SHA-256')

        split_roots = list(candidates([self.data.get('eval_split_ids'), eval_manifest.get('split_id_lists'),
                                      root.parent / 'eval_split_ids'],
                                     self.project, self.data_root, root.parent))
        eligible = [Path(split) / f'{task}_protein_ids.txt'
                    for split, _ in PANELS.values() for task in tasks]
        chosen = next((p for p in split_roots if all((p / f).is_file() for f in eligible)), None)
        if chosen:
            self.data['eval_split_ids'] = str(chosen)
        if self.data.get('scope', self.source.scope) == 'followup_ids':
            self.add('all', 'eval_split_ids', 'found' if chosen else 'missing_complete_selection',
                     chosen or self.current_value('eval_split_ids'))
        for task in tasks:
            for name in ('go_ids.txt', 'vocabulary_mapping.tsv'):
                path = root / 'labels' / task / name
                self.add(task, name, 'found' if path.is_file() else 'missing', path)
            if self.data.get('scope', self.source.scope) == 'historical_all':
                for panel, name in (*IPR_MATRICES.items(), ('ipr_row_axis', 'row_metadata')):
                    path = root / 'labels' / task / (name + ('.tsv' if panel == 'ipr_row_axis' else '.npz'))
                    self.add(task, panel, 'found' if path.is_file() else 'missing_reference', path)
        return True

    def latence_stage1(self, task, record, train):
        data = train.get('data', {})
        roots = list(candidates([data.get('root'), record.get('data_root')], self.project, self.data_root))
        roots = [p for p in roots if p.is_dir()]
        rep_paths = files([record.get('representation_manifest'), data.get('representation_manifest'),
                          *(p / 'features/representation_manifest.json' for p in roots)],
                          *roots, self.project, self.data_root)
        weak_paths = files([record.get('weak_graph_manifest'), data.get('weak_graph_predictions_manifest'),
                           *(p / rel for p in roots for rel in (
                               'weak_graph_predictions_full_task_top512/weak_graph_predictions_manifest.json',
                               'weak_graph_predictions/weak_graph_predictions_manifest.json'))],
                           *roots, self.project, self.data_root)
        if not (roots and rep_paths and weak_paths):
            self.add(task, 'LATENCE.stage1_graph', 'missing', record.get('data_root'),
                     'Need both representation and weak graph prediction manifests')
            return []
        rep = read_json(rep_paths[0])
        weak = read_json(weak_paths[0])
        if weak.get('task', task) != task:
            raise ValueError(f'{weak_paths[0]} declares task {weak["task"]}, expected {task}')
        checkpoint = weak.get('checkpoint')
        hashes = {v for v in (rep.get('checkpoint_sha256'),
                              checkpoint.get('sha256') if isinstance(checkpoint, dict) else None)
                  if v}
        ckpts = [record.get('stage1_checkpoint'), recorded_path(rep, 'checkpoint'),
                 recorded_path(weak, 'checkpoint')]
        for old in ckpts[1:3]:
            p = Path(old) if isinstance(old, str) else Path()
            if p.parent.name and p.suffix in ('.pt', '.pth'):
                tail = Path('outputs/weak_exp_train_detr') / p.parent.name / p.name
                ckpts.extend((self.project / tail, self.data_root / tail))
        if task == 'bp':
            known = Path('outputs/weak_exp_train_detr/bp_weak_detr_v3_expert_prob_warmstart340_to400'
                         '/weak_detr_decoder_epoch100.pt')
            ckpts.extend((self.data_root / known, self.project / known))
        options = files(ckpts, self.project, self.data_root)
        verified = self.matching(options, next(iter(hashes))) if len(hashes) == 1 else None
        if verified:
            record.update(data_root=str(roots[0]), stage1_checkpoint=str(verified),
                          representation_manifest=str(rep_paths[0]), weak_graph_manifest=str(weak_paths[0]))
            self.add(task, 'LATENCE.stage1_checkpoint', 'verified', verified,
                     f'SHA-256 from {rep_paths[0]} and {weak_paths[0]}')
        else:
            self.add(task, 'LATENCE.stage1_checkpoint', 'missing_compatible',
                     options[0] if options else record.get('stage1_checkpoint'),
                     f'{len(options)} live candidate(s); {len(hashes)} distinct recorded SHA-256 value(s)')
        recorded_args = [rep.get('train_args_source')]
        if isinstance(checkpoint, dict):
            recorded_args.extend(checkpoint.get('training_config_sources') or [])
        args_paths = files(recorded_args, self.project, self.data_root)
        if verified and args_paths and record.get('train_args_json') in (None, '', 'auto'):
            selected = args_paths[0]
            if selected.suffix == '.json' and read_json(selected).get('task', task) == task:
                record['train_args_json'] = str(selected)
        nearby_args = []
        if verified:
            nearby_args = [verified.parent / 'args.json', verified.parent.parent / 'args.json']
        return files([record.get('train_args_json'), *args_paths, *nearby_args],
                     self.project, self.data_root)

    def msa_view_sources(self, task, paths):
        found, assemblies = [], []
        for path in paths:
            manifest = path.with_suffix('.manifest.json')
            if not manifest.is_file():
                continue
            try:
                info = read_json(manifest)
            except (OSError, ValueError) as exc:
                self.add(task, 'LATENCE.msa_view', 'rejected', manifest, str(exc))
                continue
            if info.get('schema') != 'latence_msa_index_view_v1':
                continue
            if self.matching([path], info.get('view_sha256')) is None:
                self.add(task, 'LATENCE.msa_view', 'sha_mismatch', path)
                continue
            records = info.get('source_indices', [])
            matched = []
            for source in records:
                choices = files([source.get('index_path')], path.parent, self.project, self.data_root)
                checked = self.matching(choices, source.get('index_sha256'))
                if checked:
                    matched.append(checked)
            found.extend(matched)
            policy = info.get('duplicate_policy', 'error')
            if len(matched) == len(records) and len(matched) > 1 and policy in ('first', 'error'):
                assembly = (tuple(matched), policy)
                if assembly not in assemblies:
                    assemblies.append(assembly)
        return found, assemblies

    def assemble_msa(self, cfg, task, folder, assemblies):
        output = cfg.run / 'msa' / task
        builder = self.project / 'scripts/dark_weak/prepare_msa_index_view.py'
        if not builder.is_file() or output.exists():
            return None
        for paths, policy in assemblies:
            try:
                with publish_dir(output) as stage:
                    index = stage / 'index.pkl'
                    command = [sys.executable, str(builder), '--target-ids', str(folder / 'protein_ids.txt'),
                               '--out-index', str(index), '--duplicate-policy', policy]
                    for path in paths:
                        command.extend(('--source-index', str(path)))
                    result = subprocess.run(command, cwd=self.project, text=True, capture_output=True)
                    if result.returncode:
                        raise ValueError(result.stderr.strip().splitlines()[-1] if result.stderr.strip()
                                         else f'MSA view builder exited with code {result.returncode}')
                    verify_binary_msa(index, folder)
                    manifest = index.with_suffix('.manifest.json')
                    info = read_json(manifest)
                    info['view_index'] = str(output / index.name)
                    jsonwrite(manifest, info)
            except (OSError, ValueError, KeyError, TypeError, EOFError, pickle.PickleError) as exc:
                self.add(task, 'LATENCE.msa_assembly', 'rejected', output, str(exc))
                continue
            return output / 'index.pkl'
        return None

    def latence_msa(self, cfg, task, record, training_sources, prepared):
        bench = self.current_value('unified').parent
        folder = cfg.input_dir(task)
        ckpt = record.get('stage1_checkpoint')
        train_args = list(training_sources)
        if isinstance(ckpt, str) and 'FILL_' not in ckpt:
            where = self.source.path(ckpt)
            train_args += [where.parent / 'train_args.json', where.with_suffix('.train_args.json')]
        recorded = [read_json(p).get('working_address') for p in
                    files(train_args, self.project, self.data_root) if p.suffix == '.json']
        options = files(
            [record.get('msa_index'), *self.extra_msa, bench / f'msa_v094_{task}/index.pkl',
             *sorted(bench.glob('msa*/index.pkl')), *recorded,
             cfg.run / 'msa' / task / 'index.pkl',
             self.data_root / 'sprot_2204_MSA_bin/index.pkl',
             self.data_root.parent / 'sprot_2204_MSA_bin/index.pkl',
             self.project / 'data/sprot_2204_MSA_bin/index.pkl'],
            self.project, self.data_root, bench)
        assemblies = []
        if cfg.scope == 'historical_all':
            sources, assemblies = self.msa_view_sources(task, options)
            options = list(dict.fromkeys([*options, *sources]))
        if not prepared:
            self.add(task, 'LATENCE.msa_index', 'awaiting_query_input',
                     options[0] if options else None, f'{len(options)} candidate index(es) found')
            return
        for path in options:
            try:
                verify_binary_msa(path, folder)
            except (OSError, ValueError, KeyError, TypeError, EOFError, pickle.PickleError) as exc:
                self.add(task, 'LATENCE.msa_index_candidate', 'rejected', path, str(exc))
                continue
            record['msa_index'] = str(path)
            self.add(task, 'LATENCE.msa_index', 'verified_query_tokens', path,
                     'Full frozen query coverage. Homolog database time provenance requires separate evidence.')
            return
        built = self.assemble_msa(cfg, task, folder, assemblies) if assemblies else None
        if built:
            record['msa_index'] = str(built)
            self.add(task, 'LATENCE.msa_index', 'verified_query_tokens', built,
                     'Complete validated view over the original historical source indices')
            return
        self.add(task, 'LATENCE.msa_index', 'missing_compatible',
                 record.get('msa_index'), f'{len(options)} candidates checked against frozen query tokens')

    def latence_esm(self, cfg, task, record, train):
        queries = cfg.input_dir(task) / 'protein_ids.txt'
        manifest = train.get('data', {}).get('esm_features_manifest')
        if not (queries.is_file() and manifest):
            return
        paths = files([manifest], self.project, self.data_root)
        if not paths:
            self.add(task, 'LATENCE.esm_training_manifest', 'missing', manifest)
            return
        path = paths[0]
        info = read_json(path)
        ids_source = recorded_path(info.get('files', {}), 'protein_ids') or info.get('ids_file')
        ids_files = files([ids_source], path.parent, self.project)
        if not ids_files:
            self.add(task, 'LATENCE.esm_training_ids', 'missing', ids_source)
            return
        wanted = set(id_list(queries))
        missing = wanted - set(id_list(ids_files[0]))
        self.add(task, 'LATENCE.esm_training_ids', 'covered' if not missing else 'partial', ids_files[0],
                 f'{len(wanted) - len(missing)}/{len(wanted)} query IDs')
        if not missing or record.get('esm') or record.get('esm_penultimate'):
            return
        source = self.matching(files([info.get('source_model_path'), self.project / 'esm_models/model.py'],
                                     self.project, self.data_root), info.get('source_model_sha256'))
        head_paths = []
        for segment in info.get('segments', []):
            hits = files([segment.get('checkpoint')], self.project, self.data_root)
            head = self.matching(hits, segment.get('checkpoint_sha256'))
            if not head:
                self.add(task, 'LATENCE.esm_classifier', 'missing_compatible', segment.get('checkpoint'))
                return
            head_paths.append(str(head))
        raw_dirs = [p for p in candidates(info.get('plm_cache_dirs', []), self.project, self.data_root) if p.is_dir()]
        raw_missing = sum(not any((d / f'{p}.npy').is_file() for d in raw_dirs) for p in wanted)
        backbones = files([self.data_root / 'esm_models/esm2_t36_3B_UR50D.pt',
                          self.project / 'data/esm_models/esm2_t36_3B_UR50D.pt'],
                          self.project)
        if (not source or not head_paths or info.get('repr_layers') != [34, 35, 36]
                or raw_missing and (not backbones or not (source.parent / 'plm.py').is_file())):
            self.add(task, 'LATENCE.esm_supplement', 'missing_source_or_features', path,
                     f'{raw_missing} query IDs without a recorded raw cache')
            return
        expr = {'esm_source_dir': str(source.parent), 'checkpoints': head_paths,
                'features_dirs': list(map(str, raw_dirs)), 'dtype': info.get('dtype', 'float16')}
        if raw_missing:
            expr['esm_checkpoint'] = str(backbones[0])
        record['esm'] = expr
        self.add(task, 'LATENCE.esm_supplement', 'configured', source,
                 f'Original head order and SHA-256 checked; {raw_missing} query IDs need PLM extraction')

    def latence(self, task, prepared):
        cfg = Settings(self.path)
        if source_type(cfg.method('LATENCE', task), 'LATENCE') != 'latence':
            return
        effective = cfg.method('LATENCE', task)
        if effective.get('input_dir') or effective.get('export_manifest'):
            self.add(task, 'LATENCE.native_input', 'configured', effective.get('input_dir'))
            return
        native = files([effective.get('config')], self.project, self.data_root)
        if not native:
            self.add(task, 'LATENCE.resolved_config', 'missing', effective.get('config'))
            return
        train = read_json(native[0])
        if train.get('task', task) != task:
            raise ValueError(f'{native[0]} declares task {train["task"]}, expected {task}')
        self.add(task, 'LATENCE.resolved_config', 'found', native[0])
        before = dict(effective)
        train_sources = self.latence_stage1(task, effective, train)
        self.latence_msa(cfg, task, effective, train_sources, prepared)
        if prepared:
            self.latence_esm(cfg, task, effective, train)
        target = self.data.setdefault('methods', {}).setdefault('LATENCE', {}).setdefault(task, {})
        target.update({k: v for k, v in effective.items() if k not in before or v != before[k]})

    def baseline_hints(self, task, cfg, extra_roots):
        bases = (self.project, self.data_root, self.data_root.parent, *extra_roots)
        name = NS[task]
        for method, aliases, marker, layouts in (
            ('InterLabelGO', ('esm_models', 'interlabelgo', 'InterLabelGO'), 'model.py',
             ('plm.py',)),
            ('MZSGO', ('MZSGO', 'MZSGO-main', 'MZSGO-official'), 'model.py',
             (f'ckpt/cafa5/MZSGO/{name}.pt',
              'data/embeddings_cache/domain/domain_embeddings_qwen_4b.pkl')),
            ('ENGINE', ('ENGINE', 'ENGINE-main', 'wangziwen/ENGINE'), 'model.py',
             (f'model/train/best_model_{task}.pt', f'model/best_model_{task}.pt')),
            ('COSMOS', ('COSMOS', 'COSMOS-main'), 'inference.py',
             (f'data/{task}_fewshot/train.txt', f'data/{task}_fewshot/relation2id.json',
              f'checkpoints/{task}_fewshot/best_graph_classifier.pth')),
        ):
            record = cfg.method(method, task)
            roots = candidates([record.get('repo'), record.get('esm_source_dir'), *extra_roots,
                                *(base / alias for base in bases for alias in aliases)], self.project)
            for root in roots:
                options = [root / layout for layout in layouts if (root / layout).is_file()]
                if (root / marker).is_file():
                    options.insert(0, root)
                for option in options:
                    self.add(task, method + '.candidate', 'located', option,
                             'Existing path; check the original inference variant and file identity')


def write_json_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--out-config', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--tasks', nargs='+', choices=tuple(NS), default=['bp'])
    parser.add_argument('--historical-all', action='store_true',
                        help='Use every frozen T0 protein in a separate historical_all_v1 run')
    parser.add_argument('--msa-index', action='append', type=Path, default=[],
                        help='Additional trusted historical view or binary index (repeatable)')
    parser.add_argument('--asset-root', action='append', type=Path, default=[],
                        help='Additional baseline repository or parent directory (repeatable)')
    parser.add_argument('--prepare', action='store_true', help='Build and verify the benchmark query inputs')
    args = parser.parse_args()
    args.config, args.out_config, args.report = (p.resolve() for p in (args.config, args.out_config, args.report))
    if len({args.config, args.out_config, args.report}) != 3:
        parser.error('Use different paths for the source config, resolved config and report')
    tasks = tuple(dict.fromkeys(args.tasks))
    resolver = Resolver(args.config, args.out_config, args.msa_index, args.historical_all)
    errors = (OSError, ValueError, KeyError, RuntimeError, TypeError)
    can_prepare = False
    try:
        can_prepare = resolver.shared(tasks)
    except errors as exc:
        resolver.add('all', 'benchmark', 'blocked', detail=str(exc))
    write_json_atomic(args.out_config, resolver.data)
    prepared = Settings(args.out_config)
    for task in tasks:
        input_ready = False
        if args.prepare:
            try:
                if not can_prepare:
                    raise ValueError('A compatible frozen benchmark is required')
                prepare(prepared, (task,))
                info = load_input(prepared, task)
                input_ready = True
                resolver.add(task, 'query_inputs', 'prepared', prepared.input_dir(task),
                             f'{info["protein_count"]} queries × {info["go_count"]} candidate GO')
            except errors as exc:
                resolver.add(task, 'query_inputs', 'blocked', prepared.input_dir(task), str(exc))
        elif can_prepare and (prepared.input_dir(task) / 'input_manifest.json').is_file():
            try:
                load_input(prepared, task)
                input_ready = True
            except errors as exc:
                resolver.add(task, 'query_inputs', 'blocked', prepared.input_dir(task), str(exc))
        try:
            resolver.latence(task, input_ready)
        except errors as exc:
            resolver.add(task, 'LATENCE.input_resolution', 'blocked', detail=str(exc))
    write_json_atomic(args.out_config, resolver.data)
    resolved = Settings(args.out_config)
    for task in tasks:
        resolver.baseline_hints(task, resolved, [path.resolve() for path in args.asset_root])
        for method in METHODS:
            status, details = preflight(resolved, task, method)
            resolver.add(task, method, status, detail=' | '.join(details))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('w', encoding='utf-8', newline='') as stream:
        writer = table_writer(stream, ['task', 'field', 'status', 'path', 'detail'])
        writer.writerows(resolver.rows)
    for row in resolver.rows:
        if row['field'] in ('query_inputs', 'LATENCE.stage1_checkpoint', 'LATENCE.msa_index', 'LATENCE'):
            print(f'{row["task"]} {row["field"]} {row["status"]} {row["detail"]}', flush=True)
    print(f'Resolved configuration: {args.out_config}\nReport: {args.report}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
