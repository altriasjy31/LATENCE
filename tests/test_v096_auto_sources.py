"""Exercise automatic MF/CC path selection with the project's emitted BP JSON schemas."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
RESOLVER = ROOT / 'scripts/nbs/resolve_v096_aspect_inputs.py'
SOURCE_TEMPLATE = ROOT / 'nbs_models/nbs_protein_go/configs/bp_full_task_v092_geometry_single12800.json'


def write(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(contents, dict):
        contents = json.dumps(contents)
    path.write_text(contents, encoding='utf-8')
    return path


class AutoSourcesTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bp_graph = self.root / 'outputs/latence_nbs/bp_weak_detr/epoch100/bp'
        self.shared = self.root / 'data/bp_archive'
        self.model_parent = self.root / 'assets/bpcache/decoders'
        self.ckpt = {task: self.model_parent / f'{task}_weak_detr' / 'weak_detr_decoder_epoch100.pt'
                     for task in ('bp', 'mf', 'cc')}
        self.vocab = {task: self.root / f'assets/go_columns/go_terms_{task}.tsv'
                      for task in self.ckpt}
        self.models = {task: self.root / f'assets/model_opts/{task}_msa_model_config.pkl'
                       for task in self.ckpt}
        self.metadata = write(self.shared / 'records.pkl', 'metadata')
        self.train_msa = write(self.shared / 'sprot2204/index.pkl', 'msa')
        self.obo = write(self.shared / 'go-basic.obo', 'obo')
        self.ppi = write(self.shared / 'ppi.tsv', 'ppi')
        for task, path in self.ckpt.items():
            write(path, 'checkpoint fixture')
            write(self.vocab[task], 'GO:0000001\n')
            write(self.models[task], 'model')
            write(path.parent / 'args.json', {
                'task': task, 'num_classes': {'bp': 21312, 'mf': 7038, 'cc': 2903}[task],
                'model_config': str(self.models[task]), 'file_address': str(self.metadata),
                'working_address': str(self.train_msa),
            })
            write(self.root / f'data/external_probs/esm2_3b_exp_train/{task}_exp_train_predictions.prop.float16.npy', 'scores')
        write(self.root / 'data/ind_MSA_bin/index.pkl', 'ind')
        source = json.loads(SOURCE_TEMPLATE.read_text())
        source['data']['root'] = str(self.bp_graph)
        source['go_boxsqel']['alignment_manifest'] = str(self.bp_graph / 'nbs_indices/go_boxsqel_512/go_box_alignment_manifest.json')
        self.box = write(self.shared / 'full/boxsqel_full_ontology_manifest.json', {})
        self.relations = write(self.shared / 'full/gg_boxsqel_relations_manifest.json', {})
        source['data'].update(full_go_box_manifest=str(self.box), boxsqel_gg_relations_manifest=str(self.relations))
        for key in ('manifest', 'parser_report'):
            source['go_boxsqel'][key] = str(write(self.shared / f'box_{key}.json', {}))
        write(self.bp_graph / source['data']['representation_manifest'], {
            'task': 'bp', 'checkpoint': str(self.ckpt['bp']),
            'train_args_source': str(self.ckpt['bp'].parent / 'args.json'),
        })
        write(self.bp_graph / source['data']['weak_graph_predictions_manifest'], {
            'task': 'bp', 'checkpoint': {'path': str(self.ckpt['bp'])},
            'go_registry': {'path': str(self.bp_graph / 'gg_relations/go_registry.tsv'), 'num_terms': 21312},
        })
        write(self.bp_graph / 'gg_relations/gg_relations_manifest.json', {
            'task': 'bp', 'vocabulary_source': str(self.vocab['bp']), 'ontology_source': str(self.obo),
        })
        write(self.bp_graph / 'pp_edge_types/pp_edge_types_manifest.json', {
            'task': 'bp', 'source_details': {'ppi': {'input': {'path': str(self.ppi)}}},
        })
        dataset = self.root / 'outputs/latence_nbs_experiments/v094/weak_teacher_dataset'
        snapshot = write(dataset / 'source_config_snapshot.json', source)
        manifest = write(dataset / 'unified_dataset_manifest.json', {
            'schema': 'nbs-weak-dataset-v094-r1', 'task': 'bp', 'complete': True,
            'files': {'source_config_snapshot': snapshot.name}, 'sources': {},
            'source_config': {'path': str(self.root / 'moved/bp/resolved_config.json'),
                              'sha256': hashlib.sha256(snapshot.read_bytes()).hexdigest()},
        })
        self.ref = write(self.root / 'runs/bp/resolved_config.json', {
            'task': 'bp', 'release_version': '0.9.6', 'model_version': '0.9.6',
            'full_task': {'initialization': {'mode': 'fresh'}},
            'data': {'unified_dataset_manifest': str(manifest)},
        })

    def run_resolver(self, task, **env):
        out = self.root / 'recipes' / f'{task}.json'
        result = subprocess.run(
            [sys.executable, str(RESOLVER), '--project-root', str(self.root), '--task', task,
             '--reference-config', str(self.ref), '--output', str(out)],
            cwd=self.root, capture_output=True, text=True, env={**os.environ, **env})
        return result, json.loads(out.read_text()) if out.is_file() else None

    def path(self, value):
        return (self.root / value).resolve()

    def test_archived_bp_sources_map_each_aspect_and_reuse_shared_paths(self):
        for task in ('mf', 'cc'):
            with self.subTest(task=task):
                result, recipe = self.run_resolver(task)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                actual = recipe['inputs']
                self.assertEqual(self.path(actual['stage1_checkpoint']), self.ckpt[task])
                self.assertEqual(self.path(actual['stage1_model_config']), self.models[task])
                self.assertEqual(self.path(actual['go_terms']), self.vocab[task])
                for key, expected in (
                        ('metadata_file', self.metadata), ('train_msa_index', self.train_msa),
                        ('go_obo', self.obo), ('ppi_tsv', self.ppi)):
                    self.assertEqual(self.path(actual[key]), expected, key)
                self.assertEqual(self.path(recipe['full_go_box_manifest']), self.box)
                self.assertEqual(self.path(recipe['boxsqel_gg_relations_manifest']), self.relations)
                self.assertIn(task, Path(actual['weak_external_prob']).name)
                self.assertNotEqual(self.path(recipe.get('graph_root') or recipe['output_root']), self.bp_graph)

    def test_never_substitutes_different_epoch_or_bp_checkpoint(self):
        self.ckpt['mf'].unlink()
        decoy = write(self.ckpt['mf'].with_name('weak_detr_decoder_epoch145.pt'), 'different epoch')
        result, recipe = self.run_resolver('mf')
        if result.returncode == 0:
            self.assertIsNotNone(recipe)
            actual = self.path(recipe['inputs']['stage1_checkpoint'])
            self.assertNotIn(actual, (decoy, self.ckpt['bp']))
            self.assertFalse(actual.exists())
        else:
            self.assertIn('MF_STAGE1', result.stderr + result.stdout)

    def test_preserves_bp_expert_propagation_when_only_raw_target_scores_exist(self):
        folder = self.root / 'data/external_probs/esm2_3b_exp_train'
        expected = folder / 'mf_exp_train_predictions.prop.float16.npy'
        expected.unlink()
        write(folder / 'mf_exp_train_predictions.float16.npy', 'unpropagated')
        result, recipe = self.run_resolver('mf')
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertEqual(self.path(recipe['inputs']['weak_external_prob']), expected)
        self.assertFalse(expected.exists())

    def test_explicit_target_checkpoint_overrides_a_different_run_tag(self):
        self.ckpt['mf'].unlink()
        alternate = self.root / 'other/mf_weak_detr_alternate/weak_detr_decoder_epoch80.pt'
        write(alternate, 'chosen checkpoint')
        write(alternate.parent / 'args.json', {'task': 'mf', 'num_classes': 7038})
        result, recipe = self.run_resolver('mf', MF_STAGE1=str(alternate))
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertEqual(self.path(recipe['inputs']['stage1_checkpoint']), alternate)

    def test_auto_training_plan_uses_global_ontology_and_task_alignment(self):
        result, _ = self.run_resolver('mf')
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        # Stage 2 training never consumes this independent-test MSA index.
        (self.root / 'data/ind_MSA_bin/index.pkl').unlink()
        plan = subprocess.run(
            [sys.executable, str(RESOLVER.with_name('prepare_v096_aspect_inputs.py')),
             'plan', '--task', 'mf', '--recipe', str(self.root / 'recipes/mf.json'),
             '--project-root', str(self.root), '--training-only'],
            cwd=self.root, capture_output=True, text=True)
        self.assertEqual(plan.returncode, 0, plan.stderr + plan.stdout)
        report = json.loads(plan.stdout)
        names = {step['name'] for step in report['steps']}
        self.assertIn('task_box_alignment', names)
        self.assertFalse(names.intersection({'ontology_relations', 'full_ontology', 'external_inputs'}))
        self.assertNotIn(str(self.root / 'data/ind_MSA_bin/index.pkl'), report['missing_raw_assets'])

    def test_two_argument_entry_reuses_target_dataset_without_external_cache(self):
        scripts = self.root / 'scripts/nbs'
        scripts.mkdir(parents=True)
        for name in ('start_v096_aspect.sh', 'configure_nbs_v096_aspect.py',
                     'run_nbs_v094.py', 'prepare_v096_aspect_inputs.py', RESOLVER.name):
            shutil.copy2(ROOT / 'scripts/nbs' / name, scripts / name)
        # Replace only the two expensive GPU consumers by argument recorders.
        recorder = (
            'import json, os, sys\n'
            'from pathlib import Path\n'
            'Path(sys.argv[1]).write_text(json.dumps({'
            '"gpu":os.environ["CUDA_VISIBLE_DEVICES"], "args":sys.argv[2:]}))\n')
        write(self.root / 'record.py', recorder)
        write(scripts / 'prepare_v096_aspect_esm.sh', 'exec "$PYTHON" record.py esm.json "$@"\n')
        write(scripts / 'run_nbs_v096_aspect.py', 'import runpy,sys\n'
              'sys.argv.insert(1, "train.json")\nrunpy.run_path("record.py")\n')
        parent = self.root / 'outputs/latence_nbs_experiments/v096'
        reference = json.loads(self.ref.read_text())
        reference['full_task'] = json.loads((ROOT / 'configs/nbs/v096_scratch_single12800.json').read_text())['full_task']
        reference['full_task']['experiment_revision'] = '0.9.6-esm-penultimate-r1'
        bp_esm = write(self.root / 'assets/esm/custom_bp/manifest.json', {'dtype': 'float32'})
        reference['data']['esm_features_manifest'] = str(bp_esm)
        write(parent / 'esm_penultimate_single12800_scratch/resolved_config.json', reference)
        dataset = write(parent / 'mf_dataset/unified_dataset_manifest.json', {'complete': True, 'task': 'mf'})
        source = write(parent / 'mf_source/resolved_config.json', {'task': 'mf', 'data': {
            'root': str(self.root / 'graphs/mf'), 'unified_dataset_manifest': str(dataset),
            'weak_graph_predictions_manifest': 'weak_graph_predictions_full_task_top512/weak_graph_predictions_manifest.json',
            'representation_manifest': 'features/representation_manifest.json',
        }})
        env = {k: v for k, v in os.environ.items() if not k.startswith('V096_')}
        env['PYTHON'] = sys.executable
        run = subprocess.run(['bash', str(scripts / 'start_v096_aspect.sh'), 'mf', '1'],
                             cwd=self.root, env=env, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
        for log in ('esm.json', 'train.json'):
            record = json.loads((self.root / log).read_text())
            self.assertEqual(record['gpu'], '1')
            args = record['args']
            self.assertEqual(args[args.index('--task') + 1], 'mf')
            self.assertEqual(args[args.index('--gpu') + 1], '1')
            if log == 'esm.json':
                self.assertEqual(args[args.index('--bp-manifest') + 1], str(bp_esm))
            else:
                self.assertEqual(args[0], 'train')
                self.assertEqual(args[args.index('--source-config') + 1], str(source))
                self.assertEqual(args[args.index('--dataset-dir') + 1], str(dataset.parent))
                self.assertNotIn('--init-from', args)


if __name__ == '__main__':
    unittest.main()
