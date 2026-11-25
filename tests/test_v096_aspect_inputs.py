"""MF/CC upstream commands, preflight and existing-graph separation."""
from copy import deepcopy
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('aspect_inputs', ROOT / 'scripts/nbs/prepare_v096_aspect_inputs.py')
up = importlib.util.module_from_spec(spec); spec.loader.exec_module(up)


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) if isinstance(value, dict) else value, encoding='utf-8')


def template_root(directory):
    root = Path(directory)
    target = root / up.TEMPLATE; target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / up.TEMPLATE, target)
    return root


def existing_graph(root, task='mf'):
    recipe = up.recipe_template(task); recipe['graph_root'] = 'existing/' + task
    graph = root / recipe['graph_root']
    config = up.bootstrap_config(recipe, root)
    write(graph / 'features/protein_registry.csv', 'protein_idx,protein_id,role,role_row_idx\n0,P0,core,0\n')
    lines = ['go_idx\tinput_go_id\tgo_id\tname\tnamespace\tstatus']
    for index in range(up.TASKS[task][1]):
        term = f'GO:{index + 1000000}'
        lines.append(f'{index}\t{term}\t{term}\tx\t{up.TASKS[task][0]}\tactive')
    write(graph / 'gg_relations/go_registry.tsv', '\n'.join(lines) + '\n')
    for key, value in config['data'].items():
        if key == 'root': continue
        target = up.resolve(root if key in ('full_go_box_manifest', 'boxsqel_gg_relations_manifest') else graph, value)
        write(target, {'task': task, 'go_registry': {'num_terms': up.TASKS[task][1]}})
    for key in ('manifest', 'parser_report', 'alignment_manifest'):
        write(config['go_boxsqel'][key], {})
    return recipe, config


class UpstreamInputTests(unittest.TestCase):
    def test_task_scoped_commands_preserve_real_export_protocol(self):
        for task in ('mf', 'cc'):
            steps = up.plan_commands(up.recipe_template(task), ROOT)
            self.assertEqual([step['name'] for step in steps], list(up.STEPS))
            first, weak = steps[0]['command'], steps[2]['command']
            self.assertEqual(first[first.index('--sample-seed') + 1], '3407')
            self.assertEqual(weak[weak.index('--sample-seed') + 1], '1')
            self.assertEqual(first[first.index('--num-classes') + 1], str(up.TASKS[task][1]))
            self.assertEqual(first[first.index('--top-k') + 1], '64')
            self.assertEqual(first[first.index('--max-len') + 1], '2048')
            for step in steps:
                command = step['command']
                self.assertNotIn('v095', ' '.join(command))
                self.assertNotIn('--overwrite', command)
                if '--task' in command: self.assertEqual(command[command.index('--task') + 1], task)
            self.assertIn('--roles', first)
            self.assertEqual(first[first.index('--roles') + 1], 'core,weak')
            gold = next(s for s in steps if s['name'] == 'gold')['command']
            self.assertEqual(gold[gold.index('--mode') + 1], 'train')
            self.assertEqual(gold[gold.index('--label-key') + 1], 'prop_annotations')

    def test_template_cli_accepts_actual_assets_without_an_editor(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'mf.json'
            self.assertEqual(up.main(['template', '--task', 'mf', '--recipe', str(path),
                '--project-root', str(ROOT), '--stage1-checkpoint', '/actual/mf.pt',
                '--graph-root', '/actual/mf_graph', '--external-input-dir', '/actual/mf_test']), 0)
            recipe = up.read_json(path)
            self.assertEqual(recipe['inputs']['stage1_checkpoint'], '/actual/mf.pt')
            self.assertEqual(recipe['graph_root'], '/actual/mf_graph')
            self.assertEqual(recipe['external_input_dir'], '/actual/mf_test')
            self.assertEqual(recipe['inputs']['go_terms'], 'data/go_edges/go_terms_mf.txt')

    def test_raw_missing_assets_fail_before_any_subprocess(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(up.subprocess, 'run') as run:
                with self.assertRaisesRegex(FileNotFoundError, 'before any GPU') as raised:
                    up.execute_recipe(up.recipe_template('mf'), Path(temp), gpu='3', python=sys.executable)
                run.assert_not_called()
            self.assertIn('stage1_checkpoint', str(raised.exception))
            self.assertIn('ppi', str(raised.exception))
            self.assertFalse((Path(temp) / 'outputs').exists())

    def test_failed_existing_graph_does_not_freeze_bad_configuration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = template_root(temp)
            recipe = up.recipe_template('cc'); recipe['graph_root'] = 'missing_graph'
            with self.assertRaisesRegex(ValueError, 'Existing graph is incomplete'):
                up.execute_recipe(recipe, root, gpu='2', python=sys.executable)
            self.assertFalse(up.locations(recipe, root)['source_config'].exists())

    def test_existing_graph_needs_no_stage1_raw_inputs_and_reports_external(self):
        with tempfile.TemporaryDirectory() as temp:
            root = template_root(temp)
            recipe, config = existing_graph(root)
            self.assertIsNone(recipe['inputs']['stage1_checkpoint'])
            report = up.recipe_report(recipe, root)
            self.assertTrue(report['complete'])
            self.assertNotIn('missing_raw_assets', report)
            self.assertFalse(report['external']['complete'])
            self.assertIn('--msa-index', report['external_build_command'])
            with patch.object(up.subprocess, 'run') as run:
                with self.assertRaisesRegex(FileNotFoundError, 'before any GPU'):
                    up.execute_recipe(recipe, root, gpu='3', python=sys.executable)
                run.assert_not_called()
            self.assertFalse(up.locations(recipe, root)['source_config'].is_file())
            self.assertEqual(config['full_task']['label_split'], 'all_seen')
            self.assertEqual(config['bootstrap_provenance']['kind'], 'configuration_only_no_stage2_training_or_checkpoint')

    def test_task_and_fixed_axis_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = template_root(temp)
            recipe, config = existing_graph(root)
            weak = up.resolve(config['data']['root'], config['data']['weak_graph_predictions_manifest'])
            write(weak, {'task': 'bp', 'go_registry': {'num_terms': 21312}})
            report = up.check_source(root / 'source.json', 'mf', root, config=config)
            self.assertFalse(report['complete'])
            self.assertTrue(any('task=' in issue for issue in report['issues']))
            recipe['num_classes'] = 7
            path = root / 'recipe.json'; write(path, recipe)
            with self.assertRaisesRegex(ValueError, 'fixed GO axis'): up.load_recipe(path, 'mf')

    def test_selected_box_artifact_maps_best_and_auto_args_are_bound(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); recipe = up.recipe_template('cc')
            recipe['artifact_selection'] = 'selected'
            recipe['inputs']['stage1_checkpoint'] = 'models/cc.pt'
            write(root / 'models/cc.pt', 'checkpoint')
            write(root / 'models/args.json', {'task': 'cc'})
            write(root / recipe['inputs']['boxsqel_manifest'], {
                'artifacts': {'best_checkpoint': 'box/best.pt', 'final_checkpoint': 'box/final.pt'},
                'config': {'data_file': 'data/go.norm'}})
            values = up.input_paths(recipe, root)
            self.assertEqual(values['boxsqel_checkpoint'], str(root / 'box/best.pt'))
            self.assertEqual(values['stage1_train_args_json'], str(root / 'models/args.json'))

    def test_check_returns_failure_for_missing_external_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = template_root(temp)
            recipe, _ = existing_graph(root)
            path = root / 'recipe.json'; write(path, recipe)
            with redirect_stdout(io.StringIO()):
                code = up.main(['check', '--task', 'mf', '--recipe', str(path), '--project-root', str(root)])
            self.assertEqual(code, 2)

    def test_external_manifest_hashes_aspect_and_graph_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = template_root(temp); recipe, config = existing_graph(root)
            directory = up.locations(recipe, root)['external_input_dir']; directory.mkdir(parents=True)
            (directory / 'protein_ids.txt').write_text('NEW1\n')
            arrays = {'ind_test_repr.f16.npy': np.zeros((1, 4), np.float16),
                'backbone_ind_test_prob.f16.npy': np.zeros((1, 7038), np.float16),
                'candidate_go_index.i32.npy': np.zeros((1, 512), np.int32),
                'candidate_edge_attr.f32.npy': np.zeros((1, 512, 3), np.float32),
                'test_core_neighbors.i32.npy': np.zeros((1, 8), np.int32),
                'test_core_edge_attr.f32.npy': np.zeros((1, 8, 3), np.float32)}
            for name, values in arrays.items(): np.save(directory / name, values)
            h = lambda filename: up.digest(directory / filename)
            manifest = {'task': 'mf', 'num_proteins': 1, 'protein_ids_file_sha256': h('protein_ids.txt'),
                'representation': {'sha256': h('ind_test_repr.f16.npy')},
                'base_probability': {'sha256': h('backbone_ind_test_prob.f16.npy')},
                'candidate_evidence': {'selector_scope': 'full_task', 'expert_probability_used': False,
                    'label_hint_used': False, 'go_index_sha256': h('candidate_go_index.i32.npy'),
                    'edge_attr_sha256': h('candidate_edge_attr.f32.npy')},
                'external_pp': {'neighbor_index_sha256': h('test_core_neighbors.i32.npy'),
                    'edge_attr_sha256': h('test_core_edge_attr.f32.npy')},
                'cache_signature': {
                    'representation_manifest_sha256': up.digest(Path(config['data']['root']) / 'features/representation_manifest.json'),
                    'go_registry_sha256': up.digest(Path(config['data']['root']) / 'gg_relations/go_registry.tsv'),
                    'weak_graph_manifest_sha256': up.digest(Path(config['data']['root']) / config['data']['weak_graph_predictions_manifest'])}}
            write(directory / 'ind_test_input_manifest.json', manifest)
            self.assertTrue(up.check_external(directory, 'mf', config=config, root=root)['complete'])
            with patch.object(up.subprocess, 'run') as run:
                report = up.execute_recipe(recipe, root, gpu='3', python=sys.executable)
                run.assert_not_called()
            self.assertTrue(report['complete'])
            self.assertTrue(up.locations(recipe, root)['source_config'].is_file())
            manifest['task'] = 'bp'; write(directory / 'ind_test_input_manifest.json', manifest)
            self.assertFalse(up.check_external(directory, 'mf', config=config, root=root)['complete'])
            manifest['task'] = 'mf'; write(directory / 'ind_test_input_manifest.json', manifest)
            np.save(directory / 'ind_test_repr.f16.npy', np.ones((1, 4), np.float16))
            report = up.check_external(directory, 'mf', config=config, root=root)
            self.assertFalse(report['complete'])
            self.assertTrue(any('hash' in issue for issue in report['issues']))

    def test_physical_gpu_passed_once_and_receipt_resumes_selected_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); recipe = up.recipe_template('mf')
            recipe['inputs']['stage1_checkpoint'] = 'models/mf.pt'
            stage = up.plan_commands(recipe, root)[0]
            for name in stage['requires']: write(name, 'input')
            write(stage['command'][1], 'print(1)')
            def run(command, **kwargs):
                self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '5')
                self.assertEqual(command[command.index('--device') + 1], 'cuda:0')
                for name in stage['outputs']: write(name, {'task': 'mf'})
                return subprocess.CompletedProcess(command, 0)
            with patch.object(up.subprocess, 'run', side_effect=run) as mocked:
                up.execute_recipe(recipe, root, gpu='5', python=sys.executable, selected_steps=['representations'])
                self.assertEqual(mocked.call_count, 1)
            with patch.object(up.subprocess, 'run') as mocked:
                up.execute_recipe(recipe, root, gpu='5', python=sys.executable, selected_steps=['representations'])
                mocked.assert_not_called()


if __name__ == '__main__': unittest.main()
