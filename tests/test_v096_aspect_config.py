"""Configuration safeguards without GPU, checkpoints or production datasets."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.nbs import configure_nbs_v096_aspect as config_api
from scripts.nbs import run_nbs_v096_aspect as launcher


class AspectConfigTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.ft = json.loads((ROOT/'configs/nbs/v096_scratch_single12800.json').read_text())['full_task']
        self.ft.update(experiment_revision=config_api.REVISION, label_split='unified_dataset',
                       neighbor_cache='bp-neighbors', holdout_core_count=0, holdout_seed=8080)
        self.ft['sampler'].update(cache_dir='bp-pools', fanouts=[13, 7, 3])
        self.ft['model'].update(esm_dim=2048, input_dropout=.17, dropout=.23)
        self.write('bp.json', dict(task='bp',release_version='0.9.6',model_version='0.9.6',full_task=self.ft))
        self.write('source.json',dict(task='mf',source_kind='bootstrap_configuration',
            data={'root':'mf-data'},full_task={'holdout_core_count':0,'holdout_seed':8080}))
        self.write('dataset.json',dict(schema='nbs-weak-dataset-v094-r1',complete=True,task='mf',
            source_config={'sha256':config_api.digest(self.root/'source.json')}))
        self.write('esm.json',dict(schema='latence-esm-penultimate-v096-v1',complete=True,feature_dim=512,
            segments=[{'aspect':'MFO','dim':512}]))

    def write(self, name, value):
        (self.root/name).write_text(json.dumps(value))

    def configure(self, **kwargs):
        return config_api.configure('mf','source.json','dataset.json','esm.json','outputs/mf',
            reference_config_path='bp.json',project_root=self.root,**kwargs)

    def test_complete_actual_bp_protocol_and_fresh_lineage(self):
        path=self.configure(evaluation_input_dir='eval/mf',metadata_file='metadata.pkl')
        saved=config_api.read_json(path)
        self.assertEqual(config_api.normalized_protocol(saved['full_task']),config_api.normalized_protocol(self.ft))
        self.assertEqual(saved['full_task']['sampler']['fanouts'],[13,7,3])
        self.assertEqual(saved['full_task']['model']['dropout'],.23)
        self.assertEqual(saved['full_task']['model']['input_dropout'],.17)
        self.assertEqual(saved['full_task']['model']['esm_dim'],512)
        self.assertEqual(saved['full_task']['initialization'],{'mode':'fresh'})
        self.assertEqual(saved['full_task']['learning_rate'],.003)
        self.assertEqual(saved['full_task']['epochs'],200)
        self.assertFalse(saved['v096_aspect_training']['source_checkpoint_loaded'])
        self.assertEqual(saved['v096_aspect_training']['evaluation']['input_dir'],str(self.root/'eval/mf'))
        self.assertNotIn('bp-pools',saved['full_task']['sampler']['cache_dir'])
        self.assertEqual(config_api.digest(self.root/'bp.json'),saved['v096_aspect_training']['reference_config_sha256'])

    def test_configuration_is_idempotent_and_refuses_new_reference(self):
        path=self.configure()
        self.assertEqual(path,self.configure())
        ref=config_api.read_json(self.root/'bp.json');ref['full_task']['model']['dropout']=.31
        self.write('bp.json',ref)
        with self.assertRaisesRegex(ValueError,'Existing MF/CC training configuration differs'):
            self.configure()

    def test_dataset_is_bound_to_source_configuration(self):
        source=config_api.read_json(self.root/'source.json');source['data']['root']='other'
        self.write('source.json',source)
        with self.assertRaisesRegex(ValueError,'not built from this bootstrap'):
            self.configure()

    def test_real_existing_same_task_source_is_configuration_only(self):
        source=config_api.read_json(self.root/'source.json')
        source.update(release_version='0.9.5',model_version='0.9.5')
        source['data']['unified_dataset_manifest']='dataset.json'
        source['full_task']['initialization']={'mode':'v094_weights_only','checkpoint':'ABSENT.pt'}
        self.write('source.json',source)
        saved=config_api.read_json(self.configure())
        self.assertEqual(saved['full_task']['initialization'],{'mode':'fresh'})
        self.assertEqual(saved['release_version'],'0.9.6')
        self.assertFalse(saved['v096_aspect_training']['source_checkpoint_loaded'])

    def test_rejects_bp_esm_and_task_mismatch(self):
        esm=config_api.read_json(self.root/'esm.json');esm['segments'][0]['aspect']='BPO'
        self.write('esm.json',esm)
        with self.assertRaisesRegex(ValueError,'does not match mf'):self.configure()
        dataset=config_api.read_json(self.root/'dataset.json');dataset['task']='cc'
        self.write('dataset.json',dataset)
        with self.assertRaisesRegex(ValueError,'requested task must agree'):self.configure()

    def test_freeze_validation_does_not_need_original_configurations(self):
        saved=config_api.read_json(self.configure())
        for name in ('source.json','bp.json','esm.json'):(self.root/name).unlink()
        self.assertIs(config_api.validate_frozen(saved,'mf'),saved)
        saved['full_task']['sampler']['fanouts'][0]+=1
        with self.assertRaisesRegex(ValueError,'protocol changed'):config_api.validate_frozen(saved,'mf')

    def test_reference_requires_actual_scratch_bp_run(self):
        ref=config_api.read_json(self.root/'bp.json')
        for changed in ({'task':'mf'},{'release_version':'0.9.5'}):
            with self.assertRaises(ValueError):config_api.validate_reference({**ref,**changed})
        ref['full_task']['initialization']={'mode':'v095_weights_only','checkpoint':'unused.pt'}
        with self.assertRaisesRegex(ValueError,'trained from scratch'):config_api.validate_reference(ref)


class AspectLauncherTests(unittest.TestCase):
    def test_help_is_scratch_only_and_requires_no_files(self):
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream),self.assertRaises(SystemExit) as stopped:
            launcher.main(['--help'])
        self.assertEqual(stopped.exception.code,0)
        help_text=stream.getvalue()
        self.assertNotIn('--init-from',help_text)
        self.assertNotIn('recommended E125',help_text)
        self.assertNotIn('default .001',help_text)
        self.assertIn('--task {mf,cc}',help_text)

    def test_checkpoint_initialization_is_rejected_before_file_access(self):
        with patch.object(launcher,'read_json',side_effect=AssertionError('unexpected read')):
            with self.assertRaisesRegex(ValueError,'never --init-from'):
                launcher.main(['train','--task','cc','--init-from','missing.pt'])

    def test_check_is_data_independent_and_delegates_existing_checks(self):
        with patch.object(launcher,'read_json',side_effect=AssertionError('unexpected read')):
            with patch.object(launcher.base.subprocess,'run') as run:
                launcher.main(['check','--task','mf'])
        self.assertEqual(run.call_count,2)
        self.assertIn('test_v096*.py',run.call_args.args[0])

    def test_task_defaults_are_isolated(self):
        paths=[]
        for task in ('mf','cc'):
            args=launcher.fill_paths(launcher.parser().parse_args(['train','--task',task]))
            self.assertEqual(args.work_dir.name,task+'_esm_penultimate_single12800_scratch')
            self.assertEqual(args.dataset_dir.name,task+'_dataset')
            self.assertEqual(args.esm_manifest.parent.name,task+'_penultimate')
            self.assertIn(task+'_shared_full_task',args.input_dir.name)
            paths.append(args.work_dir)
        self.assertNotEqual(*paths)

    def test_evaluation_rejects_wrong_task_before_worker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);inp=root/'eval';inp.mkdir()
            (inp/'ind_test_input_manifest.json').write_text(json.dumps({'task':'bp'}))
            frozen={'full_task':{'epochs':200},'v096_aspect_training':{'evaluation':{
                'input_dir':str(inp),'metadata_file':str(root/'metadata.pkl')}}}
            with patch.object(launcher,'read_json',side_effect=[frozen,{'task':'bp'}]),\
                 patch.object(launcher,'validate_frozen',return_value=frozen),\
                 patch.object(launcher.base.subprocess,'run') as run:
                for action in ('evaluate','predict-go'):
                    # Each command checks its own saved run and external aspect.
                    with patch.object(launcher,'read_json',side_effect=[frozen,{'task':'bp'}]):
                        with self.assertRaisesRegex(ValueError,'belongs to another task'):
                            launcher.main([action,'--task','mf','--work-dir',str(root),'--epoch','5'])
                run.assert_not_called()


if __name__=='__main__':unittest.main()
