"""CPU MF/CC integration through the unchanged v096 worker and exact metrics.

This fixture supplies a small sampled graph in memory. It exercises real
forward/backward, native checkpoint identity, exact same-run resume, arbitrary
GO target scoring, and metric generation. It does not emulate production data
loading, GPU throughput, or assess biological quality.
"""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'nbs_models/nbs_protein_go')]


def exercise_worker(task):
    import numpy as np
    import torch
    from scripts.nbs.train_nbs_full_task_v096 import install, validate_experiment, REVISION
    from scripts.nbs.predict_nbs_go_v096 import load_validated_model
    from nbs_pg.full_task_model_v096 import FullTaskModelConfigV096
    from nbs_pg.full_task_loss_v095 import FullTaskLossConfigV095
    from nbs_pg.optimizer_v095 import configure_training_runtime
    from nbs_pg.evaluation_report_v096 import summarize_predictions
    from nbs_pg import full_task_metrics_v085 as metrics
    torch.set_num_threads(1)
    n = {'mf': 5, 'cc': 3}[task]
    base = install()
    device = torch.device('cpu')

    def ontology():
        g = torch.Generator().manual_seed(211)
        return dict(center=torch.randn(n+2, 6, generator=g),
                    offset=torch.rand(n+2, 6, generator=g)+.1,
                    task_to_ontology=torch.arange(n),
                    edges={'is_a':torch.tensor([[0,1,2],[1,2,n+1]])})

    def sampled_batch(ids):
        g = torch.Generator().manual_seed(32)
        blocks = []
        stages = [([-1,-2,0,1,4,5],[1,2,0,4]),
                  ([-2,0,-1,4],[1,0,2]), ([0,-2,-1],[2,1])]
        for src, mapping in stages:
            src,mapping=torch.tensor(src),torch.tensor(mapping)
            support=torch.where(src>=0)[0].tolist()
            edge=[(support[k%len(support)],r) for r in range(len(mapping)) for k in range(5)]
            blocks.append(dict(src_global_ids=src,dst_global_ids=src[mapping],dst_in_src=mapping,
                edge_index=torch.tensor(edge).T,edge_type=torch.arange(len(edge))%5,
                edge_attr=torch.ones(len(edge),3)))
        target=torch.zeros(2,n);target[0,[0,1]]=1.;target[1,[1,n-1]]=1.
        return dict(sampled_protein_x=torch.randn(6,6,generator=g),
                    sampled_esm_x=torch.randn(6,7,generator=g),
                    sampled_node_type=torch.tensor([2,2,0,0,1,1]),
                    sampled_candidate_go=torch.randint(n,(6,2),generator=g),
                    sampled_candidate_attr=torch.rand(6,2,3,generator=g),
                    sampled_gold_edge=torch.tensor([[2,2,3],[0,1,n-1]]),
                    sampled_pseudo_edge=torch.tensor([[4,5],[1,n-1]]),
                    blocks=blocks, targets=target,positive_mask=target.bool(),
                    is_weak=torch.tensor(ids==1),seen_task_mask=torch.ones(n,dtype=torch.bool),
                    weak_modelout_prob=torch.where(target.bool(),.8,.005))

    class TinyData:
        feature_dim=6
        num_task_go=n
        weak_ids,core_ids=np.array([1]),np.array([0])
        seen_task_mask=np.ones(n,dtype=bool)
        stores=SimpleNamespace(episode_sampler=SimpleNamespace(base_logit_store=
            SimpleNamespace(arrays={},slices=[],probability_clip=.0001)))
        def ensure_prepared(self): pass
        def set_sampling_context(self, *args, **kwargs): pass
        def ontology(self, device): return ontology()
        def data_contract(self):
            return {'synthetic_fixture':'v096-mf-cc-worker','task':task,
                    'task_to_ontology_sha256':hashlib.sha256(np.arange(n,dtype='<i8').tobytes()).hexdigest(),
                    'v096_esm_features':{'synthetic':True,'aspect':task,'feature_dim':7}}
        def batch(self, ids, device, **kwargs):
            assert len(ids)==2
            return sampled_batch(ids)

    options=FullTaskModelConfigV096(hidden_dim=16,ontology_layers=1,input_dropout=.1,
        dropout=.1,raw_geometry_width=12,random_feature_dim=8,esm_dim=7,esm_dropout=.1)
    config=dict(task=task,release_version='0.9.6',model_version='0.9.6',
        data={'unified_dataset_manifest':'synthetic-only','esm_features_manifest':'synthetic-only',
              'esm_features_manifest_sha256':'synthetic-only'},
        full_task=dict(seed=1096,epochs=5,expected_world_size=1,weak_batch=1,core_batch=1,
            accumulation_steps=1,learning_rate=.003,weight_decay=.0001,grad_clip=5.,
            epoch_unit='weak',variant='dynamic',sampler={'mode':'dynamic'},monitor_core=False,
            checkpoint_every_epochs=1,log_every=1,precision='fp32',initialization={'mode':'fresh'},
            experiment_revision=REVISION,model=asdict(options),loss=asdict(FullTaskLossConfigV095()),
            optimizer=dict(name='adamw',eps=1e-8,betas=[.9,.999],decay_policy='matrices_only'),
            scheduler=dict(name='epoch_warmup_hold_cosine',warmup_epochs=.1,hold_until_epoch=1.,min_lr=.00003)))
    validate_experiment(config)
    configure_training_runtime(base,config);base._v096_precision='fp32'
    data=TinyData()

    def train(directory, stop, resume=None):
        args=SimpleNamespace(work_dir=directory,stop_step=stop,stop_epoch=None,
            epochs=None,resume=resume,encoder_from=None)
        torch.manual_seed(1096)
        base.train(args,deepcopy(config),data,device,0,1)
        return torch.load(directory/'latest.pt',map_location='cpu',weights_only=False)

    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        full=train(root/'full',2)
        first=train(root/'resumed',1)
        resumed=train(root/'resumed',2,root/'resumed/latest.pt')
        assert first['step']==1 and resumed['step']==2
        assert resumed['config']['task']==task
        assert resumed['runner_version']==resumed['model_architecture_version']==resumed['data_architecture_version']=='0.9.6'
        for key,value in full['model'].items():
            torch.testing.assert_close(value,resumed['model'][key],rtol=0,atol=0)
        for left,right in zip(full['optimizer']['state'].values(),resumed['optimizer']['state'].values()):
            for key,value in left.items():torch.testing.assert_close(value,right[key],rtol=0,atol=0)
        assert full['scheduler']==resumed['scheduler']
        for left,right in zip(full['history'],resumed['history']):
            for key in ('loss','grad_norm','hard_ASL','modelout_soft_KL','hierarchy','esm_gate','esm_gate_effective'):
                assert left[key]==right[key],key
        saved_config=json.loads((root/'resumed/resolved_config.json').read_text())
        checked=load_validated_model(base,SimpleNamespace(checkpoint=root/'resumed/nbs_epoch2.pt'),
                                     saved_config,data,device)
        model=checked['model'];batch=sampled_batch(np.array([0,1]))
        inference={k:v for k,v in batch.items() if k not in
            ('targets','positive_mask','is_weak','seen_task_mask','weak_modelout_prob')}
        with torch.no_grad():
            probability=model(inference).sigmoid()
            extended=model(inference,target_ontology_ids=[n+1,1,n]).sigmoid()
        assert probability.shape==(2,n) and extended.shape==(2,3)
        torch.testing.assert_close(extended[:,1],probability[:,1])
        assert torch.isfinite(extended).all()
        report=summarize_predictions(batch['targets'].numpy(),{'NBS_final':probability.numpy()},
            np.arange(1,n+1,dtype=np.int64),data.seen_task_mask,metrics)
        assert report['num_GO_columns']==n and report['num_proteins']==2
        assert report['methods']['NBS_final']['fmax'] is not None
        assert report['methods']['NBS_final']['micro_ap'] is not None
        # A checkpoint trained on this aspect must reject a changed data axis.
        original=data.data_contract
        data.data_contract=lambda:{**original(),'task':'cc' if task=='mf' else 'mf'}
        try:
            load_validated_model(base,SimpleNamespace(checkpoint=root/'resumed/nbs_epoch2.pt'),saved_config,data,device)
        except ValueError as error:
            assert 'data/ontology/split' in str(error)
        else:
            raise AssertionError('Cross-aspect checkpoint was accepted')


class AspectWorkerIntegrationTests(unittest.TestCase):
    def test_mf_actual_worker_resume_checkpoint_and_scoring(self):self.run_aspect('mf')
    def test_cc_actual_worker_resume_checkpoint_and_scoring(self):self.run_aspect('cc')
    def run_aspect(self,aspect):
        result=subprocess.run([sys.executable,__file__,'--exercise',aspect],cwd=ROOT,
            capture_output=True,text=True,timeout=90)
        self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)


def aspect_config_fixture(root, task):
    from scripts.nbs.configure_nbs_v096_aspect import REVISION, digest
    reference=json.loads((ROOT/'configs/nbs/v096_scratch_single12800.json').read_text())['full_task']
    reference.update(experiment_revision=REVISION,label_split='unified_dataset',holdout_core_count=0,
                     holdout_seed=8080,neighbor_cache='outputs/bp_cache')
    reference['sampler'].update(cache_dir='outputs/bp_pool',fanouts=[11,7,3])
    reference['model'].update(esm_dim=1024,input_dropout=.17,dropout=.23)
    payload={'task':'bp','release_version':'0.9.6','model_version':'0.9.6','full_task':reference}
    (root/'reference').mkdir();(root/'source').mkdir();(root/'dataset').mkdir();(root/'esm').mkdir()
    (root/'reference/resolved_config.json').write_text(json.dumps(payload))
    source={'task':task,'data':{'root':'relative_data/'+task},'full_task':{'holdout_core_count':0,'holdout_seed':8080}}
    (root/'source/config.json').write_text(json.dumps(source))
    manifest={'schema':'nbs-weak-dataset-v094-r1','complete':True,'task':task,
              'source_config':{'sha256':digest(root/'source/config.json')}}
    (root/'dataset/unified_dataset_manifest.json').write_text(json.dumps(manifest))
    esm={'schema':'latence-esm-penultimate-v096-v1','complete':True,'feature_dim':512,
         'segments':[{'aspect':'MFO' if task=='mf' else 'CCO','dim':512}]}
    (root/'esm/manifest.json').write_text(json.dumps(esm))
    return payload,source


class AspectRelativePathIntegrationTests(unittest.TestCase):
    def test_both_tasks_configure_from_foreign_cwd_and_preserve_complete_bp_protocol(self):
        from scripts.nbs.configure_nbs_v096_aspect import configure,normalized_protocol,validate_frozen
        for task in ('mf','cc'):
            with self.subTest(task=task),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary)/'project';root.mkdir()
                foreign=Path(temporary)/'foreign';foreign.mkdir()
                reference,_=aspect_config_fixture(root,task)
                previous=Path.cwd()
                try:
                    os.chdir(foreign)
                    destination=configure(task,'source/config.json','dataset/unified_dataset_manifest.json',
                        'esm/manifest.json','outputs/'+task,reference_config_path='reference/resolved_config.json',
                        project_root=root)
                finally:os.chdir(previous)
                self.assertEqual(destination,root/'outputs'/f'{task}_config/training_config.json')
                config=json.loads(destination.read_text())
                self.assertEqual(config['task'],task)
                self.assertEqual(config['data']['unified_dataset_manifest'],str(root/'dataset/unified_dataset_manifest.json'))
                self.assertEqual(config['data']['esm_features_manifest'],str(root/'esm/manifest.json'))
                self.assertEqual(normalized_protocol(config['full_task']),normalized_protocol(reference['full_task']))
                self.assertEqual(config['full_task']['model']['input_dropout'],.17)
                self.assertEqual(config['full_task']['model']['dropout'],.23)
                self.assertEqual(config['full_task']['sampler']['fanouts'],[11,7,3])
                self.assertEqual(config['full_task']['model']['esm_dim'],512)
                self.assertIn(task+'_graph_cache',config['full_task']['neighbor_cache'])
                self.assertNotIn('bp_cache',config['full_task']['neighbor_cache'])
                self.assertEqual(config['full_task']['initialization'],{'mode':'fresh'})
                self.assertFalse(config['v096_aspect_training']['source_checkpoint_loaded'])
                self.assertIs(validate_frozen(config,task),config)


    def test_launcher_relative_train_resume_evaluate_from_foreign_cwd(self):
        from scripts.nbs import run_nbs_v096_aspect as launcher
        for task in ('mf','cc'):
            with self.subTest(task=task),tempfile.TemporaryDirectory(prefix='aspect_cli_',dir=ROOT) as tmp, tempfile.TemporaryDirectory() as foreign:
                root=Path(tmp)
                aspect_config_fixture(root,task)
                relative=root.relative_to(ROOT)
                output=root/'outputs'/task
                evaluation=root/'eval';evaluation.mkdir()
                (evaluation/'ind_test_input_manifest.json').write_text(json.dumps({'task':task}))
                metadata=root/'metadata.pkl';metadata.write_bytes(b'metadata-command-fixture')
                fresh=['--task',task,'--source-config',str(relative/'source/config.json'),
                       '--reference-config',str(relative/'reference/resolved_config.json'),
                       '--dataset-dir',str(relative/'dataset'),'--esm-manifest',str(relative/'esm/manifest.json'),
                       '--work-dir',str(relative/'outputs'/task),'--input-dir',str(relative/'eval'),
                       '--metadata-file',str(relative/'metadata.pkl'),'--gpu','0']
                previous=Path.cwd()
                try:
                    os.chdir(foreign)
                    with patch.object(launcher.base.subprocess,'run') as run:
                        launcher.main(['train',*fresh,'--stop-step','2'])
                    self.assertEqual(run.call_count,2)
                    commands=[call.args[0] for call in run.call_args_list]
                    self.assertEqual(commands[0][commands[0].index('--stage')+1],'prepare')
                    self.assertEqual(commands[1][commands[1].index('--stage')+1],'train')
                    self.assertEqual(commands[1][commands[1].index('--work-dir')+1],str(output))
                    self.assertEqual(commands[1][-2:],['--stop-step','2'])
                    self.assertNotIn('--init-from',commands[1])
                    self.assertEqual(run.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'],'0')
                    frozen=json.loads((root/'outputs'/f'{task}_config/training_config.json').read_text())
                    self.assertEqual(frozen['v096_aspect_training']['evaluation'],
                        {'input_dir':str(evaluation),'metadata_file':str(metadata)})
                    output.mkdir()
                    (output/'resolved_config.json').write_text(json.dumps(frozen))
                    (output/'latest.pt').write_bytes(b'checkpoint-command-fixture')
                    (output/'nbs_epoch5.pt').write_bytes(b'checkpoint-command-fixture')
                    # Upstream configuration-only sources are not reopened by
                    # these frozen entrypoint commands; runtime data stays put.
                    (root/'source/config.json').unlink()
                    (root/'reference/resolved_config.json').unlink()
                    os.chdir(foreign)
                    with patch.object(launcher.base.subprocess,'run') as run:
                        launcher.main(['resume','--task',task,'--work-dir',str(relative/'outputs'/task),
                            '--reference-config','/absent/bp.json','--source-config','/absent/task.json'])
                    command=run.call_args.args[0]
                    self.assertEqual(command[command.index('--resume')+1],str(output/'latest.pt'))
                    self.assertNotIn('--learning-rate',command)
                    os.chdir(foreign)
                    with patch.object(launcher.base.subprocess,'run') as run:
                        launcher.main(['evaluate','--task',task,'--work-dir',str(relative/'outputs'/task),
                            '--reference-config','/absent/bp.json','--source-config','/absent/task.json','--epoch','5'])
                    self.assertEqual(run.call_count,1)
                    command=run.call_args.args[0]
                    self.assertEqual(command[command.index('--stage')+1],'evaluate')
                    self.assertEqual(command[command.index('--checkpoint')+1],str(output/'nbs_epoch5.pt'))
                    self.assertEqual(command[command.index('--input-dir')+1],str(evaluation))
                    self.assertEqual(command[command.index('--metadata-file')+1],str(metadata))
                    (evaluation/'ind_test_input_manifest.json').write_text(json.dumps({'task':'cc' if task=='mf' else 'mf'}))
                    with patch.object(launcher.base.subprocess,'run') as rejected:
                        with self.assertRaisesRegex(ValueError,'belongs to another task'):
                            launcher.main(['evaluate','--task',task,'--work-dir',str(output),'--epoch','5'])
                    rejected.assert_not_called()
                finally:os.chdir(previous)


if __name__=='__main__':
    if '--exercise' in sys.argv:exercise_worker(sys.argv[-1])
    else:unittest.main()
