"""Small paired end-to-end regression through the pinned COSMOS and LATENCE readers."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import logit

from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

import cosmos_priority as cm


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put_json(path, value):
    path.write_text(json.dumps(value))


def write_pair(root):
    proteins = ['P2','P1','P3']
    terms = [f'GO:{i:07d}' for i in range(1,7)]
    counts = np.array([1,2,3,4,50,100], dtype='<i8')
    y = np.array([[0,1,1,0,1,1],[1,1,0,1,1,0],[0,0,1,1,0,0]], bool)
    metadata = root/'meta.pkl'
    metadata.write_bytes(pickle.dumps({'ind_test': {'mf': {'proteins': proteins, 'prop_annotations': y}}}))
    table = pd.DataFrame(dict(task='mf',go_idx=np.arange(len(terms)),go_id=terms,train_core_count=counts,
                              test_positive_count=y.sum(axis=0)))
    table.to_csv(root/'reference_go.tsv.gz', sep='\t', index=False)
    export, runs, inputs, work = (root/name for name in ('axes','cosmos','input','model'))
    for folder in (export,runs,inputs,work):
        folder.mkdir()
    (export/'go_ids.txt').write_text('\n'.join(terms)+'\n')
    (export/'protein_ids.txt').write_text('\n'.join(proteins)+'\n')
    # Native order deliberately differs from the frozen benchmark.
    (inputs/'protein_ids.txt').write_text('\n'.join(proteins[::-1])+'\n')
    src = dict(num_GO_columns=len(terms), num_proteins=len(proteins),test_positive_pairs=int(y.sum()),
               core_frequency_sha256=hashlib.sha256(counts.tobytes()).hexdigest(), metadata_sha256=sha(metadata),
               metadata_file=str(cm.native.NATIVE_DATA/metadata.name), input_dir=str(cm.native.NATIVE_DATA/'input'),
               protein_ids_file_sha256=sha(inputs/'protein_ids.txt'), go_registry_sha256='registry',
               task_vocabulary_sha256='vocab', unified_dataset_manifest_sha256='dataset')
    hashes = {p.name:sha(p) for p in export.iterdir()}
    put_json(export/'manifest.json',dict(task='mf',complete=True,cohort='ind_test',shape=list(y.shape),
             sha256=hashes,task_contract=src,metadata_sha256=sha(metadata)))
    put_json(inputs/'ind_test_input_manifest.json',dict(task='mf',num_proteins=3,
             protein_ids_file_sha256=sha(inputs/'protein_ids.txt')))
    folder = work/'eval_step9600/full'
    folder.mkdir(parents=True)
    scores = (np.arange(y.size).reshape(y.shape) / y.size).astype(np.float32)
    np.save(folder/'nbs_ind_test_prob.f32.npy',scores[::-1])
    put_json(folder/'nbs_full_task_prediction_manifest.json',dict(schema='nbs-v096-unified-prediction-v1',
             complete=True,task='mf',epoch=2,step=9600,num_task_go=len(terms),checkpoint_sha256='0'*64,
             input_manifest_sha256=sha(inputs/'ind_test_input_manifest.json'),
             output_probability_sha256=sha(folder/'nbs_ind_test_prob.f32.npy'),
             contract={'data':{'v094_unified_dataset':{'manifest_sha256':'dataset'}}}))
    legacy = cm.reader.load_legacy()
    relation,graph,checkpoint = legacy.ASSETS['mf']
    cols = [0,1,2,3]
    plan = dict(task='mf',format=legacy.FORMAT,cohort='ind_test',split='fewshot',relation=relation,
                graph_sha256=graph,checkpoint_sha256=checkpoint,hop=3,max_nodes_per_hop=256,
                enclosing_subgraph=True,axis_sha256=hashes,full_shape=list(y.shape),
                rows=[[i,p,'A'+str(i)] for i,p in enumerate(proteins)],columns=[[j,terms[j]] for j in cols])
    put_json(runs/'mf_plan.json', plan)
    digest = sha(runs/'mf_plan.json')
    logits = np.array([[990,0,-100,0],[1000,1,-101,-1],[920,-1,-102,1]])
    raw = []
    for i, protein in enumerate(proteins):
        for j in cols:
            raw.append(dict(task='mf',scope='full',seed=42,query_relation=relation,plan_sha256=digest,
                            mapped_row=i,protein_idx=i,protein=protein,accession='A'+str(i),go_idx=j,
                            go_id=terms[j],logit=logits[i,j],n_nodes=3,n_edges=4,root_only=0,query_in_context=0,
                            any_nonneg_direct=int(j==0)))
    pd.DataFrame(raw).to_csv(runs/'mf_full.tsv',sep='\t',index=False)
    args = argparse.Namespace(task='mf',project_root=root,data_root=root,run_dir=runs,metadata_file=metadata,
                           export_dir=export,per_go=None,cosmos_only=False,work_dir=work,input_dir=inputs,
                           betas=[.5,1,2],min_test_positive=[1,3,5],supplementary=True,out=root/'result')
    return src, args, table


class ConditionalPriority(unittest.TestCase):
    def test_strict_grid(self):
        raw = np.array([-1000, -800, logit(.13), np.nextafter(logit(.13), np.inf), 0, 800, 1000])
        np.testing.assert_array_equal(cm.grid_scores(raw)[:,None] > cm.GRID, raw[:,None] > logit(cm.GRID))

    def test_conditional_rank_areas(self):
        y = np.array([[0,1,1],[1,1,0],[1,0,1],[0,1,0]], bool)
        s = np.array([[.4,-1000,0],[.4,1000,1000],[1.,0,990],[.1,1000,0]])
        keep = np.array([[1,1,0],[1,1,0],[1,0,0],[1,1,0]], bool)
        reports, terms = cm.rank_supplement('mf','COSMOS','exclude_direct',y,s,{'all':np.ones(3,bool)},
                                             keep,[2,4,8],['g2','g4','g8'])
        expected_rocs, expected_prs = [], []
        for j in range(2):
            yc, sc = y[keep[:,j],j], s[keep[:,j],j]
            precision,recall,_ = precision_recall_curve(yc,sc)
            expected_prs.append(100*auc(recall,precision))
            self.assertAlmostEqual(terms[j]['aupr_pct'], expected_prs[-1])
            if not yc.all():
                expected_rocs.append(100*roc_auc_score(yc,sc))
                self.assertAlmostEqual(terms[j]['auroc_pct'], expected_rocs[-1])
        self.assertAlmostEqual(reports[0]['macro_auroc_pct'], np.mean(expected_rocs))
        self.assertAlmostEqual(reports[0]['macro_aupr_pct'], np.mean(expected_prs))
        self.assertEqual((reports[0]['n_go_auroc'], reports[0]['n_go_aupr']), (1, 2))
        self.assertTrue(np.isnan(terms[-1]['aupr_pct']))

    def test_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, args, axis = write_pair(root)
            with patch.object(cm.native,'ARCHIVE',root), patch.object(cm.native,'SOURCES',{'mf':src}):
                wrong = root/'wrong.tsv'
                axis.loc[5,'train_core_count'] = 99
                axis.to_csv(wrong,sep='\t',index=False)
                with self.assertRaisesRegex(ValueError,'training counts'):
                    cm.frozen_axis('mf',wrong)
                with contextlib.redirect_stdout(io.StringIO()):
                    result = cm.run(args)
                    args.supplementary = False
                    default_result = cm.run(args)
                self.assertIsNone(args.per_go)
                self.assertFalse((default_result/'exclude_direct/supplementary.tsv').exists())
            meta = json.loads((result/'run.json').read_text())
            self.assertEqual((meta['full_axis_strata']['q1'],meta['full_axis_strata']['q3']),(2.25,38.5))
            self.assertEqual(meta['mapped_n_go_by_group']['rare'],2)
            self.assertEqual(meta['conditional_masks']['exclude_direct']['candidate_pairs'],9)
            all_go = pd.read_csv(result/'all_candidates/per_go.tsv.gz',sep='\t')
            excluded = pd.read_csv(result/'exclude_direct/per_go.tsv.gz',sep='\t')
            self.assertEqual(set(all_go.method),{'COSMOS','LATENCE'})
            self.assertTrue((all_go[all_go.go_idx==1].tier=='rare').all())
            self.assertTrue((all_go[all_go.go_idx==3].tier=='medium').all())
            self.assertEqual(all_go[(all_go.method=='COSMOS') & (all_go.go_idx==0)].ap_pct.item(),100)
            self.assertEqual(excluded[excluded.go_idx==0].candidate_proteins.sum(),0)
            self.assertTrue(excluded[excluded.go_idx==0].ap_pct.isna().all())
            fig2 = pd.read_csv(result/'all_candidates/Fig2_primary.tsv',sep='\t')
            fig3 = pd.read_csv(result/'all_candidates/Fig3_fewshot.tsv',sep='\t')
            self.assertEqual(set(fig2.group), {'all','rare','medium','common'})
            self.assertEqual(set(fig3.group), {'few_1_5','few_6_9'})
            self.assertEqual(set(fig3.protocol), {'cosmos_fewshot_all_candidates'})
            supplement = pd.read_csv(result/'exclude_direct/supplementary.tsv', sep='\t')
            terms = pd.read_csv(result/'all_candidates/per_go_supplementary.tsv.gz', sep='\t')
            self.assertEqual(set(supplement.method), {'COSMOS','LATENCE'})
            self.assertEqual(len(supplement), 12)
            self.assertEqual(set(supplement.protocol), {'cosmos_fewshot_exclude_direct'})
            self.assertEqual(terms[(terms.method=='COSMOS') & (terms.go_idx==0)].auroc_pct.item(),100.)


if __name__ == '__main__':
    unittest.main()
