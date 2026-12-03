"""One report schema for fixed-vocabulary and masked COSMOS candidate experiments."""
from contextlib import ExitStack
import csv
import gzip
from pathlib import Path
import sys

import numpy as np

LEGACY = Path(__file__).resolve().parent / '_frozen_v096'
if str(LEGACY) not in sys.path:
    sys.path.append(str(LEGACY))
from beta_metrics import evaluate_beta
from focus import write_focus
from core.macro import native_report

GROUPS = ('all', 'rare', 'medium', 'common', 'few_1_5', 'few_6_9')
PRIMARY = ('task','method','group','macro_ap_pct','macro_fmax_pct','threshold',
           'macro_f1_at_all_threshold_pct','all_f1_threshold','macro_f1_at_0_5_pct',
           'n_eligible_go','n_test_singletons','n_positive_pairs','n_go_test_positive','min_test_positive')
BETA = ('task','method','role','group','min_test_positive','beta','macro_ap_pct','macro_fbeta_max_pct',
        'threshold','precision_at_peak_pct','recall_at_peak_pct','n_eligible_go','n_test_singletons',
        'n_go_test_positive','n_positive_pairs','all_f1_threshold','macro_fbeta_at_all_f1_threshold_pct',
        'all_beta_threshold','macro_fbeta_at_all_beta_threshold_pct','macro_fbeta_at_0_5_pct',
        'primary_all_f1_threshold','macro_fbeta_at_primary_all_f1_threshold_pct',
        'primary_group_beta_threshold','macro_fbeta_at_primary_group_beta_threshold_pct')
CURVES = ('task','method','role','group','beta','min_test_positive','threshold','macro_precision_pct',
          'macro_recall_pct','macro_fbeta_pct','n_eligible_go')
TERMS = ('task','method','go_idx','go_id','train_core_count','test_positive_count','candidate_proteins',
         'tier','few_group','ap_pct','f1_at_all_threshold_pct','f1_at_tier_threshold_pct','f1_at_few_threshold_pct')


def role(group):
    return 'fig3' if group.startswith('few_') else 'fig2'


def ap_per_go(labels, scores, pair_mask):
    if pair_mask is None:
        return native_report.per_go_average_precision(labels, scores)
    ap = np.full(labels.shape[1], np.nan)
    for j in np.flatnonzero((labels & pair_mask).any(axis=0)):
        keep = pair_mask[:, j]
        ap[j] = native_report.per_go_average_precision(labels[keep,j:j+1], scores[keep,j:j+1])[0]
    return ap


def summarize(task,method,labels,rank_scores,threshold_scores,counts,masks,betas,support,
              *,pair_mask=None,go_ids,go_indices=None,ap_by_go=None):
    """Compute one method on the caller's aligned candidate set. All outputs are in percent."""
    labels, rank_scores, counts = np.asarray(labels), np.asarray(rank_scores), np.asarray(counts)
    if labels.dtype != bool or labels.shape != rank_scores.shape or len(go_ids) != labels.shape[1]:
        raise ValueError('Gold, ranking scores and GO axes must align; gold must be boolean')
    if set(masks) != set(GROUPS) or counts.shape != (len(go_ids),):
        raise ValueError('Expected the frozen training bins on the given GO axis')
    ids = np.arange(len(go_ids)) if go_indices is None else np.asarray(go_indices)
    if ids.shape != counts.shape or len(set(ids)) != len(counts) or len(set(go_ids)) != len(counts):
        raise ValueError('Duplicate or mismatched GO indices/IDs')
    for start in range(0,len(labels),64):
        block=rank_scores[start:start+64]
        if pair_mask is not None:
            block=block[pair_mask[start:start+64]]
        if not np.isfinite(block).all():
            raise ValueError('Non-finite raw ranking score in an evaluated pair')
    summary,curves,term_f1 = evaluate_beta(labels,threshold_scores,masks,betas,support,pair_mask=pair_mask)
    positive = labels.sum(axis=0) if pair_mask is None else (labels & pair_mask).sum(axis=0)
    candidates = np.full(len(positive),len(labels)) if pair_mask is None else pair_mask.sum(axis=0)
    ap = ap_per_go(labels, rank_scores, pair_mask) if ap_by_go is None else np.asarray(ap_by_go)
    if (ap.shape != counts.shape or not np.array_equal(np.isfinite(ap),positive>0)
            or np.any((ap<0)|(ap>100.00000000001))):
        raise ValueError('Unexpected AP support or range')
    support_info={}
    for group,mask in masks.items():
        n_positive_go=int(np.count_nonzero(mask & (positive>0)))
        for cut in support:
            eligible=mask & (positive>=cut)
            support_info[group,cut]=dict(
                macro_ap_pct=float(ap[eligible].mean()) if eligible.any() else None,
                n_positive_pairs=int(positive[eligible].sum()), n_go_test_positive=n_positive_go,
                n_test_singletons=int(np.count_nonzero(eligible & (positive==1))))
    for row in summary:
        group=row['group']
        row.update(task=task,method=method,role=role(group),**support_info[group,row['min_test_positive']])
        if row['beta']==1:
            row.update(macro_fmax_pct=row['macro_fbeta_max_pct'],
                       macro_f1_at_all_threshold_pct=row['macro_fbeta_at_all_f1_threshold_pct'],
                       macro_f1_at_0_5_pct=row['macro_fbeta_at_0_5_pct'])

    def curve_rows():
        for (group,b),points in curves.items():
            n=support_info[group,1]['n_go_test_positive']
            for t,p,r,f in zip(points['threshold'],points['macro_precision_pct'],
                               points['macro_recall_pct'],points['macro_fbeta_pct']):
                yield dict(task=task,method=method,role=role(group),group=group,beta=b,min_test_positive=1,
                           threshold=t,macro_precision_pct=p,macro_recall_pct=r,macro_fbeta_pct=f,n_eligible_go=n)

    def term_rows():
        for j,g in enumerate(go_ids):
            tier=next((k for k in ('rare','medium','common') if masks[k][j]),None)
            few=next((k for k in ('few_1_5','few_6_9') if masks[k][j]),None)
            yield dict(task=task,method=method,go_idx=ids[j],go_id=g,train_core_count=counts[j],
                       test_positive_count=positive[j],candidate_proteins=candidates[j],
                       tier=tier or 'zero_train',few_group=few,ap_pct=ap[j],
                       f1_at_all_threshold_pct=term_f1['all'][j],
                       f1_at_tier_threshold_pct=term_f1[tier][j] if tier else None,
                       f1_at_few_threshold_pct=term_f1[few][j] if few else None)
    return summary,curve_rows(),term_rows()


def cell(v):
    if v is None or (isinstance(v,(float,np.floating)) and not np.isfinite(v)):
        return 'NA'
    return v


class ReportWriter:
    """Stream per-GO records and threshold curves so multiple methods fit in memory."""
    files = {'Fig2_primary.tsv':PRIMARY,'Fig3_fewshot.tsv':PRIMARY,'fbeta_summary.tsv':BETA,
             'support_sensitivity.tsv':PRIMARY+('macro_fbeta_at_primary_all_f1_threshold_pct',
                                                 'primary_all_f1_threshold',),
             'fbeta_thresholds.tsv.gz':CURVES,'per_go.tsv.gz':TERMS}

    def __init__(self,out,protocol='full_fixed'):
        self.out=Path(out)
        self.protocol=protocol
        self.stack=ExitStack()
        self.writers={}

    def __enter__(self):
        self.out.mkdir(parents=True,exist_ok=True)
        for name,fields in self.files.items():
            path=self.out/name
            stream=self.stack.enter_context(gzip.open(path,'wt',encoding='utf-8',newline='',compresslevel=3)
                         if name.endswith('.gz') else path.open('w',encoding='utf-8',newline=''))
            writer=self.writers[name]=csv.writer(stream,delimiter='\t',lineterminator='\n')
            writer.writerow(('protocol', *fields))
        return self

    def write(self,name,row):
        self.writers[name].writerow([self.protocol, *(cell(row[k]) for k in self.files[name])])

    def add(self,rows,curves,pergo):
        for row in rows:
            self.write('fbeta_summary.tsv',row)
            if row['beta']==1:
                self.write('support_sensitivity.tsv',row)
                if row['min_test_positive']==1:
                    self.write('Fig3_fewshot.tsv' if row['role']=='fig3' else 'Fig2_primary.tsv',row)
        for row in curves:
            self.write('fbeta_thresholds.tsv.gz',row)
        for row in pergo:
            self.write('per_go.tsv.gz',row)

    def __exit__(self,*exc):
        closed = self.stack.__exit__(*exc)
        if exc[0] is None:
            write_focus(self.out, self.out)
        return closed
