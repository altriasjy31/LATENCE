"""Recover exact term-centric peaks from frozen TSV coverage and archived F1 peaks."""
import csv
import hashlib
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
READER = ROOT/'_frozen_v096/core/weighted/archived/evaluate_interlabel_v096.py'
KERNEL = ROOT/'_frozen_v096/core/archived/evaluation_report_v096.py'
READER_SHA = '7cc88ece9af9f3c8268763cbffcddc66905867c7330b8757cede860a6941ca07'
KERNEL_SHA = 'b81508641d102a58e039be1a978ee58641a9f5deee2afed90f6f8d82ad2a23b8'
FIELDS = ('protocol','task','method','group','beta','min_test_positive','n_eligible_go','macro_ap_pct',
          'all_f1_threshold','macro_fbeta_max_pct','threshold','precision_at_peak_pct','recall_at_peak_pct',
          'macro_fbeta_at_all_f1_threshold_pct','macro_fbeta_at_all_beta_threshold_pct',
          'macro_fbeta_at_0_5_pct','source','n_supported','supported_go_ids','donor_n_eligible','donor_fmax_pct',
          'donor_first_peak_t','donor_source')


def verify_rules():
    """Only these exact reader/kernel contracts justify zero contribution at *every* grid point."""
    for path, digest in ((READER, READER_SHA), (KERNEL, KERNEL_SHA)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Cannot verify archived zero-fill and strict nonnegative threshold rules: {path}')


def peak_evidence(task, terms, masks, donor, all_threshold):
    """Call after prepare_ready has verified the two archive member hashes, ID axis and donor summary."""
    verify_rules()
    if any(r['interlabel_go_supported'] not in ('0','1') for r in terms):
        raise ValueError('Missing or invalid TSV source coverage flag')
    supported = np.asarray([r['interlabel_go_supported']=='1' for r in terms])
    pos = np.asarray([int(r['test_positive_count']) for r in terms])
    rare = masks['rare'] & (pos>0)
    few = masks['few_1_5'] & (pos>0)
    n = int(rare.sum())
    if not n:
        return []
    active = rare & supported
    n_active = int(active.sum())
    donor_n = int(few.sum())
    _, donor_peak, donor_t, donor_source = donor
    if n_active:
        if not np.array_equal(active, few & supported):
            return []
        if not (donor_n>0 and np.isfinite(donor_peak) and np.isfinite(donor_t) and 0<=donor_t<=1):
            return []
        peak = donor_peak*donor_n/n
        if peak<0 or peak>100*n_active/n+1e-10:
            raise ValueError(f'{task}: archived peak exceeds maximum possible coverage')
        # One classification error at a supported GO reduces its unscaled F1 by
        # at least 1/(2*m+1), where m is the largest eligible positive count.
        deficit = n_active-donor_peak*donor_n/100
        perfect = abs(deficit)<=1e-12 and 1e-12 < 1/(2*max(pos[active])+1)
        rule = 'all_supported_perfect_at_first_F1_peak' if perfect else 'same_supported_set_rescaled_F1'
        first = donor_t
    else:
        peak, first, perfect, rule = 0., 0., False, 'zero_calls_at_every_threshold'

    out = []
    for beta in (.5, 1., 2.):
        if n_active and not perfect and beta!=1:
            continue
        row = dict.fromkeys(FIELDS)
        row.update(protocol='full_fixed',task=task,method='InterLabelGO',group='rare',beta=beta,
                   min_test_positive=1,n_eligible_go=n,macro_ap_pct=np.mean([float(r['interlabel_ap_pct'])
                   for r, keep in zip(terms,rare) if keep]),all_f1_threshold=all_threshold,
                   macro_fbeta_max_pct=peak,threshold=first,source='archived_exact/'+rule,
                   n_supported=n_active,supported_go_ids=','.join(r['go_id'] for r,keep in zip(terms,active) if keep) or 'none')
        if n_active:
            row.update(donor_n_eligible=donor_n,donor_fmax_pct=donor_peak,donor_first_peak_t=donor_t,donor_source=donor_source)
        if not n_active or perfect:
            row.update(precision_at_peak_pct=100*n_active/n,recall_at_peak_pct=100*n_active/n)
        if not n_active or first==all_threshold:
            row['macro_fbeta_at_all_f1_threshold_pct']=peak
        if not n_active or (beta==1 and first==all_threshold):
            row['macro_fbeta_at_all_beta_threshold_pct']=peak
        if not n_active or first==0.5:
            row['macro_fbeta_at_0_5_pct']=peak
        out.append(row)
    return out


def update_rare_row(row, evidence):
    """Reconcile β=1 evidence with any already populated fields in the archive result."""
    e=next((r for r in evidence if r['beta']==1),None)
    if e is None or row['group']!='rare' or row['min_test_positives']!=1:
        return
    if (row['task']!=e['task'] or row['method']!=e['method'] or row['n_eligible_go']!=e['n_eligible_go']
            or not np.isclose(row['macro_ap_pct'], e['macro_ap_pct'],rtol=0,atol=1e-10)):
        raise ValueError('Recovered evidence and target GO subset disagree')
    for key, evidence_key, provenance in (
        ('macro_fmax_pct','macro_fbeta_max_pct','macro_fmax_source'),
        ('macro_fmax_threshold','threshold','macro_fmax_source'),
        ('macro_f1_at_all_threshold_pct','macro_fbeta_at_all_f1_threshold_pct','all_threshold_f1_source')):
        value=e[evidence_key]
        if value is None:
            continue
        if row[key] is not None and np.isfinite(row[key]) and not np.isclose(row[key],value,rtol=0,atol=1e-10):
            raise ValueError(f'{row["task"]}: conflicting archived {key}')
        row[key]=value
        row[provenance]=e['source']


def write_evidence(path, rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,delimiter='\t',lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:'NA' if v is None else v for k,v in row.items()})
