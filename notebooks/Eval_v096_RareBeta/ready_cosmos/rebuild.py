"""Rebuild both measured COSMOS candidate protocols from the bundled paired v096 tables."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from reuse_run import get_reference, REFERENCE_SHA
from strata import make_strata
from focus import write_focus

NAME = 'v096_cosmos_fewshot_metrics_results_with_fmax.zip'
ARCHIVE_SHA = 'c315bd6817850a63be5b814df0c8252bc87324cddc0bded64825e7439972a32d'
PROTOCOLS = ('all_candidates', 'exclude_direct')
STEPS = {'bp':9600, 'mf':9600, 'cc':5040}
METHODS = {'COSMOS':'COSMOS','NBS_final':'LATENCE'}


def records(task, protocol, data, metrics, axis, masks, meta):
    gi = data.go_idx.to_numpy()
    mapped = axis.iloc[gi]
    counts = data.train_core_count.to_numpy()
    pos = data.positive_pairs.to_numpy()
    candidates = data.candidate_pairs.to_numpy()
    if (len(gi)==0 or gi.min()<0 or np.any(np.diff(gi)<=0) or data.go_id.tolist()!=mapped.go_id.tolist()
            or not np.array_equal(counts,mapped.train_core_count)
            or np.any(pos<0) or np.any(pos>candidates) or np.any(pos>mapped.test_positive_count)):
        raise ValueError(f'{task}/{protocol}: mismatched mapped GO axis or candidate support')
    subset = {key:v[gi] for key,v in masks.items()}
    old_masks = dict(all=np.ones(len(gi),bool), zero=counts==0, rare_le5=(counts>=1)&(counts<=5),
                     rare=(counts>=1)&(counts<=9), medium=(counts>=10)&(counts<=99),
                     high=(counts>=100)&(counts<=999), very_high=counts>=1000)
    rows, ranked = [], []
    for native,method in METHODS.items():
        old = metrics[metrics.method==native].set_index('group',verify_integrity=True)
        if set(old.index)!=set(old_masks):
            raise ValueError(f'{task}/{protocol}/{method}: missing original group')
        ap = data[native+'_ap_pct'].to_numpy()
        if not np.array_equal(np.isfinite(ap),pos>0) or np.any((ap<0)|(ap>100+1e-10)):
            raise ValueError(f'{task}/{protocol}/{method}: AP eligibility or units')
        for key,mask in old_masks.items():
            selected = mask & (pos>0)
            r = old.loc[key]
            if ((int(mask.sum()), int(selected.sum()), int(pos[selected].sum()), int(candidates[mask].sum())) !=
                    (r.go_columns,r.go_with_positive,r.positive_pairs,r.candidate_pairs)
                    or not np.isclose(ap[selected].mean() if selected.any() else np.nan, r.macro_ap_pct,
                                      rtol=0,atol=1e-10,equal_nan=True)):
                raise ValueError(f'{task}/{protocol}/{method}/{key}: archived denominator/AP mismatch')
            if selected.any() and (not 0<=r.macro_fmax_pct<=100 or not 0<=r.macro_fmax_threshold<=1
                    or not np.isclose(1000*r.macro_fmax_threshold,round(1000*r.macro_fmax_threshold))):
                raise ValueError(f'{task}/{protocol}/{method}/{key}: invalid archived peak')
        for j in range(len(gi)):
            tier = next((k for k in ('rare','medium','common') if subset[k][j]), 'zero_train')
            few = next((k for k in ('few_1_5','few_6_9') if subset[k][j]), None)
            ranked.append(dict(protocol='cosmos_fewshot_'+protocol,task=task,method=method,go_idx=gi[j],
                  go_id=data.go_id.iat[j],train_core_count=counts[j],test_positive_count=pos[j],
                  candidate_proteins=candidates[j],tier=tier,few_group=few,ap_pct=ap[j]))
        for group,mask in subset.items():
            for cut in (1,3,5):
                sel = mask & (pos>=cut)
                n = int(sel.sum())
                peak = next((k for k,old_mask in old_masks.items()
                             if n and np.array_equal(sel, old_mask & (pos>0))),None)
                f1 = old.loc[peak].macro_fmax_pct if peak else np.nan
                t = old.loc[peak].macro_fmax_threshold if peak else np.nan
                t_primary = old.loc['all'].macro_fmax_threshold
                t_all = t_primary if np.array_equal(pos>=cut,pos>0) else np.nan
                rows.append(dict(protocol='cosmos_fewshot_'+protocol,task=task,method=method,group=group,
                    macro_ap_pct=ap[sel].mean() if n else np.nan,macro_fmax_pct=f1,threshold=t,
                    macro_f1_at_all_threshold_pct=f1 if t==t_all else np.nan, all_f1_threshold=t_all,
                    macro_f1_at_0_5_pct=f1 if t==0.5 else np.nan, n_eligible_go=n,
                    n_test_singletons=int((sel & (pos==1)).sum()), n_positive_pairs=int(pos[sel].sum()),
                    n_go_test_positive=int((mask & (pos>0)).sum()), min_test_positive=cut,
                    n_axis_go=int(mask.sum()),q1=meta['q1'],q3=meta['q3'],
                    macro_ap_source='per_go_ap' if n else 'no_eligible_go',
                    macro_fmax_source='metrics/'+peak if peak else ('scores_required' if n else 'no_eligible_go'),
                    primary_all_f1_threshold=t_primary,
                    macro_fbeta_at_primary_all_f1_threshold_pct=f1 if t==t_primary else np.nan))
    return rows, ranked


def build(archive, out):
    if out.exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=ARCHIVE_SHA:
        raise ValueError('Historical paired archive checksum mismatch')
    info = dict(source='LATENCE_Code_Experiments_Handoff_v004/evidence/'+NAME,
                archive_sha256=ARCHIVE_SHA, reference_go_sha256=REFERENCE_SHA, latence_steps=STEPS,
                units='percent; thresholds on the strict probability grid 0:.001:1',
                eligibility='candidate positive pairs >= min_test_positive, after each protocol mask',
                thresholds='Retain archived F1max only for identical eligible GO sets; missing peaks need pair scores.',
                strata={}, member_sha256={})
    axes = get_reference()
    results = {protocol:[] for protocol in PROTOCOLS}
    ranked = {protocol:[] for protocol in PROTOCOLS}
    with zipfile.ZipFile(archive) as z:
        for task,step in STEPS.items():
            prefix = f'v096_cosmos_fewshot_{task}_eval_step{step}_'
            members = [prefix+s+'.tsv' for s in ('per_go_ap','metrics')]
            for member in members:
                info['member_sha256'][member] = hashlib.sha256(z.read(member)).hexdigest()
            pergo, metrics = (pd.read_csv(z.open(member),sep='\t',float_precision='round_trip') for member in members)
            if any(set(table.protocol)!=set(PROTOCOLS) or set(table.task)!={task} for table in (pergo,metrics)):
                raise ValueError(f'{task}: protocol/task mismatch')
            axis = pd.DataFrame(axes[task]).astype({'go_idx':int,'train_core_count':int,'test_positive_count':int})
            masks, meta = make_strata(axis.train_core_count.to_numpy())
            info['strata'][task] = meta
            full = pergo[pergo.protocol=='all_candidates']
            reduced = pergo[pergo.protocol=='exclude_direct']
            if (not np.array_equal(full.go_idx,reduced.go_idx)
                    or not np.array_equal(full.candidate_pairs-full.direct_pairs,reduced.candidate_pairs)
                    or not np.array_equal(full.positive_pairs-full.direct_positive_pairs,reduced.positive_pairs)):
                raise ValueError(f'{task}: direct-context exclusion support mismatch')
            for protocol in PROTOCOLS:
                rows, terms = records(task, protocol, pergo[pergo.protocol==protocol],
                                       metrics[metrics.protocol==protocol],axis,masks,meta)
                results[protocol].extend(rows)
                ranked[protocol].extend(terms)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'tables'
        stage.mkdir()
        (stage/'sources.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
        for protocol,rows in results.items():
            folder = stage/protocol
            folder.mkdir()
            frame = pd.DataFrame(rows)
            few = frame.group.str.startswith('few_')
            files = {'Fig2_primary.tsv':frame[(~few)&(frame.min_test_positive==1)],
                     'Fig3_fewshot.tsv':frame[few&(frame.min_test_positive==1)],
                     'support_sensitivity.tsv':frame,'per_go.tsv.gz':pd.DataFrame(ranked[protocol])}
            for name,data in files.items():
                compression = {'method':'gzip','mtime':0} if name.endswith('.gz') else None
                data.to_csv(folder/name,sep='\t',index=False,na_rep='NA',compression=compression)
            write_focus(folder, folder)
        stage.rename(out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,default=HERE/'source'/NAME)
    parser.add_argument('--out',type=Path,required=True,help='New directory for both protocols')
    args=parser.parse_args()
    build(args.archive,args.out)
