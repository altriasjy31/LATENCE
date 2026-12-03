"""Reproduce the included measured/archival v004 and six-metric BP summary."""
import argparse
import csv
import gzip
import hashlib
import io
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from reuse_run import OLD, REFERENCE_SHA, get_reference, make_rows, number, read_tsv, require_close, sha, write_ready
from strata import make_strata
from archive_interlabel import KERNEL_SHA, READER_SHA, peak_evidence, update_rare_row, write_evidence
from focus import write_focus

PER_GO = 'results/per_go_full_paired.tsv.gz'
LONG = 'results/metrics_long.tsv'
ORIGINAL_HANDOFF_SHA = '649a2c82eaa3a2a9d870558e53372a93b9ee78bdf6e4c298e375d0d31e7502df'
ORIGINAL_MEMBER_SHA = {
    PER_GO:'354e403b8730110cc7332bea8153954ead0ce1c364c58e93c3f0a846db72f1c6',
    LONG:'e09d2d9aaad804869ceb4a5e3ca47270f13296acdb226ce94ae4c0ae869dd1da'}
SMALL_ZIP = 'v004_measured_members.zip'
TERM_FIELDS = ('protocol','task','method','go_idx','go_id','train_core_count',
               'test_positive_count','tier','few_group','ap_pct','source_column')
COLUMNS = {'LATENCE':'latence_ap_pct','InterLabelGO':'interlabel_ap_pct','ENGINE':'engine_ap_pct','MZSGO':None}
MEASURES = ('macro_ap_pct','macro_fmax_pct','macro_fmax_threshold')


def archived(buf, name):
    if name.endswith('.gz'):
        buf=gzip.decompress(buf)
    return list(csv.DictReader(io.StringIO(buf.decode('utf-8-sig')),delimiter='\t'))


def write_term_ap(path, rows):
    # Stable gzip header permits byte-for-byte reconstruction from the bundled evidence.
    with path.open('wb') as file, gzip.GzipFile(fileobj=file,filename='',mode='wb',mtime=0) as compressed:
        with io.TextIOWrapper(compressed,encoding='utf-8',newline='') as stream:
            writer=csv.writer(stream,delimiter='\t',lineterminator='\n')
            writer.writerow(TERM_FIELDS)
            writer.writerows(rows)


def build(handoff, latest_bp, out):
    out=Path(out)
    if out.exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    with zipfile.ZipFile(handoff) as z:
        members={m:z.read(m) for m in ORIGINAL_MEMBER_SHA}
    member_sha={m:hashlib.sha256(buf).hexdigest() for m,buf in members.items()}
    if member_sha!=ORIGINAL_MEMBER_SHA:
        raise ValueError('Input ZIP members do not match the measured v004 handoff')
    terms=archived(members[PER_GO],PER_GO)
    long=archived(members[LONG],LONG)
    observations={}
    for r in long:
        if r['protocol']!='full_fixed' or r['cohort']!='ind_test' or r['group'] not in ('all','rare_le5','rare'):
            continue
        method={'InterLabelGO_preprop':'InterLabelGO'}.get(r['method'],r['method'])
        if method not in COLUMNS or r['metric'] not in MEASURES:
            continue
        key=(r['task'],method,r['group'],r['metric'])
        if key in observations:
            raise ValueError(f'Duplicate archive entry: {key}')
        observations[key]=r
    latest=read_tsv(latest_bp)
    server={(r['method'],r['group']):r for r in latest}
    if (len(latest)!=12 or set(server)!={(method,group) for method in COLUMNS for group in OLD.values()}
            or any(r['task']!='bp' or r['macro_origin']!='recomputed' for r in latest)):
        raise ValueError('Expected the 12 recomputed BP rows for all four methods')
    info=dict(original_full_v004_handoff_sha256=ORIGINAL_HANDOFF_SHA, latest_bp_sha256=sha(latest_bp),
              source_rebuild='python prepare_ready.py --handoff ready/source/'+SMALL_ZIP+' --latest-bp ready/source/metrics.tsv --out ready_rebuilt',
              evidence='ZIP contains the two unmodified v004 member payloads at their original paths; source/metrics.tsv is the complete uploaded BP table.',
              term_table='per_go_ap.tsv.gz: full_fixed, ind_test, one record per method and GO with test_positive_count>=1. tier is a training-support quartile bin, few_group is the independent absolute training bin; NA means outside both few-shot bins.',
              handoff_member_sha256=member_sha, frozen_reference_sha256=REFERENCE_SHA,
              units='percentage points for AP/F1/Fmax; thresholds in [0,1]',
              cohort='ind_test',protocol='full_fixed', supports=[1,3,5],
              methods=list(COLUMNS),all_threshold_policy='all-GO beta=1 peak at min_test_positives=1, fixed for every sensitivity row',
              source_key={
                  'server_BP':'latest six-metric BP metrics.tsv; task/method and original all, 1-5, 6-9',
                  'handoff_per_go':'v004 results/per_go_full_paired.tsv.gz; mean over eligible GO',
                  'handoff_summary':'v004 results/metrics_long.tsv; source_id/source_member/metric_status identify original file or reported console result',
                  'handoff_AP_difference':'MZSGO overlap identity: (n1-9 * mean1-9 - n1-5 * mean1-5) / n6-9, where n counts GO with a test positive',
                  'scores_required':'no matching per-GO AP, original group threshold sweep, or fixed-threshold F1',
                  'no_eligible_go':'no GO meeting minimum test-positive support',
                  'F1_at_same_peak':'peak F1 reused only when its saved threshold equals the full-axis peak'})
    rows=[]
    evidence_rows=[]
    term_rows=[]
    for task,axis in get_reference().items():
        ordered=[r for r in terms if r['task']==task]
        check_keys=('go_id','go_idx','train_core_count','test_positive_count')
        if (len(ordered)!=len(axis) or any(r['protocol']!='full_fixed' or r['cohort']!='ind_test' or
                any(r[k]!=a[k] for k in check_keys) for r,a in zip(ordered,axis))):
            raise ValueError(f'{task}: archive axis/support mismatch')
        positives=np.array([int(a['test_positive_count']) for a in axis])
        counts=np.array([int(a['train_core_count']) for a in axis])
        masks,_=make_strata(counts)
        for method,ap_column in COLUMNS.items():
            meta={}
            for group,mask in [('all',masks['all']),('rare_le5',masks['few_1_5']),
                                ('rare',masks['few_1_5']|masks['few_6_9'])]:
                eligible=mask & (positives>0)
                data={}
                for measure in MEASURES:
                    r=observations[task,method,group,measure]
                    if ((int(r['n_go']),int(r['n_positive_go']),int(r['n_positive_pairs'])) !=
                        (int(mask.sum()),int(eligible.sum()),int(positives[eligible].sum()))):
                        raise ValueError(f'{task}/{method}/{group}: archive support mismatch')
                    value=number(r['value'])
                    if np.isfinite(value) and r['metric_status'] not in ('reported_log','verified_file'):
                        raise ValueError(f'{task}/{method}/{group}: unverified source {r["metric_status"]}')
                    data[measure]=value
                tag='handoff_summary/'+r['source_id']+'/'+r['source_member']+'/'+r['metric_status']
                meta[group]=(*[data[k] for k in MEASURES],tag)
            n5=(masks['few_1_5'] & (positives>0)).sum()
            n6=(masks['few_6_9'] & (positives>0)).sum()
            ap69=(meta['rare'][0]*(n5+n6)-meta['rare_le5'][0]*n5)/n6
            defaults={'all':meta['all'],'few_1_5':meta['rare_le5'],'few_6_9':(ap69,np.nan,np.nan,'handoff_AP_difference/'+meta['rare'][3])}
            if task=='bp':
                for group,old in OLD.items():
                    r=server[method,old]
                    val=tuple(number(r[k]) for k in MEASURES)
                    valid=masks[group] & (positives>0)
                    if int(r['n_go_ap'])!=valid.sum() or not all(np.isfinite(val)):
                        raise ValueError(f'BP/{method}/{old}: invalid latest measurement')
                    for saved,measured in zip(defaults[group][:3],val):
                        if np.isfinite(saved):
                            require_close(saved,measured,f'BP/{method}/{old}: archive vs latest')
                    defaults[group]=(*val,'server_BP/'+old)
            ap=None if not ap_column else np.array([number(r[ap_column]) for r in ordered])
            if ap is not None and (not np.array_equal(np.isfinite(ap),positives>0) or np.any((ap<0)|(ap>100))):
                raise ValueError(f'{task}/{method}: AP eligibility or unit mismatch')
            if ap is not None:
                for i in np.flatnonzero(positives>0):
                    tier=next((k for k in ('rare','medium','common') if masks[k][i]),'zero_train')
                    few=next((k for k in ('few_1_5','few_6_9') if masks[k][i]),'NA')
                    a=axis[i]
                    term_rows.append(('full_fixed',task,method,a['go_idx'],a['go_id'],counts[i],
                                      positives[i],tier,few,ordered[i][ap_column],ap_column))
            peak=defaults['all'][2]
            exact=[]
            if method=='InterLabelGO':
                exact=peak_evidence(task,ordered,masks,defaults['few_1_5'],peak)
                evidence_rows.extend(exact)
            for row,valid in make_rows(task,method,axis,[1,3,5]):
                row.update(all_threshold=peak,all_threshold_source=defaults['all'][3])
                if valid.any():
                    if ap is not None:
                        row.update(macro_ap_pct=float(ap[valid].mean()), macro_ap_source='handoff_per_go/'+ap_column)
                    for group,(a,f,t,tag) in defaults.items():
                        if not np.array_equal(valid,masks[group]&(positives>0)):
                            continue
                        if ap is not None:
                            require_close(a,row['macro_ap_pct'],f'{task}/{method}/{group}: term mean vs summary')
                        if task=='bp' or ap is None:
                            row.update(macro_ap_pct=a,macro_ap_source=tag)
                        if np.isfinite(f) and np.isfinite(t):
                            row.update(macro_fmax_pct=f,macro_fmax_threshold=t,macro_fmax_source=tag)
                            if peak==t:
                                row.update(macro_f1_at_all_threshold_pct=f,all_threshold_f1_source='F1_at_same_peak/'+tag)
                        break
                if exact:
                    update_rare_row(row,exact)
                rows.append(row)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage=Path(temp)/'ready'
        source=Path(temp)/'source'
        source.mkdir()
        with zipfile.ZipFile(source/SMALL_ZIP,'w') as bundle:
            for name,buf in members.items():
                bundle.writestr(zipfile.ZipInfo(name),buf)
        shutil.copyfile(latest_bp,source/'metrics.tsv')
        info.update(source_bundle_sha256=sha(source/SMALL_ZIP),per_go_rows=len(term_rows))
        info['interlabel_exact_recovery'] = dict(
            evidence='archived_fbeta_evidence.tsv', reader_sha256=READER_SHA, metric_sha256=KERNEL_SHA,
            source_support='results/per_go_full_paired.tsv.gz interlabel_go_supported, checked v004 member hash',
            rule='Missing TSV columns give zero F at every threshold (strict score>t, t>=0). When the supported positive GO sets in Rare and train 1–5 coincide, multiply the donor F1 peak by n_donor/n_rare; first peak t is identical. If the peak also certifies perfect calls on all supported GO, every finite positive beta has that same first perfect peak. With no supported GO, all F and P/R values are zero for any t (first t=0).')
        write_ready(stage,rows,info)
        write_evidence(stage/'archived_fbeta_evidence.tsv',evidence_rows)
        write_focus(stage,stage)
        source.rename(stage/'source')
        write_term_ap(stage/'per_go_ap.tsv.gz',term_rows)
        stage.rename(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--handoff',type=Path,default=Path(__file__).resolve().parent/'ready/source'/SMALL_ZIP,help='v004 handoff ZIP or bundled two-member ZIP')
    p.add_argument('--latest-bp',type=Path,default=Path(__file__).resolve().parent/'ready/source/metrics.tsv',help='Measured BP six-metric metrics.tsv')
    p.add_argument('--out',type=Path,required=True,help='New directory for output')
    a=p.parse_args()
    build(a.handoff,a.latest_bp,a.out)
