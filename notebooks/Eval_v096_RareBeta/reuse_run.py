"""Regroup an existing six-metric Ind GO22 run using its measured per-GO AP and F1."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from strata import make_strata
from focus import write_focus

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / '_frozen_v096/core/weighted/archived'
REFERENCE_SHA = '69040957d44b000e7c1f27a7571f36856d91da194117d82a868d665bf1d6d821'
REPORT_SHA = 'b81508641d102a58e039be1a978ee58641a9f5deee2afed90f6f8d82ad2a23b8'
OLD = {'all':'all', 'few_1_5':'1-5', 'few_6_9':'6-9'}
FIG2 = ('all', 'rare', 'medium', 'common')
VALUE_FIELDS = ('macro_ap_pct','macro_fmax_pct','macro_fmax_threshold','macro_f1_at_all_threshold_pct','all_threshold')
SOURCE_FIELDS = ('macro_ap_source','macro_fmax_source','all_threshold_f1_source','all_threshold_source')


def sha(file):
    h = hashlib.sha256()
    with Path(file).open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_tsv(file):
    opener = gzip.open if str(file).endswith('.gz') else open
    with opener(file, 'rt', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def number(value):
    return float(value) if value not in (None, '', 'NA', 'nan') else np.nan


def get_reference():
    path = REFERENCE / 'reference_go.tsv.gz'
    if sha(path) != REFERENCE_SHA:
        raise ValueError(f'Unexpected frozen reference: {path}')
    axes = {}
    for r in read_tsv(path):
        axes.setdefault(r['task'], []).append(r)
    return axes


def make_rows(task, method, axis, supports):
    counts = np.asarray([int(r['train_core_count']) for r in axis])
    positives = np.asarray([int(r['test_positive_count']) for r in axis])
    masks, metadata = make_strata(counts)
    for group, mask in masks.items():
        for minimum in supports:
            valid = mask & (positives >= minimum)
            n = int(valid.sum())
            row = dict(task=task,method=method,group=group,min_test_positives=minimum)
            row.update(dict.fromkeys(VALUE_FIELDS, None))
            row.update(n_axis_go=int(mask.sum()),n_eligible_go=n,n_test_pairs=int(positives[valid].sum()),
                       n_test_singleton_go=int((valid & (positives==1)).sum()),
                       n_go_test_positive=int((mask & (positives>=1)).sum()),q1=metadata['q1'],q3=metadata['q3'])
            row.update(dict.fromkeys(SOURCE_FIELDS, 'no_eligible_go' if n==0 else 'scores_required'))
            yield row, valid


def write_ready(out, rows, info):
    # Match the new evaluator's fields. The fixed primary threshold is available
    # at every support cutoff, but the refitted all-GO threshold is only known at 1.
    primary = ('protocol','task','method','group','macro_ap_pct','macro_fmax_pct','threshold',
               'macro_f1_at_all_threshold_pct','all_f1_threshold','macro_f1_at_0_5_pct',
               'n_eligible_go','n_test_singletons','n_positive_pairs','n_go_test_positive','min_test_positive')
    sensitivity = ('macro_fbeta_at_primary_all_f1_threshold_pct','primary_all_f1_threshold')
    extra = ('n_axis_go','q1','q3','macro_ap_source','macro_fmax_source','all_threshold_f1_source',
             'all_threshold_source','primary_all_threshold_f1_source','primary_all_threshold_source')
    for r in rows:
        r.update(protocol='full_fixed',threshold=r['macro_fmax_threshold'], min_test_positive=r['min_test_positives'],
                 n_positive_pairs=r['n_test_pairs'],n_test_singletons=r['n_test_singleton_go'],
                 primary_all_f1_threshold=r['all_threshold'],
                 macro_fbeta_at_primary_all_f1_threshold_pct=r['macro_f1_at_all_threshold_pct'],
                 primary_all_threshold_f1_source=r['all_threshold_f1_source'],
                 primary_all_threshold_source=r['all_threshold_source'],macro_f1_at_0_5_pct=None)
        if r['all_threshold']==0.5:
            r['macro_f1_at_0_5_pct']=r['macro_f1_at_all_threshold_pct']
        elif r['threshold']==0.5:
            r['macro_f1_at_0_5_pct']=r['macro_fmax_pct']
        if r['min_test_positive']==1:
            r['all_f1_threshold']=r['all_threshold']
        else:
            r.update(all_f1_threshold=None,macro_f1_at_all_threshold_pct=None,
                     all_threshold_source='scores_required',all_threshold_f1_source='scores_required')
    files = {'Fig2_primary.tsv': (primary+extra, [r for r in rows if r['min_test_positive']==1 and r['group'] in FIG2]),
             'Fig3_fewshot.tsv': (primary+extra, [r for r in rows if r['min_test_positive']==1 and r['group'] not in FIG2]),
             'support_sensitivity.tsv': (primary+sensitivity+extra, rows)}
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)/'report'
        stage.mkdir()
        for filename, (fields, records) in files.items():
            with (stage/filename).open('w', encoding='utf-8', newline='') as f:
                w=csv.DictWriter(f, fieldnames=fields,delimiter='\t',lineterminator='\n')
                w.writeheader()
                for record in records:
                    values = {k: record[k] for k in fields}
                    for k, v in values.items():
                        if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
                            values[k] = 'NA'
                    w.writerow(values)
        (stage/'sources.json').write_text(json.dumps(info,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
        write_focus(stage, stage)
        stage.rename(out)


def require_close(x, y, message):
    if not np.isclose(x,y,rtol=0,atol=1e-8, equal_nan=True):
        raise ValueError(f'{message}: {x} vs {y}')


def from_run(run_dir, out, support=(1,3,5)):
    run_dir, out = Path(run_dir), Path(out)
    supports = sorted(set((1,*support)))
    if any(n<1 for n in supports):
        raise ValueError('Minimum test support must be positive')
    manifest = json.loads((run_dir/'run.json').read_text())
    contract = {'schema':'v096_six_metrics_train_IA_v1','cohort':'ind_test','label_field':'prop_annotations',
                'units':'percent','macro_kernel_sha256':REPORT_SHA,
                'macro_threshold_grid':'strict > 0:0.001:1; first maximum', 'macro_score_stage':'as_exported'}
    if any(manifest.get(k)!=v for k,v in contract.items()):
        raise ValueError('Expected native six-metric run with frozen Ind GO22 contract')
    summary = read_tsv(run_dir/'metrics.tsv')
    if len({(r['task'],r['method'],r['group']) for r in summary}) != len(summary):
        raise ValueError('Duplicate task/method/group in metrics.tsv')
    axes = get_reference()
    sources_path = REFERENCE/'reference_sources.json'
    if sha(sources_path)!='e723b69d396dd0f93ac13f7d7a47e2e021be9bdef566fb020bbfd4c240b5eb4d':
        raise ValueError(f'Unexpected frozen source contract: {sources_path}')
    sources = json.loads(sources_path.read_text())
    for name in ('tasks','methods'):
        if not manifest[name] or len(set(manifest[name])) != len(manifest[name]):
            raise ValueError(f'Empty or duplicated {name} in run manifest')
    if set(manifest['tasks']) - axes.keys():
        raise ValueError('Unsupported ontology in six-metric run')
    allowed = {(t,m,g) for t in manifest['tasks'] for m in manifest['methods'] for g in OLD.values()}
    if {(r['task'],r['method'],r['group']) for r in summary} != allowed:
        raise ValueError('metrics.tsv lacks or adds task/method/group relative to the run manifest')
    rows, skipped = [], []
    ids = {k:sha(run_dir/k) for k in ('metrics.tsv','run.json')}
    for task in manifest['tasks']:
        axis = axes[task]
        src = sources[task]
        ref = manifest['inputs'][task].get('reference',{})
        terms_path = run_dir/task/'per_go.tsv.gz'
        all_raw = read_tsv(terms_path)
        ids[str(terms_path.relative_to(run_dir))]=sha(terms_path)
        task_methods = set(manifest['methods'])
        if any(r['task'] != task or r['method'] not in task_methods for r in all_raw):
            raise ValueError(f'{task}: unexpected task or method in per-GO file')
        if all_raw:
            keys = {'metadata_sha256':src['metadata_sha256'], 'core_frequency_sha256':src['core_frequency_sha256'],
                    'registry_sha256':src['go_registry_sha256'],'task_vocabulary_sha256':src['task_vocabulary_sha256'],
                    'bundled_registry_sha256':REFERENCE_SHA,
                    'ordered_go_sha256':hashlib.sha256(('\n'.join(r['go_id'] for r in axis)+'\n').encode()).hexdigest()}
            if any(ref.get(k)!=v for k,v in keys.items()):
                raise ValueError(f'{task}: source axis or frozen reference mismatch')
        positives=np.array([int(r['test_positive_count']) for r in axis])
        counts=np.array([int(r['train_core_count']) for r in axis])
        masks,_=make_strata(counts)
        for method in manifest['methods']:
            personal={r['group']:r for r in summary if r['task']==task and r['method']==method}
            raw=[r for r in all_raw if r['method']==method]
            if not raw:
                if any(r['macro_origin']=='recomputed' for r in personal.values()):
                    raise ValueError(f'{task}/{method}: missing recomputed per-GO records')
                skipped.append([task,method,'no recomputed per-GO records; use ready archive for previous scalars'])
                continue
            if (method not in manifest['inputs'][task].get('predictions',{}) or set(personal)!=set(OLD.values())
                    or any(r['macro_origin']!='recomputed' for r in personal.values())):
                raise ValueError(f'{task}/{method}: no consistent recomputed source')
            prediction=manifest['inputs'][task]['predictions'][method]
            if (prediction.get('method')!=method or prediction.get('task')!=task or
                    prediction.get('shape')!=[src['num_proteins'],len(axis)]):
                raise ValueError(f'{task}/{method}: prediction provenance or shape mismatch')
            if method in ('LATENCE','InterLabelGO','ENGINE'):
                expected=src['probability_sha256'] if method=='LATENCE' else src[method]['prediction_sha256']
                if prediction.get('prediction_sha256')!=expected:
                    raise ValueError(f'{task}/{method}: archived prediction fingerprint mismatch')
            if len(raw)!=len(axis) or any(
                    any(r[f]!=a[f] for f in ('go_id','go_idx','train_core_count','test_positive_count'))
                    for r,a in zip(raw,axis)):
                raise ValueError(f'{task}/{method}: per-GO IDs, order or supports disagree with frozen reference')
            cols={k:np.array([number(r[k]) for r in raw]) for k in
                  ('ap_pct','f1_all_threshold_pct','f1_group_threshold_pct')}
            for col, values in cols.items():
                valid = positives>0
                if col=='f1_group_threshold_pct':
                    valid &= (counts>=1)&(counts<=9)
                if (not np.array_equal(np.isfinite(values),valid) or np.any((values[valid]<0)|(values[valid]>100))):
                    raise ValueError(f'{task}/{method}: per-GO {col} eligibility or value changed')
            for g,old in OLD.items():
                ok=masks[g]&(positives>0)
                if int(personal[old]['n_go_ap'])!=int(ok.sum()):
                    raise ValueError(f'{task}/{method}/{g}: archived denominator mismatch')
                if not ok.any():
                    continue
                require_close(cols['ap_pct'][ok].mean(),number(personal[old]['macro_ap_pct']), f'{task}/{method}/{g} AP')
                fv=cols['f1_all_threshold_pct' if g=='all' else 'f1_group_threshold_pct']
                require_close(fv[ok].mean(),number(personal[old]['macro_fmax_pct']),f'{task}/{method}/{g} F1')
                t=number(personal[old]['macro_fmax_threshold'])
                if not np.isfinite(t) or t<0 or t>1 or abs(t*1000-round(t*1000))>1e-8:
                    raise ValueError(f'{task}/{method}/{g}: invalid native threshold')
            peak=number(personal['all']['macro_fmax_threshold'])
            for row,valid in make_rows(task,method,axis,supports):
                g=row['group']
                row.update(all_threshold=peak, all_threshold_source='run_metrics')
                if valid.any():
                    row.update(macro_ap_pct=float(cols['ap_pct'][valid].mean()), macro_ap_source='run_per_go',
                               macro_f1_at_all_threshold_pct=float(cols['f1_all_threshold_pct'][valid].mean()),
                               all_threshold_f1_source='run_per_go_all_threshold')
                    # Identical term sets and test-positive eligibility are required for an archived peak.
                    for old_group,old in OLD.items():
                        if np.array_equal(valid,masks[old_group] & (positives>0)):
                            row.update(macro_fmax_pct=number(personal[old]['macro_fmax_pct']),
                                       macro_fmax_threshold=number(personal[old]['macro_fmax_threshold']),
                                       macro_fmax_source='run_metrics_identical_eligible_GO')
                            break
                rows.append(row)
    if not rows:
        raise ValueError('This run has no recomputed per-GO data. See the run status and ready archive.')
    write_ready(out,rows,dict(run=str(run_dir.resolve()),input_sha256=ids,
                reference_sha256=REFERENCE_SHA,protocol=contract,skipped=skipped,
                all_threshold_policy='all-GO beta=1 peak at min_test_positives=1, fixed for every sensitivity row'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path,help='Existing six-metric run_ directory')
    p.add_argument('--out',required=True,type=Path,help='New output directory')
    p.add_argument('--min-test-positives',nargs='+',type=int,default=[1,3,5])
    a=p.parse_args()
    from_run(a.run,a.out,a.min_test_positives)
