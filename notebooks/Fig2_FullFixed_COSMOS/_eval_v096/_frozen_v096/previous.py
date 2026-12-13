"""Read the reported BP run and qualify comparisons on identical frozen inputs."""
import csv
import json
import numpy as np
from pathlib import Path

from core.weighted.eval_common import digest, threshold_grid
from six_weighted import _auc_percent

OLD_ID = 'run_20261202T084855Z_0137a29d'
CONSOLE = Path(__file__).with_name('reference') / 'bp_console_wfmax.tsv'


_NA = ('', 'NA', 'nan', 'NaN')
_CURVE_COLUMNS = ('task', 'method', 'group', 'threshold', 'wprecision_pct', 'wrecall_pct', 'wf_pct',
                  'n_predicted_proteins', 'n_gt_proteins')
_ERRORS = (ValueError, KeyError, TypeError, OSError, csv.Error, UnicodeError)


def _old_area(points, summary, grid):
    """Validate a single native method/group curve before reusing its weighted PR points."""
    thresholds, _ = threshold_grid(grid)
    if len(points) != len(thresholds):
        raise ValueError(f'expected {len(thresholds)} threshold records; found {len(points)}')
    actual = np.asarray([float(p['threshold']) for p in points])
    if not np.array_equal(actual, thresholds):
        raise ValueError('thresholds differ from the ordered, unique complete grid')
    covered = np.asarray([int(p['n_predicted_proteins']) for p in points])
    eligible = np.asarray([int(p['n_gt_proteins']) for p in points])
    if (np.any(eligible != int(summary['n_gt_proteins'])) or np.any(eligible < 0)
            or np.any(covered < 0) or np.any(covered > eligible) or np.any(np.diff(covered) > 0)):
        raise ValueError('coverage or fixed gold denominator disagrees across thresholds')
    raw_positive = int(summary['n_positive_ia_gold_proteins'])
    if not 0 <= raw_positive <= eligible[0]:
        raise ValueError('invalid number of proteins with positive-weight gold')
    fields = ('wprecision_pct', 'wrecall_pct', 'wf_pct')
    if summary['state'] == 'no_positive_IA_gold':
        if (raw_positive != 0 or summary['wfmax_pct'] not in _NA or summary['threshold'] not in _NA
                or any(p[key] not in _NA for p in points for key in fields)):
            raise ValueError('no_positive_IA_gold conflicts with reported values')
        return dict(context='no_positive_IA_gold', value=None)
    if summary['state'] != 'ok' or raw_positive == 0:
        raise ValueError('unexpected previous wFmax state or zero positive-weight gold')
    p, r, f = (np.array([float(row[k]) for row in points]) / 100. for k in fields)
    for arr in (p, r, f):
        if (not np.isfinite(arr).all() or np.any(arr < -1e-12) or np.any(arr > 1+1e-12)
                or np.any(np.abs(arr[covered == 0]) > 1e-12)):
            raise ValueError('non-finite, out-of-range or nonzero uncovered point')
    harmonic = np.divide(2*p*r, p+r, out=np.zeros_like(f), where=(p+r)>0)
    if np.any(np.diff(r) > 1e-12) or not np.allclose(f, harmonic, atol=1e-12, rtol=0):
        raise ValueError('recall monotonicity or pointwise wF1 is inconsistent')
    # Use the actual % wF values written by the previous evaluator for its first-peak rule.
    reported_f = np.array([float(row['wf_pct']) for row in points])
    peak = int(np.argmax(reported_f))
    if (not np.isclose(reported_f[peak], float(summary['wfmax_pct']), atol=1e-10, rtol=0)
            or thresholds[peak] != float(summary['threshold'])
            or int(summary['n_weighted_predictions_proteins_at_peak']) != covered[peak]
            or not np.isclose(p[peak]*100, float(summary['wprecision_pct']), atol=1e-10, rtol=0)
            or not np.isclose(r[peak]*100, float(summary['wrecall_pct']), atol=1e-10, rtol=0)):
        raise ValueError('curve peak, threshold, P/R or coverage disagrees with wfmax.tsv')
    area, _ = _auc_percent(dict(n_predicted=covered, precision=p, recall=r))
    return dict(context='validated_previous_curve', value=area)


def _curve_files(root, summaries, grid):
    records = {}
    for task in sorted({key[0] for key in summaries}):
        fpath = root / task / 'threshold_curves.tsv'
        item = records[task] = dict(file=str(fpath.resolve()), sha256=None, context='curve_file_missing', groups={})
        if not fpath.is_file():
            continue
        try:
            item['sha256'] = digest(fpath)
            grouped = {}
            with fpath.open(encoding='utf-8', newline='') as stream:
                reader = csv.DictReader(stream, delimiter='\t')
                if not set(_CURVE_COLUMNS).issubset(reader.fieldnames or ()):
                    raise ValueError('required threshold-curve columns missing')
                for row in reader:
                    key = (row['task'], row['method'], row['group'])
                    if key[0] != task or key not in summaries:
                        raise ValueError(f'unexpected threshold-curve key {key}')
                    grouped.setdefault(key, []).append(row)
            item['context'] = 'group_missing_in_curve_file'
            for key, points in grouped.items():
                try:
                    result = _old_area(points, summaries[key], grid)
                except _ERRORS as e:
                    result = dict(context='invalid_previous_curve', value=None, detail=str(e))
                item['groups'].setdefault(key[1], {})[key[2]] = result
        except _ERRORS as e:
            item.update(context='invalid_previous_curve_file', detail=str(e), groups={})
    return records


def load_previous(args):
    relative = Path('outputs/latence_nbs_eval/wfmax_v096') / OLD_ID
    path = args.previous_run or next((p for p in (args.data_root/relative, args.project_root/relative)
                                      if (p/'run.json').is_file() and (p/'wfmax.tsv').is_file()), None)
    if path:
        origin = path/'wfmax.tsv'
        m = json.loads((path/'run.json').read_text(encoding='utf-8'))
        if (m.get('protocol'), m.get('cohort'), m.get('label_field')) != (
                'v096_full_fixed_IA_protein_wFmax','ind_test','prop_annotations'):
            raise ValueError(f'Unexpected prior run protocol: {path}')
    else:
        origin, m = CONSOLE, {}
    values, summaries = {}, {}
    with origin.open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            key = r['task'],r['method'],r['group']
            if key in summaries:
                raise ValueError(f'Duplicate prior result {key}: {origin}')
            summaries[key] = r
            if r['wfmax_pct'] not in _NA:
                v = float(r['wfmax_pct'])
                if not 0 <= v <= 100:
                    raise ValueError(f'Invalid previous wFmax at {key}')
                values[key] = v
    source = {'file':str(origin.resolve()), 'sha256':digest(origin), 'origin':'prior_report' if path else 'console_transcription',
              'run_dir':str(path.resolve()) if path else None, 'ia_sha256':m.get('ia_sha256'),
              'ia_file':m.get('ia_file'), 'manifest_sha256':digest(path/'run.json') if path else None,
              'weighted_grid':m.get('threshold_grid'), 'propagation':m.get('propagation')}
    source['curve_files'] = _curve_files(path, summaries, m.get('threshold_grid')) if path else {}
    return values, m, source


def compare(rows, old, manifest, current, previous_source, grid, missing, kernel_sha):
    out = []
    for row in rows:
        t,method,group = (row[k] for k in ('task','method','group'))
        val = row.get('wfmax_pct')
        prior = old.get((t,method,group))
        context = current.get(t,{})
        old_task = manifest.get('inputs',{}).get(t,{})
        issues = []
        if not manifest:
            issues.append('console_only_settings_unverified')
        elif prior is not None and val is not None:
            if (manifest.get('threshold_grid') != grid or manifest.get('threshold_comparator') != ('>' if grid=='v096' else '>=') or
                    manifest.get('missing_ia') != missing or manifest.get('metric_sha256') != kernel_sha):
                issues.append('weighted_metric_settings')
            for k in ('reference','ontology'):
                prev, now = old_task.get(k,{}), context.get(k,{})
                check = ('ordered_proteins_sha256','ordered_go_sha256','labels_bool_c_order_sha256','core_frequency_sha256') if k=='reference' else ('policy',)
                if k=='ontology' and prev.get('policy')=='max_descendant_score':
                    check += ('obo_sha256',)
                if any(prev.get(x) is None or prev[x] != now.get(x) for x in check):
                    issues.append(k)
            old_pred=old_task.get('predictions',{}).get(method,{})
            new_pred=context.get('predictions',{}).get(method,{})
            a,b=old_pred.get('prediction_sha256'),new_pred.get('prediction_sha256')
            if a is None:
                a={k:v.get('sha256') for k,v in old_pred.get('sources',{}).items()}
                b={k:v.get('sha256') for k,v in new_pred.get('sources',{}).items()}
            if not a or a!=b:
                issues.append('predictions')
        ok = prior is not None and val is not None
        status = ('old_value_missing' if prior is None else 'new_value_missing' if val is None else
                  'unverified_or_changed_context' if issues else 'matched_non_IA_settings')
        curve_file = previous_source.get('curve_files', {}).get(t, {})
        curve = curve_file.get('groups', {}).get(method, {}).get(group, {})
        curve_status = curve.get('context', curve_file.get('context', 'console_only_no_curve' if not manifest
                                                           else 'no_previous_task'))
        area_before, area_now = curve.get('value'), row.get('waupr_pct')
        area_ok = area_before is not None and area_now is not None
        area_context = ('old_area_unavailable' if area_before is None else 'new_area_unavailable' if area_now is None
                        else 'unverified_or_changed_context' if issues or not ok else 'matched_non_IA_settings')
        out.append(dict(task=t,method=method,group=group,old_wfmax_pct=prior,new_wfmax_pct=val,
                        delta_pp=val-prior if ok else None,comparison_status=status,detail=','.join(issues),
                        old_waupr_pct=area_before,new_waupr_pct=area_now,
                        waupr_delta_pp=area_now-area_before if area_ok else None,
                        waupr_comparison_status=area_context,curve_context=curve_status,
                        curve_detail=curve.get('detail',curve_file.get('detail','')),
                        old_curve_sha256=curve_file.get('sha256'),
                        old_ia_sha256=previous_source.get('ia_sha256'),new_ia_sha256=context.get('ia_sha256')))
    return out
