"""Summarize a v096 MacroPriority run or its archived per-group tables without rescoring."""
import argparse
import csv
import math
from pathlib import Path
import tempfile


KEY = ('protocol', 'task', 'method')
HEADLINE = (*KEY, 'macro_ap_pct', 'macro_fmax_pct', 'rare_macro_fmax_pct',
            't_all', 't_rare', 'rare_macro_f1_at_t_all_pct', 'n_all', 'n_rare',
            'macro_ap_source', 'macro_fmax_source', 'rare_macro_fmax_source',
            'rare_macro_f1_at_t_all_source')
BETA = (*KEY, 'beta', 'rare_macro_fbeta_max_pct', 't_rare_beta', 't_all_beta',
        'rare_macro_fbeta_at_t_all_beta_pct', 't_all_f1', 'rare_macro_fbeta_at_t_all_f1_pct',
        'rare_macro_fbeta_at_0_5_pct', 'rare_macro_precision_at_peak_pct',
        'rare_macro_recall_at_peak_pct', 'rare_peak_minus_at_t_all_beta_pp', 'n_rare', 'source')
RAW = 'fbeta_summary.tsv'
GROUPED = 'Fig2_primary.tsv'
EVIDENCE = 'archived_fbeta_evidence.tsv'
EVIDENCE_FIELDS = ('macro_fbeta_max_pct', 'threshold', 'precision_at_peak_pct', 'recall_at_peak_pct',
                   'macro_fbeta_at_all_f1_threshold_pct', 'macro_fbeta_at_all_beta_threshold_pct',
                   'macro_fbeta_at_0_5_pct')
DEFAULT_BETAS = (.5, 1., 2.)


def value(row, field):
    s = row.get(field)
    if s in (None, '', 'NA', 'nan'):
        return None
    x = float(s)
    if not math.isfinite(x):
        raise ValueError(f'Invalid {field}: {s}')
    if field == 'n_eligible_go':
        if not x.is_integer() or x < 0:
            raise ValueError(f'Invalid GO count: {s}')
        return int(x)
    return x


def consistent(label, *candidates):
    present = [v for v in candidates if v is not None]
    if not present:
        return None
    if not all(math.isclose(v, present[0], rel_tol=0, abs_tol=1e-8) for v in present):
        raise ValueError(f'Contradictory inputs for {label}: {present}')
    return present[0]


def rows_by_method(path, is_raw):
    groups = {}
    required = {*KEY, 'group', 'min_test_positive', 'macro_ap_pct', 'n_eligible_go', 'threshold'}
    required.update(('beta', 'macro_fbeta_max_pct', 'all_f1_threshold','all_beta_threshold',
                     'macro_fbeta_at_all_f1_threshold_pct', 'macro_fbeta_at_all_beta_threshold_pct',
                     'macro_fbeta_at_0_5_pct', 'precision_at_peak_pct','recall_at_peak_pct')
                    if is_raw else ('macro_fmax_pct', 'macro_f1_at_all_threshold_pct',
                                    'all_f1_threshold', 'macro_f1_at_0_5_pct'))
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}')
        for row in reader:
            if row['min_test_positive'] != '1' or row['group'] not in ('all', 'rare'):
                continue
            key = tuple(row[k] for k in KEY)
            method = groups.setdefault(key, {})
            beta = value(row, 'beta') if is_raw else 1.
            if beta is None or beta <= 0:
                raise ValueError(f'{path}: invalid beta at {key}')
            point = (row['group'], beta)
            if point in method:
                raise ValueError(f'{path}: duplicate {key} {point}')
            method[point] = row
    return groups


def archived_beta(path, primary):
    """Read exact archive deductions on the same rare set and same all-F1 operating point."""
    groups = {}
    if not path.is_file():
        return groups
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        required = {*KEY, 'group', 'beta', 'min_test_positive', 'n_eligible_go', 'macro_ap_pct',
                    'all_f1_threshold', 'source', *EVIDENCE_FIELDS}
        if missing := required.difference(reader.fieldnames or ()):
            raise ValueError(f'{path}: missing columns {sorted(missing)}')
        for row in reader:
            key = tuple(row[k] for k in KEY)
            beta = value(row, 'beta')
            rare = primary.get(key, {}).get(('rare', 1.), {})
            if (not rare or row['group'] != 'rare' or row['min_test_positive'] != '1' or
                    beta is None or beta <= 0 or row['source'] in (None, '', 'NA')):
                raise ValueError(f'{path}: unmatched evidence, eligibility, beta or source at {key}')
            for field in ('n_eligible_go', 'macro_ap_pct', 'all_f1_threshold'):
                actual, anchor = value(row, field), value(rare, field)
                if actual is None or anchor is None:
                    raise ValueError(f'{path}: missing independent {field} at {key}')
                consistent((key, beta, field), anchor, actual)
            for field in EVIDENCE_FIELDS:
                v = value(row, field)
                if v is not None and not 0 <= v <= (1 if field == 'threshold' else 100.00000000001):
                    raise ValueError(f'{path}: {field} out of range at {key}/{beta}')
            known = groups.setdefault(key, {})
            if beta in known:
                raise ValueError(f'{path}: duplicate {key}/{beta}')
            known[beta] = row
    return groups


def with_evidence(row, evidence, label):
    if not evidence:
        return row
    merged = dict(row)
    origins = {}
    for field in EVIDENCE_FIELDS:
        observed, derived = value(row, field), value(evidence, field)
        consistent((label, field), observed, derived)
        if observed is None and derived is not None:
            merged[field] = evidence[field]
            origins[field] = evidence['source']
    if origins:
        merged['_origins'] = origins
    return merged


def point_at_one(label, direct, archive):
    """Merge matching primary observations. A missing archival cell supplies no evidence."""
    def measure(raw_field, prior_field):
        return consistent((label, prior_field), value(direct, raw_field), value(archive, prior_field))

    def source(raw_field, prior_field, provenance, n):
        if value(direct, raw_field) is not None:
            return direct.get('_origins', {}).get(raw_field, RAW)
        if value(archive, prior_field) is not None:
            return archive.get(provenance) or GROUPED
        return 'no_eligible_go' if n == 0 else 'scores_required'

    n = measure('n_eligible_go', 'n_eligible_go')
    return dict(ap=measure('macro_ap_pct','macro_ap_pct'), peak=measure('macro_fbeta_max_pct','macro_fmax_pct'),
                t=measure('threshold','threshold'), t_all=measure('all_f1_threshold','all_f1_threshold'),
                fixed=measure('macro_fbeta_at_all_f1_threshold_pct','macro_f1_at_all_threshold_pct'),
                half=measure('macro_fbeta_at_0_5_pct','macro_f1_at_0_5_pct'), n=n,
                ap_source=source('macro_ap_pct','macro_ap_pct','macro_ap_source',n),
                peak_source=source('macro_fbeta_max_pct','macro_fmax_pct','macro_fmax_source',n),
                fixed_source=source('macro_fbeta_at_all_f1_threshold_pct','macro_f1_at_all_threshold_pct',
                                    'all_threshold_f1_source',n))


def collect(source_dir, defaults):
    primary = rows_by_method(source_dir/GROUPED, False)
    raw = rows_by_method(source_dir/RAW, True) if (source_dir/RAW).is_file() else {}
    evidence = archived_beta(source_dir/EVIDENCE, primary)
    headlines, thresholds = [], []
    for key in dict.fromkeys((*primary, *raw)):
        ids = dict(zip(KEY, key))
        direct, archive = raw.get(key, {}), primary.get(key, {})
        if direct:
            betas = list(dict.fromkeys(b for _, b in direct))
            if 1 not in betas or any((g,b) not in direct for g in ('all','rare') for b in betas):
                raise ValueError(f'{key}: incomplete beta summary rows for all/rare')
        else:
            betas = defaults
        derived = evidence.get(key, {})
        rare_points = {b: with_evidence(direct.get(('rare', b), {}), derived.get(b), (key, b))
                       for b in betas}
        def primary_point(group):
            point = rare_points[1.] if group == 'rare' else direct.get((group,1.),{})
            return point_at_one((*key,group), point, archive.get((group,1.),{}))
        full, rare = primary_point('all'), primary_point('rare')
        t_all = consistent((key,'all F1 threshold'), full['t'], full['t_all'], rare['t_all'])
        headlines.append(dict(**ids, macro_ap_pct=full['ap'], macro_fmax_pct=full['peak'],
            rare_macro_fmax_pct=rare['peak'], t_all=t_all, t_rare=rare['t'],
            rare_macro_f1_at_t_all_pct=rare['fixed'], n_all=full['n'], n_rare=rare['n'],
            macro_ap_source=full['ap_source'], macro_fmax_source=full['peak_source'],
            rare_macro_fmax_source=rare['peak_source'], rare_macro_f1_at_t_all_source=rare['fixed_source']))
        for beta in betas:
            r, a = rare_points[beta], direct.get(('all',beta),{})
            peak = rare['peak'] if beta == 1 else value(r, 'macro_fbeta_max_pct')
            t_rare = rare['t'] if beta == 1 else value(r, 'threshold')
            t_all_beta = consistent((key,beta,'all beta threshold'), value(r,'all_beta_threshold'),
                                    value(a,'threshold'), t_all if beta == 1 else None)
            consistent((key,beta,'all F1 threshold'), value(r,'all_f1_threshold'), t_all)
            n = consistent((key,beta,'rare GO count'), value(r,'n_eligible_go'), rare['n'])
            at_global = consistent((key,beta,'rare score at all beta threshold'),
                                   value(r,'macro_fbeta_at_all_beta_threshold_pct'),
                                   rare['fixed'] if beta == 1 else None)
            at_f1 = rare['fixed'] if beta == 1 else value(r,'macro_fbeta_at_all_f1_threshold_pct')
            half = rare['half'] if beta == 1 else value(r,'macro_fbeta_at_0_5_pct')
            gap = None if peak is None or at_global is None else peak - at_global
            if gap is not None and gap < -1e-8:
                raise ValueError(f'{key}/{beta}: rare F-beta at global threshold exceeds its peak')
            origins = ([RAW] if ('rare', beta) in direct else []) + list(r.get('_origins', {}).values())
            if not origins and beta == 1 and (peak is not None or at_global is not None or half is not None):
                origins = [GROUPED]
            origin = '|'.join(dict.fromkeys(origins)) if origins else ('no_eligible_go' if n == 0 else 'scores_required')
            thresholds.append(dict(**ids, beta=beta, rare_macro_fbeta_max_pct=peak,
                t_rare_beta=t_rare, t_all_beta=t_all_beta, rare_macro_fbeta_at_t_all_beta_pct=at_global,
                t_all_f1=t_all, rare_macro_fbeta_at_t_all_f1_pct=at_f1, rare_macro_fbeta_at_0_5_pct=half,
                rare_macro_precision_at_peak_pct=value(r,'precision_at_peak_pct'),
                rare_macro_recall_at_peak_pct=value(r,'recall_at_peak_pct'),
                rare_peak_minus_at_t_all_beta_pp=gap, n_rare=n, source=origin))
    return headlines, thresholds


def write_focus(source_dir, out_dir, *, betas=DEFAULT_BETAS):
    """Write two projections to a report directory, preserving values and candidate protocols."""
    source_dir, out_dir = Path(source_dir), Path(out_dir)
    betas = tuple(map(float, betas))
    if 1 not in betas or not all(math.isfinite(b) and b > 0 for b in betas) or len(set(betas)) != len(betas):
        raise ValueError('Specify unique positive beta values including 1')
    headlines, thresholds = collect(source_dir, betas)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        tables = [('Fig2_headline.tsv', HEADLINE, headlines), ('rare_beta_thresholds.tsv', BETA, thresholds)]
        for name, fields, records in tables:
            with (Path(tmp)/name).open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t', lineterminator='\n')
                writer.writeheader()
                for row in records:
                    writer.writerow({k: ('NA' if v is None else v) for k,v in row.items()})
        for name, _, _ in tables:
            (Path(tmp)/name).replace(out_dir/name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Input directory containing Fig2_primary.tsv')
    parser.add_argument('--out', type=Path, required=True, help='New directory for both tables')
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        parser.error(f'Output already exists: {args.out}')
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp)/'tables'
        write_focus(args.run, stage)
        stage.rename(args.out)
    print(f'Report: {args.out.resolve()}')


if __name__ == '__main__':
    main()
