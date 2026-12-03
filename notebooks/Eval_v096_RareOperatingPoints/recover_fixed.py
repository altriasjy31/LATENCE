"""Reproduce BP Rare F-beta at two stored F1 thresholds from the pinned v096 run.

Enumerate nonzero-hit term confusion counts from F1, gold support and candidate
count. For a term with zero F1 all P/R/F-beta contributions are zero, regardless
of its unobserved FP count. Retain the unique joint assignment consistent with
the five separately exported macro P/R/F0.5/F1/F2 numbers at that grid point.
The result is a fixed-threshold measurement, with no optimization for new beta.
"""
import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import tempfile
import zipfile

import numpy as np


ARCHIVE_SHA = '7f54ad1a7c2a5b3752e5b86dff763057115a3359f4bc419f27e09853e6603465'
MEMBER_SHA = {
    'run.json': 'af3c95463829889a5236a85455a54af5bd43a83afce3b8fdf8d89765a5673caa',
    'fbeta_thresholds.tsv.gz': '2ea1778b7783de792643fa198f91acc5948ad55ed5eea7b7e8fa089d202f6f44',
    'Fig2_headline.tsv': '0f80a7c8bff5487ea77e7a5ffc55983e65c854084147b5716630947a791d6c96',
    'per_go.tsv.gz': '0f556f6706f751d6276d47ac8d79331d18f148ca257762eedeb1610eacfc5c65',
}
REFERENCE_BETAS = (.5, 1., 2.)
NEW_BETAS = (.1, .25)
# All comparisons here are in percentage points, including the tolerance.
TOL = 1e-9


def candidates(f1, pos, n):
    """Return possible (TP, calls) for a nonzero F1 from integer constraints."""
    if not (math.isfinite(f1) and 0 < f1 <= 100 and 0 < pos <= n):
        raise ValueError(f'Invalid term observation: {pos}, {n}, {f1}')
    pairs = []
    for tp in range(1, pos+1):
        # 200*TP/(pos+calls) equals F1, allowing only serialization tolerance.
        first = max(tp, math.ceil(200*tp/(f1+TOL) - pos))
        last = n-(pos-tp)
        if f1 > TOL:
            last = min(last, math.floor(200*tp/(f1-TOL) - pos))
        for calls in range(first, last+1):
            if abs(200*tp/(pos+calls)-f1) <= TOL:
                pairs.append((tp, calls))
    if not pairs:
        raise ValueError(f'Inconsistent per-term F1: {f1}, pos={pos}, candidates={n}')
    return pairs


def measures(tp, calls, pos, betas):
    return np.array([tp/calls, tp/pos,
                     *((1+b*b)*tp/(b*b*pos+calls) for b in betas)])


def recover_point(observations, target, betas=NEW_BETAS):
    """Fail closed if there is no unique nonzero-hit assignment."""
    target = np.asarray(target, dtype=float)
    if not len(observations) or target.shape != (5,) or not np.isfinite(target).all():
        raise ValueError('Missing terms or reference measurements')
    if not np.all((target >= 0) & (target <= 100+TOL)):
        raise ValueError('Out-of-range reference measurement')
    all_betas = (*REFERENCE_BETAS, *betas)
    determined = np.zeros(2+len(all_betas))
    alternatives = []
    n_hit_go = 0
    for f1, pos, n in observations:
        if not (0 < pos <= n):
            raise ValueError('Invalid eligible GO support')
        if f1 == 0:
            # Even one TP would give at least 200/(pos+n), well above TOL.
            if 200/(pos+n) <= TOL:
                raise ValueError('Rounded zero F1 could conceal nonzero TP')
            continue
        n_hit_go += 1
        counts = candidates(f1, pos, n)
        # One false negative reduces mean recall by at least 100/(n_GO*pos).
        if abs(target[1]-100) <= TOL and 100/(len(observations)*pos) > 2*TOL:
            counts = [(tp,k) for tp,k in counts if tp==pos]
        if not counts:
            raise ValueError('Term observation contradicts archived full recall')
        options = [measures(tp,k,pos,all_betas) for tp,k in counts]
        if len(options) == 1:
            determined += options[0]
        else:
            alternatives.append(options)
    n_combinations = math.prod(len(options) for options in alternatives)
    if n_combinations > 500000:
        raise ValueError('Ambiguous assignment search too large; use raw scores')
    found = None
    scale = 100/len(observations)
    for combination in itertools.product(*alternatives):
        observed = determined.copy()
        for option in combination:
            observed += option
        observed *= scale
        if np.max(np.abs(observed[:5]-target)) > TOL:
            continue
        if found is not None:
            raise ValueError('Non-unique term assignments; use raw scores')
        found = observed
    if found is None:
        raise ValueError('No assignment reproduces the reference curves; use raw scores')
    return found[5:], n_hit_go, n_combinations


def load_pinned(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError('Expected the original uploaded BP rare_beta_v096.zip')
    tables = {}
    with zipfile.ZipFile(path) as archive:
        for name, sha in MEMBER_SHA.items():
            entry, = [k for k in archive.namelist() if k.endswith('/'+name)]
            data = archive.read(entry)
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(f'Source hash differs: {entry}')
            if name == 'run.json':
                manifest = json.loads(data)
                if (manifest['schema'] != 'v096_rare_beta_v1' or manifest['protocol'] != 'full_fixed'
                        or manifest['tasks'] != ['bp'] or not manifest['complete']):
                    raise ValueError('Incompatible run')
            else:
                if name.endswith('.gz'):
                    data = gzip.decompress(data)
                tables[name] = list(csv.DictReader(io.StringIO(data.decode()), delimiter='\t'))
    return tables


def extract(path):
    tables = load_pinned(path)
    terms = [r for r in tables['per_go.tsv.gz'] if r['tier']=='rare' and int(r['test_positive_count'])>0]
    curve = {}
    for r in tables['fbeta_thresholds.tsv.gz']:
        if r['group'] != 'rare' or r['min_test_positive'] != '1':
            continue
        key = (r['method'], float(r['beta']), float(r['threshold']))
        if key in curve:
            raise ValueError('Duplicate curve point')
        curve[key] = r
    rows = []
    for summary in tables['Fig2_headline.tsv']:
        method = summary['method']
        part = [r for r in terms if r['method']==method]
        n = len(part)
        if n!=int(summary['n_rare']) or len({r['go_id'] for r in part})!=n:
            raise ValueError('Wrong Rare terms or denominator')
        for role, peak_col, f1_col in [
            ('all_F1_optimum','t_all','f1_at_all_threshold_pct'),
            ('rare_F1_optimum','t_rare','f1_at_tier_threshold_pct')
        ]:
            t = float(summary[peak_col])
            at_t = [curve[method,b,t] for b in REFERENCE_BETAS]
            checks = ['macro_precision_pct', 'macro_recall_pct', 'n_eligible_go']
            if any(len({r[c] for r in at_t})!=1 for c in checks) or int(at_t[0]['n_eligible_go'])!=n:
                raise ValueError('Inconsistent P/R or eligibility across beta')
            fixed_f1 = summary['rare_macro_f1_at_t_all_pct' if role=='all_F1_optimum' else 'rare_macro_fmax_pct']
            if abs(float(fixed_f1)-float(at_t[1]['macro_fbeta_pct']))>TOL:
                raise ValueError('Headline and threshold curve disagree')
            target = [float(at_t[0][c]) for c in checks[:2]]+[float(r['macro_fbeta_pct']) for r in at_t]
            observations = [(float(r[f1_col]), int(r['test_positive_count']), int(r['candidate_proteins'])) for r in part]
            result, hits, tries = recover_point(observations, target)
            for b, value in zip(NEW_BETAS, result):
                rows.append(dict(protocol=summary['protocol'],task=summary['task'],group='rare',method=method,
                                 threshold_role=role,threshold=t,beta=b,macro_fbeta_at_fixed_t_pct=value,
                                 macro_precision_pct=target[0],macro_recall_pct=target[1],n_eligible_go=n,
                                 n_go_with_hit=hits,n_assignments_examined=tries,n_matching_assignments=1,
                                 source_run='run_20261202T143941Z_209cb400',
                                 archive_sha256=ARCHIVE_SHA,terms_source='per_go.tsv.gz',curve_source='fbeta_thresholds.tsv.gz',
                                 terms_sha256=MEMBER_SHA['per_go.tsv.gz'],curve_sha256=MEMBER_SHA['fbeta_thresholds.tsv.gz']))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True,help='Output TSV file')
    a = p.parse_args()
    rows = extract(a.archive)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',dir=a.out.parent,delete=False,encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    Path(stream.name).replace(a.out)
