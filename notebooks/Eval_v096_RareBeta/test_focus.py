"""Regression cases for the three Fig. 2 metrics and Rare beta-threshold comparisons."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from focus import write_focus
from reporting import ReportWriter, summarize
from strata import make_strata


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def write_rows(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys(), delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


Y = np.array([[1, 0, 1, 0, 1], [1, 1, 1, 0, 0], [1, 1, 0, 1, 0], [1, 0, 0, 0, 0]], dtype=bool)
S = np.array([[.875,.25,.5,.75,0], [.875,.5,.75,.5,0], [.875,.5,.375,.25,0], [.875,.75,.25,.5,0]])
COUNTS = np.array([10,1,7,4,0])
BETAS = (.5,1,1.5,2)
GRID = np.arange(1001, dtype=float)/1000


def fixture(folder, gold=Y):
    masks, _ = make_strata(COUNTS)
    ids = [f'GO:{i:07d}' for i in range(Y.shape[1])]
    stats, curves, terms = summarize('bp', 'model', gold, S, S, COUNTS, masks, BETAS, (1,3,5), go_ids=ids)
    with ReportWriter(folder, protocol='paired_example') as report:
        report.add(stats, curves, terms)


def fbeta(indices, beta):
    truth = Y[:,indices]
    calls = S[:,indices][None,:,:] > GRID[:,None,None]
    tp = np.sum(calls & truth[None,:,:], axis=1)
    n = np.sum(calls, axis=1)
    npos = np.sum(truth, axis=0)
    return 100*((1 + beta*beta)*tp/(beta*beta*npos+n)).mean(axis=1)


class FocusTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.measured = self.root/'measured'
        fixture(self.measured)

    def test_existing_summary_exact_new_headline(self):
        out = self.root/'rebuilt'
        out.mkdir()
        write_focus(self.measured, out)
        heads = read_rows(out/'Fig2_headline.tsv')
        self.assertEqual(len(heads),1)
        h = heads[0]
        self.assertEqual(h['protocol'], 'paired_example')
        self.assertAlmostEqual(float(h['macro_ap_pct']), 63.33333333333333)
        self.assertAlmostEqual(float(h['macro_fmax_pct']), fbeta(range(5), 1).max())
        self.assertAlmostEqual(float(h['rare_macro_fmax_pct']), fbeta([1], 1).max())
        self.assertNotEqual(float(h['rare_macro_fmax_pct']), float(h['macro_fmax_pct']))
        for file in ('Fig2_headline.tsv','rare_beta_thresholds.tsv'):
            self.assertEqual((self.measured/file).read_bytes(),(out/file).read_bytes())
        by_beta = {float(r['beta']): r for r in read_rows(out/'rare_beta_thresholds.tsv')}
        self.assertEqual(set(by_beta), set(BETAS))
        for b, row in by_beta.items():
            r, a = fbeta([1], b), fbeta(range(5), b)
            f1 = fbeta(range(5), 1)
            for field, expected in {
                'rare_macro_fbeta_max_pct': r.max(),
                't_rare_beta': GRID[r.argmax()],
                't_all_beta': GRID[a.argmax()],
                'rare_macro_fbeta_at_t_all_beta_pct': r[a.argmax()],
                'rare_macro_fbeta_at_t_all_f1_pct': r[f1.argmax()],
                'rare_macro_fbeta_at_0_5_pct': r[500],
            }.items():
                self.assertAlmostEqual(float(row[field]), expected, msg=(b,field))
        self.assertLess(float(by_beta[2]['rare_macro_fbeta_at_t_all_beta_pct']),
                        float(by_beta[2]['rare_macro_fbeta_max_pct']))

    def test_empty_rare_and_archived_missing_thresholds(self):
        empty = self.root/'empty'
        gold = Y.copy()
        gold[:,1]=False
        fixture(empty, gold)
        headline = read_rows(empty/'Fig2_headline.tsv')[0]
        self.assertEqual(headline['rare_macro_fmax_pct'],'NA')
        rows = read_rows(empty/'rare_beta_thresholds.tsv')
        for row in rows:
            self.assertEqual(row['rare_macro_fbeta_max_pct'],'NA')
            self.assertEqual(row['t_rare_beta'],'NA')
            self.assertNotEqual(row['t_all_beta'],'NA')

        archived = self.root/'archive'
        archived.mkdir()
        old = read_rows(self.measured/'Fig2_primary.tsv')
        rare = next(r for r in old if r['group']=='rare')
        for field in ('macro_fmax_pct','threshold','macro_f1_at_all_threshold_pct','macro_f1_at_0_5_pct'):
            rare[field] = 'NA'
        write_rows(archived/'Fig2_primary.tsv',old)
        write_focus(archived,archived)
        h = read_rows(archived/'Fig2_headline.tsv')[0]
        self.assertEqual(h['rare_macro_fmax_pct'],'NA')
        self.assertAlmostEqual(float(h['macro_fmax_pct']),56.)
        for row in read_rows(archived/'rare_beta_thresholds.tsv'):
            self.assertEqual(row['rare_macro_fbeta_max_pct'],'NA')
            self.assertEqual(row['t_rare_beta'],'NA')
            if float(row['beta']) != 1:
                self.assertEqual(row['t_all_beta'],'NA')

    def test_archive_evidence_matches_direct_or_fails(self):
        projected = self.root/'evidence_test'
        projected.mkdir()
        (projected/'Fig2_primary.tsv').write_bytes((self.measured/'Fig2_primary.tsv').read_bytes())
        raw = read_rows(self.measured/'fbeta_summary.tsv')
        r = next(r for r in raw if r['group']=='rare' and float(r['beta'])==2 and r['min_test_positive']=='1')
        r['source'] = 'archival_consistency_fixture'
        write_rows(projected/'archived_fbeta_evidence.tsv', [r])
        write_focus(projected, projected)
        rows = read_rows(projected/'rare_beta_thresholds.tsv')
        archived = next(row for row in rows if float(row['beta'])==2)
        self.assertAlmostEqual(float(archived['rare_macro_fbeta_max_pct']), fbeta([1],2).max())
        self.assertEqual(archived['source'], r['source'])
        self.assertEqual(archived['t_all_beta'], 'NA')
        (projected/'fbeta_summary.tsv').write_bytes((self.measured/'fbeta_summary.tsv').read_bytes())
        write_focus(projected, projected)
        row = next(row for row in read_rows(projected/'rare_beta_thresholds.tsv') if float(row['beta'])==2)
        self.assertEqual(row['source'], 'fbeta_summary.tsv')
        for field in ('macro_fbeta_max_pct','n_eligible_go','macro_ap_pct','all_f1_threshold','protocol'):
            conflicting = dict(r)
            conflicting[field] = 'other_axis' if field == 'protocol' else 0
            write_rows(projected/'archived_fbeta_evidence.tsv', [conflicting])
            with self.assertRaises(ValueError, msg=field):
                write_focus(projected, projected)

    def test_sparse_coverage_identity_and_perfect_peak(self):
        from archive_interlabel import peak_evidence
        terms = [dict(go_id=f'GO:{i:07d}',test_positive_count=1,interlabel_ap_pct=1.,
                      interlabel_go_supported=str(x)) for i,x in enumerate((1,0,0,0))]
        rare = np.array([True,True,False,False])
        few = np.array([True,True,True,True])
        masks = {'rare':rare,'few_1_5':few}
        def recover(f1):
            evidence = peak_evidence('bp',terms,masks,(None,f1,.12,'fixture'),.32)
            return {r['beta']:r for r in evidence}
        all_beta = recover(25.)
        self.assertEqual(set(all_beta), {0.5,1.,2.})
        for row in all_beta.values():
            self.assertEqual((row['macro_fbeta_max_pct'],row['threshold']),(50.,.12))
            self.assertIsNone(row['macro_fbeta_at_all_f1_threshold_pct'])
        self.assertEqual(set(recover(20.)), {1.})
        terms[2]['interlabel_go_supported'] = '1'
        self.assertEqual(recover(25.),{})
        terms[0]['interlabel_go_supported'] = '0'
        unavailable = recover(25.)
        self.assertEqual(set(unavailable), {0.5,1.,2.})
        for row in unavailable.values():
            self.assertEqual((row['macro_fbeta_max_pct'],row['threshold']),(0.,0.))

    def test_conflicting_primary_and_beta_one(self):
        source = self.root/'conflict'
        source.mkdir()
        full = read_rows(self.measured/'Fig2_primary.tsv')
        for r in full:
            if r['group']=='rare':
                r['macro_fmax_pct'] = 1.
        write_rows(source/'Fig2_primary.tsv',full)
        (source/'fbeta_summary.tsv').write_bytes((self.measured/'fbeta_summary.tsv').read_bytes())
        with self.assertRaises(ValueError):
            write_focus(source,source)


if __name__ == '__main__':
    unittest.main()
