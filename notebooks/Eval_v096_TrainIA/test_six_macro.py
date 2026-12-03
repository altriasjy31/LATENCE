"""CPU checks for term-centric metrics. Optional reference parity tests use scikit-learn."""
import unittest

import numpy as np

from core.macro import GRID, native_report
from six_macro import evaluate_macro

try:
    from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score
except ImportError:
    auc = average_precision_score = precision_recall_curve = roc_auc_score = None


class SixMacroTests(unittest.TestCase):
    def test_constant_ties_and_one_class_terms(self):
        y = np.array([[1, 0, 1], [1, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=bool)
        r, term = evaluate_macro(y, np.zeros_like(y, dtype=np.float64), [5, 7, 9])
        np.testing.assert_allclose(term['ap_pct'], [100, np.nan, 25], equal_nan=True)
        np.testing.assert_allclose(term['aupr_pct'], [100, np.nan, 62.5], equal_nan=True)
        np.testing.assert_allclose(term['auroc_pct'], [np.nan, np.nan, 50], equal_nan=True)
        self.assertEqual((r['all']['n_go_ap'], r['all']['n_go_auroc']), (2,1))
        self.assertEqual(r['1-5']['macro_auroc_pct'], None)
        self.assertEqual(r['all']['macro_fmax_pct'], 0)
        self.assertEqual(r['all']['macro_fmax_threshold'], 0)

    @unittest.skipIf(auc is None, 'scikit-learn reference implementation unavailable')
    def test_rank_metrics_match_sklearn_and_native_in_multiple_blocks(self):
        rng = np.random.default_rng(42)
        y = rng.random((29, 146)) < .35
        y[:, 0] = False
        y[:, 1] = True
        y[:, 2] = False
        y[0, 2] = True
        s = (rng.integers(0, 12, size=y.shape) / 11).astype(np.float32)
        s[:, 3:6] = .25
        counts = rng.integers(0, 15, size=y.shape[1])
        rows, terms = evaluate_macro(y, s, counts)
        # Match the archived arithmetic, including its summation order for AP.
        np.testing.assert_array_equal(terms['ap_pct'], native_report.per_go_average_precision(y, s))
        for j in np.flatnonzero(y.any(axis=0)):
            p, r, _ = precision_recall_curve(y[:, j], s[:, j])
            self.assertAlmostEqual(terms['ap_pct'][j], 100 * average_precision_score(y[:, j], s[:, j]), places=11)
            self.assertAlmostEqual(terms['aupr_pct'][j], 100 * auc(r, p), places=11)
            if not y[:, j].all():
                self.assertAlmostEqual(terms['auroc_pct'][j], 100 * roc_auc_score(y[:, j], s[:, j]), places=11)
        for group, mask in [('all', np.ones(len(counts), bool)), ('1-5', (counts >= 1) & (counts <= 5)),
                            ('6-9', (counts >= 6) & (counts <= 9))]:
            for metric in ('ap', 'auroc', 'aupr'):
                self.assertAlmostEqual(rows[group]['macro_' + metric + '_pct'],
                                       np.nanmean(terms[metric + '_pct'][mask]), places=11)

    def test_shared_threshold_matches_direct_oracle_and_native(self):
        y = np.array([[1,0,1],[0,1,0],[0,1,0]], bool)
        s = np.array([[.2,.6,.1],[.1,.7,.5],[.1,.7,.5]], np.float32)
        counts = np.array([4,5,11])
        rows, terms = evaluate_macro(y, s, counts)
        for group, mask in [('all', counts >= 0), ('1-5', counts <= 5)]:
            active = s[:, mask, None].astype(np.float64) > GRID[None,None,:]
            true = y[:, mask]
            f = 2 * (true[:, :, None] & active).sum(0) / (true.sum(0)[:,None] + active.sum(0))
            macro = f.mean(0)
            peak = int(np.argmax(macro))
            self.assertAlmostEqual(rows[group]['macro_fmax_pct'], 100 * macro[peak], places=11)
            self.assertEqual(rows[group]['macro_fmax_threshold'], GRID[peak])
            f1 = terms['f1_' + ('all' if group == 'all' else 'group') + '_threshold_pct'][mask]
            np.testing.assert_allclose(f1, 100*f[:,peak])
        self.assertTrue(np.isnan(terms['f1_group_threshold_pct'][-1]))
        self.assertIsNone(rows['6-9']['macro_fmax_pct'])
        self.assertIsNone(rows['6-9']['macro_aupr_pct'])
        self.assertIsNone(rows['6-9']['macro_fmax_threshold'])
        self.assertEqual(rows['6-9']['n_go_ap'], 0)

    def test_bad_input(self):
        for y, s, counts in [([[2]], [[.2]], [1]), ([[0]], [[np.inf]], [1]),
                             ([[1]], [[.2]], [-1]), ([[1],[0]], [[.2]], [1])]:
            with self.assertRaises(ValueError):
                evaluate_macro(y, s, counts)


if __name__ == '__main__':
    unittest.main(verbosity=2)
