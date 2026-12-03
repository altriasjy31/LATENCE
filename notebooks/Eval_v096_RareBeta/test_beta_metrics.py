"""Brute-force tests of common thresholds, support sensitivity, ties and candidate masks."""
import sys
import unittest
from pathlib import Path

import numpy as np

from beta_metrics import GRID, evaluate_beta

sys.path.insert(0, str(Path(__file__).resolve().parent / '_frozen_v096'))
from core.macro import native_report


class BetaTests(unittest.TestCase):
    def test_native_f1_with_ties_float_conversion_and_no_calls(self):
        rng = np.random.default_rng(907)
        gold = rng.random((15, 151)) < .18
        gold[:, 0] = False
        gold[:, 1] = True
        groups = {'all': np.ones(151, bool), 'odd': np.arange(151) % 2 == 1, 'empty': np.zeros(151, bool)}
        picks = [0, .001, .1, .123, .5, .811, .999, 1]
        for dtype in (np.float16, np.float32, np.float64):
            p = rng.choice(picks, gold.shape).astype(dtype)
            p[:, 2:8] = 0
            rows, cur, terms = evaluate_beta(gold, p, groups)
            original = native_report._macro_fmax_by_subset(gold, p, groups, GRID)
            for row in rows:
                if row['min_test_positive'] == row['beta'] == 1:
                    g = row['group']
                    self.assertEqual((row['macro_fbeta_max_pct'], row['threshold']), original[g])
                    if original[g][0] is not None:
                        self.assertAlmostEqual(np.nanmean(terms[g]), original[g][0], places=11)
                    else:
                        self.assertTrue(np.all(np.isnan(terms[g])))
                        self.assertTrue(np.all(np.isnan(cur[g, 1.]['macro_fbeta_pct'])))

    def test_mask_and_threshold_oracle(self):
        y = np.array([[1,0,0,1,1],[1,1,0,0,0],[1,0,1,0,0],[0,0,1,0,1],
                      [0,1,1,0,1],[0,0,0,0,1]], dtype=bool)
        p = np.array([[.25,.25,0,.8,.2],[.4,.15,0,1,.95],[.6,.5,.5,.9,.95],
                      [.35,.2,.9,1,.4],[.31,.1,.6,.7,.405],[.258,.4,.7,.4,.506]])
        keep = np.ones_like(y)
        keep[0, 3] = False
        keep[3:5, 4] = False
        p[~keep] = np.nan  # Outside-candidate scores cannot enter the grid histogram.
        g = {'all': np.ones(y.shape[1], bool), 'small':np.array([0,1,0,0,1],bool)}
        rows, curves, terms = evaluate_beta(y, p, g, (.5,1,2), (1,2,3), keep)
        # This small tensor is for verification only. The evaluator uses threshold histograms.
        predicted = ((np.asarray(p, np.float64)[...,None] > GRID) & keep[...,None])
        gt = (y & keep).sum(0)
        tp = (predicted & y[...,None]).sum(0)
        calls = predicted.sum(0)
        prec = np.divide(tp, calls, out=np.zeros_like(tp,float), where=calls>0)
        rec = np.divide(tp, gt[:,None], out=np.zeros_like(tp,float), where=gt[:,None]>0)
        direct = {}
        for r in rows:
            key = r['group'], r['min_test_positive'], r['beta']
            name, k, b = key
            cols = g[name] & (gt >= k)
            self.assertEqual(r['n_eligible_go'], int(cols.sum()))
            if not cols.any():
                self.assertIsNone(r['macro_fbeta_max_pct'])
                continue
            denom = b*b*gt[:,None] + calls
            f = np.divide((1+b*b)*tp, denom, out=np.zeros_like(tp,float), where=denom>0)
            mean = np.mean(f[cols],axis=0)*100
            t = mean.argmax()
            direct[key] = (mean, t)
            self.assertAlmostEqual(r['macro_fbeta_max_pct'],mean[t], places=11)
            self.assertEqual(r['threshold'],GRID[t])
            self.assertAlmostEqual(r['macro_fbeta_at_0_5_pct'],mean[500], places=11)
            self.assertAlmostEqual(r['precision_at_peak_pct'],100*prec[cols,t].mean(), places=11)
            self.assertAlmostEqual(r['recall_at_peak_pct'],100*rec[cols,t].mean(), places=11)
            if k == 1:
                np.testing.assert_allclose(curves[name,b]['macro_fbeta_pct'], mean, atol=1e-12)
                if b == 1:
                    np.testing.assert_allclose(terms[name][cols], f[cols,t]*100,atol=1e-12)
                    self.assertTrue(np.all(np.isnan(terms[name][~cols])))
        for r in rows:
            name,k,b = r['group'], r['min_test_positive'],r['beta']
            if (name,k,b) not in direct:
                continue
            mean, _ = direct[name,k,b]
            for field,key in [('all_f1',('all',k,1.)),('all_beta',('all',k,b)),
                              ('primary_all_f1',('all',1,1.)),('primary_group_beta',(name,1,b))]:
                ref = direct[key][1]
                self.assertEqual(r[field+'_threshold'],GRID[ref])
                self.assertAlmostEqual(r['macro_fbeta_at_'+field+'_threshold_pct'],mean[ref],places=11)

    def test_empty_eligibility_shared_vs_own_cutoff(self):
        y=np.array([[False,True,True],[False,False,True],[False,False,True]])
        p=np.zeros_like(y,dtype=float)
        m={'all':np.ones(3,bool), 'one':np.array([False,True,False])}
        rr,_,_=evaluate_beta(y,p,m)
        rows={(r['group'],r['min_test_positive'],r['beta']):r for r in rr}
        self.assertEqual(rows['one',1,1.]['macro_fbeta_max_pct'],0.)
        self.assertEqual(rows['one',1,1.]['threshold'],0.)
        self.assertIsNone(rows['one',3,1.]['threshold'])
        self.assertEqual(rows['one',3,1.]['all_f1_threshold'],0.)
        self.assertIsNone(rows['one',5,1.]['all_f1_threshold'])

    def test_invalid_inputs(self):
        y=np.ones((3,4), bool)
        p=y.astype(float)
        g={'all':np.ones(4,bool)}
        for betas,cuts in [((.5,2),(1,3)), ((1,0),(1,)), ((1,np.nan),(1,)),
                           ((1,1),(1,)), ((1,),(1,1)), ((1,),(1,.5)), ((1,),(3,))]:
            with self.assertRaises(ValueError):
                evaluate_beta(y,p,g,betas,cuts)
        for masks, keep in [({'all':np.zeros(4,bool)},None), (g, np.ones((3,3),bool))]:
            with self.assertRaises(ValueError):
                evaluate_beta(y,p,masks,pair_mask=keep)
        with self.assertRaises(ValueError):
            evaluate_beta(y,p*2,g)


if __name__ == '__main__':
    unittest.main(verbosity=2)
