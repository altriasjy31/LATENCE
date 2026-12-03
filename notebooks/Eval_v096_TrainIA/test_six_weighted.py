"""Regression cases for protein-centric evaluation with training-fitted IA."""
import unittest

import numpy as np

from core.weighted import eval_common
from six_weighted import evaluate_weighted


class WeightedTests(unittest.TestCase):
    def evaluate(self, y, p, w, counts=None, known=None, **kw):
        y = np.array(y, dtype=bool)
        return evaluate_weighted(
            y, np.asarray(p), np.array(counts if counts is not None else [1]*y.shape[1]),
            np.asarray(w), np.array(known if known is not None else [True]*y.shape[1]), **kw)

    def test_perfect_single_jump_no_call_anchor(self):
        for score in (.50, 1.):
            with self.subTest(score=score):
                rows, curves = self.evaluate([[1, 0]], [[score, 0]], [1, 1])
                self.assertEqual(rows['all']['waupr_pct'], 100.)
                self.assertEqual(rows['all']['wfmax_pct'], 100.)
                self.assertEqual(rows['all']['wfmax_threshold'], .01)
                if score < 1:
                    self.assertEqual(curves['all'][-1]['wprecision_pct'], 0.)
                    self.assertFalse(curves['all'][-1]['used_for_waupr'])
                else:
                    self.assertTrue(curves['all'][-1]['used_for_waupr'])

    def test_called_false_positive_at_zero_recall_is_not_an_empty_call(self):
        rows, curves = self.evaluate([[1,0]], [[.20,.80]], [1,1])
        false_positive = next(r for r in curves['all'] if r['threshold'] == .8)
        self.assertTrue(false_positive['used_for_waupr'])
        self.assertEqual((false_positive['wprecision_pct'], false_positive['wrecall_pct']), (0.,0.))
        # R spans 0 -> 1 as P moves from 0 to 1/2.
        self.assertAlmostEqual(rows['all']['waupr_pct'], 25.)

    def test_partial_recall_and_uncalled_proteins(self):
        rows, curves = self.evaluate([[1],[1]], [[.5],[.001]], [1])
        self.assertEqual(rows['all']['waupr_pct'], 50.)
        self.assertEqual(rows['all']['waupr_max_observed_wrecall_pct'], 50.)
        self.assertEqual(rows['all']['n_gt_proteins'], 2)
        self.assertEqual(curves['all'][0]['n_predicted_proteins'], 1)
        self.assertEqual(curves['all'][0]['wprecision_pct'], 100.)
        self.assertEqual(curves['all'][0]['wrecall_pct'], 50.)

    def test_repeated_recall_retains_threshold_order(self):
        # t=.9 P=1 R=.5; t=.6 P=.5 R=.5; t=.3 P=2/3 R=1.
        rows, curves = self.evaluate([[1,1,0]], [[.9,.3,.6]], [1.,1.,1.])
        expected = 100. * (.5 + .5 * (.5 + 2./3) / 2)
        self.assertAlmostEqual(rows['all']['waupr_pct'], expected)
        # Reconstruct the integral using only the published audit and anchor.
        rr = rows['all']
        prev_p, prev_r = rr['waupr_anchor_wprecision_pct'], rr['waupr_anchor_wrecall_pct']
        total = 0.
        for point in reversed(curves['all']):
            if point['used_for_waupr']:
                p, r = point['wprecision_pct'], point['wrecall_pct']
                total += (r-prev_r) * (p+prev_p) / 200.
                prev_p, prev_r = p, r
        self.assertAlmostEqual(total, expected)

    def test_degenerate_groups_and_zero_weights(self):
        y = [[1,0,0],[0,1,0],[0,0,0]]
        p = [[0.,0.,0.],[0.,0.,0.],[1.,1.,1.]]
        rows, curves = self.evaluate(y,p,[1.,0.,0.],counts=[10,1,6], known=[True,True,False])
        self.assertEqual(rows['all']['wfmax_pct'], 0.)
        self.assertEqual(rows['all']['wfmax_threshold'], .01)
        self.assertEqual(rows['all']['waupr_pct'], 0.)
        self.assertEqual(rows['all']['n_gt_proteins'], 2)
        self.assertEqual(rows['all']['n_positive_ia_gold_proteins'], 1)
        self.assertFalse(any(c['used_for_waupr'] for c in curves['all']))
        self.assertEqual(rows['1-5']['n_gt_proteins'], 1)
        self.assertEqual(rows['1-5']['n_go_ia_zero'], 1)
        self.assertEqual(rows['6-9']['n_gt_proteins'], 0)
        self.assertEqual(rows['6-9']['n_go_ia_missing'], 1)
        for group in ('1-5','6-9'):
            self.assertIsNone(rows[group]['wfmax_pct'])
            self.assertIsNone(rows[group]['waupr_pct'])
            self.assertIsNone(curves[group][0]['wprecision_pct'])
        rows, _ = self.evaluate([[1]], [[1.]], [0.])
        self.assertIsNone(rows['all']['waupr_pct'])
        rows, curves = self.evaluate([[1,0],[0,1]], [[0.,1.],[0.,1.]], [0.,1.])
        self.assertEqual(curves['all'][0]['wprecision_pct'], 50.)
        self.assertEqual(curves['all'][0]['wrecall_pct'], 50.)

    def test_pair_mask_and_boundary_dtype(self):
        # Near .1, float16(.1) falls below the float64 .1 threshold. Test a
        # true boundary with .5 and compare every weighted F point independently.
        gold = np.array([[1,1,0],[1,0,1]], bool)
        p = np.array([[.1,.5,1.],[.5,.9,.9]], dtype=np.float16)
        keep = np.array([[True,False,True],[True,True,False]])
        weights = np.array([3.,2.,.5])
        rows, curves = self.evaluate(gold,p,weights,pair_mask=keep)
        ratios = []
        for j, t in enumerate(np.arange(1,101)/100):
            y = gold & keep
            pos = (p.astype(np.float64) >= t) & keep
            true_mass, called_mass, overlap = y @ weights, pos @ weights, (y&pos) @ weights
            selected = called_mass > 0
            pp = np.mean(overlap[selected]/called_mass[selected]) if selected.any() else 0.
            rr = np.mean(overlap / true_mass)
            f = 2*pp*rr/(pp+rr) if pp+rr else 0.
            ratios.append(f)
            self.assertAlmostEqual(curves['all'][j]['wprecision_pct'], 100*pp)
            self.assertAlmostEqual(curves['all'][j]['wrecall_pct'], 100*rr)
        self.assertAlmostEqual(rows['all']['wfmax_pct'], 100*max(ratios))

    def test_bit_exact_previous_wfmax_on_every_supported_grid(self):
        rng=np.random.default_rng(59)
        scores = rng.choice([.001,.01,.1,.25,.5,.75,.9,1,0],(9,8)).astype(np.float32)
        labels = rng.random(scores.shape) < .35
        counts=np.array([0,1,5,6,9,10,75,1000])
        weights=np.array([0.,.75,2.,4.,.1,2.,0.,1.])
        known=np.array([False,True,True,True,True,True,True,True])
        for grid in ('si100','cafa99','v096'):
            rows,curves=evaluate_weighted(labels,scores,counts,weights,known,grid)
            old, points = eval_common.evaluate('bp','M',labels,scores,[str(i) for i in range(8)],
                                               counts,weights,known,grid)
            for record in old:
                new = rows[record['group']]
                for col in ('wfmax_pct','n_gt_proteins','n_positive_ia_gold_proteins','n_go_ia_missing',
                            'n_go_ia_zero','n_go_ia_positive'):
                    self.assertEqual(new[col],record[col])
                self.assertEqual(new['wfmax_threshold'],record['threshold'])
            for group in rows:
                for prior, new in zip((p for p in points if p['group']==group), curves[group]):
                    for col in ('threshold','wprecision_pct','wrecall_pct','wf_pct','n_predicted_proteins'):
                        self.assertEqual(prior[col],new[col])


if __name__ == '__main__':
    unittest.main()
