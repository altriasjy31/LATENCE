"""Regression for two COSMOS masks, ties, extreme logits, and weighted threshold boundaries."""
import unittest

import numpy as np
from scipy.special import logit
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

from evaluate import GRID, WGRID, conditional, load_legacy, native_inputs, native_report


class ConditionalMetrics(unittest.TestCase):
    def test_mask_and_thresholds(self):
        y = np.array([[1,1,1,0,1],[0,1,1,1,0],[1,1,1,0,0],[1,1,1,0,0],[0,1,1,0,0]], bool)
        logits = np.array([[1000,0,-1,.3,1],[-1000,0,0,1,2],[-1,.1,.2,0,-3],
                           [0,.5,-5,-.1,-.4],[2.5,0,0,.3,1000.]])
        logits[1,2] = logit(.13)
        prob = np.array([[.9,.2,0,1,.1],[.3,.5,0,0,0],[.5,.9,0,1,0],[.1,.2,0,.5,.5],[1,0,0,.99,1]],
                        dtype=np.float32)
        direct = np.array([[0,1,1,0,1],[0,1,1,1,0],[1,1,0,0,0],[1,1,0,0,0],[1,1,0,0,1]], bool)
        counts = np.array([4,3,7,9,10])
        terms = [f'GO:{i:07d}' for i in range(len(counts))]
        models = {'COSMOS': logits, 'NBS_final': prob}
        native = load_legacy()
        old, perg = native.conditional_reports('mf', np.arange(len(counts)), terms, counts, y,
                                      models, np.zeros_like(y), np.zeros_like(y), direct,
                                      (native_inputs.metrics, native_report))
        weights = np.array([1.,0.,4.,.25,2.])
        ia = dict(zip(terms,weights))
        del ia[terms[1]]  # Real missing entry in a group with some supported terms.
        stats, curves, observations = conditional('mf', np.arange(len(counts)), terms, counts, y, models,
                                                   direct, old, perg, ia, 'synthetic')
        self.assertEqual(len(stats), 12)
        self.assertEqual(len(observations), 4*len(counts))
        for record in stats:
            g, method, protocol = (record[k] for k in ('group','method','protocol'))
            keep = np.ones_like(y) if protocol.endswith('all_candidates') else ~direct
            cols = np.ones(len(counts),bool) if g=='all' else (
                    (counts>=1)&(counts<=5) if g=='1-5' else (counts>=6)&(counts<=9))
            raw = logits if method=='COSMOS' else prob.astype(float)
            mt = logit(GRID) if method=='COSMOS' else GRID
            wt = logit(WGRID) if method=='COSMOS' else WGRID
            ap, roc, pr, f = [], [], [], []
            for j in np.flatnonzero(cols):
                a, s = y[keep[:,j],j], raw[keep[:,j],j]
                if not a.any():
                    continue
                ap.append(average_precision_score(a,s))
                p,r,_ = precision_recall_curve(a,s)
                pr.append(auc(r,p))
                if not a.all():
                    roc.append(roc_auc_score(a,s))
                called = s[:,None] > mt[None,:]
                f.append(2*(called & a[:,None]).sum(0)/(called.sum(0)+a.sum()))
            for field, values in [('macro_ap_pct',ap),('macro_auroc_pct',roc),('macro_aupr_pct',pr)]:
                if values:
                    self.assertAlmostEqual(record[field],np.mean(values)*100,places=11)
                else:
                    self.assertIsNone(record[field])
            if f:
                self.assertAlmostEqual(record['macro_fmax_pct'],100*np.mean(f,axis=0).max(),places=11)
            else:
                self.assertIsNone(record['macro_fmax_pct'])
            valid = keep & cols[None,:]
            gt = valid & y
            eligible = gt.any(axis=1)
            truth = gt @ weights
            wP, wR, wF, called_any = [], [], [], []
            for t in wt:
                called = (raw>=t)&valid
                called_mass = called @ weights
                tp = (called & gt) @ weights
                covered = eligible & (called_mass>0)
                called_any.append(bool(covered.any()))
                precision = np.mean(tp[covered]/called_mass[covered]) if covered.any() else 0
                recalls = np.divide(tp,truth,out=np.zeros(len(y)),where=truth>0)
                recall = recalls[eligible].mean() if eligible.any() else 0.
                wP.append(precision)
                wR.append(recall)
                wF.append(2*recall*precision/(recall+precision) if recall+precision else 0.)
            line = [c for c in curves if (c['group'],c['method'],c['protocol'])==(g,method,protocol)]
            if (truth>0).any():
                self.assertAlmostEqual(record['wfmax_pct'],100*max(wF),places=11)
                np.testing.assert_allclose([r['wprecision_pct'] for r in line],100*np.array(wP),atol=1e-10)
                np.testing.assert_allclose([r['wrecall_pct'] for r in line],100*np.array(wR),atol=1e-10)
                points=[(0.,1.)] + [(r,p) for r,p,ok in zip(wR[::-1],wP[::-1],called_any[::-1]) if ok]
                expected_area = sum(.5*(p1+p2)*(r2-r1) for (r1,p1),(r2,p2) in zip(points,points[1:]))
                self.assertAlmostEqual(record['waupr_pct'],100*expected_area,places=11)
            else:
                self.assertIsNone(record['wfmax_pct'])
                self.assertIsNone(record['waupr_pct'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
