"""Independent, direct classification oracle for the rare-only threshold sweep."""
import unittest

import numpy as np

from exact_rare import exact_rare_peaks, rare_operating_report


def oracle(y, scores, b, t):
    keep = y.any(axis=0)
    y = y[:, keep]
    calls = scores[:, keep].astype(np.float64) > t
    tp = np.count_nonzero(calls & y, axis=0)
    predicted = calls.sum(axis=0)
    pos = y.sum(axis=0)
    p = np.divide(tp, predicted, out=np.zeros(len(tp)), where=predicted > 0)
    r = tp/pos
    f = (1+b*b)*tp/(b*b*pos+predicted)
    return 100*np.array([f.mean(), p.mean(), r.mean()])


class ExactTest(unittest.TestCase):
    def assert_direct(self, y, scores):
        betas = (.1,.25,.5,1,2)
        fixed = (0., .00001, .001, .5, 1.)
        peaks, operating = exact_rare_peaks(y, scores, betas, fixed)
        exact = np.unique(np.r_[0., scores[:, y.any(axis=0)].astype(float).ravel(), 1.])
        grid = np.arange(1001)/1000
        for row in peaks:
            beta = row['beta']
            self.assertEqual(row['n_eligible_go'], y.any(axis=0).sum())
            for key, ts in [('exact',exact),('grid',grid)]:
                fr = np.array([oracle(y,scores,beta,t) for t in ts])
                best = np.flatnonzero(fr[:,0] >= fr[:,0].max()-1e-12)[0]
                self.assertEqual(row[key+'_threshold'],ts[best])
                vals = [row[key+'_'+k] for k in ('macro_fbeta_pct','macro_precision_pct','macro_recall_pct')]
                np.testing.assert_allclose(vals, fr[best],rtol=0,atol=1e-11)
        for row in operating:
            vals = [row[k] for k in ('macro_fbeta_pct','macro_precision_pct','macro_recall_pct')]
            np.testing.assert_allclose(vals,oracle(y,scores,row['beta'],row['threshold']),rtol=0,atol=1e-11)

    def test_strict_subgrid_and_unequal_support(self):
        y = np.array([[1,0,1,0], [0,1,0,0], [0,1,0,0], [0,1,0,0], [0,0,0,0]], bool)
        s = np.array([[.0002, .0001, 0,1],[.0001, .0002, 0,1],[.0001,.0002,0,1],
                      [.0001,.0002,0,1],[.0001,.0001,0,1]],dtype='f4')
        self.assert_direct(y,s)
        rows,_ = exact_rare_peaks(y,s)
        for row in rows:
            self.assertEqual(row['exact_threshold'],float(s[0,1]))
            self.assertGreater(row['exact_macro_fbeta_pct'],row['grid_macro_fbeta_pct'])

    def test_tied_scores_and_random_oracle(self):
        rng=np.random.default_rng(1284)
        y=rng.random((23,13))<.2
        y[:,1]=False
        scores=rng.choice(np.array([0, .00025, .00075, .123, .5, .82, 1],dtype='f4'),size=y.shape)
        self.assert_direct(y,scores)

    def test_recall_at_precision_floors(self):
        y = np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]], bool)
        s = np.array([[.0002, .0001, .0], [.0001, .0002, .0], [.0001, .0002, .0],
                      [.0001, .0001, .0]], dtype=np.float64)
        requested = (1., 25., 50., 100.)
        peaks, operating, rows = rare_operating_report(y,s,precision_floors=requested)
        self.assertEqual((peaks, operating), exact_rare_peaks(y,s))
        for prefix, ts in [('exact',np.unique(np.r_[0.,s.ravel(),1.])),
                           ('grid',np.arange(1001)/1000)]:
            observed = np.asarray([oracle(y,s,1,t) for t in ts])
            for row, floor in zip(rows, requested):
                ok = np.flatnonzero(observed[:,1] >= floor-1e-12)
                if not len(ok):
                    self.assertIsNone(row[prefix+'_threshold'])
                    self.assertIsNone(row[prefix+'_macro_recall_pct'])
                    continue
                maxi = np.max(observed[ok,2])
                best = ok[np.flatnonzero(observed[ok,2]==maxi)[0]]
                self.assertEqual(row[prefix+'_threshold'],ts[best])
                self.assertAlmostEqual(row[prefix+'_macro_recall_pct'],maxi)
                self.assertAlmostEqual(row[prefix+'_macro_precision_pct'],observed[best,1])
        self.assertIsNone(rows[2]['grid_threshold'])
        self.assertEqual(rows[2]['exact_threshold'],.0001)
        self.assertEqual(rows[1]['exact_threshold'],0.)
        _, _, empty = rare_operating_report(np.zeros_like(y),s)
        self.assertTrue(all(row['exact_threshold'] is None for row in empty))
        for bad in ([0], [10,10], [float('nan')], [True], [101]):
            with self.assertRaises(ValueError):
                rare_operating_report(y,s,precision_floors=bad)

    def test_empty_groups_and_zero_calls(self):
        y=np.zeros((4,3),bool)
        rows,points=exact_rare_peaks(y,y,betas=(1,))
        self.assertIsNone(rows[0]['grid_threshold'])
        self.assertIsNone(points[0]['macro_fbeta_pct'])
        rows,_=exact_rare_peaks(~y,y,betas=(1,))
        self.assertEqual(rows[0]['exact_macro_fbeta_pct'],0)
        self.assertEqual(rows[0]['exact_threshold'],0)
        for bad in ([0], [1,1], [float('nan')], [False]):
            with self.assertRaises(ValueError):
                exact_rare_peaks(y,y,bad)


if __name__ == '__main__':
    unittest.main()
