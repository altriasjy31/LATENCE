"""Cut-point ties, fractional boundaries, zero support and exact figure groups."""
import unittest
import numpy as np
from strata import make_strata


class StrataTest(unittest.TestCase):
    def test_fractional_cutpoint_and_figure_overlap(self):
        counts = np.array([0,1,1,2,3,4,6,9,10])
        bins, meta = make_strata(counts)
        self.assertEqual((meta['q1'],meta['q3']), (1.75,6.75))
        np.testing.assert_array_equal(np.flatnonzero(bins['rare']), [1,2])
        np.testing.assert_array_equal(np.flatnonzero(bins['medium']), [3,4,5,6])
        np.testing.assert_array_equal(np.flatnonzero(bins['common']), [7,8])
        np.testing.assert_array_equal(np.flatnonzero(bins['few_1_5']), [1,2,3,4,5])
        np.testing.assert_array_equal(np.flatnonzero(bins['few_6_9']), [6,7])
        self.assertTrue(bins['all'].all())
        self.assertEqual(meta['few_to_tier_overlap']['few_1_5'], {'rare':2,'medium':3,'common':0})

    def test_ties_and_no_train_positives(self):
        bins, meta = make_strata(np.array([0,1,2,2,2,3,3,3,9,15]))
        self.assertEqual((meta['q1'],meta['q3']), (2,3))
        self.assertEqual(bins['rare'].sum(),4)
        self.assertEqual(bins['medium'].sum(),3)
        same, meta = make_strata(np.array([0,3,3,3]))
        self.assertEqual(meta['q1'], meta['q3'])
        self.assertEqual(meta['n_training_zero_go'],1)
        self.assertFalse(same['medium'].any() or same['common'].any())
        bins, meta = make_strata(np.zeros(4,dtype=int))
        self.assertIsNone(meta['q1'])
        self.assertFalse(any(mask.any() for key,mask in bins.items() if key != 'all'))
        with self.assertRaises(ValueError):
            make_strata(np.array([3,-1]))


if __name__ == '__main__':
    unittest.main()
