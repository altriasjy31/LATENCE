import unittest
import numpy as np
from recover_fixed import measures, recover_point, REFERENCE_BETAS, NEW_BETAS


class Recovery(unittest.TestCase):
    def test_selects_counts_using_stored_means(self):
        ref = measures(1,1,2,(*REFERENCE_BETAS,*NEW_BETAS))*50
        out, hits, tested = recover_point([(200/3,2,10),(0.,1,10)],ref[:5])
        np.testing.assert_allclose(out,ref[5:])
        self.assertEqual((hits,tested),(1,2))

    def test_refuses_ambiguous_or_conflicting_input(self):
        a,b = (measures(tp,k,2,REFERENCE_BETAS) for tp,k in [(1,1),(2,4)])
        tied = [(200/3,2,10)]*2
        with self.assertRaisesRegex(ValueError, 'Non-unique'):
            recover_point(tied,50*(a+b))
        with self.assertRaisesRegex(ValueError, 'No assignment'):
            recover_point(tied,np.zeros(5))


if __name__=='__main__':
    unittest.main()
