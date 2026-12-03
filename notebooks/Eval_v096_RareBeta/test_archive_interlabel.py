"""Cross-check numerical archive deductions against direct threshold decisions."""
import unittest

import numpy as np

from archive_interlabel import peak_evidence, update_rare_row


class ArchiveInterLabelTest(unittest.TestCase):
    def setUp(self):
        self.y=np.array([[1,0,1],[0,1,1],[1,1,0],[0,0,1]],dtype=bool)
        self.s=np.array([[.9,0,0],[.128,0,0],[.7,0,0],[.23,0,0]])
        self.masks={'rare':np.array([1,1,0],bool),'few_1_5':np.ones(3,bool)}
        self.rows=[dict(go_id=f'GO:{i+1:07d}',test_positive_count=str(int(self.y[:,i].sum())),
                        interlabel_go_supported=str(int(i==0)),interlabel_ap_pct='60') for i in range(3)]

    def sweep(self,group,beta):
        grid=np.arange(1001)/1000
        y=self.y[:,self.masks[group]]
        s=self.s[:,self.masks[group]]
        calls=s[None,:,:]>grid[:,None,None]
        tp=np.count_nonzero(calls & y[None,:,:],axis=1)
        n=calls.sum(axis=1)
        p=y.sum(axis=0)
        f=((1+beta**2)*tp/(beta**2*p+n)).mean(axis=1)*100
        precision=np.divide(tp,n,where=n>0,out=np.zeros_like(n,dtype=float)).mean(axis=1)*100
        recall=(tp/p).mean(axis=1)*100
        i=np.argmax(f)
        return f[i], grid[i], precision[i], recall[i]

    def recover(self):
        f,t,_,_=self.sweep('few_1_5',1)
        return peak_evidence('fixture',self.rows,self.masks,(None,f,t,'archived/fixture'),.482)

    def test_exact_supported_set_and_first_perfect_peak(self):
        rows=self.recover()
        self.assertEqual(len(rows),3)
        for row in rows:
            expected=self.sweep('rare', row['beta'])
            np.testing.assert_allclose([row[k] for k in ('macro_fbeta_max_pct','threshold',
                'precision_at_peak_pct','recall_at_peak_pct')],expected,atol=1e-12,rtol=0)
            self.assertIsNone(row['macro_fbeta_at_all_f1_threshold_pct'])
        # Lower the second positive score across a negative. F1 now certifies
        # only its own maximum; the beta=.5/2 results and P/R stay unknown.
        self.s[2,0]=.001
        row,=self.recover()
        self.assertEqual(row['beta'],1.)
        self.assertIsNone(row['recall_at_peak_pct'])
        np.testing.assert_allclose([row['macro_fbeta_max_pct'],row['threshold']],self.sweep('rare',1)[:2])

    def test_empty_coverage_and_unmatched_supported_axis(self):
        self.rows[0]['interlabel_go_supported']='0'
        self.s[:,0]=0
        for row in self.recover():
            self.assertEqual(row['macro_fbeta_max_pct'],0.)
            self.assertEqual(row['threshold'],0.)
            self.assertEqual(row['macro_fbeta_at_all_beta_threshold_pct'],0.)
            self.assertEqual(row['macro_fbeta_at_0_5_pct'],0.)
        self.rows[0]['interlabel_go_supported']='1'
        self.rows[2]['interlabel_go_supported']='1'
        self.assertEqual(self.recover(),[])
        self.rows[2]['interlabel_go_supported']='NA'
        with self.assertRaises(ValueError):
            self.recover()

    def test_refuse_conflict_with_saved_peak(self):
        row=dict(task='fixture',method='InterLabelGO',group='rare',min_test_positives=1,
                 n_eligible_go=2,macro_ap_pct=60.,macro_fmax_pct=1.,macro_fmax_threshold=None)
        with self.assertRaises(ValueError):
            update_rare_row(row,self.recover())


if __name__=='__main__':
    unittest.main()
