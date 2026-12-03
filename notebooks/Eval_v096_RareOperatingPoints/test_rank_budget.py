"""Fixed budgets with signed logits, ties, different candidate pools and empty groups."""
import itertools
import unittest

import numpy as np

from rank_budget import budget_rows


class RankBudgetTests(unittest.TestCase):
    def test_tie_block_matches_exhaustive_rankings(self):
        y = np.array([[1, 0], [1, 1], [0, 0], [0, 1]], bool)
        s = np.array([[2, -1], [1, -3], [1, -3], [1, -2]])
        groups = {'rare': np.array([True, True]), 'one': np.array([True, False])}
        ks = (1, 2, 3, 10)
        rows = budget_rows(y, s, groups, ks)
        for row in rows:
            precision, recall = [], []
            for j in np.flatnonzero(groups[row['group']]):
                orders = [order for order in itertools.permutations(range(4))
                          if np.all(np.diff(s[list(order), j]) <= 0)]
                b = min(row['k'], len(y))
                hits = np.mean([np.count_nonzero(y[list(order[:b]), j]) for order in orders])
                precision.append(hits/b)
                recall.append(hits/y[:, j].sum())
            self.assertAlmostEqual(row['macro_precision_at_k_pct'],100*np.mean(precision))
            self.assertAlmostEqual(row['macro_recall_at_k_pct'],100*np.mean(recall))

    def test_candidate_mask_and_constant_score(self):
        y = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 0]], bool)
        mask = np.array([[0, 1, 0], [1, 1, 0], [1, 1, 0]], bool)
        s = np.where(mask, 0., np.nan)
        groups = {'all': np.ones(3,bool), 'empty': np.array([0,0,1],bool)}
        rows = budget_rows(y, s, groups, (1, 2, 5), pair_mask=mask)
        for row in rows[:3]:
            self.assertEqual(row['n_eligible_go'], 2)
            self.assertAlmostEqual(row['macro_recall_at_k_pct'],row['random_macro_recall_at_k_pct'])
            self.assertAlmostEqual(row['macro_precision_at_k_pct'],row['random_macro_precision_at_k_pct'])
            self.assertAlmostEqual(row['macro_precision_at_k_pct'],100*(.5+2/3)/2)
        self.assertAlmostEqual(rows[1]['macro_recall_at_k_pct'],100*(1+2/3)/2)
        self.assertAlmostEqual(rows[2]['macro_recall_at_k_pct'],100)
        self.assertTrue(all(row['n_eligible_go']==0 and row['macro_recall_at_k_pct'] is None for row in rows[3:]))


if __name__ == '__main__':
    unittest.main()
