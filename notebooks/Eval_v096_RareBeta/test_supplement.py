"""Parity of secondary metrics and archived training-only IA verification."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / '_frozen_v096'))

import supplement
from six_macro import evaluate_macro
from six_weighted import evaluate_weighted
from strata import make_strata


class SupplementTest(unittest.TestCase):
    def setUp(self):
        self.ref = SimpleNamespace(labels=np.array([[0, 0, 0, 1, 0], [1, 0, 1, 0, 1],
                                                    [0, 0, 0, 1, 1], [1, 0, 1, 0, 1]], bool),
                                   go_ids=[f'GO:{i:07d}' for i in range(1, 6)],
                                   train_counts=np.array([0, 1, 3, 6, 12]))
        self.s = np.array([[.2, 0, 0, 1, .6], [.2, 0, .8, .7, .8], [.3, 0, .2, .5, .2], [1, 0, 0, .3, .9]])
        self.masks, _ = make_strata(self.ref.train_counts)
        self.w = np.array([0, 0, 2, 3, .5])
        self.known = np.array([False, True, True, True, True])
        self.old_macro, self.terms = evaluate_macro(self.ref.labels, self.s, self.ref.train_counts)

    def test_group_parity_and_cached_rankings(self):
        rows = supplement.supplement_rows('bp', 'model', self.ref, self.s, self.masks, self.w, self.known)
        self.assertEqual(len(rows), len(self.masks))
        old_rows, _ = evaluate_weighted(self.ref.labels, self.s, self.ref.train_counts, self.w, self.known)
        by_group = {r['group']:r for r in rows}
        for new, old in [('all', 'all'), ('few_1_5', '1-5'), ('few_6_9', '6-9')]:
            for key in ('wfmax_pct', 'wfmax_threshold', 'waupr_pct', 'n_gt_proteins'):
                self.assertEqual(by_group[new][key], old_rows[old][key])
            for key in ('macro_auroc_pct', 'macro_aupr_pct'):
                self.assertEqual(by_group[new][key], self.old_macro[old][key])
        for group in ('rare', 'medium', 'common'):
            mask = self.masks[group]
            subset = (self.ref.labels[:,mask], self.s[:,mask], self.ref.train_counts[mask])
            expected, _ = evaluate_weighted(*subset, self.w[mask], self.known[mask])
            for key in ('wfmax_pct', 'wfmax_threshold', 'waupr_pct'):
                self.assertEqual(by_group[group][key], expected['all'][key])
        ranks = tuple(self.terms[k] for k in ('ap_pct', 'auroc_pct', 'aupr_pct'))
        with patch.object(supplement, '_rank_areas', side_effect=AssertionError('repeated ranking')):
            cached = supplement.supplement_rows('bp', 'model', self.ref, self.s, self.masks,
                                                self.w, self.known, rank_terms=ranks)
        self.assertEqual(cached, rows)

    def test_missing_ia_empty_gold_and_no_calls(self):
        masks = {'all': self.masks['all'], 'empty': np.zeros_like(self.w, dtype=bool)}
        rows = supplement.supplement_rows('bp', 'model', self.ref, self.s, masks)
        self.assertIsNotNone(rows[0]['macro_auroc_pct'])
        self.assertIsNone(rows[0]['wfmax_pct'])
        self.assertIsNone(rows[1]['macro_aupr_pct'])
        self.assertEqual(rows[1]['weighted_status'], 'ia_unavailable')
        rows = supplement.supplement_rows('bp', 'model', self.ref, self.s * 0, masks, self.w, self.known)
        self.assertEqual(rows[0]['waupr_pct'], 0)
        self.assertEqual(rows[1]['weighted_status'], 'no_positive_IA_gold')
        self.assertIsNone(rows[1]['wfmax_pct'])
        changed = supplement.supplement_rows('bp', 'model', self.ref, self.s, masks, self.w, self.known,
                                             weighted_scores=self.s * 0)
        self.assertEqual(changed[0]['macro_auroc_pct'], self.old_macro['all']['macro_auroc_pct'])
        self.assertEqual(changed[0]['wfmax_pct'], 0)

    def test_use_archived_train_fit_only_after_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'bp' / 'train_ia'
            folder.mkdir(parents=True)
            ia = folder / 'ia.tsv'
            ia.write_text(''.join(f'{go}\t1.5\n' for go in self.ref.go_ids))
            audit = folder / 'ia_audit.tsv'
            audit.write_text('go_idx\tgo_id\traw_core_count\n' + ''.join(
                f'{i}\t{go}\t{count}\n' for i, (go, count) in enumerate(zip(self.ref.go_ids, self.ref.train_counts))))
            sha = supplement.eval_common.digest
            fit = dict(schema='v096_frozen_core_conditional_ia_v2', task='bp', pseudocount=1,
                       unit='bits', relations=['is_a','part_of'], test_labels_used=False, weak_labels_used=False,
                       source_files={'unified_manifest': {'sha256':supplement.fit_train_ia.FROZEN['bp'][1]}},
                       ordered_raw_go_sha256=supplement.fit_train_ia.ordered_sha(self.ref.go_ids),
                       ia_sha256=sha(ia), audit_sha256=sha(audit), n_extra_input_rows=0)
            manifest = folder / 'manifest.json'
            manifest.write_text(json.dumps(fit))
            run = dict(schema='v096_six_metrics_train_IA_v1',
                       inputs={'bp':dict(ia_sha256=sha(ia), ia_fit_manifest_sha256=sha(manifest))})
            (root / 'run.json').write_text(json.dumps(run))
            with patch.object(supplement.fit_train_ia, 'fit_for_task', side_effect=AssertionError('refit')):
                w, known, meta = supplement.fit_weights('bp', self.ref, root/'new', root, root, previous_run=root)
            np.testing.assert_array_equal(w, np.full(5, 1.5))
            self.assertTrue(known.all())
            self.assertEqual(meta['source'], 'reused_v096_six_metric_run')
            self.ref.train_counts[0] += 1
            with self.assertRaisesRegex(ValueError, 'support mismatch'):
                supplement.fit_weights('bp', self.ref, root/'new', root, root, previous_run=root)
            ia.write_text(ia.read_text()+'#changed\n')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                supplement.fit_weights('bp', self.ref, root/'new', root, root, previous_run=root)


if __name__ == '__main__':
    unittest.main()
