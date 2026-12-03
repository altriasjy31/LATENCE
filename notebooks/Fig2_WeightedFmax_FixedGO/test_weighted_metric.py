"""Run directly with Python; requires only NumPy. Uses independent scalar definitions."""
import math
import unittest

import numpy as np

from weighted_metric import weighted_curve


def oracle(y, scores, w, thresholds, mask=None, inclusive=False, recall_norm="gt"):
    """Small correctness oracle. Deliberately uses explicit sets and fractions per protein."""
    result = {"precision": [], "recall": [], "f1": [], "n_predicted": []}
    allowed = np.ones_like(y, bool) if mask is None else np.broadcast_to(mask, y.shape)
    gold = [{j for j in range(len(w)) if allowed[i, j] and y[i, j]}
            for i in range(len(y))]
    result["n_eligible"] = sum(bool(g) for g in gold)
    result["n_positive_weight_gold"] = sum(any(w[j] > 0 for j in g) for g in gold)
    for t in thresholds:
        precision, recall = [], []
        for i, g in enumerate(gold):
            if not g:
                continue
            calls = {j for j in range(len(w)) if allowed[i, j] and w[j] > 0
                     and (float(scores[i, j]) >= t if inclusive else float(scores[i, j]) > t)}
            tp = math.fsum(w[j] for j in calls & g)
            gmass = math.fsum(w[j] for j in g)
            if recall_norm == "gt" or calls:
                recall.append(tp / gmass if gmass > 0 else 0)
            if calls:
                precision.append(tp / math.fsum(w[j] for j in calls))
        p = math.fsum(precision) / len(precision) if precision else 0
        r = math.fsum(recall) / len(recall) if recall else 0
        result["precision"].append(p)
        result["recall"].append(r)
        result["f1"].append(2 * p * r / (p + r) if p + r else 0)
        result["n_predicted"].append(len(precision))
    return result


class WeightedMetricTests(unittest.TestCase):
    def assert_curve(self, observed, expected):
        for key in ("precision", "recall", "f1"):
            np.testing.assert_allclose(observed[key], expected[key], rtol=2e-14, atol=1e-15)
        np.testing.assert_array_equal(observed["n_predicted"], expected["n_predicted"])
        for key in ["n_eligible", "n_positive_weight_gold"]:
            self.assertEqual(observed[key], expected[key])

    def test_denominators_and_weights(self):
        # t=.5: row 0 calls one true and one false term; row 1 misses all gold.
        # Row 2 has zero-weight gold and calls a positive-weight term: P=0, R=0.
        y = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 1]])
        s = np.array([[.9, .8, .9], [.4, .4, .9], [.9, .2, .99]])
        w = np.array([3., 1., 0.])
        result = weighted_curve(y, s, w, [.5])
        self.assert_curve(result, dict(precision=[.375], recall=[1/3], f1=[6/17],
                                       n_predicted=[2], n_eligible=3, n_positive_weight_gold=2))
        pred_norm = weighted_curve(y, s, w, [.5], recall_norm="pred")
        self.assert_curve(pred_norm, dict(precision=[.375], recall=[.5], f1=[3/7],
                                          n_predicted=[2], n_eligible=3, n_positive_weight_gold=2))

    def test_ones_and_nonuniform_ia_against_independent_set_oracle(self):
        rng = np.random.default_rng(42)
        y = rng.integers(0, 2, (13, 36), dtype=np.int8)
        y[1] = 0
        scores = rng.integers(0, 6, y.shape).astype(np.float32) / 5
        thresholds = np.arange(11, dtype=np.float64) / 10
        weights = rng.uniform(.03, 1.9, y.shape[1])
        weights[::5] = 0
        for w in [np.ones(y.shape[1]), weights]:
            for mask in [None, (weights < 1.4), rng.uniform(size=y.shape) < .7]:
                for inclusive in (False, True):
                    with self.subTest(unweighted=bool(np.all(w == 1)), inclusive=inclusive):
                        observed = weighted_curve(y, scores, w, thresholds, mask, inclusive=inclusive)
                        self.assert_curve(observed, oracle(y, scores, w, thresholds, mask, inclusive))

    def test_all_ones_reproduces_archived_v096(self):
        from archived.full_task_metrics_v085 import _protein_curve, _thresholds

        rng = np.random.default_rng(42)
        y = rng.integers(0, 2, (16, 83)).astype(bool)
        y[5] = False
        t = _thresholds(.001)
        for dtype in (np.float16, np.float32, np.float64):
            s = (rng.integers(0, 19, y.shape) / 18).astype(dtype)
            f1, precision, recall, eligible = _protein_curve(y, s, t)
            curve = weighted_curve(y, s, np.ones(y.shape[1]), t)
            for key, values in [("f1", f1), ("precision", precision), ("recall", recall)]:
                np.testing.assert_array_equal(curve[key], values)
            self.assertEqual(curve["n_eligible"], eligible)

    def test_float32_boundary_and_ties(self):
        # The float32 approximation to 0.1 is strictly above float64 0.1.
        y = np.array([[1, 0], [1, 1]], bool)
        s = np.array([[.1, .1], [.1, 0]], dtype=np.float32)
        ts = np.array([0, .1, float(s[0, 0]), 1.], dtype=np.float64)
        for inclusive in [True, False]:
            expected = oracle(y, s, [1., 1.], ts, inclusive=inclusive)
            self.assert_curve(weighted_curve(y, s, [1, 1], ts, inclusive=inclusive), expected)

    def test_first_grid_max_and_tiny_active_mass(self):
        y = np.array([[0, 1]], bool)
        s = np.array([[0., 1.]])
        t = [0., .5, 1.]
        result = weighted_curve(y, s, [1., 1e-18], t)
        self.assert_curve(result, dict(precision=[1, 1, 0], recall=[1, 1, 0],
                                       f1=[1, 1, 0], n_predicted=[1, 1, 0], n_eligible=1, n_positive_weight_gold=1))
        self.assertEqual(int(np.argmax(result["f1"])), 0)

    def test_true_zero_and_unevaluable(self):
        y = np.array([[1, 0]])
        s = np.array([[0., .8]])
        observed = weighted_curve(y, s, [1, 1], [.5])
        self.assert_curve(observed, dict(precision=[0], recall=[0], f1=[0],
                                         n_predicted=[1], n_eligible=1, n_positive_weight_gold=1))
        for w, mask, n_eligible in [([0, 0], None, 1), ([1, 1], np.array([False, True]), 0)]:
            self.assert_curve(weighted_curve(y, s, w, [.5], mask),
                              dict(precision=[0], recall=[0], f1=[0], n_predicted=[0],
                                   n_eligible=n_eligible, n_positive_weight_gold=0))

    def test_invalid_inputs(self):
        examples = [
            ([[1]], [[.7]], [0], [1, 0]), ([[0]], [[.2]], [1], [0, 0]),
            ([[2]], [[.5]], [0], [.5]), ([[0]], [[np.nan]], [0], [.5]),
            ([[1]], [[1.1]], [1], [.5]), ([[1]], [[0]], [-1], [.5]),
            ([[1]], [[.2]], [np.inf], [.5]), ([[1], [0]], [[.2]], [1], [.5]),
            ([[1]], [[.2]], [1], [.5], [1]), ([[1]], [[.2]], [1], [.5], [True, False]),
        ]
        for args in examples:
            with self.subTest(args=args), self.assertRaises(ValueError):
                weighted_curve(*args)


if __name__ == "__main__":
    unittest.main(verbosity=2)
