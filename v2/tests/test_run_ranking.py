import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from run_ranking import (  # noqa: E402
    auc_score, ceiling_ndcg, inner_split, ndcg_at_k, rrf_score,
    train_logreg_irls,
)


class TestRanking(unittest.TestCase):
    def test_ndcg_perfect_and_ceiling(self):
        self.assertAlmostEqual(ndcg_at_k([1, 2, 3], {1, 2}), 1.0)
        # 相关集 5 个、池内只命中 2 个：上限 < 1 且等于前2位全中
        self.assertAlmostEqual(ceiling_ndcg(5, 2), ndcg_at_k([1, 2], {1, 2, 3, 4, 5}))
        self.assertLess(ceiling_ndcg(5, 2), 1.0)
        self.assertAlmostEqual(ceiling_ndcg(3, 10), 1.0)

    def test_rrf_missing_rank_contributes_zero(self):
        self.assertAlmostEqual(rrf_score([1, None, 1]), 2 / 61)
        self.assertEqual(rrf_score([None, None]), 0.0)

    def test_inner_split_chronological_80_20(self):
        rows = {1: [{"userId": 1, "movieId": i, "rating": 4.0,
                     "timestamp": 100 - i} for i in range(10)]}
        history, labels = inner_split(rows)
        self.assertEqual(len(history), 8)
        self.assertEqual(len(labels), 2)
        self.assertLess(max(r["timestamp"] for r in history),
                        min(r["timestamp"] for r in labels))

    def test_irls_separates_and_auc(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(400, 2))
        y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(float)
        w = train_logreg_irls(X, y)
        self.assertGreater(w[1], 0)
        self.assertGreater(auc_score(y, w[0] + X @ w[1:]), 0.95)
        self.assertAlmostEqual(auc_score(np.array([0., 1.]), np.array([0., 1.])), 1.0)


if __name__ == "__main__":
    unittest.main()
