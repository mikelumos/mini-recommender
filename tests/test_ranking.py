"""排序层测试：指标算对、特征不泄漏、冷用户不给假信号、训练可复现。"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_recommender.config import DataConfig
from mini_recommender.ranking import (
    FEATURE_NAMES,
    auc,
    build_feature_stats,
    feature_matrix,
    logloss,
    predict_proba,
    rank_pool,
    ranking_metrics,
    train_logreg,
)

CFG = DataConfig(n_users=3, n_items=4, n_categories=2)
ITEMS = pd.DataFrame({"item_id": [0, 1, 2, 3], "category_id": [0, 0, 1, 1]})


def _history():
    # user0 点过类目0 两次；user1 只曝光没点；user2 完全没出现（冷用户）
    return pd.DataFrame({
        "user_id": [0, 0, 0, 1, 1],
        "item_id": [0, 1, 2, 0, 3],
        "category_id": [0, 0, 1, 0, 1],
        "clicked": [1, 1, 0, 0, 0],
    })


class TestMetrics(unittest.TestCase):
    def test_auc_perfect_and_ties(self):
        self.assertEqual(auc(np.array([0, 0, 1, 1]),
                             np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertEqual(auc(np.array([0, 1]), np.array([0.5, 0.5])), 0.5)
        self.assertEqual(auc(np.array([0, 1]), np.array([0.9, 0.1])), 0.0)

    def test_logloss_known_value(self):
        # p=0.5 时 logloss = ln2，与标签无关
        self.assertAlmostEqual(
            logloss(np.array([0.0, 1.0]), np.array([0.5, 0.5])),
            np.log(2), places=10)

    def test_ndcg_rewards_earlier_hit(self):
        rel = {0: {5}}
        early = ranking_metrics({0: [5, 1, 2]}, rel, ks=(3,))
        late = ranking_metrics({0: [1, 2, 5]}, rel, ks=(3,))
        self.assertEqual(early["ndcg@3"], 1.0)
        self.assertAlmostEqual(late["ndcg@3"], 0.5, places=10)  # 1/log2(4)
        self.assertEqual(early["recall@3"], late["recall@3"])


class TestFeatures(unittest.TestCase):
    def test_cold_user_gets_uniform_affinity(self):
        stats = build_feature_stats(_history(), ITEMS, CFG)
        # user2 无历史：类目亲和 = 均匀先验 1/2，不编造偏好
        self.assertTrue(np.allclose(stats.cat_affinity[2], [0.5, 0.5]))
        self.assertEqual(stats.user_activity_log[2], 0.0)

    def test_affinity_reflects_history_only(self):
        stats = build_feature_stats(_history(), ITEMS, CFG)
        # user0 点了 2 次类目0、0 次类目1：(2+1)/(2+2)=0.75
        self.assertAlmostEqual(stats.cat_affinity[0, 0], 0.75)
        self.assertAlmostEqual(stats.cat_affinity[0, 1], 0.25)

    def test_feature_matrix_shape_and_rr_range(self):
        stats = build_feature_stats(_history(), ITEMS, CFG)
        pairs = pd.DataFrame({"user_id": [0, 2], "item_id": [3, 0]})
        X = feature_matrix(pairs, stats)
        self.assertEqual(X.shape, (2, len(FEATURE_NAMES)))
        self.assertTrue(np.isfinite(X).all())
        # 倒数名次在 (0, 1] 内
        self.assertTrue(((X[:, 5:] > 0) & (X[:, 5:] <= 1)).all())


class TestLogReg(unittest.TestCase):
    def test_learns_separable_signal_and_is_deterministic(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(400, 2))
        y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(float)
        m1 = train_logreg(X, y)
        m2 = train_logreg(X, y)
        self.assertTrue(np.allclose(m1.weights, m2.weights))
        self.assertGreater(auc(y, predict_proba(m1, X)), 0.95)
        self.assertGreater(m1.weights[0], m1.weights[1])  # 权重方向对

    def test_rank_pool_tie_breaks_by_item_id(self):
        pool = pd.DataFrame({"user_id": [0, 0, 0], "item_id": [7, 3, 5]})
        ranked = rank_pool(pool, np.array([0.5, 0.5, 0.9]))
        self.assertEqual(ranked[0], [5, 3, 7])


if __name__ == "__main__":
    unittest.main()
