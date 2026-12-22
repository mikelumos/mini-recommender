"""召回层测试（标准库 unittest，本机没有 pytest 就不假装有）。

跑法（项目根目录）：PYTHONPATH=src python3 -m unittest discover -s tests -v
"""

import unittest

import numpy as np
import pandas as pd

from mini_recommender.recall import (
    als_mf_scores,
    build_candidate_pool,
    build_click_matrix,
    coverage_at_k,
    itemcf_scores,
    pool_recall,
    popularity_scores,
    recall_at_k,
    relevant_from_val,
    topk_items,
)


def toy_train() -> pd.DataFrame:
    # 3 用户 4 物品：u0 点 {0,1}（0 点了两次），u1 点 {1,2}，u2 没点过
    return pd.DataFrame({
        "user_id": [0, 0, 0, 1, 1, 2],
        "item_id": [0, 0, 1, 1, 2, 3],
        "clicked": [1, 1, 1, 1, 1, 0],
    })


class TestRecall(unittest.TestCase):
    def setUp(self):
        from mini_recommender.config import DataConfig
        self.cfg = DataConfig(n_users=3, n_items=4)
        self.R = build_click_matrix(toy_train(), self.cfg)

    def test_click_matrix_dedup_and_shape(self):
        self.assertEqual(self.R.shape, (3, 4))
        self.assertEqual(self.R.sum(), 4)          # 重复点击只记一次
        self.assertEqual(self.R[2].sum(), 0)       # 曝光未点不算点击

    def test_popularity_same_for_all_users(self):
        scores = popularity_scores(self.R)
        self.assertTrue((scores[0] == scores[1]).all())
        self.assertEqual(scores[0].tolist(), [1, 2, 1, 0])

    def test_itemcf_recommends_co_clicked(self):
        # u0 点过 0、1；物品 2 与 1 共现（u1），物品 3 无人点
        # 所以 u0 的候选里 2 应排在 3 前面
        scores = itemcf_scores(self.R, shrink=10.0)
        top = topk_items(scores[0], self.R[0] > 0, 2)
        self.assertEqual(top.tolist(), [2, 3])

    def test_topk_excludes_seen_and_breaks_ties_by_item_id(self):
        scores = np.array([5.0, 5.0, 5.0, 1.0])
        seen = np.array([True, False, False, False])
        self.assertEqual(topk_items(scores, seen, 2).tolist(), [1, 2])

    def test_relevant_excludes_train_clicked(self):
        val = pd.DataFrame({
            "user_id": [0, 0, 1],
            "item_id": [1, 3, 2],     # u0 的 1、u1 的 2 都是 train 点过的
            "clicked": [1, 1, 1],
        })
        rel = relevant_from_val(val, self.R)
        self.assertEqual(rel, {0: {3}})   # u1 没有新点击，不进分母

    def test_recall_and_coverage_hand_example(self):
        # 分数让 u0 top2 = {3, 2}，相关集 {3} -> Recall@2 = 1.0
        scores = np.array([[0.0, 0.0, 1.0, 2.0],
                           [2.0, 0.0, 0.0, 1.0],
                           [0.0, 1.0, 2.0, 3.0]])
        self.assertEqual(recall_at_k(scores, self.R, {0: {3}}, 2), 1.0)
        self.assertEqual(recall_at_k(scores, self.R, {0: {3, 2}}, 1), 0.5)
        # top1 并集：u0->3, u1->0, u2->3 => 覆盖 2/4
        self.assertEqual(coverage_at_k(scores, self.R, 1), 0.5)

    def test_als_deterministic_same_seed(self):
        a = als_mf_scores(self.R)
        b = als_mf_scores(self.R)
        self.assertTrue(np.allclose(a, b))
        self.assertEqual(a.shape, (3, 4))
        self.assertTrue(np.isfinite(a).all())

    def test_candidate_pool_sources_and_cold_user(self):
        routes = {
            "popularity": popularity_scores(self.R),
            "itemcf": itemcf_scores(self.R, shrink=10.0),
            "mf": als_mf_scores(self.R),
        }
        pool = build_candidate_pool(routes, self.R, topk=2)
        # 冷用户 u2 只走热门路
        cold = pool[pool["user_id"] == 2]
        self.assertTrue((cold["sources"] == "popularity").all())
        self.assertTrue((cold["is_cold_user"] == 1).all())
        # 已点过的物品不进候选池
        for u in range(3):
            seen = set(np.where(self.R[u] > 0)[0].tolist())
            got = set(pool[pool["user_id"] == u]["item_id"].tolist())
            self.assertTrue(seen.isdisjoint(got))
        # 池召回上限：相关集在池内则为 1
        self.assertEqual(pool_recall(pool, {0: {2}}), 1.0)


if __name__ == "__main__":
    unittest.main()
