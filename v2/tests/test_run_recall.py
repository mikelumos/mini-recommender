"""v2 切片3 召回脚本单元测试（小数组验证口径函数，不读真实数据）。"""
import importlib.util
import os
import unittest

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "run_recall",
    os.path.join(os.path.dirname(__file__), "..", "scripts", "run_recall.py"))
rr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rr)


class TestTopk(unittest.TestCase):
    def test_excludes_seen_and_ties_by_index(self):
        scores = np.array([[5.0, 5.0, 5.0, 1.0]], dtype=np.float32)
        seen = np.array([[False, True, False, False]])
        self.assertEqual(rr.topk_indices(scores, seen, 2).tolist(), [[0, 2]])


class TestExactTruncation(unittest.TestCase):
    def test_counts_only_up_to_cutoff(self):
        events = [(10, 0), (20, 1), (30, 0)]  # (ts, item)
        out = rr.exact_truncated_popularity(events, np.array([15, 30]), 2)
        self.assertEqual(out.tolist(), [[1.0, 0.0], [2.0, 1.0]])


class TestItemCF(unittest.TestCase):
    def test_cooccurring_item_scores_higher(self):
        R = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=np.float32)
        s = rr.itemcf_scores(R, shrink=0.0)
        self.assertGreater(s[2, 0], -1)  # 不崩
        self.assertGreater(s[0, 1], s[0, 2])


class TestALS(unittest.TestCase):
    def test_deterministic_and_shape(self):
        rng = np.random.default_rng(0)
        R = (rng.random((8, 12)) < 0.3).astype(np.float32)
        a = rr.als_scores(R, reg=10.0, dim=4, iters=3)
        b = rr.als_scores(R, reg=10.0, dim=4, iters=3)
        self.assertEqual(a.shape, (8, 12))
        np.testing.assert_array_equal(a, b)


class TestEvaluate(unittest.TestCase):
    def test_unseen_positive_stays_in_denominator(self):
        # 用户0 相关集: 物品1(已见) + 占位-5(未见电影)；top 命中物品1
        scores = np.array([[0.0, 3.0, 2.0, 1.0]], dtype=np.float32)
        seen = np.zeros((1, 4), dtype=bool)
        rel_all = {0: {1, -5}}
        rel_seen = {0: {1}}
        m, _ = rr.evaluate(scores, seen, rel_all, rel_seen, [0], [0])
        self.assertEqual(m["recall@10"], 0.5)          # 分母含未见电影
        self.assertEqual(m["recall@50_seen_conditional"], 1.0)


if __name__ == "__main__":
    unittest.main()
