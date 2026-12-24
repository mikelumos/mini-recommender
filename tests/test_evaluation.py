"""评估层测试：口径算对、宏/微平均分得清、bootstrap 可复现、判定线不含糊。"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_recommender.evaluation import (
    bootstrap_mean_ci,
    coverage_at_k,
    decide_default_ranking,
    micro_recall,
    paired_bootstrap_diff,
    per_user_metrics,
    relevant_new_clicks,
)
from mini_recommender.ranking import ranking_metrics


class TestRelevantSet(unittest.TestCase):
    def test_excludes_train_clicked_and_empty_users(self):
        # R: user0 train 点过 item1；评估期 user0 点 1(旧)+2(新)，
        # user1 只点旧的 item0（train 点过），user2 没点
        R = np.zeros((3, 4))
        R[0, 1] = 1
        R[1, 0] = 1
        period = pd.DataFrame({
            "user_id": [0, 0, 1, 2],
            "item_id": [1, 2, 0, 3],
            "clicked": [1, 1, 1, 0],
        })
        self.assertEqual(relevant_new_clicks(period, R), {0: {2}})


class TestPerUserMetrics(unittest.TestCase):
    def test_hand_calculated_recall_and_ndcg(self):
        # user0 相关 {5,6}，榜 [5,1,6]：Recall@3=1，
        # DCG = 1/log2(2) + 1/log2(4) = 1.5，
        # IDCG = 1 + 1/log2(3)，NDCG = 1.5/(1+1/log2(3))
        rel = {0: {5, 6}}
        out = per_user_metrics({0: [5, 1, 6]}, rel, ks=(3,))
        self.assertEqual(out["recall@3"][0], 1.0)
        self.assertAlmostEqual(out["ndcg@3"][0],
                               1.5 / (1.0 + 1.0 / np.log2(3)), places=12)

    def test_macro_matches_ranking_metrics(self):
        # 评估模块的宏平均必须与排序切片的 ranking_metrics 逐字一致，
        # 否则 val 对账就是假的
        rel = {0: {1, 2}, 1: {3}, 2: {4, 5, 6}}
        ranked = {0: [1, 9, 2], 1: [8, 3, 7], 2: [4, 0, 0]}
        per_user = per_user_metrics(ranked, rel, ks=(2, 3))
        macro = ranking_metrics(ranked, rel, ks=(2, 3))
        for key, values in per_user.items():
            self.assertAlmostEqual(float(values.mean()), macro[key], places=12)

    def test_micro_weights_relevant_rich_users_more(self):
        # user0 相关 1 个全命中，user1 相关 3 个命中 0：
        # 宏平均 (1+0)/2=0.5，微平均 1/4=0.25——口径不同数就不同
        rel = {0: {1}, 1: {2, 3, 4}}
        ranked = {0: [1], 1: [9]}
        macro = per_user_metrics(ranked, rel, ks=(1,))["recall@1"].mean()
        self.assertEqual(macro, 0.5)
        self.assertEqual(micro_recall(ranked, rel, 1), 0.25)

    def test_coverage_counts_distinct_over_all_users(self):
        ranked = {0: [1, 2, 3], 1: [2, 3, 4]}
        self.assertEqual(coverage_at_k(ranked, 2, 10), 0.3)   # {1,2,3}
        self.assertEqual(coverage_at_k(ranked, 3, 10), 0.4)   # {1,2,3,4}


class TestBootstrap(unittest.TestCase):
    def test_deterministic_and_brackets_mean(self):
        values = np.array([0.0, 0.5, 1.0, 0.5, 0.0, 1.0])
        ci1 = bootstrap_mean_ci(values, n_boot=2000, seed=7)
        ci2 = bootstrap_mean_ci(values, n_boot=2000, seed=7)
        self.assertEqual(ci1, ci2)                      # 同 seed 逐字一致
        self.assertLessEqual(ci1[0], values.mean())
        self.assertGreaterEqual(ci1[1], values.mean())

    def test_paired_diff_identical_methods_is_zero(self):
        a = np.array([0.1, 0.4, 0.9, 0.0])
        d = paired_bootstrap_diff(a, a.copy(), n_boot=500, seed=7)
        self.assertEqual(d["diff"], 0.0)
        self.assertEqual(d["ci95_low"], 0.0)
        self.assertEqual(d["prob_diff_positive"], 0.0)

    def test_paired_diff_clear_winner(self):
        a = np.full(50, 0.6)
        b = np.full(50, 0.4)
        d = paired_bootstrap_diff(a, b, n_boot=500, seed=7)
        self.assertAlmostEqual(d["diff"], 0.2, places=12)
        self.assertEqual(d["prob_diff_positive"], 1.0)


class TestDecisionRule(unittest.TestCase):
    def test_strictly_above_both_keeps_candidate(self):
        primary = {"logreg_ranking": 0.21, "popularity": 0.20,
                   "rrf_fusion": 0.205}
        self.assertEqual(decide_default_ranking(primary), "logreg_ranking")

    def test_tie_or_loss_falls_back(self):
        tie = {"logreg_ranking": 0.20, "popularity": 0.19,
               "rrf_fusion": 0.20}
        loss = {"logreg_ranking": 0.19, "popularity": 0.20,
                "rrf_fusion": 0.18}
        self.assertEqual(decide_default_ranking(tie), "rrf_fusion")
        self.assertEqual(decide_default_ranking(loss), "rrf_fusion")


if __name__ == "__main__":
    unittest.main()
