"""冷启动测试：状态判定、分层拼法、探索预算、日志契约 v3、遮蔽卫生。"""

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_recommender.cold_start import (
    classify_entity,
    history_counts,
    ndcg_at_k,
    slot_counts,
    stratified_sample,
    thompson_category_order,
)
from mini_recommender.config import DataConfig
from mini_recommender.ranking import build_feature_stats
from mini_recommender.serving import ModelBundle, RecommenderService

CFG = DataConfig(n_users=4, n_items=40, n_categories=8)
ITEMS = pd.DataFrame({"item_id": range(40),
                      "category_id": [i % 8 for i in range(40)]})
SELECTED = ["item_pop_log", "item_ctr_smooth",
            "rr_popularity", "rr_itemcf", "rr_mf"]


def _history():
    rows = []
    for u in range(3):
        for i in range(24):
            rows.append({"user_id": u, "item_id": i,
                         "category_id": i % 8,
                         "clicked": int((u + i) % 3 == 0)})
    return pd.DataFrame(rows)


def _service(**overrides):
    stats = build_feature_stats(_history(), ITEMS, CFG)
    bundle = ModelBundle(model_version="test_v1", feature_names=SELECTED,
                         weights=np.zeros(5), bias=0.0,
                         mean=np.zeros(5), std=np.ones(5))
    pool = pd.DataFrame({"user_id": [0] * 36, "item_id": list(range(4, 40)),
                         "sources": ["mf"] * 36})
    kwargs = dict(
        known_users={0, 1, 2, 3},
        clicked_by_user={0: {0, 1, 2}, 3: {4, 5}},
        user_impressions=np.array([30.0, 10.0, 30.0, 10.0]),
        user_click_counts=np.array([10.0, 0.0, 10.0, 2.0]),
        item_impressions=np.array([10.0] * 36 + [0.0, 10.0, 10.0, 10.0]),
        item_click_counts=np.array([5.0] * 36 + [0.0, 0.0, 0.0, 0.0]),
        user_category_clicks=np.array(
            [[2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [0.0] * 8,
             [2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
             [2.0] + [0.0] * 7]),
        user_category_impressions=np.array(
            [[4.0] * 8, [2.0] * 8, [4.0] * 8,
             [5.0, 2.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0]]),
        feature_as_of="train_days_0-9",
        clock=lambda: datetime(2026, 12, 26, 9, 40,
                               tzinfo=timezone.utc),
    )
    kwargs.update(overrides)
    return RecommenderService(bundle, stats, pool, **kwargs)


class TestClassifyAndSlots(unittest.TestCase):
    def test_four_states_distinguished(self):
        self.assertEqual(classify_entity(0, 0), "unseen_entity")
        self.assertEqual(classify_entity(10, 0), "seen_no_positive")
        self.assertEqual(classify_entity(10, 2), "short_history")
        self.assertEqual(classify_entity(10, 3), "warm")

    def test_slot_budget(self):
        self.assertEqual(slot_counts(10), (6, 2, 2))  # 探索预算 20%
        for k in range(1, 21):
            pop, cat, exp = slot_counts(k)
            self.assertEqual(pop + cat + exp, k)
            self.assertLessEqual(exp, int(np.ceil(k * 0.2)))


class TestThompsonAndStratified(unittest.TestCase):
    def test_thompson_learns_from_clicks_and_is_reproducible(self):
        clicks = np.array([90.0, 0.0, 0.0, 0.0])
        imprs = np.array([100.0, 100.0, 100.0, 100.0])
        order1 = thompson_category_order(
            clicks, imprs, np.random.default_rng(7))
        order2 = thompson_category_order(
            clicks, imprs, np.random.default_rng(7))
        self.assertEqual(order1, order2)
        self.assertEqual(order1[0], 0)

    def test_stratified_sample_covers_activity_range(self):
        counts = np.arange(100, dtype=float)
        picked = stratified_sample(counts, 20, np.random.default_rng(1))
        self.assertEqual(len(picked), 20)
        self.assertLess(min(picked), 25)       # 低活跃层有人
        self.assertGreaterEqual(max(picked), 75)  # 高活跃层有人

    def test_ndcg_known_value(self):
        self.assertAlmostEqual(ndcg_at_k([1, 2, 3], {2}, k=3),
                               1 / np.log2(3))
        self.assertEqual(ndcg_at_k([1, 2], {9}, k=2), 0.0)


class TestTieredServing(unittest.TestCase):
    def test_unseen_user_tiered_with_exploration_budget(self):
        resp = _service().recommend(9999, k=10, request_id="r1",
                                    event_time="2026-12-26T09:40:00+08:00")
        self.assertEqual(resp["fallback_reason"], "unseen_entity")
        self.assertEqual(resp["served_by"], "cold_start_tiered")
        self.assertEqual(resp["user_state"], "unseen_entity")
        tiers = [it["tier"] for it in resp["items"]]
        self.assertEqual(tiers.count("popularity"), 6)
        self.assertEqual(tiers.count("category_probe"), 2)
        self.assertEqual(tiers.count("exploration"), 2)
        self.assertEqual(resp["exploration_slots"], 2)
        self.assertEqual(len({it["item_id"] for it in resp["items"]}), 10)
        self.assertEqual([it["position"] for it in resp["items"]],
                         list(range(1, 11)))
        # 日志契约 v3 五字段齐全
        self.assertEqual(resp["log_schema_version"], 3)
        self.assertEqual(resp["feature_version"], "features_v1")
        self.assertEqual(resp["feature_as_of"], "train_days_0-9")
        self.assertEqual(resp["event_time"], "2026-12-26T09:40:00+08:00")
        self.assertTrue(resp["generated_at"].startswith("2026-12-26T09:40"))
        for it in resp["items"]:
            self.assertIn("score_type", it)
            self.assertIn("item_state", it)

    def test_seen_no_positive_and_short_history_not_conflated(self):
        svc = _service()
        self.assertEqual(svc.recommend(1, k=10)["fallback_reason"],
                         "seen_no_positive")
        resp = svc.recommend(3, k=10)
        self.assertEqual(resp["fallback_reason"], "short_history")
        self.assertIn("category", [it["tier"] for it in resp["items"]])
        # 已点物品不重复推
        self.assertTrue({4, 5}.isdisjoint(
            it["item_id"] for it in resp["items"]))

    def test_feature_problems_are_not_cold_start(self):
        missing = _service(feature_missing_users={0}).recommend(0, k=10)
        self.assertEqual(missing["fallback_reason"], "feature_missing")
        self.assertEqual(missing["served_by"], "popularity_fallback")
        self.assertEqual(missing["user_state"], "warm")
        stale = _service(feature_stale=True).recommend(0, k=10)
        self.assertEqual(stale["fallback_reason"], "feature_stale")

    def test_warm_user_one_probe_slot_at_end(self):
        resp = _service().recommend(0, k=10)
        self.assertEqual(resp["served_by"], "logreg")
        self.assertIsNone(resp["fallback_reason"])
        self.assertEqual(resp["exploration_slots"], 1)
        last = resp["items"][-1]
        self.assertTrue(last["is_exploration"])
        self.assertEqual(last["sources"], ["cold_item_probe"])
        self.assertIn(last["item_state"],
                      ("unseen_entity", "seen_no_positive"))
        self.assertTrue(all(not it["is_exploration"]
                            for it in resp["items"][:-1]))
        pure = _service(enable_warm_probe=False).recommend(0, k=10)
        self.assertEqual(pure["exploration_slots"], 0)


class TestMaskingHygiene(unittest.TestCase):
    def test_masked_entity_counts_zero_and_popularity_recomputed(self):
        history = _history()
        masked = history[(history["user_id"] != 0)
                         & (history["item_id"] != 1)]
        counts = history_counts(masked, CFG.n_users, CFG.n_items,
                                CFG.n_categories)
        self.assertEqual(counts["user_impressions"][0], 0)
        self.assertEqual(counts["item_impressions"][1], 0)
        stats = build_feature_stats(masked, ITEMS, CFG)
        # 被遮物品热门分归零：遮蔽后重算，不是沿用原榜
        self.assertEqual(stats.route_scores["popularity"][0][1], 0)


if __name__ == "__main__":
    unittest.main()
