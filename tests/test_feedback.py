"""数据回流测试：日志契约 v3、join 纪律、探针隔离、快照、ESS、校准。"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_recommender.config import DataConfig
from mini_recommender.feedback import (
    assign_experiment_bucket,
    build_snapshot,
    calibration,
    flatten_responses,
    ips_readiness,
    join_feedback,
)
from mini_recommender.ranking import build_feature_stats, train_logreg
from mini_recommender.serving import ModelBundle, RecommenderService

CFG = DataConfig(n_users=4, n_items=40, n_categories=8)
ITEMS = pd.DataFrame({"item_id": range(40),
                      "category_id": [i % 8 for i in range(40)]})
SELECTED = ["item_pop_log", "item_ctr_smooth",
            "rr_popularity", "rr_itemcf", "rr_mf"]


def _service():
    rows = []
    for u in range(3):
        for i in range(24):
            rows.append({"user_id": u, "item_id": i,
                         "category_id": i % 8,
                         "clicked": int((u + i) % 3 == 0)})
    stats = build_feature_stats(pd.DataFrame(rows), ITEMS, CFG)
    bundle = ModelBundle(model_version="test_v1", feature_names=SELECTED,
                         weights=np.zeros(5), bias=0.0,
                         mean=np.zeros(5), std=np.ones(5))
    pool = pd.DataFrame({"user_id": [0] * 36, "item_id": list(range(4, 40)),
                         "sources": ["mf"] * 36})
    return RecommenderService(
        bundle, stats, pool, known_users={0, 1, 2, 3},
        clicked_by_user={0: {0, 1, 2}},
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
        feature_as_of="train_days_0-9", feature_cutoff_day=10,
        propensity_mc_reps=64)


class TestLogContractV3(unittest.TestCase):
    def test_warm_probe_propensity_is_true_uniform(self):
        resp = _service().recommend(0, k=10, request_id="r-warm",
                                    event_day=10, rng_seed=42)
        self.assertEqual(resp["log_schema_version"], 3)
        self.assertEqual(resp["policy_version"], "serving_policy_v3")
        self.assertEqual(resp["rng_seed"], 42)
        self.assertEqual(resp["feature_cutoff_day"], 10)
        self.assertEqual(resp["event_day"], 10)
        for it in resp["items"][:-1]:  # 确定性利用位记 1 不记 null
            self.assertEqual(it["propensity"], 1.0)
            self.assertEqual(it["slot_type"], "exploitation_logreg")
        probe = resp["items"][-1]
        self.assertEqual(probe["slot_type"], "cold_item_probe")
        self.assertAlmostEqual(probe["propensity"],
                               1.0 / probe["candidate_count"])
        self.assertEqual(probe["propensity_basis"], "uniform_cold_probe")

    def test_cold_exploration_propensity_mc_and_thompson_logged(self):
        resp = _service().recommend(9999, k=10, request_id="r-cold",
                                    event_day=10, rng_seed=7)
        expl = [it for it in resp["items"] if it["is_exploration"]]
        self.assertEqual(len(expl), 2)
        for it in expl:
            self.assertGreater(it["propensity"], 0.0)
            self.assertLessEqual(it["propensity"], 1.0)
            self.assertIn("monte_carlo_whole_policy", it["propensity_basis"])
            self.assertIsNotNone(it["thompson"])
            self.assertIn("alpha", it["thompson"])
            self.assertIn("beta", it["thompson"])
            self.assertIn("theta", it["thompson"])
        for it in resp["items"]:
            if not it["is_exploration"]:
                self.assertEqual(it["propensity"], 1.0)

    def test_per_request_randomness_and_seed_reproducible(self):
        svc = _service()
        a = svc.recommend(9999, k=10, request_id="a", rng_seed=1)
        b = svc.recommend(9999, k=10, request_id="a", rng_seed=1)
        self.assertEqual([i["item_id"] for i in a["items"]],
                         [i["item_id"] for i in b["items"]])
        # 不同 seed 探索位有机会不同（多试几个，至少一处不同）
        seen = {tuple(i["item_id"] for i in
                      svc.recommend(9999, k=10, rng_seed=s)["items"])
                for s in range(10)}
        self.assertGreater(len(seen), 1)

    def test_control_bucket_no_probe(self):
        resp = _service().recommend(0, k=10, probe_enabled=False)
        self.assertEqual(resp["experiment_bucket"], "control_no_probe")
        self.assertEqual(resp["exploration_slots"], 0)
        cold = _service().recommend(9999, k=10, probe_enabled=False)
        self.assertEqual(cold["exploration_slots"], 0)
        self.assertIn("control_no_probe_fill",
                      [it["slot_type"] for it in cold["items"]])

    def test_feature_cutoff_after_event_rejected(self):
        with self.assertRaises(ValueError):
            _service().recommend(0, k=10, event_day=9)


def _exposures():
    return pd.DataFrame([
        {"request_id": "r1", "user_id": 0, "item_id": 1,
         "category_id": 0, "position": 1, "event_day": 10,
         "feature_cutoff_day": 10, "model_version": "v1",
         "policy_version": "p3", "served_by": "logreg",
         "segment": "warm", "user_state": "warm",
         "item_state": "warm", "tier": "logreg",
         "slot_type": "exploitation_logreg", "is_exploration": False,
         "propensity": 1.0, "propensity_basis": "deterministic",
         "score": 0.3, "score_type": "logreg_probability",
         "experiment_bucket": "probe_enabled", "log_schema_version": 3},
        {"request_id": "r1", "user_id": 0, "item_id": 2,
         "category_id": 1, "position": 10, "event_day": 10,
         "feature_cutoff_day": 10, "model_version": "v1",
         "policy_version": "p3", "served_by": "logreg",
         "segment": "warm", "user_state": "warm",
         "item_state": "seen_no_positive", "tier": "exploration",
         "slot_type": "cold_item_probe", "is_exploration": True,
         "propensity": 0.25, "propensity_basis": "uniform_cold_probe",
         "score": 0.1, "score_type": "item_ctr_prior",
         "experiment_bucket": "probe_enabled", "log_schema_version": 3},
        {"request_id": "r1", "user_id": 0, "item_id": 3,
         "category_id": 2, "position": 2, "event_day": 10,
         "feature_cutoff_day": 10, "model_version": "v1",
         "policy_version": "p3", "served_by": "logreg",
         "segment": "warm", "user_state": "warm",
         "item_state": "warm", "tier": "logreg",
         "slot_type": "exploitation_logreg", "is_exploration": False,
         "propensity": 1.0, "propensity_basis": "deterministic",
         "score": 0.2, "score_type": "logreg_probability",
         "experiment_bucket": "probe_enabled", "log_schema_version": 3},
    ])


class TestJoinAndSnapshot(unittest.TestCase):
    def test_join_dedup_orphan_late_pending(self):
        clicks = pd.DataFrame([
            {"request_id": "r1", "item_id": 1, "click_day": 11},
            {"request_id": "r1", "item_id": 1, "click_day": 11},  # 重复
            {"request_id": "ghost", "item_id": 9, "click_day": 10},
            {"request_id": "r1", "item_id": 3, "click_day": 13},  # 窗口外
        ])
        labeled, audit = join_feedback(_exposures(), clicks,
                                       cutoff_day=11)
        self.assertEqual(audit["duplicate_clicks_dropped"], 1)
        self.assertEqual(audit["orphan_clicks"], 1)
        self.assertEqual(audit["clicks_after_window"], 1)
        self.assertEqual(audit["matched_clicks_in_window"], 1)
        # 正例成熟、两个负例 pending（窗口 [10,12) 未走完）
        self.assertEqual(audit["mature_rows"], 1)
        self.assertEqual(audit["pending_rows"], 2)
        labeled2, audit2 = join_feedback(_exposures(), clicks,
                                         cutoff_day=12)
        self.assertEqual(audit2["pending_rows"], 0)
        self.assertEqual(int(labeled2["label"].sum()), 1)

    def test_probe_isolated_from_main_training(self):
        clicks = pd.DataFrame([
            {"request_id": "r1", "item_id": 2, "click_day": 10}])
        labeled, _ = join_feedback(_exposures(), clicks, cutoff_day=12)
        main, probe, meta = build_snapshot(labeled, cutoff_day=12)
        self.assertEqual(len(main), 2)
        self.assertEqual(int(main["label"].sum()), 0)
        self.assertEqual(len(probe), 1)
        self.assertEqual(meta["probe_clicks"], 1)
        self.assertTrue(meta["dataset_version"].startswith(
            "feedback_snapshot_v1_"))
        self.assertEqual(meta["sample_weight_policy"],
                         "all_ones_v1_ips_not_applied")
        # 同数据同版本
        _, _, meta2 = build_snapshot(labeled, cutoff_day=12)
        self.assertEqual(meta["dataset_version"],
                         meta2["dataset_version"])

    def test_point_in_time_leakage_rejected(self):
        exp = _exposures()
        exp.loc[0, "feature_cutoff_day"] = 11
        labeled, _ = join_feedback(
            exp, pd.DataFrame(columns=["request_id", "item_id",
                                       "click_day"]),
            cutoff_day=12)
        with self.assertRaises(ValueError):
            build_snapshot(labeled, cutoff_day=12)

    def test_flatten_responses(self):
        resp = _service().recommend(0, k=10, event_day=10, rng_seed=3)
        df = flatten_responses([resp])
        self.assertEqual(len(df), 10)
        self.assertIn("propensity", df.columns)
        self.assertIn("slot_type", df.columns)


class TestIpsCalibrationBucket(unittest.TestCase):
    def test_ips_ess_and_positive_gate(self):
        # propensity 全 0.5：权重全 2，ESS = n
        ok = ips_readiness(np.full(200, 0.5), n_positives=50)
        self.assertTrue(ok["ips_ready"])
        self.assertAlmostEqual(ok["ess_clipped"], 200.0)
        few_pos = ips_readiness(np.full(200, 0.5), n_positives=1)
        self.assertFalse(few_pos["ips_ready"])
        # 极小 propensity：未裁剪 ESS 崩，裁剪后回升但仍报告原始
        skewed = ips_readiness(np.array([0.001] + [0.5] * 199),
                               n_positives=50)
        self.assertLess(skewed["ess_unclipped"], skewed["ess_clipped"])
        self.assertEqual(skewed["max_weight_unclipped"], 1000.0)

    def test_calibration_perfect_and_bad(self):
        y = np.array([0.0, 0.0, 1.0, 1.0])
        good = calibration(y, np.array([0.0, 0.0, 1.0, 1.0]))
        self.assertEqual(good["ece"], 0.0)
        bad = calibration(y, np.array([0.9, 0.9, 0.9, 0.9]))
        self.assertGreater(bad["ece"], 0.3)

    def test_bucket_stable_and_share_rough(self):
        self.assertEqual(assign_experiment_bucket(7),
                         assign_experiment_bucket(7))
        buckets = [assign_experiment_bucket(u) for u in range(1000)]
        share = buckets.count("control_no_probe") / 1000
        self.assertTrue(0.02 < share < 0.09)

    def test_sample_weight_all_ones_equivalent(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(50, 3))
        y = (rng.random(50) > 0.5).astype(float)
        a = train_logreg(X, y)
        b = train_logreg(X, y, sample_weight=np.ones(50))
        self.assertTrue(np.allclose(a.weights, b.weights))
        self.assertAlmostEqual(a.bias, b.bias)


if __name__ == "__main__":
    unittest.main()
