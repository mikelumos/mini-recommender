"""切片 8 监控与回滚测试：硬门禁词典序、只报警项、故障注入、
原子 bundle 回滚、latch/冷却、看板防假绿、截距校准。"""

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_recommender.monitoring import (
    DEFAULT_GATE,
    AlertManager,
    BundleRegistry,
    DeploymentBundle,
    dashboard_ratio,
    evaluate_gates,
    fit_intercept_shift,
    performance_rollback,
    psi,
    shadow_compare,
)

HEALTHY = {
    "data": {"leakage_rows": 0, "missing_propensity_rate": 0.0},
    "service": {"error_rate": 0.0, "p99_latency_ms": 50.0},
    "primary": {"old_ndcg10": 0.1934, "new_ndcg10": 0.1934},
    "segments": {
        "warm": {"old_ndcg10": 0.1940, "new_ndcg10": 0.1940,
                 "n_eval_users": 215},
        "cold": {"old_ndcg10": 0.1616, "new_ndcg10": 0.1616,
                 "n_eval_users": 4},
    },
    "ece_new": 0.015,
    "alarms": {"feature_psi_max": 0.01, "shadow_overlap": 1.0,
               "ctr_rel_change": 0.0},
}


def mutated(fn):
    m = copy.deepcopy(HEALTHY)
    fn(m)
    return evaluate_gates(m, DEFAULT_GATE)


class TestPsiAndIntercept(unittest.TestCase):
    def test_psi_same_distribution_near_zero(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=20000)
        self.assertLess(psi(x, rng.normal(size=20000)), 0.01)

    def test_psi_shifted_distribution_large(self):
        rng = np.random.default_rng(0)
        self.assertGreater(
            psi(rng.normal(size=20000), rng.normal(2, 1, 20000)), 0.25)

    def test_intercept_shift_matches_rate_and_keeps_order(self):
        rng = np.random.default_rng(1)
        logits = rng.normal(0, 1, 5000)
        y = (rng.random(5000)
             < 1 / (1 + np.exp(-(logits - 2.0)))).astype(float)
        delta = fit_intercept_shift(logits, y)
        self.assertAlmostEqual(delta, -2.0, delta=0.15)
        p_old = 1 / (1 + np.exp(-logits))
        p_new = 1 / (1 + np.exp(-(logits + delta)))
        self.assertTrue(np.array_equal(np.argsort(-p_old),
                                       np.argsort(-p_new)))
        self.assertAlmostEqual(float(p_new.mean()), float(y.mean()),
                               delta=0.01)

    def test_shadow_compare_overlap(self):
        out = shadow_compare(
            np.array([0.1, 0.2, 0.3]), np.array([0.1, 0.2, 0.3]),
            {0: list(range(10))}, {0: list(range(5, 15))})
        self.assertEqual(out["top10_overlap_mean"], 0.5)
        self.assertLess(out["score_psi_old_to_new"], 0.01)


class TestHardGates(unittest.TestCase):
    def test_healthy_baseline_passes_with_small_segment_alarm(self):
        out = evaluate_gates(copy.deepcopy(HEALTHY), DEFAULT_GATE)
        self.assertEqual(out["decision"], "pass")
        self.assertIn("segment:cold", out["alarms"])  # n=4 只报警
        self.assertEqual(out["gate_config_hash"],
                         DEFAULT_GATE.content_hash())

    def test_calibration_cannot_offset_ndcg_drop(self):
        out = mutated(lambda m: (m["primary"].update(new_ndcg10=0.1885),
                                 m.update(ece_new=0.001)))
        self.assertEqual(out["decision"], "block_candidate")
        self.assertIn("primary_noninferiority", out["hard_failed"])

    def test_service_safety_rolls_back_immediately(self):
        out = mutated(lambda m: m["service"].update(error_rate=0.05))
        self.assertEqual(out["decision"], "rollback_immediately")
        out = mutated(lambda m: m["service"].update(p99_latency_ms=900))
        self.assertEqual(out["decision"], "rollback_immediately")

    def test_data_integrity_faults_block(self):
        self.assertEqual(
            mutated(lambda m: m["data"].update(leakage_rows=1))["decision"],
            "block_candidate")
        self.assertEqual(
            mutated(lambda m: m["data"].update(
                missing_propensity_rate=0.02))["decision"],
            "block_candidate")

    def test_missing_metrics_are_not_pass(self):
        out = mutated(lambda m: m.update(service={}))
        self.assertEqual(out["decision"], "rollback_immediately")
        out = mutated(lambda m: m.update(ece_new=None))
        self.assertEqual(out["decision"], "block_candidate")

    def test_segment_floor_and_ece_ceiling(self):
        # 大 segment 跌破护栏 -> 硬拦
        out = mutated(lambda m: m["segments"]["warm"].update(
            new_ndcg10=0.10))
        self.assertEqual(out["decision"], "block_candidate")
        # 小 segment 跌到 0 -> 只报警不拦（样本不足也不能认证）
        out = mutated(lambda m: m["segments"]["cold"].update(
            new_ndcg10=0.0))
        self.assertEqual(out["decision"], "pass")
        self.assertIn("segment:cold", out["alarms"])
        out = mutated(lambda m: m.update(ece_new=0.20))
        self.assertEqual(out["decision"], "block_candidate")

    def test_alarm_only_signals_never_block(self):
        out = mutated(lambda m: m["alarms"].update(
            feature_psi_max=8.25, shadow_overlap=0.1,
            ctr_rel_change=-0.30))
        self.assertEqual(out["decision"], "pass")
        self.assertTrue({"drift_psi", "shadow_overlap",
                         "short_window_ctr"} <= set(out["alarms"]))


class TestPerformanceRollback(unittest.TestCase):
    BAD = [{"exposures": 12000, "ctr_rel_change": -0.15},
           {"exposures": 12000, "ctr_rel_change": -0.12}]

    def test_no_peeking_before_decision_point(self):
        out = performance_rollback(self.BAD, False, DEFAULT_GATE)
        self.assertEqual(out["decision"],
                         "not_judged_before_decision_point")

    def test_sustained_drop_rolls_back_at_point(self):
        out = performance_rollback(self.BAD, True, DEFAULT_GATE)
        self.assertEqual(out["decision"], "rollback")

    def test_insufficient_exposures_and_recovery(self):
        out = performance_rollback(self.BAD[:1], True, DEFAULT_GATE)
        self.assertEqual(out["decision"], "insufficient_exposures")
        recovered = [self.BAD[0],
                     {"exposures": 12000, "ctr_rel_change": -0.01}]
        out = performance_rollback(recovered, True, DEFAULT_GATE)
        self.assertEqual(out["decision"], "keep")


class TestAlertsAndDashboard(unittest.TestCase):
    def test_alert_cooldown_dedup(self):
        am = AlertManager(cooldown_seconds=3600)
        self.assertTrue(am.fire("psi", 0))
        self.assertFalse(am.fire("psi", 60))
        self.assertTrue(am.fire("other", 60))
        self.assertTrue(am.fire("psi", 7200))
        self.assertEqual(am.suppressed_counts(), {"psi": 1})

    def test_rollback_latch_needs_manual_reset(self):
        am = AlertManager()
        self.assertTrue(am.trigger_rollback("error rate"))
        self.assertFalse(am.trigger_rollback("again"))
        am.manual_reset()
        self.assertTrue(am.trigger_rollback("new incident"))

    def test_dashboard_missing_logs_unknown_not_zero(self):
        row = dashboard_ratio("ctr", None, None, window="d10",
                              segment="all", last_event_seconds=None,
                              now_seconds=1000)
        self.assertIsNone(row["value"])
        self.assertEqual(row["status"], "unknown")
        row = dashboard_ratio("ctr", 0, 0, window="d10", segment="all",
                              last_event_seconds=900, now_seconds=1000)
        self.assertIsNone(row["value"])

    def test_dashboard_ratio_carries_provenance_and_stale(self):
        row = dashboard_ratio("ctr", 112, 3000, window="d10",
                              segment="all", last_event_seconds=0,
                              now_seconds=7200)
        self.assertEqual(row["value"], round(112 / 3000, 6))
        self.assertEqual(row["numerator"], 112)
        self.assertEqual(row["denominator"], 3000)
        self.assertEqual(row["status"], "stale")


class TestBundleRegistry(unittest.TestCase):
    def _deployment(self, version, model_version):
        return DeploymentBundle(
            deployment_version=version,
            model_bundle={"model_version": model_version},
            feature_version="features_v1",
            policy_version="serving_policy_v3",
            gate_config_version=DEFAULT_GATE.version,
            gate_config_hash=DEFAULT_GATE.content_hash())

    def test_atomic_switch_rollback_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = BundleRegistry(tmp)
            reg.register(self._deployment("deploy_v1", "m1"))
            reg.register(self._deployment("deploy_v2", "m2"))
            reg.switch("deploy_v1", expected_current=None)
            reg.switch("deploy_v2", expected_current="deploy_v1")
            out = reg.verify_serving(
                lambda: reg.current()["deployment_version"])
            self.assertTrue(out["verified"])
            reg.rollback()
            self.assertEqual(reg.current()["deployment_version"],
                             "deploy_v1")
            self.assertEqual(reg.current()["history"],
                             ["deploy_v1", "deploy_v2"])

    def test_blind_switch_and_immutable_versions_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = BundleRegistry(tmp)
            reg.register(self._deployment("deploy_v1", "m1"))
            reg.switch("deploy_v1", expected_current=None)
            with self.assertRaises(ValueError):
                reg.switch("deploy_v1", expected_current=None)
            with self.assertRaises(ValueError):
                reg.register(self._deployment("deploy_v1", "other"))
            reg.register(self._deployment("deploy_v1", "m1"))  # 幂等


if __name__ == "__main__":
    unittest.main()
