"""在线服务测试：模型包只加载打分、降级标明原因、响应契约、真 HTTP。"""

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from mini_recommender.config import DataConfig
from mini_recommender.ranking import (
    FEATURE_NAMES,
    build_feature_stats,
    feature_matrix,
    predict_proba,
    train_logreg,
)
from mini_recommender.serving import (
    FALLBACK_MODEL_VERSION,
    ModelBundle,
    RecommenderService,
)
from serve import make_handler

CFG = DataConfig(n_users=3, n_items=4, n_categories=2)
ITEMS = pd.DataFrame({"item_id": [0, 1, 2, 3], "category_id": [0, 0, 1, 1]})
SELECTED = ["item_pop_log", "item_ctr_smooth",
            "rr_popularity", "rr_itemcf", "rr_mf"]


def _history():
    return pd.DataFrame({
        "user_id": [0, 0, 0, 1, 1, 1],
        "item_id": [0, 1, 2, 0, 3, 0],
        "category_id": [0, 0, 1, 0, 1, 0],
        "clicked": [1, 1, 0, 1, 0, 1],
    })


def _trained_bundle():
    stats = build_feature_stats(_history(), ITEMS, CFG)
    pairs = pd.DataFrame({"user_id": [0, 0, 1, 1, 2, 2],
                          "item_id": [0, 1, 2, 3, 0, 3]})
    X = feature_matrix(pairs, stats)
    cols = [FEATURE_NAMES.index(f) for f in SELECTED]
    y = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    model = train_logreg(X[:, cols], y)
    bundle = ModelBundle.from_model(model, SELECTED,
                                    model_version="test_v1",
                                    variant="no_category")
    return bundle, model, stats, X, cols


def _service(budget_ms=200.0, pool=None):
    bundle, _, stats, _, _ = _trained_bundle()
    if pool is None:
        pool = pd.DataFrame({
            "user_id": [0, 0, 0, 1],
            "item_id": [2, 3, 1, 2],
            "sources": ["itemcf+mf", "popularity", "mf", "itemcf"],
        })
    return RecommenderService(
        bundle, stats, pool,
        known_users={0, 1, 2},
        clicked_by_user={0: {0, 1}, 1: {0}},
        budget_ms=budget_ms,
        # 显式计数：三位用户都暖、四个物品都暖（无冷物品探针干扰）
        user_impressions=np.array([10.0, 10.0, 10.0]),
        user_click_counts=np.array([5.0, 5.0, 5.0]),
        item_impressions=np.array([10.0, 10.0, 10.0, 10.0]),
        item_click_counts=np.array([5.0, 5.0, 5.0, 5.0]))


class TestModelBundle(unittest.TestCase):
    def test_load_only_scoring_matches_retrained(self):
        bundle, model, _, X, cols = _trained_bundle()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bundle.json"
            bundle.save(path)
            loaded = ModelBundle.load(path)
        # 只加载产物（含 mean/std）打分与重训模型逐字一致
        self.assertTrue(np.array_equal(loaded.predict_proba(X),
                                       predict_proba(model, X[:, cols])))
        self.assertEqual(loaded.feature_names, SELECTED)
        self.assertEqual(loaded.model_version, "test_v1")

    def test_bundle_rejects_bad_shapes_and_std(self):
        bundle, _, _, _, _ = _trained_bundle()
        bad = ModelBundle(model_version="x", feature_names=SELECTED,
                          weights=np.zeros(3), bias=0.0,
                          mean=np.zeros(5), std=np.ones(5))
        with self.assertRaises(ValueError):
            bad.validate()
        bundle.std = np.zeros(5)
        with self.assertRaises(ValueError):
            bundle.validate()


class TestRecommend(unittest.TestCase):
    def test_known_user_contract_fields(self):
        resp = _service().recommend(0, k=2, request_id="req-1")
        self.assertEqual(resp["request_id"], "req-1")
        self.assertEqual(resp["served_by"], "logreg")
        self.assertEqual(resp["model_version"], "test_v1")
        self.assertIsNone(resp["fallback_reason"])
        self.assertEqual([it["position"] for it in resp["items"]], [1, 2])
        for it in resp["items"]:
            self.assertIn("score", it)
            self.assertTrue(it["sources"])  # 召回来源不为空（回流 join 用）
        scores = [it["score"] for it in resp["items"]]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_unknown_user_cold_tiered_labelled(self):
        # 切片 6：未知用户是 unseen_entity，走分层兜底而非纯热门
        resp = _service().recommend(9999, k=2)
        self.assertEqual(resp["fallback_reason"], "unseen_entity")
        self.assertEqual(resp["served_by"], "cold_start_tiered")
        self.assertEqual(resp["model_version"], "cold_start_tiered_v1")
        self.assertEqual(len(resp["items"]), 2)  # 不静默返回空列表
        self.assertEqual(resp["items"][0]["sources"], ["popularity"])

    def test_empty_pool_hot_fallback_excludes_clicked(self):
        pool = pd.DataFrame({"user_id": [0], "item_id": [2],
                             "sources": ["mf"]})
        resp = _service(pool=pool).recommend(1, k=3)
        self.assertEqual(resp["fallback_reason"], "empty_candidate_pool")
        # user1 点过 item0，热门兜底不该再推它
        self.assertNotIn(0, [it["item_id"] for it in resp["items"]])

    def test_timeout_fallback_labelled(self):
        resp = _service(budget_ms=0.0).recommend(0, k=2)
        self.assertEqual(resp["fallback_reason"], "timeout")
        self.assertEqual(resp["served_by"], "popularity_fallback")

    def test_bad_k_rejected_and_request_ids_unique(self):
        svc = _service()
        with self.assertRaises(ValueError):
            svc.recommend(0, k=0)
        ids = {svc.recommend(0, k=1)["request_id"] for _ in range(5)}
        self.assertEqual(len(ids), 5)


class TestHttpInterface(unittest.TestCase):
    def test_health_recommend_and_bad_request(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0),
                                     make_handler(_service()))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with urllib.request.urlopen(base + "/health") as r:
                self.assertEqual(json.load(r)["status"], "ok")
            with urllib.request.urlopen(
                    base + "/recommend?user_id=0&k=2") as r:
                resp = json.load(r)
            self.assertEqual(resp["served_by"], "logreg")
            self.assertEqual(len(resp["items"]), 2)
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(base + "/recommend?k=2")
            self.assertEqual(ctx.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
