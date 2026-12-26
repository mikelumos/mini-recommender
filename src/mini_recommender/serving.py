"""在线服务层：把离线训好的排序模型变成能接请求的接口。

依据笔记 Day277：产物包（权重+特征清单+元数据一起版本化）、
request_id 全链路、超时降级到热门榜且降级必须可观测。

本切片补上切片 5 开跑前检查发现的缺口：ranking_summary.json 只存了
weights/bias、没存标准化用的 mean/std，服务无法只靠产物打分。
这里的 ModelBundle 把 feature_names（顺序绑死）、weights、bias、
mean、std、训练窗口、模型版本打包成一个 JSON；服务启动只加载
产物打分，绝不在启动时重训冒充加载。

诚实边界：本机没有真实服务器/流量。HTTP 层用 Python 标准库
http.server（无 Flask/FastAPI，不假装跑过）；特征原料（FeatureStats）
与候选池是离线预计算快照，启动时从 train 期数据构建，相当于
在线特征存储的替身——切片 7 数据回流时再换成可刷新的版本。
延迟数字是本机进程内实测，只说明这台机器上这份代码的量级。
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .cold_start import (
    COLD_MODEL_VERSION,
    COLD_STATES,
    DEFAULT_COLD,
    LOG_SCHEMA_VERSION,
    SEEN_NO_POSITIVE,
    SHORT_HISTORY,
    UNSEEN,
    WARM,
    ColdStartConfig,
    classify_entity,
    slot_counts,
    thompson_category_order,
)
from .ranking import FEATURE_NAMES, FeatureStats, LogRegModel, feature_matrix

BUNDLE_FORMAT_VERSION = 1
FALLBACK_MODEL_VERSION = "popularity_fallback_v1"
FEATURE_VERSION = "features_v1"


@dataclass
class ModelBundle:
    """完整模型产物包：打分所需的一切都在里面，缺一不可。"""

    model_version: str
    feature_names: list[str]          # 顺序与 weights/mean/std 绑死
    weights: np.ndarray               # 标准化空间权重
    bias: float
    mean: np.ndarray                  # 训练样本特征均值（打分必须用这份）
    std: np.ndarray                   # 训练样本特征标准差
    train_window: str = ""            # 如 "labels days 7-9, features days 0-6"
    variant: str = ""                 # 如 "no_category"
    extra: dict = field(default_factory=dict)

    def validate(self) -> None:
        n = len(self.feature_names)
        if n == 0:
            raise ValueError("model bundle has no features")
        unknown = [f for f in self.feature_names if f not in FEATURE_NAMES]
        if unknown:
            raise ValueError(f"unknown features in bundle: {unknown}")
        for name, arr in (("weights", self.weights), ("mean", self.mean),
                          ("std", self.std)):
            if arr.shape != (n,):
                raise ValueError(
                    f"bundle {name} length {arr.shape} != features {n}")
            if not np.isfinite(arr).all():
                raise ValueError(f"bundle {name} contains non-finite values")
        if (self.std <= 0).any():
            raise ValueError("bundle std must be > 0")
        if not np.isfinite(self.bias):
            raise ValueError("bundle bias is not finite")

    def to_dict(self) -> dict:
        return {
            "format_version": BUNDLE_FORMAT_VERSION,
            "model_version": self.model_version,
            "variant": self.variant,
            "train_window": self.train_window,
            "feature_names": list(self.feature_names),
            "weights": [float(x) for x in self.weights],
            "bias": float(self.bias),
            "mean": [float(x) for x in self.mean],
            "std": [float(x) for x in self.std],
            "extra": self.extra,
        }

    def save(self, path: str | Path) -> None:
        self.validate()
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ModelBundle":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("format_version") != BUNDLE_FORMAT_VERSION:
            raise ValueError(
                f"unsupported bundle format_version: "
                f"{raw.get('format_version')!r}")
        bundle = cls(
            model_version=str(raw["model_version"]),
            feature_names=list(raw["feature_names"]),
            weights=np.asarray(raw["weights"], dtype=float),
            bias=float(raw["bias"]),
            mean=np.asarray(raw["mean"], dtype=float),
            std=np.asarray(raw["std"], dtype=float),
            train_window=str(raw.get("train_window", "")),
            variant=str(raw.get("variant", "")),
            extra=dict(raw.get("extra", {})),
        )
        bundle.validate()
        return bundle

    @classmethod
    def from_model(cls, model: LogRegModel, feature_names: list[str],
                   model_version: str, train_window: str = "",
                   variant: str = "", extra: dict | None = None
                   ) -> "ModelBundle":
        bundle = cls(model_version=model_version,
                     feature_names=list(feature_names),
                     weights=np.asarray(model.weights, dtype=float),
                     bias=float(model.bias),
                     mean=np.asarray(model.mean, dtype=float),
                     std=np.asarray(model.std, dtype=float),
                     train_window=train_window, variant=variant,
                     extra=extra or {})
        bundle.validate()
        return bundle

    def predict_proba(self, X_full: np.ndarray) -> np.ndarray:
        """对全特征矩阵（列序 = FEATURE_NAMES）打分。

        只取 bundle 里声明的特征列，并用 bundle 里的 mean/std 标准化
        ——这就是防 skew 的那条线：绝不用打分批自己的均值/标准差。
        """
        cols = [FEATURE_NAMES.index(f) for f in self.feature_names]
        X = X_full[:, cols]
        z = ((X - self.mean) / self.std) @ self.weights + self.bias
        out = np.empty_like(z, dtype=float)
        pos = z >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        ex = np.exp(z[~pos])
        out[~pos] = ex / (1.0 + ex)
        return out



class RecommenderService:
    """进程内推荐服务：召回池（离线快照）→ 模型打分 → top-k。

    切片 6 起按实体状态分流（cold_start.py / Day305）：
    - warm 用户：logreg 排序，末位留 1 格新物品探针（预算封顶）；
    - 冷用户（unseen_entity / seen_no_positive / short_history）：
      分层兜底 热门 60% + 类目层 20% + 探索位 20%；
    - 特征缺失/过期、空池、超时：热门兜底，fallback_reason
      与真冷启动分开标，绝不静默返回空列表。

    响应带日志契约 v2 字段（切片 7 回流 join 用）：
    feature_version / generated_at / event_time / feature_as_of /
    log_schema_version；每条 item 带 tier / is_exploration /
    item_state / score_type——score 口径随 tier 变，不许混比。
    """

    def __init__(self, bundle: ModelBundle, stats: FeatureStats,
                 pool: pd.DataFrame, known_users: set[int],
                 clicked_by_user: dict[int, set[int]] | None = None,
                 budget_ms: float = 200.0,
                 user_impressions: np.ndarray | None = None,
                 user_click_counts: np.ndarray | None = None,
                 item_impressions: np.ndarray | None = None,
                 item_click_counts: np.ndarray | None = None,
                 user_category_clicks: np.ndarray | None = None,
                 user_category_impressions: np.ndarray | None = None,
                 feature_as_of: str = "train_days_0-9",
                 feature_version: str = FEATURE_VERSION,
                 feature_stale: bool = False,
                 feature_missing_users: set[int] | None = None,
                 cold_cfg: ColdStartConfig = DEFAULT_COLD,
                 enable_warm_probe: bool = True,
                 clock: Callable[[], datetime] | None = None):
        bundle.validate()
        self.bundle = bundle
        self.stats = stats
        self.known_users = set(known_users)
        self.clicked_by_user = clicked_by_user or {}
        self.budget_ms = float(budget_ms)
        self.feature_as_of = feature_as_of
        self.feature_version = feature_version
        self.feature_stale = feature_stale
        self.feature_missing_users = set(feature_missing_users or set())
        self.cold_cfg = cold_cfg
        self.enable_warm_probe = enable_warm_probe
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        # 候选池按用户预分组，请求时不再扫全表
        self._pool_by_user: dict[int, pd.DataFrame] = {
            int(u): g.reset_index(drop=True)
            for u, g in pool.groupby("user_id")
        } if len(pool) else {}
        # 热门榜：物品被多少用户点过，降序（并列按 item_id 升序）
        pop = stats.route_scores["popularity"][0]  # 每行相同：全局热门分
        order = np.argsort(-pop, kind="stable")
        self._hot_items = [int(i) for i in order]
        self._hot_scores = {int(i): float(pop[i]) for i in order}
        self.n_users, self.n_categories = stats.cat_affinity.shape
        self.n_items = len(stats.item_category)
        # 实体历史计数（打分时点前）。调用方不给时用已知信息近似：
        # 已知用户至少出现过、点击数取 clicked_by_user；物品点击
        # 取热门分、曝光近似为点击数。正式路径（run_serving /
        # run_cold_start）传精确计数，近似只服务单元测试构造。
        if user_click_counts is None:
            user_click_counts = np.array(
                [len(self.clicked_by_user.get(u, set()))
                 for u in range(self.n_users)], dtype=float)
        if user_impressions is None:
            user_impressions = np.maximum(
                user_click_counts,
                [1.0 if u in self.known_users else 0.0
                 for u in range(self.n_users)])
        if item_click_counts is None:
            item_click_counts = np.asarray(pop, dtype=float)
        if item_impressions is None:
            item_impressions = np.asarray(item_click_counts, dtype=float)
        self.user_impressions = np.asarray(user_impressions, dtype=float)
        self.user_click_counts = np.asarray(user_click_counts, dtype=float)
        self.item_impressions = np.asarray(item_impressions, dtype=float)
        self.item_click_counts = np.asarray(item_click_counts, dtype=float)
        zeros_uc = np.zeros((self.n_users, self.n_categories))
        self.user_category_clicks = (zeros_uc.copy()
                                     if user_category_clicks is None
                                     else np.asarray(user_category_clicks,
                                                     dtype=float))
        self.user_category_impressions = (
            zeros_uc.copy() if user_category_impressions is None
            else np.asarray(user_category_impressions, dtype=float))
        # 每类目物品按热门降序（类目层/探索位取代表物品用）
        self._items_by_category: dict[int, list[int]] = {}
        for item_id in self._hot_items:
            cat = int(stats.item_category[item_id])
            self._items_by_category.setdefault(cat, []).append(item_id)
        self._cold_items = [i for i in range(self.n_items)
                            if self.item_state(i) in (UNSEEN,
                                                      SEEN_NO_POSITIVE)]

    # ---- 实体状态 ----
    def user_state(self, user_id: int) -> str:
        if not 0 <= user_id < self.n_users:
            return UNSEEN
        return classify_entity(int(self.user_impressions[user_id]),
                               int(self.user_click_counts[user_id]),
                               self.cold_cfg)

    def item_state(self, item_id: int) -> str:
        return classify_entity(int(self.item_impressions[item_id]),
                               int(self.item_click_counts[item_id]),
                               self.cold_cfg)

    # ---- 内部：组装一条结果 ----
    def _make_item(self, item_id: int, score: float, score_type: str,
                   sources: list[str], tier: str,
                   is_exploration: bool = False) -> dict:
        return {
            "item_id": int(item_id),
            "position": 0,  # 出列表时统一编号
            "score": round(float(score), 6),
            "score_type": score_type,
            "sources": sources,
            "tier": tier,
            "is_exploration": bool(is_exploration),
            "item_state": self.item_state(item_id),
            "category_id": int(self.stats.item_category[item_id]),
        }

    @staticmethod
    def _number(items: list[dict]) -> list[dict]:
        for pos, it in enumerate(items, start=1):
            it["position"] = pos
        return items

    def _logreg_items(self, user_id: int, k: int) -> list[dict]:
        rows = self._pool_by_user[user_id]
        X = feature_matrix(rows, self.stats)
        scores = self.bundle.predict_proba(X)
        order = sorted(range(len(rows)),
                       key=lambda r: (-scores[r], int(rows["item_id"].iloc[r])))
        return [self._make_item(
                    int(rows["item_id"].iloc[r]), float(scores[r]),
                    "logreg_probability",
                    str(rows["sources"].iloc[r]).split("+"), "logreg")
                for r in order[:k]]

    def _hot_items_for(self, user_id: int, k: int) -> list[dict]:
        seen = self.clicked_by_user.get(user_id, set())
        items = []
        for item_id in self._hot_items:
            if item_id in seen:
                continue
            items.append(self._make_item(
                item_id, self._hot_scores[item_id],
                "popularity_user_count", ["popularity_fallback"],
                "popularity"))
            if len(items) >= k:
                break
        return items

    def _pick_cold_item(self, user_id: int, category: int | None,
                        exclude: set[int]) -> int | None:
        """冷物品探针选品：在目标类目的冷物品里按用户种子轮转。

        冷物品之间没有可比的正反馈信号，全推同一件会让其余冷物品
        永远没曝光；按 (seed, user) 确定性轮转把探针流量摊开，
        同一用户重跑结果不变（可复现），生产应按天轮换种子。
        """
        seen = self.clicked_by_user.get(user_id, set())
        cands = [i for i in self._cold_items
                 if i not in seen and i not in exclude]
        if category is not None:
            in_cat = [i for i in cands
                      if int(self.stats.item_category[i]) == category]
            if in_cat:
                cands = in_cat
        if not cands:
            return None
        rng = np.random.default_rng(
            self.cold_cfg.seed + user_id * 1009 + (category or 0) * 9176)
        return int(cands[int(rng.integers(len(cands)))])

    def _cold_items_for(self, user_id: int, k: int,
                        state: str) -> list[dict]:
        """冷用户分层兜底：热门 60% + 类目层 20% + 探索位 20%。"""
        pop_n, cat_n, exp_n = slot_counts(k, self.cold_cfg)
        seen = self.clicked_by_user.get(user_id, set())
        items: list[dict] = []
        chosen: set[int] = set()

        def add(item_id: int, score: float, score_type: str,
                sources: list[str], tier: str,
                exploration: bool = False) -> bool:
            if item_id in chosen or item_id in seen:
                return False
            chosen.add(item_id)
            items.append(self._make_item(item_id, score, score_type,
                                         sources, tier, exploration))
            return True

        def add_popularity(n: int) -> None:
            added = 0
            for item_id in self._hot_items:
                if added >= n:
                    break
                if add(item_id, self._hot_scores[item_id],
                       "popularity_user_count", ["popularity"],
                       "popularity"):
                    added += 1

        def add_category_rep(category: int, tier: str,
                             exploration: bool = False) -> bool:
            for item_id in self._items_by_category.get(category, []):
                if add(item_id, self._hot_scores[item_id],
                       "popularity_user_count",
                       ["exploration_thompson" if exploration
                        else "category_popularity"],
                       tier, exploration):
                    return True
            return False

        # L1 热门保底
        add_popularity(pop_n)
        # L2 类目层：短历史用已点类目；无历史用未覆盖类目探针
        if 0 <= user_id < self.n_users:
            cat_clicks = self.user_category_clicks[user_id]
            cat_imprs = self.user_category_impressions[user_id]
        else:
            cat_clicks = np.zeros(self.n_categories)
            cat_imprs = np.zeros(self.n_categories)
        if state == SHORT_HISTORY and cat_clicks.sum() > 0:
            cat_order = [int(c) for c in
                         np.argsort(-cat_clicks, kind="stable")]
            source_tier = "category"
        else:
            covered = {it["category_id"] for it in items}
            cat_order = sorted(
                (c for c in range(self.n_categories) if c not in covered),
                key=lambda c: -max((self._hot_scores[i] for i in
                                    self._items_by_category.get(c, [])),
                                   default=0.0))
            source_tier = "category_probe"
        added = 0
        for category in cat_order:
            if added >= cat_n:
                break
            if add_category_rep(category, source_tier):
                added += 1
        if added < cat_n:
            add_popularity(cat_n - added)
        # L4 探索位（预算内）：Thompson 选类目；第一格类目代表，
        # 第二格起给冷物品探针（新物品第一次曝光的机会）
        rng = np.random.default_rng(self.cold_cfg.seed + user_id * 7919)
        theta_order = thompson_category_order(cat_clicks, cat_imprs, rng,
                                              self.cold_cfg)
        added = 0
        for slot, category in enumerate(theta_order):
            if added >= exp_n:
                break
            if slot == 1:
                probe = self._pick_cold_item(user_id, category, chosen)
                if probe is not None and add(
                        probe, float(self.stats.item_ctr_smooth[probe]),
                        "item_ctr_prior", ["cold_item_probe"],
                        "exploration", exploration=True):
                    added += 1
                    continue
            if add_category_rep(category, "exploration",
                                exploration=True):
                added += 1
        if added < exp_n:
            add_popularity(exp_n - added)
        return items[:k]

    def _warm_items_for(self, user_id: int, k: int) -> list[dict]:
        """暖用户：logreg 排序 + 末位 1 格新物品探针（预算封顶）。"""
        probe_slots = (self.cold_cfg.warm_probe_slots
                       if self.enable_warm_probe and k >= 5 else 0)
        items = self._logreg_items(user_id, k - probe_slots)
        if probe_slots:
            chosen = {it["item_id"] for it in items}
            # 探针类目 = 用户亲和最高且有冷物品的类目
            affinity = self.stats.cat_affinity[user_id]
            probe = None
            for category in np.argsort(-affinity, kind="stable"):
                probe = self._pick_cold_item(user_id, int(category),
                                             chosen)
                if probe is not None and int(
                        self.stats.item_category[probe]) == int(category):
                    break
                probe = None
            if probe is not None:
                items.append(self._make_item(
                    probe, float(self.stats.item_ctr_smooth[probe]),
                    "item_ctr_prior", ["cold_item_probe"],
                    "exploration", is_exploration=True))
            else:  # 没有冷物品可探，位置还给排序结果
                items = self._logreg_items(user_id, k)
        return items

    def recommend(self, user_id: int, k: int = 10,
                  request_id: str | None = None,
                  event_time: str | None = None) -> dict:
        """一次推荐请求。返回 JSON 可序列化的 dict（契约见 docs/serving.md）。"""
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        start = time.perf_counter()
        request_id = request_id or uuid.uuid4().hex
        user_id = int(user_id)
        generated_at = self._clock().isoformat()
        state = self.user_state(user_id)

        fallback_reason: str | None = None
        if user_id in self.feature_missing_users:
            fallback_reason = "feature_missing"
        elif self.feature_stale:
            fallback_reason = "feature_stale"
        elif state in COLD_STATES:
            fallback_reason = state
        elif user_id not in self._pool_by_user or len(
                self._pool_by_user[user_id]) == 0:
            fallback_reason = "empty_candidate_pool"

        if fallback_reason is None:
            items = self._warm_items_for(user_id, k)
            served_by = "logreg"
            model_version = self.bundle.model_version
            # 超时检查：算完了但已超预算，丢弃迟到结果走热门兜底
            # （Day277：慢不能演变成挂；降级要可观测，所以标原因）
            if (time.perf_counter() - start) * 1000.0 > self.budget_ms:
                fallback_reason = "timeout"
                items = self._hot_items_for(user_id, k)
                served_by = "popularity_fallback"
                model_version = FALLBACK_MODEL_VERSION
        elif fallback_reason in COLD_STATES:
            items = self._cold_items_for(user_id, k, state)
            served_by = "cold_start_tiered"
            model_version = COLD_MODEL_VERSION
        else:
            items = self._hot_items_for(user_id, k)
            served_by = "popularity_fallback"
            model_version = FALLBACK_MODEL_VERSION

        items = self._number(items)
        return {
            "request_id": request_id,
            "user_id": user_id,
            "model_version": model_version,
            "bundle_model_version": self.bundle.model_version,
            "served_by": served_by,
            "fallback_reason": fallback_reason,
            "user_state": state,
            "segment": ("cold" if state in COLD_STATES else "warm"),
            "exploration_slots": sum(1 for it in items
                                     if it["is_exploration"]),
            "feature_version": self.feature_version,
            "feature_as_of": self.feature_as_of,
            "generated_at": generated_at,
            "event_time": event_time or generated_at,
            "log_schema_version": LOG_SCHEMA_VERSION,
            "latency_ms": round((time.perf_counter() - start) * 1000.0, 3),
            "items": items,
        }
