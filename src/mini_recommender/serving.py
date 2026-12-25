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
from pathlib import Path

import numpy as np
import pandas as pd

from .ranking import FEATURE_NAMES, FeatureStats, LogRegModel, feature_matrix

BUNDLE_FORMAT_VERSION = 1
FALLBACK_MODEL_VERSION = "popularity_fallback_v1"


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

    降级梯队（Day277 概念六）：未知用户 / 空候选池 / 超时
    → 热门榜兜底，并在响应里标明 fallback_reason，绝不静默
    返回空列表、绝不白屏。每条结果带 position/score/sources，
    响应带 request_id/model_version——切片 7 数据回流时曝光与
    点击靠这些字段 join 回来。
    """

    def __init__(self, bundle: ModelBundle, stats: FeatureStats,
                 pool: pd.DataFrame, known_users: set[int],
                 clicked_by_user: dict[int, set[int]] | None = None,
                 budget_ms: float = 200.0):
        bundle.validate()
        self.bundle = bundle
        self.stats = stats
        self.known_users = set(known_users)
        self.clicked_by_user = clicked_by_user or {}
        self.budget_ms = float(budget_ms)
        # 候选池按用户预分组，请求时不再扫全表
        self._pool_by_user: dict[int, pd.DataFrame] = {
            int(u): g.reset_index(drop=True)
            for u, g in pool.groupby("user_id")
        }
        # 热门榜：全 train 期物品点击数降序（并列按 item_id 升序）
        pop = stats.route_scores["popularity"][0]  # 每行相同：全局热门分
        order = np.argsort(-pop, kind="stable")
        self._hot_items = [int(i) for i in order]
        self._hot_scores = {int(i): float(pop[i]) for i in order}

    # ---- 内部：两种出结果的方式 ----
    def _logreg_items(self, user_id: int, k: int) -> list[dict]:
        rows = self._pool_by_user[user_id]
        X = feature_matrix(rows, self.stats)
        scores = self.bundle.predict_proba(X)
        order = sorted(range(len(rows)),
                       key=lambda r: (-scores[r], int(rows["item_id"].iloc[r])))
        items = []
        for pos, r in enumerate(order[:k], start=1):
            items.append({
                "item_id": int(rows["item_id"].iloc[r]),
                "position": pos,
                "score": round(float(scores[r]), 6),
                "sources": str(rows["sources"].iloc[r]).split("+"),
            })
        return items

    def _hot_items_for(self, user_id: int, k: int) -> list[dict]:
        seen = self.clicked_by_user.get(user_id, set())
        items = []
        for item_id in self._hot_items:
            if item_id in seen:
                continue
            items.append({
                "item_id": item_id,
                "position": len(items) + 1,
                "score": round(self._hot_scores[item_id], 6),
                "sources": ["popularity_fallback"],
            })
            if len(items) >= k:
                break
        return items

    def recommend(self, user_id: int, k: int = 10,
                  request_id: str | None = None) -> dict:
        """一次推荐请求。返回 JSON 可序列化的 dict（接口契约见 docs/serving.md）。"""
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        start = time.perf_counter()
        request_id = request_id or uuid.uuid4().hex
        user_id = int(user_id)

        fallback_reason: str | None = None
        if user_id not in self.known_users:
            fallback_reason = "unknown_user"
        elif user_id not in self._pool_by_user or len(
                self._pool_by_user[user_id]) == 0:
            fallback_reason = "empty_candidate_pool"

        if fallback_reason is None:
            items = self._logreg_items(user_id, k)
            served_by = "logreg"
            model_version = self.bundle.model_version
            # 超时检查：算完了但已超预算，丢弃迟到结果走热门兜底
            # （Day277：慢不能演变成挂；降级要可观测，所以标原因）
            if (time.perf_counter() - start) * 1000.0 > self.budget_ms:
                fallback_reason = "timeout"
                items = self._hot_items_for(user_id, k)
                served_by = "popularity_fallback"
                model_version = FALLBACK_MODEL_VERSION
        else:
            items = self._hot_items_for(user_id, k)
            served_by = "popularity_fallback"
            model_version = FALLBACK_MODEL_VERSION

        return {
            "request_id": request_id,
            "user_id": user_id,
            "model_version": model_version,
            "bundle_model_version": self.bundle.model_version,
            "served_by": served_by,
            "fallback_reason": fallback_reason,
            "latency_ms": round((time.perf_counter() - start) * 1000.0, 3),
            "items": items,
        }
