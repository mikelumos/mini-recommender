"""召回层：从全库 200 个物品里，为每个用户捞一个候选池。

三路召回（多路冗余，笔记 Day279 的纪律：个性化路是命门，热门路保底）：
1. 热门路 popularity：train 期点击数排序，所有人同一张榜。
   它是「地板」也是降级兜底——个性化打不过它就不该上线。
2. 物品协同过滤 ItemCF：「点过 A 的人也常点 B」→ 物品相似度，
   用户分数 = 他点过的物品与候选物品的相似度之和。
3. 矩阵分解 MF（隐式反馈 ALS 手写，NumPy 实现，本机无 sklearn/implicit，
   不假装跑过原框架）：给每个用户、每个物品各学一个 16 维向量，
   点积高 = 预测他会点。ALS = 固定物品向量解用户、再固定用户解物品，
   交替做带正则的最小二乘。

纪律：
- 只用 train 期（天 0-9）点击建矩阵，val 期（天 10-11）只做评估/选超参，
  test 期（天 12-13）本切片不碰，留给离线评估切片做最终验收。
- 候选排除用户 train 期已点过的物品（推过又点过的，再推没意义）。
- 并列分数按 item_id 从小到大，保证同一 seed 重跑结果逐字一致。
- train 期零点击的用户（冷用户）个性化两路没有信号，只走热门路并标注。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DEFAULT_CONFIG, DataConfig


@dataclass(frozen=True)
class RecallConfig:
    """召回超参。shrink / als_reg 由 val 期 Recall@50 在小网格里选（见脚本输出）。"""

    itemcf_shrink: float = 40.0   # 相似度收缩：共现太少的物品对不可信，往 0 拉
    als_dim: int = 16             # 用户/物品向量维度
    als_alpha: float = 5.0        # 隐式反馈置信度：点过 = 1+alpha，没点过 = 1
    als_reg: float = 50.0         # L2 正则；每人平均只点过约 8 个物品，必须压得住
    als_iters: int = 15
    route_topk: int = 50          # 每路各捞 50 个进候选池


DEFAULT_RECALL = RecallConfig()


def build_click_matrix(train: pd.DataFrame,
                       cfg: DataConfig = DEFAULT_CONFIG) -> np.ndarray:
    """train 期点击 -> 0/1 矩阵 R[user, item]。同一物品点多次也只记 1。

    注意口径：空格（没点过）混合了「曝光没点」和「根本没曝光」，
    召回层先这么用；这个混杂正是曝光偏置的来源，评估时要记住。
    """
    R = np.zeros((cfg.n_users, cfg.n_items), dtype=float)
    clicks = train[train["clicked"] == 1]
    R[clicks["user_id"].to_numpy(), clicks["item_id"].to_numpy()] = 1.0
    return R


def popularity_scores(R: np.ndarray) -> np.ndarray:
    """热门路分数：每个物品被多少用户点过，所有用户同一行。"""
    return np.tile(R.sum(axis=0), (R.shape[0], 1))


def itemcf_scores(R: np.ndarray, shrink: float = DEFAULT_RECALL.itemcf_shrink) -> np.ndarray:
    """ItemCF 分数 = R @ sim，sim 是带收缩的物品余弦相似度。

    sim[i, j] = 共现人数 / (sqrt(点i人数 * 点j人数) + shrink)
    shrink 的作用：两个冷门物品被同一个人点过，共现=1、余弦却能到 1.0，
    那是巧合不是相似；分母加 shrink 把这种小样本相似度压下去。
    """
    co = R.T @ R                                # co[i, j] = 同时点过 i、j 的人数
    norm = np.sqrt(np.diag(co))
    denom = np.outer(norm, norm) + shrink
    # 无人点过的物品 norm=0、shrink=0 时分母为 0：相似度定义为 0，不出 NaN
    sim = np.divide(co, denom, out=np.zeros_like(co), where=denom > 0)
    np.fill_diagonal(sim, 0.0)                  # 自己和自己不算相似
    return R @ sim


def als_mf_scores(R: np.ndarray, rcfg: RecallConfig = DEFAULT_RECALL,
                  seed: int = DEFAULT_CONFIG.seed) -> np.ndarray:
    """隐式反馈 ALS 矩阵分解（Hu-Koren-Volinsky 2008 的手写 NumPy 版）。

    目标：min sum_{u,i} c_ui * (p_ui - x_u·y_i)^2 + reg*(|x|^2+|y|^2)
    p_ui = 是否点过（0/1），c_ui = 1 + alpha*p_ui（点过更可信）。
    交替求解：固定 Y 时每个 x_u 是一个带正则的最小二乘，有闭式解；
    再固定 X 解 Y。seed 固定，初始化可复现。
    """
    rng = np.random.default_rng(seed)
    n_users, n_items = R.shape
    d = rcfg.als_dim
    X = rng.normal(0.0, 0.1, size=(n_users, d))
    Y = rng.normal(0.0, 0.1, size=(n_items, d))
    C = 1.0 + rcfg.als_alpha * R                # 置信度矩阵
    eye = np.eye(d)
    for _ in range(rcfg.als_iters):
        YtY = Y.T @ Y
        for u in range(n_users):
            # Y^T C_u Y = YtY + Y^T diag(c_u - 1) Y，只有点击处 c-1 非零
            A = YtY + Y.T @ ((C[u] - 1.0)[:, None] * Y) + rcfg.als_reg * eye
            X[u] = np.linalg.solve(A, Y.T @ (C[u] * R[u]))
        XtX = X.T @ X
        for i in range(n_items):
            A = XtX + X.T @ ((C[:, i] - 1.0)[:, None] * X) + rcfg.als_reg * eye
            Y[i] = np.linalg.solve(A, X.T @ (C[:, i] * R[:, i]))
    return X @ Y.T


def topk_items(scores_row: np.ndarray, seen: np.ndarray, k: int) -> np.ndarray:
    """单用户 top-k：排除已点过的，并列按 item_id 从小到大（stable 排序）。"""
    s = np.where(seen, -np.inf, scores_row)
    return np.argsort(-s, kind="stable")[:k]


def relevant_from_val(val: pd.DataFrame, R: np.ndarray) -> dict[int, set[int]]:
    """val 期相关集：val 里点过、且 train 期没点过的新物品。

    排除 train 已点过的，因为候选生成也排除它们——分母里放够不着的
    物品，Recall 会被人为压低，口径就不公平了。只保留至少有 1 个
    新点击的用户（其余用户没法算 Recall，单独报人数）。
    """
    rel: dict[int, set[int]] = {}
    for u, group in val[val["clicked"] == 1].groupby("user_id"):
        new = set(group["item_id"].tolist()) - set(np.where(R[u] > 0)[0].tolist())
        if new:
            rel[int(u)] = new
    return rel


def recall_at_k(scores: np.ndarray, R: np.ndarray,
                rel: dict[int, set[int]], k: int) -> float:
    """Recall@k = 对每个用户，top-k 命中相关集的比例，再对用户取平均。"""
    hits = []
    for u, relevant in rel.items():
        topk = set(topk_items(scores[u], R[u] > 0, k).tolist())
        hits.append(len(topk & relevant) / len(relevant))
    return float(np.mean(hits)) if hits else 0.0


def coverage_at_k(scores: np.ndarray, R: np.ndarray, k: int) -> float:
    """覆盖率@k：有 train 点击的用户 top-k 并集占全库比例。防「只推热门」。

    冷用户（train 零点击）不计入：个性化路对他分数全为 0，top-k 退化成
    按 item_id 取前 k，会把覆盖率虚高——那不是真覆盖，是排序假象。
    """
    seen_items: set[int] = set()
    for u in range(scores.shape[0]):
        if R[u].sum() == 0:
            continue
        seen_items.update(topk_items(scores[u], R[u] > 0, k).tolist())
    return len(seen_items) / scores.shape[1]


def build_candidate_pool(route_scores: dict[str, np.ndarray], R: np.ndarray,
                         topk: int = DEFAULT_RECALL.route_topk) -> pd.DataFrame:
    """三路各捞 top-k 取并集，得到给排序层用的候选池。

    每行一个 (user, item)，带它被哪几路捞到（sources）和各路名次，
    排序切片可以直接吃这张表。冷用户（train 零点击）只走热门路。
    """
    rows = []
    cold_users = set(np.where(R.sum(axis=1) == 0)[0].tolist())
    for u in range(R.shape[0]):
        per_item: dict[int, dict[str, int]] = {}
        for route, scores in route_scores.items():
            if u in cold_users and route != "popularity":
                continue
            for rank, item in enumerate(topk_items(scores[u], R[u] > 0, topk), start=1):
                per_item.setdefault(int(item), {})[route] = rank
        for item, ranks in sorted(per_item.items()):
            rows.append({
                "user_id": u,
                "item_id": item,
                "sources": "+".join(sorted(ranks)),
                "rank_popularity": ranks.get("popularity"),
                "rank_itemcf": ranks.get("itemcf"),
                "rank_mf": ranks.get("mf"),
                "is_cold_user": int(u in cold_users),
            })
    return pd.DataFrame(rows)


def pool_recall(pool: pd.DataFrame, rel: dict[int, set[int]]) -> float:
    """候选池召回上限：相关物品有多少进了池子（排序再强也超不过它）。"""
    by_user = pool.groupby("user_id")["item_id"].apply(set).to_dict()
    hits = [len(by_user.get(u, set()) & relevant) / len(relevant)
            for u, relevant in rel.items()]
    return float(np.mean(hits)) if hits else 0.0
